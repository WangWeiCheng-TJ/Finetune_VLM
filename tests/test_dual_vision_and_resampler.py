"""Wave 3: dual frozen vision encoders (SigLIP + DINOv2) and the cross-attention resampler.

(a) grid alignment: SigLIP's 14x14 patch grid is resized to DINOv2's 16x16 by 2D bilinear interpolation,
    never truncated; checked against a naive per-cell implementation.
(b) freeze: both vision backbones and the LLM keep bit-identical weights (per-tensor SHA256) through real
    optimizer steps; only the fusion head moves.
(c) resampler: a fixed number of output tokens whatever the input grid, and the <image> / -100 layout
    still lines up one to one.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from conftest import CONFIGS, REPO, TOY_OVERLAY, raw_config, toy_raw
from src.config import ConfigError, load_config_with_overlays, validate_config
from src.data.defect_dataset import (IGNORE_INDEX, IMAGE_TOKEN_ID, DefectDataset, build_task_samples, collate,
                                     label_space)
from src.engine.trainer import train_projector
from src.models.dual_vision import DualEncoderFusion, SemanticTower, build_tiny_semantic, resize_token_grid
from src.models.freeze_guard import (assert_no_frozen_grads, assert_trainable_exact, changed_tensors, freeze_audit,
                                     frozen_digests)
from src.models.projector import Projector, ResamplerLayer, grid_positions, sincos_2d
from src.models.stitched_vlm import build_stitched_vlm

DUAL = ["stitch_dual_siglip_dinov2_concat.yaml", "stitch_dual_eagle_style_seq.yaml"]
FUSION_KIND = {DUAL[0]: "channel_concat_mlp", DUAL[1]: "sequence_concat_mlp"}
RESAMPLER = "stitch_dinov2_resampler.yaml"
RESAMPLER_CFG = {"num_queries": 9, "num_layers": 2, "num_heads": 4, "width": 32, "pos_embed": "sincos_2d"}


def build(name: str, **sections):
    raw = toy_raw(name)
    for sec, kv in sections.items():
        raw[sec].update(kv)
    cfg = validate_config(raw)
    model, tok, info = build_stitched_vlm(cfg, "cpu")
    return cfg, model, tok, info


def dataset(cfg, model, tok, samples, root, with_answer=True):
    semantic = cfg.vision_semantic if "vision_semantic" in cfg else None
    return DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, with_answer,
                         semantic)


def samples_for(cfg, records):
    return build_task_samples(records, list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt,
                              label_space(records), cfg.split.seed)


def quiet(_msg):
    pass


# ---------------------------------------------------------------- (a) grid alignment

def naive_bilinear(tokens: torch.Tensor, src: tuple[int, int], dst: tuple[int, int]) -> torch.Tensor:
    """Per output cell: sample the source grid at the image location of the cell centre (half-pixel
    convention), clamp to the outermost source centres, blend the 4 neighbours."""
    b, _, d = tokens.shape
    (h, w), (hh, ww) = src, dst
    grid = tokens.reshape(b, h, w, d)
    out = torch.empty(b, hh, ww, d, dtype=tokens.dtype)

    def axis(i, n_in, n_out):
        x = min(max((i + 0.5) * n_in / n_out - 0.5, 0.0), n_in - 1)
        i0 = int(math.floor(x))
        return i0, min(i0 + 1, n_in - 1), x - i0

    for r in range(hh):
        y0, y1, wy = axis(r, h, hh)
        for c in range(ww):
            x0, x1, wx = axis(c, w, ww)
            out[:, r, c] = ((1 - wy) * (1 - wx) * grid[:, y0, x0] + (1 - wy) * wx * grid[:, y0, x1]
                            + wy * (1 - wx) * grid[:, y1, x0] + wy * wx * grid[:, y1, x1])
    return out.reshape(b, hh * ww, d)


@pytest.mark.parametrize("src,dst", [((14, 14), (16, 16)), ((16, 16), (14, 14)), ((3, 3), (4, 4)), ((5, 7), (8, 4))])
def test_grid_resize_equals_naive_bilinear(src, dst):
    torch.manual_seed(0)
    tokens = torch.randn(2, src[0] * src[1], 5, dtype=torch.float64)
    out = resize_token_grid(tokens, src, dst)
    assert out.shape == (2, dst[0] * dst[1], 5)
    torch.testing.assert_close(out, naive_bilinear(tokens, src, dst), rtol=1e-12, atol=1e-12)


def test_siglip_14x14_to_dinov2_16x16_reproduces_a_linear_field_inside_the_grid():
    """Channel 0 = image row coordinate of the cell centre, channel 1 = column; bilinear interpolation is
    exact for linear fields wherever no clamping happens (all but the outermost ring)."""
    f64 = torch.float64
    r, c = torch.meshgrid(torch.arange(14, dtype=f64), torch.arange(14, dtype=f64), indexing="ij")
    tokens = torch.stack([(r + 0.5) / 14, (c + 0.5) / 14], dim=-1).reshape(1, 196, 2)
    out = resize_token_grid(tokens, (14, 14), (16, 16)).reshape(16, 16, 2)
    rr, cc = torch.meshgrid(torch.arange(16, dtype=f64), torch.arange(16, dtype=f64), indexing="ij")
    expected = torch.stack([(rr + 0.5) / 16, (cc + 0.5) / 16], dim=-1)
    torch.testing.assert_close(out[1:15, 1:15], expected[1:15, 1:15], rtol=0, atol=1e-12)
    # outermost ring: the sample point falls outside the first/last source centre and is clamped to it
    assert out[0, 5, 0] == pytest.approx(0.5 / 14) and out[15, 5, 0] == pytest.approx(13.5 / 14)


def test_grid_resize_keeps_orientation_and_is_identity_on_equal_grids():
    tokens = torch.zeros(1, 196, 1)
    tokens[0, 13, 0] = 1.0  # top-right corner of the 14x14 grid (row 0, column 13)
    out = resize_token_grid(tokens, (14, 14), (16, 16)).reshape(16, 16)
    assert divmod(int(out.argmax()), 16) == (0, 15)  # still top-right: not transposed, not flipped
    assert float(out[8:, :8].abs().sum()) == 0.0
    same = torch.randn(2, 256, 3)
    assert resize_token_grid(same, (16, 16), (16, 16)) is same


def test_grid_resize_never_truncates_a_mismatched_token_count():
    with pytest.raises(ValueError, match="14x14"):
        resize_token_grid(torch.randn(1, 200, 4), (14, 14), (16, 16))  # 200 tokens are not a 14x14 grid


def test_channel_concat_feeds_the_mlp_with_aligned_branches():
    torch.manual_seed(0)
    fusion = DualEncoderFusion("channel_concat_mlp", sem_dim=6, geo_dim=4, out_dim=12, sem_grid=(14, 14),
                               geo_grid=(16, 16), target_grid=(16, 16), head_kind="mlp2", hidden_dim=20,
                               activation="gelu", pre_norm=False, output_norm="none")
    sem, geo = torch.randn(2, 196, 6), torch.randn(2, 256, 4)
    seen = {}
    fusion.head.register_forward_hook(lambda m, args, out: seen.update(inp=args[0]))  # returns None: output kept
    out = fusion((sem, geo))
    assert out.shape == (2, 256, 12) and fusion.num_output_tokens() == 256
    torch.testing.assert_close(seen["inp"], torch.cat([resize_token_grid(sem, (14, 14), (16, 16)), geo], dim=-1))
    with pytest.raises(ValueError, match="14x14"):
        fusion((torch.randn(2, 256, 6), geo))  # semantic tokens that do not form the declared grid


def test_sequence_concat_projects_each_branch_and_appends_without_resizing():
    torch.manual_seed(0)
    fusion = DualEncoderFusion("sequence_concat_mlp", sem_dim=6, geo_dim=4, out_dim=12, sem_grid=(14, 14),
                               geo_grid=(16, 16), target_grid=None, head_kind="mlp2", hidden_dim=20,
                               activation="gelu", pre_norm=True, output_norm="none")
    sem, geo = torch.randn(2, 196, 6), torch.randn(2, 256, 4)
    out = fusion((sem, geo))
    assert out.shape == (2, 196 + 256, 12) and fusion.num_output_tokens() == 452
    torch.testing.assert_close(out[:, :196], fusion.head_sem(fusion.norm_sem(sem)))  # semantic block first
    torch.testing.assert_close(out[:, 196:], fusion.head_geo(fusion.norm_geo(geo)))


def test_tiny_siglip_and_clip_stubs_expose_the_patch_grid():
    for family, n_prefix in (("siglip", 0), ("clip", 1)):
        raw = toy_raw(DUAL[0])
        raw["vision_semantic"]["family"] = family
        cfg = validate_config(raw)
        model, patch, info = build_tiny_semantic(cfg)
        tower = SemanticTower(model, family, patch, cfg.vision_semantic.feature_layer).eval()
        px = torch.randn(2, 3, 48, 48)
        summary, regs, patches, grid = tower.forward_all(px)
        out = model(pixel_values=px, output_hidden_states=True)
        assert grid == (3, 3) and patches.shape == (2, 9, cfg.tiny.semantic_hidden) and regs.shape[1] == 0
        assert torch.equal(patches, out.hidden_states[cfg.vision_semantic.feature_layer][:, n_prefix:])
        assert torch.equal(summary, out.pooler_output) and info["model_id"] == f"tiny-random-{family}"
    with pytest.raises(ValueError, match="feature_layer"):
        SemanticTower(model, "clip", patch, -(model.config.num_hidden_layers + 1))


# ---------------------------------------------------------------- (b) three-part freeze

@pytest.mark.parametrize("name", DUAL)
def test_three_real_steps_change_the_fusion_head_and_no_frozen_weight(name, toy_records):
    records, root = toy_records
    cfg, model, tok, info = build(name)
    parts = model.frozen_parts()
    assert list(parts) == ["vision", "vision_semantic", "llm"]
    assert info["vision_semantic"]["model_id"] == "tiny-random-siglip" and info["fusion"]["kind"] == FUSION_KIND[name]
    before = frozen_digests(parts)
    head0 = {n: p.detach().clone() for n, p in model.projector.named_parameters()}
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:12], root)
    opt = torch.optim.AdamW(model.projector.parameters(), lr=1e-2)
    model.train()
    assert not any(m.training for part in parts.values() for m in part.modules())
    for step in range(3):
        batch = collate([ds[i] for i in range(4 * step, 4 * step + 4)], tok.pad_token_id, "right")
        assert batch["pixel_values"].shape == (4, 3, 56, 56) and batch["pixel_values_semantic"].shape == (4, 3, 48, 48)
        loss = model.loss(batch)
        assert torch.isfinite(loss)
        loss.backward()
        for part_name, part in parts.items():
            assert_no_frozen_grads(part, part_name)
        assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.projector.parameters())
        opt.step()
        opt.zero_grad(set_to_none=True)
    after = frozen_digests(model.frozen_parts())
    for part_name in parts:
        assert changed_tensors(before[part_name], after[part_name]) == [] and len(before[part_name]) > 5
    audit = freeze_audit(before, after)
    assert audit["parts"] == ["vision", "vision_semantic", "llm"] and audit["passed"]
    assert audit["vision_semantic_sha256_before"] == audit["vision_semantic_sha256_after"]
    for n, p in model.projector.named_parameters():
        assert not torch.equal(p.detach(), head0[n]), f"projector.{n} did not move"


def test_trainer_audits_both_backbones_and_the_llm(toy_records):
    records, root = toy_records
    cfg, model, tok, _ = build(DUAL[0])
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:8], root)
    result = train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)
    audit = result["freeze_audit"]
    assert audit["parts"] == ["vision", "vision_semantic", "llm"] and audit["passed"]
    for part in audit["parts"]:
        assert audit[f"{part}_sha256_before"] == audit[f"{part}_sha256_after"] and audit[f"n_{part}_tensors"] > 5


def test_unfrozen_semantic_tower_is_caught_before_any_step(toy_records):
    records, root = toy_records
    cfg, model, tok, _ = build(DUAL[1])
    model.vision_semantic.model.vision_model.post_layernorm.weight.requires_grad_(True)
    with pytest.raises(AssertionError, match="outside 'projector.'.*vision_semantic"):
        assert_trainable_exact(model, "projector.")
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:8], root)
    with pytest.raises(AssertionError, match="outside 'projector.'"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)


def test_in_place_change_of_a_semantic_weight_fails_the_audit(toy_records):
    records, root = toy_records
    cfg, model, tok, _ = build(DUAL[0])
    w = model.vision_semantic.model.vision_model.embeddings.patch_embedding.weight

    def nudge(module, args):
        with torch.no_grad():
            w.add_(1e-3)

    model.vision_semantic.model.register_forward_pre_hook(nudge)
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:8], root)
    with pytest.raises(AssertionError, match=r"vision_semantic weights changed during training.*patch_embedding"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)


def test_freeze_audit_refuses_a_different_set_of_parts():
    a = {"vision": {"w": "0"}, "llm": {"w": "1"}}
    with pytest.raises(AssertionError, match="parts"):
        freeze_audit(a, {"vision": {"w": "0"}})


# ---------------------------------------------------------------- (c) resampler

@pytest.mark.parametrize("n_tokens", [16, 36, 256])
def test_resampler_emits_num_queries_tokens_for_any_grid(n_tokens):
    torch.manual_seed(0)
    p = Projector("cross_attn_resampler", 32, 48, 64, "gelu", None, False, "none", resampler=RESAMPLER_CFG)
    out = p(torch.randn(2, n_tokens, 32))
    assert out.shape == (2, 9, 48) and p.num_output_tokens(n_tokens) == 9
    assert torch.isfinite(out).all()


def test_resampler_attention_equals_torch_multihead_attention():
    torch.manual_seed(0)
    layer = ResamplerLayer(16, 4, 32)
    mha = nn.MultiheadAttention(16, 4, batch_first=True)
    with torch.no_grad():
        mha.in_proj_weight.copy_(torch.cat([layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight]))
        mha.in_proj_bias.copy_(torch.cat([layer.q_proj.bias, layer.k_proj.bias, layer.v_proj.bias]))
        mha.out_proj.weight.copy_(layer.o_proj.weight)
        mha.out_proj.bias.copy_(layer.o_proj.bias)
    q, k, v = torch.randn(2, 5, 16), torch.randn(2, 7, 16), torch.randn(2, 7, 16)
    torch.testing.assert_close(layer.attend(q, k, v), mha(q, k, v, need_weights=False)[0], rtol=1e-5, atol=1e-6)


def test_resampler_is_blind_to_patch_order_without_positions_and_not_with_them():
    torch.manual_seed(0)
    x, perm = torch.randn(2, 16, 32), torch.randperm(16)
    for pos, order_blind in (("none", True), ("sincos_2d", False)):
        torch.manual_seed(1)
        p = Projector("cross_attn_resampler", 32, 24, 48, "gelu", None, False, "none",
                      resampler={**RESAMPLER_CFG, "num_queries": 4, "pos_embed": pos})
        assert torch.allclose(p(x), p(x[:, perm]), atol=1e-5) is order_blind, pos


def test_sincos_known_values():
    emb = sincos_2d(torch.tensor([[0.0, 0.0], [1.0, 2.0]]), 8)  # quarter = 2 frequencies: 1 and 1/100
    w = torch.tensor([1.0, 0.01])
    expected = torch.cat([torch.sin(1 * w), torch.cos(1 * w), torch.sin(2 * w), torch.cos(2 * w)])
    torch.testing.assert_close(emb[0], torch.tensor([0.0, 0, 1, 1, 0, 0, 1, 1]))
    torch.testing.assert_close(emb[1], expected)
    with pytest.raises(ValueError, match="divisible by 4"):
        sincos_2d(torch.zeros(1, 2), 6)


def test_each_query_anchor_is_closest_to_its_own_2x2_patch_block():
    """8x8 query anchors in the 16x16 key frame: the 4 most similar key positions of query (i, j) are the
    patches (2i..2i+1, 2j..2j+1), so the position term biases every query towards its own region."""
    keys = sincos_2d(grid_positions(16, 16, (16, 16)), 64)
    queries = sincos_2d(grid_positions(8, 8, (16, 16)), 64)
    sim = queries @ keys.T
    for qi in range(64):
        i, j = divmod(qi, 8)
        block = {(2 * i + dy) * 16 + 2 * j + dx for dy in (0, 1) for dx in (0, 1)}
        assert set(sim[qi].topk(4).indices.tolist()) == block


def test_resampler_model_keeps_image_slots_and_labels_aligned(toy_records):
    records, root = toy_records
    cfg, model, tok, info = build(RESAMPLER)
    assert model.n_visual == info["n_visual_tokens"] == cfg.projector.resampler.num_queries == 64
    samples = samples_for(cfg, [r for r in records if r["is_anomalous"]][:2])
    ds = dataset(cfg, model, tok, samples, root)
    items = [ds[i] for i in range(len(samples))]
    batch = collate(items, tok.pad_token_id, "right")
    ids, labels, am = batch["input_ids"], batch["labels"], batch["attention_mask"]
    pre = cfg.chat.template.format(system=cfg.prompt.system, question="?").split(cfg.chat.image_placeholder)[0]
    prefix_len = len(tok.encode(pre))
    for b, (it, s) in enumerate(zip(items, samples)):
        length, p = len(it["input_ids"]), it["prompt_len"]
        answer_ids = tok.encode(s["answer"] + cfg.chat.answer_suffix)
        assert (ids[b] == IMAGE_TOKEN_ID).nonzero().flatten().tolist() == list(range(prefix_len, prefix_len + 64))
        assert (labels[b, :p] == IGNORE_INDEX).all() and labels[b, p:length].tolist() == answer_ids
        assert (labels[b, length:] == IGNORE_INDEX).all() and (am[b, length:] == 0).all()
    visual = model.visual_embeds(batch["pixel_values"])
    assert visual.shape == (len(items), 64, model.llm_hidden)
    embeds = model.splice(ids, visual)
    for b in range(ids.shape[0]):
        img = ids[b] == IMAGE_TOKEN_ID
        assert torch.equal(embeds[b, img], visual[b])
    ref = model.llm(inputs_embeds=embeds, attention_mask=am, labels=labels).loss
    torch.testing.assert_close(model.loss(batch), ref, rtol=1e-5, atol=1e-6)


def test_resampler_token_count_does_not_follow_the_image_size():
    _, small, _, _ = build(RESAMPLER, vision={"image_size": 28})  # 2x2 patch grid
    _, large, _, _ = build(RESAMPLER, vision={"image_size": 112})  # 8x8 patch grid
    for model, size in ((small, 28), (large, 112)):
        assert model.n_visual == 64
        assert model.visual_embeds(torch.randn(2, 3, size, size)).shape == (2, 64, model.llm_hidden)


# ---------------------------------------------------------------- configs

def _diff(a: dict, b: dict) -> set[str]:
    keys = {(s, k) for s in a for k in a[s]} | {(s, k) for s in b for k in b[s]}
    return {f"{s}.{k}" for s, k in keys if a.get(s, {}).get(k) != b.get(s, {}).get(k)}


def test_new_configs_change_only_the_connector():
    main = raw_config()
    assert _diff(main, raw_config(RESAMPLER)) == {"run.name", "projector.kind", "projector.resampler"}
    for name in DUAL:
        other = raw_config(name)
        added = {f"{s}.{k}" for s in ("vision_semantic", "fusion") for k, v in other[s].items() if v is not None}
        assert _diff(main, other) == {"run.name", "projector.pre_norm"} | added, name
        assert other["fusion"]["kind"] == FUSION_KIND[name]
    a, b = raw_config(DUAL[0]), raw_config(DUAL[1])
    assert a["vision_semantic"] == b["vision_semantic"] and a["projector"] == b["projector"]


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.pop("fusion"), "together"),
    (lambda r: r["fusion"].update(align_grid_to=None), "align_grid_to"),
    (lambda r: r["fusion"].update(kind="sequence_concat_mlp"), "align_grid_to"),
    (lambda r: r["vision"].update(keep_cls=True), "patch grid"),
    (lambda r: r["projector"].update(kind="pixel_shuffle_mlp", merge_factor=2), "mlp2 or linear"),
    (lambda r: r["vision_semantic"].update(feature_layer=0), "feature_layer"),
    (lambda r: r["vision_semantic"].update(family="eva"), "not in"),
])
def test_dual_config_errors(mutate, match):
    raw = raw_config(DUAL[0])
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["projector"].update(resampler=None), "resampler"),
    (lambda r: r["projector"]["resampler"].update(num_queries=10), "square"),
    (lambda r: r["projector"]["resampler"].update(num_heads=5), "num_heads"),
    (lambda r: r["projector"]["resampler"].update(num_layers=0), "num_layers"),
    (lambda r: r["projector"].update(hidden_dim=None), "hidden_dim"),
    (lambda r: r["vision"].update(keep_registers=True), "patch grid"),
    (lambda r: r["projector"].update(merge_factor=2), "merge_factor"),
])
def test_resampler_config_errors(mutate, match):
    raw = raw_config(RESAMPLER)
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


def test_resampler_section_is_rejected_on_other_connectors_and_dual_sections_on_probe_runs():
    raw = raw_config()
    raw["projector"]["resampler"] = raw_config(RESAMPLER)["projector"]["resampler"]
    with pytest.raises(ConfigError, match="resampler"):
        validate_config(raw)
    raw = raw_config("baseline_dinov2_linear_probe.yaml")
    raw["vision_semantic"] = raw_config(DUAL[0])["vision_semantic"]
    with pytest.raises(ConfigError, match="not allowed"):
        validate_config(raw)


def test_bf16_overlay_reaches_the_semantic_tower():
    cfg, (rec,) = load_config_with_overlays(CONFIGS / DUAL[0], [CONFIGS / "overlays" / "bf16.yaml"])
    assert cfg.vision_semantic.dtype == cfg.vision.dtype == cfg.llm.dtype == "bfloat16"
    assert rec["skipped_sections"] == ["native_vlm"]


# ---------------------------------------------------------------- end to end (toy backend)

@pytest.fixture(scope="module")
def wave3_runs(tmp_path_factory):
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher
    from src.engine import pipeline as pipeline_mod

    root = tmp_path_factory.mktemp("wave3")
    toy = make_toy_mmad(root / "toy")
    out = {}
    for name in DUAL + [RESAMPLER]:
        cfg, overlays = load_config_with_overlays(CONFIGS / name, [TOY_OVERLAY])
        run_dir = root / name[:-5]
        m = pipeline_mod.run(cfg, root / "data", run_dir, "cpu", toy_fetcher(toy),
                             {"commit": "f" * 40, "dirty": False, "source": "test"}, overlays=overlays)
        out[name] = (cfg, run_dir, m)
    return out


@pytest.mark.parametrize("name,n_visual,parts", [
    (DUAL[0], 16, ["vision", "vision_semantic", "llm"]),  # 3x3 SigLIP stub resized onto the 4x4 DINOv2 grid
    (DUAL[1], 25, ["vision", "vision_semantic", "llm"]),  # 9 + 16 tokens, no resizing
    (RESAMPLER, 64, ["vision", "llm"]),
])
def test_pipeline_runs_complete_and_verify(wave3_runs, name, n_visual, parts):
    from src.utils.manifest import verify_manifest

    cfg, run_dir, m = wave3_runs[name]
    assert m["status"] == "completed" and m["error"] is None
    assert verify_manifest(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")), run_dir) == []
    assert m["models"]["n_visual_tokens"] == n_visual
    audit = m["freeze_audit"]
    assert audit["parts"] == parts and all(audit[f"{p}_sha256_before"] == audit[f"{p}_sha256_after"] for p in parts)
    assert all(c["expected"] == c["actual"] for c in m["counts"].values())


@pytest.mark.parametrize("name", DUAL)
def test_dual_runs_report_both_frozen_branches(wave3_runs, name):
    cfg, run_dir, m = wave3_runs[name]
    d = m["diagnostics"]
    assert set(d["cosine"]) == {"vision", "vision_semantic", "projected"}
    probe = m["metrics"]["probe"]
    assert probe["towers"] == ["vision", "vision_semantic"]
    assert probe["feature_dim"] == len(cfg.probe.pooling) * (cfg.tiny.vision_hidden + cfg.tiny.semantic_hidden)
    arr = np.load(run_dir / "diagnostics_arrays.npz")
    m_img = m["counts"]["diagnostics_images"]["actual"]
    assert arr["cosine_vision_semantic"].shape == arr["cosine_vision"].shape == (m_img, m_img)
    assert m["models"]["fusion"]["semantic_grid"] == [3, 3] and m["models"]["fusion"]["vision_grid"] == [4, 4]


def test_resampler_run_reports_a_dinov2_only_probe(wave3_runs):
    _, _, m = wave3_runs[RESAMPLER]
    assert m["metrics"]["probe"]["towers"] == ["vision"] and set(m["diagnostics"]["cosine"]) == {"vision", "projected"}


def test_session_report_names_each_connector(wave3_runs):
    from src.utils.report import summarize

    manifests = {m["run_name"]: m for _, _, m in wave3_runs.values()}
    session = {"session": "s", "bundle_git_commit": "f" * 40, "bundle_git_dirty": False, "device": "cpu",
               "overlays": [], "runs": [{"run_name": n, "config": n, "status": "completed", "returncode": 0,
                                         "reason": None} for n in manifests]}
    text = summarize(session, manifests, {})
    for label in ("dual channel_concat_mlp (siglip + dinov2, mlp2)", "dual sequence_concat_mlp (siglip + dinov2, mlp2)",
                  "cross_attn_resampler"):
        assert label in text


# ---------------------------------------------------------------- Colab notebook

def test_notebook_can_run_the_four_single_and_two_dual_connectors():
    import nbformat

    nb = nbformat.read(REPO / "colab" / "run_colab_gpu.ipynb", as_version=4)
    codes = [c.source for c in nb.cells if c.cell_type == "code"]
    settings = next(c for c in codes if "QUICK = " in c)
    preflight = next(c for c in codes if "'--toy'" in c)
    run_cell = next(c for c in codes if c.startswith("SESSION ="))
    assert "RUN_STITCHING_SUITE = " in settings
    for name in ("stitch_dinov2_mlp_qwen", "stitch_dinov2_linear_ablation", "stitch_dinov2_pixelshuffle_hires",
                 "stitch_dinov2_resampler", "stitch_dual_siglip_dinov2_concat", "stitch_dual_eagle_style_seq"):
        assert f"configs/{name}.yaml" in run_cell, name
    for cell in (preflight, run_cell):  # the new connectors are preflighted on the tiny models before real runs
        assert "if RUN_STITCHING_SUITE:" in cell
        assert "configs/stitch_dinov2_resampler.yaml" in cell and "configs/stitch_dual_eagle_style_seq.yaml" in cell
