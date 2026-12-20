"""Wave 4: two-stage alignment (Stage 1 vision-side alignment -> Stage 2 frozen-LM prediction finetune) and the
resampler at 518 px / on the SigLIP + DINOv2 channel concat.

(a) loss maths: InfoNCE with multi-positive caption groups and the cross-image cosine against naive loops; the
    caption target is the mean of the frozen embedding rows.
(b) Stage 1: the align loss falls, the LLM decoder never runs, only projector + head move, frozen parts stay
    bit-identical; Stage 2's auxiliary terms see each image once and never move the frozen head.
(c) end to end on the toy backend: Stage 1 -> Stage 2 -> eval, manifests verify, the freeze audit spans both
    stages and catches a change made between them; Stage 2 starts from the Stage 1 projector.
(d) shapes, 2D positions and gradient flow of the 64-query resampler on a 37x37 grid (518 px) and on the
    channel-concatenated dual-encoder grid.
(e) configs, the Colab notebook switch and ``colab_runner.py --toy`` on the three Wave 4 configs.
"""
from __future__ import annotations

import json
import math
import zipfile

import pytest
import torch
import torch.nn.functional as F

from conftest import CONFIGS, REPO, TOY_OVERLAY, raw_config, toy_raw
from src.config import ConfigError, load_config_with_overlays, validate_config
from src.data.defect_dataset import ImageRecordDataset, collate
from src.engine.stage1_align import (Stage2Aux, build_targets, caption_vectors, decoder_forbidden, info_nce,
                                     mean_cross_image_cosine, train_stage1)
from src.engine.trainer import train_projector
from src.models.dual_vision import DualEncoderFusion, resize_token_grid
from src.models.freeze_guard import changed_tensors, frozen_digests
from src.models.projector import grid_positions
from src.models.stitched_vlm import build_stitched_vlm
from src.utils.manifest import verify_manifest

TWO = "stitch_dinov2_resampler_2stage.yaml"
HIRES = "stitch_dinov2_resampler_hires518_2stage.yaml"
DUAL = "stitch_dual_siglip_dinov2_resampler_2stage.yaml"
WAVE4 = [TWO, HIRES, DUAL]
OLD_TEN = ["baseline_dinov2_linear_probe.yaml", "baseline_native_vlm_zero.yaml", "sanity_permuted_captions.yaml",
           "stitch_dinov2_linear_ablation.yaml", "stitch_dinov2_mlp_normgate.yaml", "stitch_dinov2_mlp_qwen.yaml",
           "stitch_dinov2_pixelshuffle_hires.yaml", "stitch_dinov2_resampler.yaml", "stitch_dual_eagle_style_seq.yaml",
           "stitch_dual_siglip_dinov2_concat.yaml"]
GIT = {"commit": "d" * 40, "dirty": False, "source": "test"}
RESAMPLER_CFG = {"num_queries": 64, "num_layers": 1, "num_heads": 4, "width": 32, "pos_embed": "sincos_2d"}


def quiet(_msg):
    pass


def build(name: str, stage1: dict | None = None, stage2: dict | None = None, **sections):
    raw = toy_raw(name)
    for sec, kv in sections.items():
        raw[sec].update(kv)
    raw["align"]["stage1"].update(stage1 or {})
    raw["align"]["stage2"].update(stage2 or {})
    cfg = validate_config(raw)
    model, tok, _ = build_stitched_vlm(cfg, "cpu")
    return cfg, model, tok


def stage1_inputs(cfg, model, tok, toy_records):
    """Train / val image datasets of the toy split, the targets and a fresh class head."""
    from src.engine.pipeline import make_splits

    records, root = toy_records
    splits = make_splits(cfg, records)
    targets = build_targets(model.llm, tok, splits["train"] + splits["val"], records)
    torch.manual_seed(0)
    head = torch.nn.Linear(model.llm_hidden, len(targets.classes))
    semantic = cfg.vision_semantic if "vision_semantic" in cfg else None
    train_ds = ImageRecordDataset(splits["train"], root, cfg.vision, semantic)
    val_ds = ImageRecordDataset(splits["val"], root, cfg.vision, semantic)
    return splits, targets, head, train_ds, val_ds


# ---------------------------------------------------------------- (a) loss maths

def naive_info_nce(v, t, groups, temperature):
    b = v.shape[0]
    logits = [[float(F.cosine_similarity(v[i], t[j], dim=0)) / temperature for j in range(b)] for i in range(b)]
    total = 0.0
    for direction in ("i2t", "t2i"):
        for i in range(b):
            row = [logits[i][j] if direction == "i2t" else logits[j][i] for j in range(b)]
            log_z = math.log(sum(math.exp(x) for x in row))
            pos = [j for j in range(b) if groups[j] == groups[i]]
            total += -sum(row[j] - log_z for j in pos) / len(pos) / b
    return total / 2


@pytest.mark.parametrize("groups", [[0, 1, 2, 3], [0, 0, 1, 2], [5, 5, 5, 5]])
def test_info_nce_equals_a_naive_multi_positive_loop(groups):
    torch.manual_seed(0)
    v, t = torch.randn(4, 8, dtype=torch.float64), torch.randn(4, 8, dtype=torch.float64)
    t[1] = t[0] if groups[0] == groups[1] else t[1]  # equal captions carry equal targets
    got = info_nce(v, t, torch.tensor(groups), 0.07)
    assert float(got) == pytest.approx(naive_info_nce(v, t, groups, 0.07), rel=1e-9)


def test_info_nce_with_distinct_captions_is_clip_loss():
    torch.manual_seed(1)
    v, t = torch.randn(5, 8), torch.randn(5, 8)
    logits = F.normalize(v, dim=-1) @ F.normalize(t, dim=-1).T / 0.1
    clip = 0.5 * (F.cross_entropy(logits, torch.arange(5)) + F.cross_entropy(logits.T, torch.arange(5)))
    torch.testing.assert_close(info_nce(v, t, torch.arange(5), 0.1), clip)
    # a perfectly aligned batch with a sharp temperature has a loss near 0
    assert float(info_nce(t * 3, t, torch.arange(5), 0.01)) < 1e-3


def test_mean_cross_image_cosine_known_values():
    x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [-3.0, 0.0]])
    # pairs: (0,1) 0, (0,2) -1, (1,2) 0 -> mean over the 6 ordered pairs = -2/6
    assert float(mean_cross_image_cosine(x)) == pytest.approx(-1 / 3)
    assert float(mean_cross_image_cosine(torch.ones(3, 4))) == pytest.approx(1.0)
    assert float(mean_cross_image_cosine(torch.ones(1, 4))) == 0.0


def test_caption_target_is_the_mean_of_frozen_embedding_rows(toy_records):
    cfg, model, tok = build(TWO)
    caption = "A scratch on the top left."
    (vec,) = caption_vectors(model.llm, tok, [caption])
    ids = tok.encode(caption)
    rows = model.llm.get_input_embeddings().weight[ids].float()
    torch.testing.assert_close(vec, rows.mean(dim=0))
    records, _ = toy_records
    targets = build_targets(model.llm, tok, records, records)
    normal = [r for r in records if not r["is_anomalous"]]
    assert len({targets.group[r["sample_id"]] for r in normal}) == 1  # one shared normal caption -> one group
    assert targets.classes == sorted({r["label"] for r in records}) and len(targets.classes) == 6
    with pytest.raises(ValueError, match="zero tokens"):
        caption_vectors(model.llm, tok, [""])


# ---------------------------------------------------------------- (b) Stage 1 and the Stage 2 auxiliary terms

def test_stage1_lowers_the_align_loss_without_the_decoder_or_any_frozen_change(toy_records, tmp_path):
    cfg, model, tok = build(TWO, stage1={"epochs": 6, "batch_size": 8, "lr": 1e-3, "warmup_ratio": 0.0,
                                         "scheduler": "constant", "select_by": "last"})
    _, targets, head, train_ds, val_ds = stage1_inputs(cfg, model, tok, toy_records)
    calls = []
    model.llm.get_decoder().register_forward_hook(lambda *a: calls.append(1))
    before = frozen_digests(model.frozen_parts())
    proj0 = {n: p.detach().clone() for n, p in model.projector.named_parameters()}
    head0 = head.weight.detach().clone()
    steps = tmp_path / "stage1_steps.jsonl"
    result = train_stage1(model, head, train_ds, val_ds, targets, cfg.align.stage1, 0, quiet, steps)
    hist = result["history"]
    assert hist[-1]["train_align_loss"] < 0.7 * hist[0]["train_align_loss"]
    assert hist[-1]["val_align_loss"] < hist[0]["val_align_loss"] and hist[-1]["train_cls_acc"] >= 0.75
    assert calls == []  # the LLM decoder never ran
    after = frozen_digests(model.frozen_parts())
    assert all(changed_tensors(before[p], after[p]) == [] for p in before)
    audit = result["freeze_audit"]
    assert audit["passed"] and audit["parts"] == ["vision", "llm"]
    assert all(audit[f"{p}_sha256_before"] == audit[f"{p}_sha256_after"] for p in audit["parts"])
    assert all(not torch.equal(p.detach(), proj0[n]) for n, p in model.projector.named_parameters())
    assert not torch.equal(head.weight, head0)
    lines = [json.loads(line) for line in steps.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == result["optimizer_steps"] == 6 * math.ceil(len(train_ds) / 8)
    assert {"align_loss", "contrastive", "cls", "cls_acc", "lr", "grad_norm"} <= set(lines[0])
    assert result["samples_per_epoch"] == [len(train_ds)] * 6 and result["val_samples_per_epoch"] == [len(val_ds)] * 6
    for rec in hist:
        assert {"val_cls_acc", "val_cross_image_cosine", "val_contrastive", "val_cls"} <= set(rec)
        assert -1.0 <= rec["val_cross_image_cosine"] <= 1.0


def test_stage1_selects_the_best_val_epoch(toy_records):
    cfg, model, tok = build(TWO, stage1={"epochs": 3, "batch_size": 8})
    _, targets, head, train_ds, val_ds = stage1_inputs(cfg, model, tok, toy_records)
    result = train_stage1(model, head, train_ds, val_ds, targets, cfg.align.stage1, 0, quiet)
    assert result["best_val_align_loss"] == min(h["val_align_loss"] for h in result["history"])


def test_decoder_guard_raises_and_is_removed():
    _, model, _ = build(TWO)
    embeds = torch.zeros(1, 3, model.llm_hidden)
    with decoder_forbidden(model.llm), pytest.raises(RuntimeError, match="decoder ran during Stage 1"):
        model.llm.get_decoder()(inputs_embeds=embeds)
    model.llm.get_decoder()(inputs_embeds=embeds)  # the hook is gone afterwards


def test_stage1_refuses_an_unfrozen_llm_and_a_frozen_weight_changed_in_place(toy_records):
    cfg, model, tok = build(TWO, stage1={"epochs": 1, "batch_size": 8})
    _, targets, head, train_ds, val_ds = stage1_inputs(cfg, model, tok, toy_records)
    model.llm.get_input_embeddings().weight.requires_grad_(True)
    with pytest.raises(AssertionError, match="outside 'projector.'"):
        train_stage1(model, head, train_ds, val_ds, targets, cfg.align.stage1, 0, quiet)
    model.llm.get_input_embeddings().weight.requires_grad_(False)
    w = model.vision.model.embeddings.patch_embeddings.projection.weight

    def nudge(module, args):
        with torch.no_grad():
            w.add_(1e-3)

    model.vision.model.register_forward_pre_hook(nudge)
    with pytest.raises(AssertionError, match="vision weights changed during training"):
        train_stage1(model, head, train_ds, val_ds, targets, cfg.align.stage1, 0, quiet)


def test_stage2_aux_counts_each_image_once_and_never_moves_the_head(toy_records):
    from src.data.defect_dataset import DefectDataset, build_task_samples, label_space

    cfg, model, tok = build(TWO, stage2={"aux_contrastive_weight": 0.5, "aux_cosine_weight": 0.5,
                                         "aux_cls_weight": 0.5})
    splits, targets, head, _, _ = stage1_inputs(cfg, model, tok, toy_records)
    records, root = toy_records
    aux = Stage2Aux(targets, head, cfg.align.stage2, cfg.align.stage1.temperature)
    assert not any(p.requires_grad for p in head.parameters())
    samples = build_task_samples(splits["train"][:2], list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt,
                                 label_space(records), cfg.split.seed)
    ds = DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, True)
    batch = collate([ds[i] for i in range(len(samples))], tok.pad_token_id, "right")
    assert len(samples) > 2  # several task samples of the same two images
    loss, parts = aux(model, batch)
    assert parts["n_images"] == 2 and torch.isfinite(loss)
    expected = 0.5 * (parts["contrastive"] + parts["cosine"] + parts["cls"])
    assert float(loss) == pytest.approx(expected, rel=1e-5)
    head0 = head.weight.detach().clone()
    loss.backward()
    assert head.weight.grad is None and torch.equal(head.weight, head0)
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.projector.parameters())


def test_stage2_trainer_logs_the_aux_term_and_keeps_selection_on_lm_nll(toy_records):
    from src.data.defect_dataset import DefectDataset, build_task_samples, label_space

    cfg, model, tok = build(TWO)
    splits, targets, head, _, _ = stage1_inputs(cfg, model, tok, toy_records)
    records, root = toy_records
    aux = Stage2Aux(targets, head, cfg.align.stage2, cfg.align.stage1.temperature)
    samples = build_task_samples(splits["train"][:3], list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt,
                                 label_space(records), cfg.split.seed)
    ds = DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, True)
    result = train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet, aux_loss=aux)
    assert all("aux_loss" in s and math.isfinite(s["aux_loss"]) for s in result["step_log"])
    assert all("train_aux_loss_mean" in h for h in result["history"])
    assert result["best_val_nll"] == min(h["val_nll"] for h in result["history"])
    assert result["freeze_audit"]["passed"]


# ---------------------------------------------------------------- (c) end to end

@pytest.fixture(scope="module")
def wave4_runs(tmp_path_factory):
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher
    from src.engine import pipeline as pipeline_mod

    root = tmp_path_factory.mktemp("wave4")
    toy = make_toy_mmad(root / "toy")
    out = {}
    for name in (TWO, DUAL):
        cfg, overlays = load_config_with_overlays(CONFIGS / name, [TOY_OVERLAY])
        run_dir = root / name[:-5]
        m = pipeline_mod.run(cfg, root / "data", run_dir, "cpu", toy_fetcher(toy), GIT, overlays=overlays)
        out[name] = (cfg, run_dir, m)
    return out, toy, root


@pytest.mark.parametrize("name,parts", [(TWO, ["vision", "llm"]), (DUAL, ["vision", "vision_semantic", "llm"])])
def test_two_stage_runs_complete_verify_and_audit_both_stages(wave4_runs, name, parts):
    cfg, run_dir, m = wave4_runs[0][name]
    assert m["status"] == "completed" and m["error"] is None
    assert verify_manifest(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")), run_dir) == []
    audit = m["freeze_audit"]
    assert audit["scope"] == "stage1_start_to_stage2_end" and audit["parts"] == parts and audit["passed"]
    for p in parts:  # one digest before Stage 1, the same digest after Stage 2, and per stage likewise
        assert audit[f"{p}_sha256_before"] == audit[f"{p}_sha256_after"]
        assert audit["stage1"][f"{p}_sha256_before"] == audit[f"{p}_sha256_before"]
        assert audit["stage2"][f"{p}_sha256_after"] == audit[f"{p}_sha256_after"]
    assert m["models"]["n_visual_tokens"] == 64
    epochs = cfg.align.stage1.epochs
    for e in range(epochs):
        assert m["counts"][f"stage1_train_epoch{e}_samples"]["actual"] == m["data"]["split_sizes"]["train"]
        assert m["counts"][f"stage1_val_epoch{e}_samples"]["actual"] == m["data"]["split_sizes"]["val"]
    s1 = m["metrics"]["stage1"]
    assert len(s1["history"]) == epochs and s1["n_classes"] == 6
    assert s1["stage2_aux"] == cfg.align.stage2.to_dict()
    steps = (run_dir / "stage1_steps.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(steps) == s1["optimizer_steps"] > 0
    assert {"stage1_steps", "stage1_projector", "stage1_cls_head", "projector"} <= set(m["artifacts"])
    head = torch.load(run_dir / "stage1_cls_head.pt", map_location="cpu", weights_only=True)
    assert head["state_dict"]["weight"].shape == (6, cfg.tiny.llm_hidden) and len(head["meta"]["classes"]) == 6
    assert all("aux_loss" in json.loads(line) for line in
               (run_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines())


def test_verify_manifest_flags_a_two_stage_run_without_the_spanning_audit(wave4_runs):
    _, run_dir, m = wave4_runs[0][TWO]
    broken = json.loads(json.dumps(m))
    broken["freeze_audit"]["scope"] = "stage2"
    assert verify_manifest(broken, run_dir) == ["two-stage run without a freeze audit from Stage 1 start to "
                                                "Stage 2 end"]
    broken = json.loads(json.dumps(m))
    del broken["artifacts"]["stage1_cls_head"]
    assert verify_manifest(broken, run_dir) == ["two-stage run without Stage 1 artifacts ['stage1_cls_head']"]


def test_stage2_starts_from_the_stage1_projector(wave4_runs, monkeypatch, tmp_path):
    from src.data.toy_mmad import toy_fetcher
    from src.engine import pipeline as pipeline_mod

    _, toy, _ = wave4_runs
    seen = {}
    real = pipeline_mod.train_projector

    def spy(model, *args, **kwargs):
        seen["state"] = {k: v.clone() for k, v in model.projector.state_dict().items()}
        seen["aux"] = kwargs["aux_loss"]
        return real(model, *args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "train_projector", spy)
    raw = toy_raw(TWO)
    raw["align"]["stage1"]["epochs"] = 2
    pipeline_mod.run(validate_config(raw), tmp_path / "data", tmp_path / "out", "cpu", toy_fetcher(toy), GIT)
    stage1 = torch.load(tmp_path / "out" / "stage1_projector.pt", map_location="cpu", weights_only=True)
    assert stage1["meta"]["stage"] == 1
    for k, v in stage1["state_dict"].items():
        assert torch.equal(seen["state"][k], v), k
    assert isinstance(seen["aux"], Stage2Aux)


def test_overall_audit_catches_a_change_between_the_two_stages(wave4_runs, monkeypatch, tmp_path):
    from src.data.toy_mmad import toy_fetcher
    from src.engine import pipeline as pipeline_mod

    _, toy, _ = wave4_runs
    real = pipeline_mod.train_projector

    def tamper_then_train(model, *args, **kwargs):
        with torch.no_grad():  # after Stage 1's own audit, before Stage 2 takes its digests
            model.llm.get_input_embeddings().weight[0, 0] += 1.0
        return real(model, *args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "train_projector", tamper_then_train)
    raw = toy_raw(TWO)
    raw["align"]["stage1"]["epochs"] = 1
    with pytest.raises(AssertionError, match=r"llm weights changed during training.*embed_tokens"):
        pipeline_mod.run(validate_config(raw), tmp_path / "data", tmp_path / "out", "cpu", toy_fetcher(toy), GIT)
    m = json.loads((tmp_path / "out" / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "failed" and "embed_tokens" in m["error"]


def test_all_zero_stage2_weights_train_without_an_aux_term(wave4_runs, tmp_path):
    from src.data.toy_mmad import toy_fetcher
    from src.engine import pipeline as pipeline_mod

    _, toy, _ = wave4_runs
    raw = toy_raw(TWO)
    raw["align"]["stage1"]["epochs"] = 1
    raw["align"]["stage2"].update(aux_contrastive_weight=0.0, aux_cosine_weight=0.0, aux_cls_weight=0.0)
    m = pipeline_mod.run(validate_config(raw), tmp_path / "data", tmp_path / "out", "cpu", toy_fetcher(toy), GIT)
    assert verify_manifest(m, tmp_path / "out") == []
    assert all("aux_loss" not in json.loads(line) for line in
               (tmp_path / "out" / "train_steps.jsonl").read_text(encoding="utf-8").splitlines())


# ---------------------------------------------------------------- (d) resampler at 518 px and on the dual grid

def test_518px_resampler_reads_a_37x37_grid_into_64_tokens_with_aligned_positions():
    cfg, model, _ = build(HIRES, vision={"image_size": 518})
    assert model.n_visual == 64
    resampler = model.projector.net
    pos_q, pos_k = resampler.positions(37 * 37, "cpu")
    assert pos_q.shape == (64, cfg.projector.resampler.width) and pos_k.shape == (1369, cfg.projector.resampler.width)
    # query anchor (i, j) sits at ((i + 0.5) * 37 / 8, ...) in patch units, i.e. over patch floor of that value
    anchors = grid_positions(8, 8, (37, 37))
    keys = grid_positions(37, 37, (37, 37))
    nearest = torch.cdist(anchors, keys).argmin(dim=1)
    for q in (0, 9, 27, 63):
        i, j = divmod(q, 8)
        assert divmod(int(nearest[q]), 37) == (int((i + 0.5) * 37 / 8), int((j + 0.5) * 37 / 8))
        sims = pos_q[q] @ pos_k.T  # the sin-cos codes peak at the patch under the anchor
        assert divmod(int(sims.argmax()), 37) == divmod(int(nearest[q]), 37)
    pixels = torch.randn(2, 3, 518, 518)
    tokens = model.encode_images(pixels)
    assert tokens.shape == (2, 1369, cfg.tiny.vision_hidden)
    out = model.visual_embeds(pixels)
    assert out.shape == (2, 64, model.llm_hidden) and torch.isfinite(out).all()
    out.pow(2).mean().backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.projector.parameters())
    assert all(p.grad is None for part in model.frozen_parts().values() for p in part.parameters())


def test_channel_concat_resampler_reads_the_layernormed_concat_grid():
    torch.manual_seed(0)
    fusion = DualEncoderFusion("channel_concat_resampler", 24, 32, 48, (3, 3), (4, 4), (4, 4), "cross_attn_resampler",
                               64, "gelu", True, "none", {**RESAMPLER_CFG, "num_queries": 9})
    assert fusion.num_output_tokens() == 9 and fusion.heads() == [fusion.head]
    sem = torch.randn(2, 9, 24, requires_grad=True)
    geo = torch.randn(2, 16, 32, requires_grad=True)
    seen = {}

    def grab(module, args):
        seen["x"] = args[0]

    fusion.head.register_forward_pre_hook(grab)
    out = fusion((sem, geo))
    assert out.shape == (2, 9, 48)
    expected = torch.cat([fusion.norm_sem(resize_token_grid(sem, (3, 3), (4, 4))), fusion.norm_geo(geo)], dim=-1)
    assert seen["x"].shape == (2, 16, 56) and torch.equal(seen["x"], expected)
    pos_q, pos_k = fusion.head.net.positions(16, "cpu")  # the 4x4 common grid carries the key positions
    assert pos_q.shape == (9, 32) and pos_k.shape == (16, 32)
    out.sum().backward()
    assert float(sem.grad.abs().sum()) > 0 and float(geo.grad.abs().sum()) > 0
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in fusion.parameters())


def test_channel_concat_resampler_at_full_size_is_256_by_1536_into_64_tokens():
    torch.manual_seed(0)
    fusion = DualEncoderFusion("channel_concat_resampler", 768, 768, 1536, (14, 14), (16, 16), (16, 16),
                               "cross_attn_resampler", 1536, "gelu", True, "none",
                               {"num_queries": 64, "num_layers": 1, "num_heads": 12, "width": 768,
                                "pos_embed": "sincos_2d"})
    seen = {}

    def grab(module, args):
        seen["shape"] = tuple(args[0].shape)

    fusion.head.net.register_forward_pre_hook(grab)
    with torch.no_grad():
        out = fusion((torch.randn(1, 196, 768), torch.randn(1, 256, 768)))
    assert seen["shape"] == (1, 256, 1536) and out.shape == (1, 64, 1536)
    assert fusion.head.net.kv_proj.weight.shape == (768, 1536)


def test_dual_resampler_model_trains_only_the_fusion(toy_records):
    cfg, model, tok = build(DUAL, stage1={"epochs": 1})
    assert list(model.frozen_parts()) == ["vision", "vision_semantic", "llm"] and model.n_visual == 64
    assert model.projector.kind == "channel_concat_resampler" and model.projector.target_grid == (4, 4)
    _, targets, head, train_ds, val_ds = stage1_inputs(cfg, model, tok, toy_records)
    result = train_stage1(model, head, train_ds, val_ds, targets, cfg.align.stage1, 0, quiet)
    assert result["freeze_audit"]["parts"] == ["vision", "vision_semantic", "llm"] and result["freeze_audit"]["passed"]


# ---------------------------------------------------------------- (e) configs, notebook, Colab runner

def _diff(a: dict, b: dict) -> set[str]:
    keys = {(s, k) for s in a for k in a[s]} | {(s, k) for s in b for k in b[s]}
    return {f"{s}.{k}" for s, k in keys if a.get(s, {}).get(k) != b.get(s, {}).get(k)}


def test_wave4_configs_change_one_thing_at_a_time():
    two = raw_config(TWO)
    assert _diff(raw_config("stitch_dinov2_resampler.yaml"), two) == {"run.name", "align.stage1", "align.stage2"}
    assert _diff(two, raw_config(HIRES)) == {"run.name", "vision.image_size"}
    assert raw_config(HIRES)["vision"]["image_size"] == 518
    dual = raw_config(DUAL)
    added = {f"{s}.{k}" for s in ("vision_semantic", "fusion") for k in dual[s]}
    assert _diff(two, dual) == {"run.name", "projector.pre_norm"} | added
    assert dual["fusion"]["kind"] == "channel_concat_resampler"
    assert dual["vision_semantic"] == raw_config("stitch_dual_siglip_dinov2_concat.yaml")["vision_semantic"]


def test_the_ten_earlier_configs_stay_single_stage():
    for name in OLD_TEN:
        assert "align" not in raw_config(name), name


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["align"]["stage1"].update(batch_size=1), "InfoNCE needs in-batch negatives"),
    (lambda r: r["align"]["stage1"].update(temperature=0.0), "temperature must be positive"),
    (lambda r: r["align"]["stage1"].update(contrastive_weight=0.0, cls_weight=0.0), "contrastive_weight > 0 or"),
    (lambda r: r["align"]["stage1"].update(cls_weight=0.0), "aux_cls_weight > 0 anchors"),
    (lambda r: r["align"]["stage2"].update(aux_cosine_weight=-0.1), "weights must be >= 0"),
    (lambda r: r["align"]["stage1"].update(epochs=0), "epochs must be >= 1"),
    (lambda r: r["align"]["stage1"].pop("temperature"), "missing required field"),
    (lambda r: r["align"]["stage2"].update(aux_var_weight=0.1), "unknown field"),
])
def test_align_config_errors(mutate, match):
    raw = raw_config(TWO)
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


def test_align_is_rejected_outside_stitch_runs():
    raw = raw_config("baseline_dinov2_linear_probe.yaml")
    raw["align"] = raw_config(TWO)["align"]
    with pytest.raises(ConfigError, match="not allowed"):
        validate_config(raw)


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["projector"].update(kind="mlp2", resampler=None), "needs projector.kind=cross_attn_resampler"),
    (lambda r: r["fusion"].update(align_grid_to=None), "align_grid_to"),
    (lambda r: r["projector"]["resampler"].update(num_queries=60), "square"),
])
def test_dual_resampler_config_errors(mutate, match):
    raw = raw_config(DUAL)
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


def test_wave4_configs_take_the_bf16_and_toy_overlays():
    for name in WAVE4:
        cfg, (rec,) = load_config_with_overlays(CONFIGS / name, [CONFIGS / "overlays" / "bf16.yaml"])
        assert cfg.llm.dtype == "bfloat16" and cfg.train.precision == "bf16" and "align" not in rec["applied"]
        assert validate_config(toy_raw(name)).run.backend == "tiny_random"


def test_notebook_runs_wave4_behind_a_switch_with_a_toy_preflight():
    import nbformat

    nb = nbformat.read(REPO / "colab" / "run_colab_gpu.ipynb", as_version=4)
    codes = [c.source for c in nb.cells if c.cell_type == "code"]
    settings = next(c for c in codes if "QUICK = " in c)
    preflight = next(c for c in codes if "'--toy'" in c)
    run_cell = next(c for c in codes if c.startswith("SESSION ="))
    assert "RUN_WAVE4 = False" in settings
    for cell in (preflight, run_cell):
        assert "if RUN_WAVE4:" in cell
        for name in WAVE4:
            assert f"configs/{name}" in cell, name


def test_colab_runner_toy_preflight_runs_the_three_wave4_configs(tmp_path):
    from colab import colab_runner, pack_for_colab
    from test_colab_roundtrip import fake_repo

    zip_path = pack_for_colab.pack(fake_repo(tmp_path), tmp_path / "dist", allow_dirty=False,
                                   git={"commit": "b" * 40, "dirty": False, "source": "git"})
    code_dir = tmp_path / "content" / "finetune_vlm"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(code_dir)
    drive = tmp_path / "drive"
    rc = colab_runner.main(["--code-dir", str(code_dir), "--drive-root", str(drive), "--device", "cpu", "--toy",
                            "--session", "wave4-toy", "--configs", *[f"configs/{n}" for n in WAVE4]])
    session_dir = drive / "runs" / "wave4-toy"
    s = json.loads((session_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rc == 0 and [r["status"] for r in s["runs"]] == ["completed"] * 3
    for r in s["runs"]:
        run_dir = session_dir / r["run_name"]
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert verify_manifest(m, run_dir) == [] and m["freeze_audit"]["scope"] == "stage1_start_to_stage2_end"
    summary = (session_dir / "session_summary.md").read_text(encoding="utf-8")
    assert "dual channel_concat_resampler (siglip + dinov2, cross_attn_resampler)" in summary
