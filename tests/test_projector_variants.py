"""Phase-E projector options: 2x2 pixel-shuffle merger and the output-norm calibration / learnable gate."""
from __future__ import annotations

import math

import pytest
import torch

from conftest import toy_raw
from src.config import validate_config
from src.engine.diagnostics import norm_report
from src.models.projector import Projector, embedding_rms, pixel_shuffle
from src.models.stitched_vlm import build_stitched_vlm

# ---------------------------------------------------------------- pixel shuffle


def test_pixel_shuffle_known_answer_with_zero_padding():
    tokens = torch.arange(1, 10, dtype=torch.float32).reshape(1, 9, 1)  # 3x3 grid, values 1..9 row-major
    out = pixel_shuffle(tokens, 2)  # padded to 4x4, folded to 2x2 tokens of 4 values (dy, dx order)
    assert out.shape == (1, 4, 4)
    assert out[0].tolist() == [[1, 2, 4, 5], [3, 0, 6, 0], [7, 8, 0, 0], [9, 0, 0, 0]]


@pytest.mark.parametrize("grid,factor,expected", [(37, 2, 19), (16, 2, 8), (4, 2, 2), (5, 2, 3), (9, 3, 3)])
def test_pixel_shuffle_shapes_and_every_token_kept_once(grid, factor, expected):
    d = 3
    tokens = torch.randn(2, grid * grid, d)
    out = pixel_shuffle(tokens, factor)
    assert out.shape == (2, expected * expected, factor * factor * d)
    flat_in = tokens.reshape(2, -1)
    flat_out = out.reshape(2, -1)
    assert flat_out.shape[1] - flat_in.shape[1] == (expected * factor) ** 2 * d - grid * grid * d  # only zero pads
    for b in range(2):  # the multiset of values is preserved; padding adds zeros only
        kept = flat_out[b][flat_out[b] != 0].sort().values
        torch.testing.assert_close(kept, flat_in[b][flat_in[b] != 0].sort().values)


def test_pixel_shuffle_keeps_spatial_neighbours_together():
    g, d = 6, 2
    rows = torch.arange(g).repeat_interleave(g).float()
    cols = torch.arange(g).repeat(g).float()
    tokens = torch.stack([rows, cols], dim=-1).reshape(1, g * g, d)
    out = pixel_shuffle(tokens, 2).reshape(1, 9, 4, d)  # 9 merged tokens x 4 source patches x (row, col)
    for t in range(9):
        r, c = out[0, t, :, 0], out[0, t, :, 1]
        assert r.max() - r.min() <= 1 and c.max() - c.min() <= 1  # a 2x2 block, never two distant patches
        assert (r.min(), c.min()) == (2 * (t // 3), 2 * (t % 3))


def test_pixel_shuffle_rejects_non_square_grids():
    with pytest.raises(ValueError, match="square token grid"):
        pixel_shuffle(torch.randn(1, 10, 4), 2)


def test_projector_token_counts_and_parameter_count():
    p = Projector("pixel_shuffle_mlp", 768, 1536, 1536, "gelu", 2, False, "none")
    assert p.num_output_tokens(37 * 37) == 361 and p.num_output_tokens(256) == 64
    assert sum(x.numel() for x in p.parameters()) == (3072 * 1536 + 1536) + (1536 * 1536 + 1536)
    assert p(torch.randn(1, 1369, 768)).shape == (1, 361, 1536)
    with pytest.raises(ValueError, match="merge_factor >= 2"):
        Projector("pixel_shuffle_mlp", 8, 8, 8, "gelu", None, False, "none")
    with pytest.raises(ValueError, match="only valid for pixel_shuffle_mlp"):
        Projector("mlp2", 8, 8, 8, "gelu", 2, False, "none")


def test_hires_pixel_shuffle_model_trains_end_to_end(toy_records):
    from src.data.defect_dataset import DefectDataset, build_task_samples, collate, label_space

    records, root = toy_records
    raw = toy_raw("stitch_dinov2_pixelshuffle_hires.yaml")
    raw["vision"]["image_size"] = 70  # 5x5 patch grid: odd, so the zero-padding path is exercised
    cfg = validate_config(raw)
    model, tok, info = build_stitched_vlm(cfg, "cpu")
    assert model.n_visual == info["n_visual_tokens"] == 9  # ceil(5/2)^2
    samples = build_task_samples(records[:4], ["caption"], [], cfg.prompt, label_space(records), 0)
    ds = DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, True)
    batch = collate([ds[i] for i in range(4)], tok.pad_token_id, "right")
    assert int((batch["input_ids"] == -200).sum(dim=1).unique()) == 9
    loss = model.loss(batch)
    loss.backward()
    assert torch.isfinite(loss) and model.projector.net[0].weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- output norm calibration / gate

@pytest.mark.parametrize("mode", ["match_text_rms", "rmsnorm_gate", "layernorm_gate"])
def test_calibrated_output_sits_on_the_target_rms_at_init(mode):
    torch.manual_seed(0)
    p = Projector("mlp2", 16, 32, 64, "gelu", None, False, mode)
    with pytest.raises(RuntimeError, match="calibrate"):
        p(torch.randn(2, 5, 16))
    p.calibrate(0.037)
    out = p(torch.randn(2, 5, 16) * 50)  # input scale must not matter
    rms = out.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.full_like(rms, 0.037), rtol=1e-3, atol=0)
    if mode == "layernorm_gate":
        torch.testing.assert_close(out.mean(dim=-1), torch.zeros(2, 5), atol=1e-6, rtol=0)


def test_gate_is_learnable_but_fixed_rescale_is_not():
    gate = Projector("mlp2", 8, 8, 8, "gelu", None, False, "rmsnorm_gate")
    fixed = Projector("mlp2", 8, 8, 8, "gelu", None, False, "match_text_rms")
    gate.calibrate(0.5)
    fixed.calibrate(0.5)
    assert "log_gate" in dict(gate.named_parameters()) and gate.log_gate.item() == pytest.approx(math.log(0.5))
    assert "target_rms" in dict(fixed.named_buffers()) and "log_gate" not in dict(fixed.named_parameters())
    opt = torch.optim.SGD(gate.parameters(), lr=0.1)
    gate(torch.randn(3, 4, 8)).pow(2).sum().backward()  # pushes the scale down
    opt.step()
    assert gate.gate().item() < 0.5


def test_calibration_errors():
    with pytest.raises(RuntimeError, match="output_norm != none"):
        Projector("linear", 4, 4, None, None, None, False, "none").calibrate(1.0)
    p = Projector("linear", 4, 4, None, None, None, False, "rmsnorm_gate")
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="positive finite"):
            p.calibrate(bad)


def test_normgate_model_starts_on_the_llm_embedding_scale(toy_records):
    from src.data.defect_dataset import DefectDataset, build_task_samples, collate, label_space
    from src.engine.diagnostics import collect_tokens

    records, root = toy_records
    results = {}
    for name in ("stitch_dinov2_mlp_qwen.yaml", "stitch_dinov2_mlp_normgate.yaml"):
        cfg = validate_config(toy_raw(name))
        model, tok, info = build_stitched_vlm(cfg, "cpu")
        samples = build_task_samples(records[:6], ["caption"], [], cfg.prompt, label_space(records), 0)
        ds = DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, False)
        loader = torch.utils.data.DataLoader(ds, batch_size=3,
                                             collate_fn=lambda b, t=tok: collate(b, t.pad_token_id, "right"))
        _, proj, _, norms = collect_tokens(model, loader)
        results[name] = (norm_report(proj, norms, cfg.diagnostics.thresholds), info, model)
    gated, info, model = results["stitch_dinov2_mlp_normgate.yaml"]
    raw_rep = results["stitch_dinov2_mlp_qwen.yaml"][0]
    target = embedding_rms(model.llm.get_input_embeddings().weight)
    assert info["projector_target_rms"] == pytest.approx(target) and model.projector.gate().item() == pytest.approx(target)
    # mean row L2 norm of the vocabulary = sqrt(D) * mean row RMS for a table whose rows share one RMS scale
    assert gated["ratio_visual_to_vocab"] == pytest.approx(1.0, rel=0.05)
    assert not gated["flag_norm_mismatch"]
    assert raw_rep["flag_norm_mismatch"] and raw_rep["ratio_visual_to_vocab"] > 10  # untreated tiny model: mismatch
