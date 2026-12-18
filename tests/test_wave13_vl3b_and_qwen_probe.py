"""Wave 13 tests: Qwen2.5-VL text loader (qwen25_vl_text), Qwen2.5-VL vision probe, configs & toy e2e."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import Qwen2ForCausalLM, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from src.config import ConfigError, load_config, load_config_with_overlays, validate_config
from src.data.toy_mmad import make_toy_mmad
from src.engine.pipeline import local_mirror_fetcher, run
from src.models.stitched_vlm import (
    Qwen25VLVisionTower,
    build_tiny_qwen25_vl_vision,
    load_qwen25_vl_text_as_qwen2,
    patchify_qwen25_vl,
    qwen25_vl_text_from_vl,
)
from src.utils.manifest import verify_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
DUMMY_GIT = {"commit": "0" * 40, "dirty": False}


def _make_tiny_vl(tie_word_embeddings: bool) -> Qwen2_5_VLForConditionalGeneration:
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 100,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "tie_word_embeddings": tie_word_embeddings,
            "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "window_size": 56,
            "fullatt_block_indexes": [1],
        },
        tie_word_embeddings=tie_word_embeddings,
    )
    return Qwen2_5_VLForConditionalGeneration._from_config(cfg, attn_implementation="sdpa").eval()


@pytest.mark.parametrize("tie", [True, False])
def test_qwen25_vl_text_from_vl_matches_logits(tie):
    vl = _make_tiny_vl(tie_word_embeddings=tie)
    qwen2 = qwen25_vl_text_from_vl(vl, attn_implementation="sdpa").eval()
    assert isinstance(qwen2, Qwen2ForCausalLM)
    tied = qwen2.get_output_embeddings().weight.data_ptr() == qwen2.get_input_embeddings().weight.data_ptr()
    assert tied is tie
    torch.manual_seed(1)
    embeds = torch.randn(2, 7, 64)
    mask = torch.ones((2, 7), dtype=torch.long)
    with torch.no_grad():
        vl_logits = vl(inputs_embeds=embeds, attention_mask=mask).logits
        q2_logits = qwen2(inputs_embeds=embeds, attention_mask=mask).logits
    torch.testing.assert_close(q2_logits, vl_logits, atol=1e-5, rtol=0.0)


def test_qwen25_vl_text_error_paths():
    with pytest.raises(TypeError):
        qwen25_vl_text_from_vl(nn.Linear(4, 4))
    with pytest.raises(ValueError):
        load_qwen25_vl_text_as_qwen2("Qwen/Qwen2.5-VL-3B-Instruct", "main", torch.float32, "sdpa", False, True, "cpu")


def test_patchify_qwen25_vl_known_answer_and_errors():
    x = torch.arange(1 * 3 * 28 * 28, dtype=torch.float32).reshape(1, 3, 28, 28)
    patches, grid = patchify_qwen25_vl(x, patch_size=14, temporal_patch_size=2, merge_size=2)
    assert grid.tolist() == [[1, 2, 2]]
    ref = x[0].unsqueeze(0).repeat(2, 1, 1, 1).reshape(1, 2, 3, 1, 2, 14, 1, 2, 14)
    ref = ref.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(4, 3 * 2 * 14 * 14)
    torch.testing.assert_close(patches, ref, atol=1e-6, rtol=0.0)
    for bad in [(3, 28, 28), (1, 4, 28, 28), (1, 3, 30, 28)]:
        with pytest.raises(ValueError):
            patchify_qwen25_vl(torch.zeros(bad))


def test_qwen25_vl_vision_tower_and_config_guards():
    vl = _make_tiny_vl(tie_word_embeddings=True)
    tower = Qwen25VLVisionTower(vl.model.visual, 14, 2, 2).eval()
    with torch.no_grad():
        cls, regs, patches, grid = tower.forward_all(torch.randn(2, 3, 56, 56))
    assert cls.shape == (2, 64) and regs.shape == (2, 0, 64) and patches.shape == (2, 4, 64) and grid == (2, 2)

    raw = load_config(REPO_ROOT / "configs/baseline_qwen25_vl_linear_probe.yaml").to_dict()
    bad_cls = {**raw, "probe": {**raw["probe"], "pooling": ["cls", "mean"]}}
    with pytest.raises(ConfigError, match="no CLS token"):
        validate_config(bad_cls)
    bad_size = {**raw, "vision": {**raw["vision"], "image_size": 30}}
    with pytest.raises(ConfigError, match="divisible by 28"):
        validate_config(bad_size)


def test_wave13_toy_e2e_qwen_probe_and_vl3b_stage1_ablation(tmp_path):
    mirror = tmp_path / "mirror"
    make_toy_mmad(mirror)
    data_dir = tmp_path / "data"

    # 1. Qwen2.5-VL linear probe e2e
    probe_cfg, probe_ov = load_config_with_overlays(
        REPO_ROOT / "configs/baseline_qwen25_vl_linear_probe.yaml",
        [REPO_ROOT / "configs/overlays/toy_tiny.yaml"],
    )
    probe_out = tmp_path / "probe_run"
    probe_m = run(probe_cfg, data_dir, probe_out, "cpu", local_mirror_fetcher(mirror), DUMMY_GIT, overlays=probe_ov)
    assert verify_manifest(probe_m, probe_out) == []
    assert (probe_out / "probe_predictions.jsonl").exists()

    # 2. VL-3B stitched + stage1_infonce_only + epochs5 e2e
    st_cfg, st_ov = load_config_with_overlays(
        REPO_ROOT / "configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml",
        [
            REPO_ROOT / "configs/overlays/toy_tiny.yaml",
            REPO_ROOT / "configs/overlays/stage1_infonce_only.yaml",
            REPO_ROOT / "configs/overlays/epochs5.yaml",
        ],
    )
    assert st_cfg.train.epochs == 5
    assert st_cfg.align.stage1.cls_weight == 0.0 and st_cfg.align.stage2.aux_cls_weight == 0.0
    st_out = tmp_path / "stitch_vl3b_run"
    st_m = run(st_cfg, data_dir, st_out, "cpu", local_mirror_fetcher(mirror), DUMMY_GIT, overlays=st_ov)
    assert verify_manifest(st_m, st_out) == []
    assert (st_out / "lora.pt").exists()
