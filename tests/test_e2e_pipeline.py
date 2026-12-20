"""End-to-end toy runs through ``src.engine.pipeline`` (the same entry point Colab calls per config)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import yaml

from conftest import CONFIGS, TOY_OVERLAY, toy_raw
from src.config import load_config_with_overlays, validate_config
from src.engine import pipeline as pipeline_mod
from src.engine.trainer import load_projector
from src.models.projector import build_projector
from src.utils.manifest import REQUIRED_FIELDS, sha256_file, verify_manifest

GIT = {"commit": "e" * 40, "dirty": False, "source": "test"}


@pytest.fixture(scope="module")
def stitch_run(tmp_path_factory):
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher

    root = tmp_path_factory.mktemp("e2e")
    toy = make_toy_mmad(root / "toy")
    cfg, overlays = load_config_with_overlays(CONFIGS / "stitch_dinov2_mlp_qwen.yaml", [TOY_OVERLAY])
    manifest = pipeline_mod.run(cfg, root / "data", root / "out", "cpu", toy_fetcher(toy), GIT, overlays=overlays)
    return cfg, root / "out", manifest, toy, root


def test_stitch_run_completes_and_verifies(stitch_run):
    cfg, out, m, _, _ = stitch_run
    assert m["status"] == "completed" and m["error"] is None
    assert set(REQUIRED_FIELDS) <= set(m)
    assert verify_manifest(json.loads((out / "run_manifest.json").read_text(encoding="utf-8")), out) == []
    assert all(c["expected"] == c["actual"] for c in m["counts"].values())
    assert {"records", "train_epoch0_samples", "train_epoch1_samples", "eval_caption", "eval_classify", "eval_mcq",
            "diagnostics_images", "diagnostics_swap_samples", "probe_features_train", "probe_features_val",
            "probe_features_test"} <= set(m["counts"])
    for name, art in m["artifacts"].items():
        assert sha256_file(out / art["path"]) == art["sha256"], name
    assert m["run_name"] == "stitch_dinov2_mlp_qwen__toy_tiny" and m["git"] == GIT


def test_manifest_records_the_overlay_as_a_deviation(stitch_run):
    _, _, m, _, _ = stitch_run
    (ov,) = m["overlays"]
    assert ov["name"] == "toy_tiny" and ov["sha256"] == sha256_file(TOY_OVERLAY)
    # vision_semantic (the dual-encoder tower) is not in a single-encoder config: skipped and recorded
    assert ov["applied"]["run"] == {"backend": "tiny_random"} and ov["skipped_sections"] == ["vision_semantic"]
    assert any('"overlay": "toy_tiny"' in d for d in m["deviations"])
    assert m["config"]["run"]["backend"] == "tiny_random"  # the merged config is what gets recorded


def test_freeze_audit_and_training_records(stitch_run):
    _, out, m, _, _ = stitch_run
    audit = m["freeze_audit"]
    assert audit["passed"] and audit["vision_sha256_before"] == audit["vision_sha256_after"]
    assert audit["llm_sha256_before"] == audit["llm_sha256_after"] and audit["n_llm_tensors"] > 5
    steps = [json.loads(line) for line in (out / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps) == m["metrics"]["train"]["optimizer_steps"] > 0
    assert [s["step"] for s in steps] == list(range(1, len(steps) + 1))
    assert all(np.isfinite(s["loss"]) and s["grad_norm"] is not None for s in steps)
    assert len(m["metrics"]["train"]["history"]) == 2


def test_predictions_and_metrics_cover_every_eval_sample(stitch_run):
    cfg, out, m, _, _ = stitch_run
    preds = [json.loads(line) for line in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    n = m["metrics"]["eval"]["n_samples"]
    assert len(preds) == sum(n.values()) and len({p["sample_id"] for p in preds}) == len(preds)
    assert {p["task"] for p in preds} == {"caption", "classify", "mcq"}
    probe = m["metrics"]["probe"]
    assert probe["test_macro_f1"] >= 0.9  # the toy defects are trivially visible to DINOv2 features
    assert {"bleu4", "rouge_l_f1", "keywords_location"} <= set(probe["knn_caption_baseline"])
    assert m["models"]["n_visual_tokens"] == 16 and m["models"]["projector_params"] > 0


def test_diagnostics_report_and_arrays(stitch_run):
    cfg, out, m, _, _ = stitch_run
    d = m["diagnostics"]
    assert set(d["swap"]) == set(cfg.diagnostics.swap_modes)
    assert {"ratio_visual_to_text", "flag_norm_mismatch"} <= set(d["norm"])
    assert {"vision", "projected"} == set(d["cosine"]) and d["verdict"]
    arr = np.load(out / "diagnostics_arrays.npz")
    m_img = m["counts"]["diagnostics_images"]["actual"]
    assert arr["visual_norm"].shape == arr["text_norm"].shape == (m_img,)
    assert arr["cosine_vision"].shape == arr["cosine_projected"].shape == (m_img, m_img)
    for mode in cfg.diagnostics.swap_modes:
        assert arr[f"swap_delta_{mode}"].shape == (m["counts"]["diagnostics_swap_samples"]["actual"],)
    assert d["norm"]["visual_token_norm_mean"] == pytest.approx(float(arr["visual_norm"].mean()), rel=1e-5)


def test_projector_checkpoint_round_trip(stitch_run):
    cfg, out, m, _, _ = stitch_run
    blob = torch.load(out / "projector.pt", map_location="cpu", weights_only=True)
    fresh = build_projector(cfg, 32, 32)
    meta = load_projector(fresh, out / "projector.pt", m["artifacts"]["projector"]["sha256"])
    assert meta["kind"] == "mlp2" and meta["n_visual_tokens"] == 16
    for k, v in fresh.state_dict().items():
        assert torch.equal(v, blob["state_dict"][k])
    with pytest.raises(ValueError, match="SHA256"):
        load_projector(fresh, out / "projector.pt", "0" * 64)


def test_batch_summary_is_written(stitch_run):
    _, out, _, _, _ = stitch_run
    summary = json.loads((out / "batch_summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"gadget", "widget"}
    assert (out / "batch_summary.md").read_text(encoding="utf-8").startswith("| 類別 |")


def test_linear_probe_and_sanity_runs(stitch_run):
    from src.data.toy_mmad import toy_fetcher

    _, _, main, toy, root = stitch_run
    cfg, ovs = load_config_with_overlays(CONFIGS / "baseline_dinov2_linear_probe.yaml", [TOY_OVERLAY])
    probe = pipeline_mod.run(cfg, root / "data", root / "probe", "cpu", toy_fetcher(toy), GIT, overlays=ovs)
    assert probe["status"] == "completed" and probe["freeze_audit"] == {}
    assert sorted(probe["overlays"][0]["skipped_sections"]) == ["chat", "diagnostics", "eval", "llm", "train",
                                                                "vision_semantic"]
    assert probe["metrics"]["probe"]["test_macro_f1"] == main["metrics"]["probe"]["test_macro_f1"]  # same features
    cfg, ovs = load_config_with_overlays(CONFIGS / "sanity_permuted_captions.yaml", [TOY_OVERLAY])
    sanity = pipeline_mod.run(cfg, root / "data", root / "sanity", "cpu", toy_fetcher(toy), GIT, overlays=ovs)
    assert sanity["status"] == "completed"
    assert sanity["data"]["split_sizes"] == main["data"]["split_sizes"]


def test_deviated_run_records_its_config_diff(stitch_run, tmp_path):
    from src.data.toy_mmad import toy_fetcher

    _, _, _, toy, _ = stitch_run
    original = tmp_path / "original.yaml"
    original.write_text(yaml.safe_dump(toy_raw()), encoding="utf-8")
    raw = toy_raw()
    raw["run"].update(name="stitch_toy_deviated_lr", deviated_from="original.yaml")
    raw["train"]["lr"] = 1e-3
    m = pipeline_mod.run(validate_config(raw), tmp_path / "data", tmp_path / "out", "cpu", toy_fetcher(toy), GIT,
                         code_root=tmp_path)
    diffs = [json.loads(d) for d in m["deviations"] if d.startswith("{")]
    (d,) = [d for d in diffs if "deviated_from" in d]
    assert d["config_diff"]["train.lr"] == {"original": 3e-3, "current": 1e-3}
    assert set(d["config_diff"]) == {"train.lr", "run.name", "run.deviated_from"}


def test_cli_entry_point_with_bundle_manifest(stitch_run, tmp_path):
    _, _, _, toy, _ = stitch_run
    bm = tmp_path / "bundle_manifest.json"
    bm.write_text(json.dumps({"git_commit": "a" * 40, "git_dirty": True, "files": {}}), encoding="utf-8")
    pipeline_mod.main(["--config", str(CONFIGS / "baseline_dinov2_linear_probe.yaml"), "--overlay", str(TOY_OVERLAY),
                       "--data-dir", str(tmp_path / "data"), "--out-dir", str(tmp_path / "out"), "--device", "cpu",
                       "--bundle-manifest", str(bm), "--local-mirror", str(toy["annotation"].parent)])
    m = json.loads((tmp_path / "out" / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "completed" and m["git"]["commit"] == "a" * 40 and m["git"]["source"] == "bundle"
    assert "code tree had uncommitted changes when this run started" in m["deviations"]
