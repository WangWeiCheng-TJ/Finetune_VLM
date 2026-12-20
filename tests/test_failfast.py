"""Fail-fast guards: non-finite numbers, schema violations and sample-count mismatches raise, never log-and-go-on."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from conftest import raw_config, toy_raw
from src.config import ConfigError, validate_config
from src.data.defect_dataset import DefectDataset, build_task_samples, label_space
from src.engine import pipeline as pipeline_mod
from src.engine.trainer import train_projector
from src.models.dinov2_probe import extract_features
from src.models.stitched_vlm import build_stitched_vlm
from src.utils.manifest import RunManifest, verify_manifest

GIT = {"commit": "f" * 40, "dirty": False, "source": "test"}


def tiny_setup(toy_records, n=8):
    records, root = toy_records
    cfg = validate_config(toy_raw())
    model, tok, _ = build_stitched_vlm(cfg, "cpu")
    samples = build_task_samples(records[:n], ["caption"], [], cfg.prompt, label_space(records), 0)
    ds = DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, True)
    return cfg, model, tok, ds


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_loss_stops_training_at_that_step(toy_records, monkeypatch, bad):
    cfg, model, tok, ds = tiny_setup(toy_records)
    before = {n: p.detach().clone() for n, p in model.projector.named_parameters()}
    real_loss = model.loss

    def poisoned(batch):
        return real_loss(batch) * 0 + bad

    monkeypatch.setattr(model, "loss", poisoned)
    with pytest.raises(FloatingPointError, match="non-finite loss"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, lambda m: None)
    assert all(torch.equal(p, before[n]) for n, p in model.projector.named_parameters())  # no update applied


def test_non_finite_projector_weights_after_a_step_stop_training(toy_records, monkeypatch):
    cfg, model, tok, ds = tiny_setup(toy_records)

    class PoisonedAdamW(torch.optim.AdamW):
        def step(self, closure=None):
            out = super().step(closure)
            with torch.no_grad():
                self.param_groups[0]["params"][0].view(-1)[0] = float("nan")
            return out

    monkeypatch.setattr(torch.optim, "AdamW", PoisonedAdamW)
    with pytest.raises(FloatingPointError, match="non-finite projector weights"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, lambda m: None)


def test_non_finite_vision_features_stop_the_probe():
    class NaNTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward_all(self, px):
            b = px.shape[0]
            return torch.full((b, 4), float("nan")), None, torch.zeros(b, 2, 4), (1, 2)

    loader = [{"pixel_values": torch.zeros(2, 3, 4, 4), "samples": [{}, {}]}]
    with pytest.raises(FloatingPointError, match="non-finite DINOv2 features"):
        extract_features(NaNTower(), loader, ["cls", "mean"], "cpu")


def test_bf16_on_a_gpu_without_native_bf16_is_refused(toy_records, monkeypatch):
    cfg, model, tok, ds = tiny_setup(toy_records)
    raw = toy_raw()
    raw["llm"]["dtype"], raw["train"]["precision"] = "bfloat16", "bf16"
    bf16 = validate_config(raw)
    monkeypatch.setattr(type(model), "device", property(lambda self: torch.device("cuda")))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    with pytest.raises(RuntimeError, match="no native bf16"):
        train_projector(model, ds, ds, bf16.train, tok.pad_token_id, 0, lambda m: None)


@pytest.mark.parametrize("section", ["run", "data", "split", "vision", "projector", "llm", "prompt", "chat", "train",
                                     "eval", "diagnostics", "probe"])
def test_any_missing_field_in_any_section_raises(section):
    raw = raw_config()
    raw[section].pop(next(iter(raw[section])))
    with pytest.raises(ConfigError, match="missing required field"):
        validate_config(raw)


def test_manifest_count_mismatch_raises_and_is_caught_on_verification(tmp_path):
    m = RunManifest("r", "linear_probe", {}, "0" * 64, GIT)
    m.record_count("ok", 5, 5)
    with pytest.raises(AssertionError, match="sample count mismatch for 'eval_caption': expected 10, got 9"):
        m.record_count("eval_caption", 10, 9)
    m.finish("completed")
    m.write(tmp_path / "run_manifest.json")
    data = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert any("eval_caption" in p for p in verify_manifest(data, tmp_path))  # a hand-edited manifest is flagged too
    with pytest.raises(KeyError, match="unknown manifest field"):
        m.set("metricz", {})


def test_pipeline_count_mismatch_fails_the_run_and_still_writes_the_manifest(toy, fetch, tmp_path, monkeypatch):
    real = pipeline_mod.prepare_dataset

    def short_by_one(cfg, data_dir, fetch):
        records, man = real(cfg, data_dir, fetch)
        return records[:-1], man  # one record lost between the cache and the run

    monkeypatch.setattr(pipeline_mod, "prepare_dataset", short_by_one)
    cfg = validate_config(toy_raw())
    with pytest.raises(AssertionError, match="sample count mismatch for 'records'"):
        pipeline_mod.run(cfg, tmp_path / "data", tmp_path / "out", "cpu", fetch, GIT)
    man = json.loads((tmp_path / "out" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "failed" and "sample count mismatch" in man["error"]
    assert man["counts"]["records"] == {"expected": 36, "actual": 35}
    assert verify_manifest(man, tmp_path / "out")  # a failed run never verifies


def test_too_long_sequences_fail_before_training(toy, fetch, tmp_path):
    raw = toy_raw()
    raw["chat"]["max_length"] = 60
    with pytest.raises(ValueError, match="exceeds chat.max_length"):
        pipeline_mod.run(validate_config(raw), tmp_path / "data", tmp_path / "out", "cpu", fetch, GIT)
    man = json.loads((tmp_path / "out" / "run_manifest.json").read_text(encoding="utf-8"))
    assert "freeze_audit" in man and man["freeze_audit"] == {}  # failed before any training


def test_runs_never_overwrite_an_existing_output_dir(toy, fetch, tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        pipeline_mod.run(validate_config(toy_raw()), tmp_path / "data", tmp_path / "out", "cpu", fetch, GIT)


def test_probe_label_space_mismatch_fails(toy_records):
    from src.models.dinov2_probe import run_probe

    x = np.zeros((3, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="appear in val/test but not in train"):
        run_probe((x, ["a", "a", "b"]), (x, ["a", "b", "z"]), (x, ["a", "b", "b"]),
                  validate_config(toy_raw()).probe, 0)
