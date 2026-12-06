"""Wave 5: controlled LLM-LoRA ablation and the cross-session comparison tool.

(a) ``LoRALinear`` / ``inject_lora``: bit-identical output at step 0, the forward formula, a target name that
    matches nothing raises, save / load round trip with the SHA256 check.
(b) freeze contract with LoRA: three real steps move only ``projector.*`` and ``lora_A`` / ``lora_B`` while
    every base LLM weight and every vision tower weight keeps its SHA256; the guards reject LoRA in a
    projector-only check, a missing ``lora_lr`` and an optimizer without the LoRA group; two LR groups.
(c) end to end on the toy backend: single-stage and two-stage LoRA runs verify; Stage 1 leaves LoRA
    bit-identical and Stage 2 moves it; ``lora.pt`` reloads through ``verify_manifest``'s SHA256; a LoRA change
    during Stage 1 stops the run.
(d) configs: ``llm.lora`` is optional, complete when present, and the two Wave 5 configs change one thing each.
(e) ``colab/compare_sessions.py`` on a toy Colab session: leaderboard, heatmap, scatter, error cases; label
    reconstruction is checked against the recorded answers; tampered runs are excluded with the reason.
(f) the Colab notebook switches ``RUN_BASE`` / ``RUN_WAVE5``.
"""
from __future__ import annotations

import json
import shutil
import zipfile

import pytest
import torch
from torch import nn

from conftest import CONFIGS, REPO, TOY_OVERLAY, raw_config, toy_raw
from src.config import ConfigError, load_config_with_overlays, validate_config
from src.data.defect_dataset import DefectDataset, build_task_samples, collate, label_space
from src.engine.trainer import train_projector
from src.models.freeze_guard import (assert_no_frozen_grads, assert_optimizer_params, assert_trainable_exact,
                                     changed_tensors, frozen_digests, tensor_fingerprints)
from src.models.lora import (LoRALinear, inject_lora, is_lora_param, load_lora, lora_state_dict, save_lora)
from src.models.stitched_vlm import build_stitched_vlm
from src.utils.manifest import sha256_file, verify_manifest

LORA = "stitch_dinov2_resampler_lora.yaml"
TWO_LORA = "stitch_dinov2_resampler_2stage_lora.yaml"
LORA_SECTION = {"rank": 4, "alpha": 8.0, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"], "lr": 1e-2}
GIT = {"commit": "f" * 40, "dirty": False, "source": "test"}


def quiet(_msg):
    pass


def build(name: str = "stitch_dinov2_mlp_qwen.yaml", lora: dict | None = None):
    raw = toy_raw(name)
    if lora is not None:
        raw["llm"]["lora"] = dict(lora)
    cfg = validate_config(raw)
    model, tok, info = build_stitched_vlm(cfg, "cpu")
    return cfg, model, tok, info


def train_dataset(cfg, model, tok, records, root, n):
    samples = build_task_samples(records, list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt,
                                 label_space(records), cfg.split.seed)[:n]
    return DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, True)


# ---------------------------------------------------------------- (a) LoRALinear / inject_lora

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lora_linear_is_bit_identical_at_init_and_keeps_the_base_dtype(dtype):
    torch.manual_seed(0)
    base = nn.Linear(16, 8).to(dtype)
    lora = LoRALinear(base, rank=4, alpha=8.0, dropout=0.0)
    x = torch.randn(3, 5, 16).to(dtype)
    out = lora(x)
    assert out.dtype == dtype and torch.equal(out, base(x))  # lora_B = 0: the branch adds exactly zero
    assert lora.lora_A.dtype == lora.lora_B.dtype == torch.float32
    assert float(lora.lora_A.abs().sum()) > 0 and float(lora.lora_B.abs().sum()) == 0
    assert not base.weight.requires_grad and not base.bias.requires_grad
    assert lora.lora_A.requires_grad and lora.lora_B.requires_grad


def test_lora_forward_is_base_plus_scaled_low_rank_update():
    torch.manual_seed(1)
    base = nn.Linear(6, 4)
    lora = LoRALinear(base, rank=2, alpha=5.0, dropout=0.0)
    with torch.no_grad():
        lora.lora_B.normal_()
    x = torch.randn(7, 6)
    expected = base(x) + (5.0 / 2) * (x @ lora.lora_A.T @ lora.lora_B.T)
    assert torch.allclose(lora(x), expected, atol=1e-6)


def test_lora_dropout_only_acts_in_train_mode():
    torch.manual_seed(2)
    lora = LoRALinear(nn.Linear(32, 32), rank=4, alpha=4.0, dropout=0.5)
    with torch.no_grad():
        lora.lora_B.normal_()
    x = torch.randn(4, 32)
    lora.eval()
    assert torch.equal(lora(x), lora(x))
    lora.train()
    assert not torch.equal(lora(x), lora(x))


def test_inject_lora_wraps_every_named_linear_and_raises_on_a_missing_target():
    _, model, _, _ = build()
    llm = model.llm
    names = inject_lora(llm, ["q_proj", "v_proj"], rank=2, alpha=4.0, dropout=0.0)
    assert names == sorted(f"model.layers.{i}.self_attn.{p}" for i in range(len(llm.model.layers))
                           for p in ("q_proj", "v_proj"))
    assert all(isinstance(llm.get_submodule(n), LoRALinear) for n in names)
    _, model, _, _ = build()
    with pytest.raises(ValueError, match=r"\['w_proj'\] match no nn.Linear"):
        inject_lora(model.llm, ["q_proj", "w_proj"], rank=2, alpha=4.0, dropout=0.0)
    assert not any(isinstance(m, LoRALinear) for m in model.llm.modules())  # nothing half-injected


def test_config_with_an_unknown_target_module_fails_at_build():
    with pytest.raises(ValueError, match="match no nn.Linear"):
        build(lora={**LORA_SECTION, "target_modules": ["q_proj", "qkv"]})


def test_stitched_model_with_lora_gives_the_frozen_models_outputs_at_step_0(toy_records):
    records, root = toy_records
    cfg, plain, tok, _ = build()
    _, adapted, _, info = build(lora=LORA_SECTION)
    assert adapted.has_lora and not plain.has_lora
    assert info["lora"]["n_modules"] == 2 * cfg.tiny.llm_layers and info["lora"]["params"] == sum(
        p.numel() for p in adapted.lora_parameters())
    ds = train_dataset(cfg, plain, tok, records, root, 6)
    batch = collate([ds[i] for i in range(6)], tok.pad_token_id, "right")
    plain.eval()
    adapted.eval()
    with torch.no_grad():
        assert torch.equal(plain.hidden_states(batch), adapted.hidden_states(batch))
        assert torch.equal(plain.loss(batch), adapted.loss(batch))


def test_save_and_load_lora_round_trip_with_sha256(tmp_path):
    cfg, model, _, _ = build(lora=LORA_SECTION)
    with torch.no_grad():
        for p in model.lora_parameters():
            p.normal_()
    digest = save_lora(model.llm, tmp_path / "lora.pt", {"note": "test"})
    assert digest == sha256_file(tmp_path / "lora.pt") and not (tmp_path / "lora.pt.tmp").exists()
    saved = lora_state_dict(model.llm)
    assert all(is_lora_param(n) for n in saved) and len(saved) == 4 * cfg.tiny.llm_layers  # A, B x q, v
    _, fresh, _, _ = build(lora=LORA_SECTION)
    assert load_lora(fresh.llm, tmp_path / "lora.pt", digest) == {"note": "test"}
    assert all(torch.equal(saved[n], t) for n, t in lora_state_dict(fresh.llm).items())
    with pytest.raises(ValueError, match="SHA256"):
        load_lora(fresh.llm, tmp_path / "lora.pt", "0" * 64)
    _, plain, _, _ = build()
    with pytest.raises(ValueError, match="does not match the model"):
        load_lora(plain.llm, tmp_path / "lora.pt", digest)


# ---------------------------------------------------------------- (b) freeze contract with LoRA

def test_three_real_steps_move_only_projector_and_lora(toy_records):
    records, root = toy_records
    cfg, model, tok, _ = build(lora=LORA_SECTION)
    ds = train_dataset(cfg, model, tok, records, root, 12)
    assert assert_trainable_exact(model, "projector.", lora=True)
    vision0 = tensor_fingerprints(model.vision)
    llm0 = tensor_fingerprints(model.llm, exclude_lora=True)
    digests0 = frozen_digests(model.frozen_parts())
    assert digests0["llm"] == llm0 and digests0["vision"] == vision0
    assert not any(is_lora_param(n) for n in llm0)
    assert any(n.endswith("q_proj.base.weight") for n in llm0)  # the wrapped base weights are still audited
    params_llm = {n for n, _ in model.llm.named_parameters()} | {n for n, _ in model.llm.named_buffers()}
    assert set(llm0) == {n for n in params_llm if not is_lora_param(n)}
    proj0 = {n: p.detach().clone() for n, p in model.projector.named_parameters()}
    lora0 = lora_state_dict(model.llm)
    opt = torch.optim.AdamW([{"params": list(model.projector.parameters()), "lr": 1e-2},
                             {"params": model.lora_parameters(), "lr": 1e-2}])
    assert_optimizer_params(opt, model.projector, model.lora_parameters())
    model.train()
    for step in range(3):
        batch = collate([ds[i] for i in range(4 * step, 4 * step + 4)], tok.pad_token_id, "right")
        model.loss(batch).backward()
        assert_no_frozen_grads(model.vision, "vision")
        assert_no_frozen_grads(model.llm, "llm", allow_lora=True)
        with pytest.raises(AssertionError, match="accumulated gradients"):
            assert_no_frozen_grads(model.llm, "llm")  # without allow_lora the LoRA grads count as frozen grads
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert changed_tensors(vision0, tensor_fingerprints(model.vision)) == []
    assert changed_tensors(llm0, tensor_fingerprints(model.llm, exclude_lora=True)) == []
    assert all(not torch.equal(p.detach(), proj0[n]) for n, p in model.projector.named_parameters())
    after = lora_state_dict(model.llm)
    assert all(not torch.equal(after[n], lora0[n]) for n in lora0), "every lora_A / lora_B must move in 3 steps"


def test_guards_reject_lora_where_it_does_not_belong(toy_records):
    records, root = toy_records
    cfg, model, tok, _ = build(lora=LORA_SECTION)
    with pytest.raises(AssertionError, match="outside 'projector.' require grad.*lora_A"):
        assert_trainable_exact(model, "projector.")  # projector-only check (Stage 1)
    model.set_lora_trainable(False)
    assert_trainable_exact(model, "projector.")
    with pytest.raises(AssertionError, match="LoRA parameters do not require grad"):
        assert_trainable_exact(model, "projector.", lora=True)
    model.set_lora_trainable(True)
    with pytest.raises(AssertionError, match="does not hold every projector parameter"):
        assert_optimizer_params(torch.optim.AdamW(model.projector.parameters()), model.projector,
                                model.lora_parameters())
    ds = train_dataset(cfg, model, tok, records, root, 4)
    with pytest.raises(ValueError, match="lora_lr"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)
    _, plain, _, _ = build()
    with pytest.raises(ValueError, match="no LoRA modules"):
        train_projector(plain, ds, ds, cfg.train, tok.pad_token_id, 0, quiet, lora_lr=1e-3)
    with pytest.raises(AssertionError, match="no LoRA parameters"):
        assert_trainable_exact(plain, "projector.", lora=True)


def test_trainer_runs_two_lr_groups_and_restores_lora_with_the_best_epoch(toy_records):
    records, root = toy_records
    cfg, model, tok, _ = build(lora=LORA_SECTION)
    ds = train_dataset(cfg, model, tok, records, root, 8)
    lora0 = lora_state_dict(model.llm)
    best = {}

    def on_best(epoch, val_nll, projector):
        best[epoch] = lora_state_dict(model.llm)

    res = train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet, on_epoch_best=on_best,
                          lora_lr=LORA_SECTION["lr"])
    assert res["freeze_audit"]["passed"]
    for rec in res["step_log"]:  # same schedule, two base learning rates
        assert rec["lora_lr"] == pytest.approx(rec["lr"] * LORA_SECTION["lr"] / cfg.train.lr)
    final = lora_state_dict(model.llm)
    best_epoch = min(range(len(res["history"])), key=lambda e: res["history"][e]["val_nll"])
    assert all(torch.equal(final[n], best[best_epoch][n]) for n in final)  # select_by=val_loss restores LoRA too
    assert any(not torch.equal(final[n], lora0[n]) for n in final)


def test_lora_dropout_follows_train_mode_while_the_llm_stays_in_eval():
    _, model, _, _ = build(lora={**LORA_SECTION, "dropout": 0.1})
    model.train()
    assert all(m.dropout.training for m in model.lora_modules)
    assert not any(m.training for m in model.llm.modules() if not isinstance(m, nn.Dropout))
    model.eval()
    assert not any(m.dropout.training for m in model.lora_modules)


# ---------------------------------------------------------------- (c) end to end

@pytest.fixture(scope="module")
def lora_runs(tmp_path_factory):
    """Single-stage and two-stage LoRA toy runs; the two-stage run records LoRA before / after each stage."""
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher
    from src.engine import pipeline as pipeline_mod

    root = tmp_path_factory.mktemp("wave5")
    toy = make_toy_mmad(root / "toy")
    snapshots = {}
    real_s1, real_s2 = pipeline_mod.train_stage1, pipeline_mod.train_projector

    def stage1(model, *args, **kwargs):
        snapshots["stage1_before"] = lora_state_dict(model.llm)
        snapshots["stage1_requires_grad"] = {p.requires_grad for p in model.lora_parameters()}
        out = real_s1(model, *args, **kwargs)
        snapshots["stage1_after"] = lora_state_dict(model.llm)
        return out

    def stage2(model, *args, **kwargs):
        snapshots["stage2_before"] = lora_state_dict(model.llm)
        out = real_s2(model, *args, **kwargs)
        snapshots["stage2_after"] = lora_state_dict(model.llm)
        return out

    out = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline_mod, "train_stage1", stage1)
        mp.setattr(pipeline_mod, "train_projector", stage2)
        for name in (LORA, TWO_LORA):
            cfg, overlays = load_config_with_overlays(CONFIGS / name, [TOY_OVERLAY])
            run_dir = root / name[:-5]
            m = pipeline_mod.run(cfg, root / "data", run_dir, "cpu", toy_fetcher(toy), GIT, overlays=overlays)
            out[name] = (cfg, run_dir, m)
            if name == LORA:
                out["single_stage2"] = (snapshots.pop("stage2_before"), snapshots.pop("stage2_after"))
    return out, snapshots, toy


@pytest.mark.parametrize("name", [LORA, TWO_LORA])
def test_lora_runs_complete_verify_and_audit(lora_runs, name):
    cfg, run_dir, m = lora_runs[0][name]
    assert m["status"] == "completed" and m["error"] is None
    assert verify_manifest(json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")), run_dir) == []
    audit = m["freeze_audit"]
    assert audit["passed"] and audit["llm_sha256_before"] == audit["llm_sha256_after"]
    assert audit["vision_sha256_before"] == audit["vision_sha256_after"]
    rec = audit["lora"]
    n_lora = 4 * cfg.tiny.llm_layers  # (lora_A, lora_B) x (q_proj, v_proj) per layer
    assert rec["excluded_from_frozen_digests"] and rec["n_tensors"] == n_lora
    assert rec["n_changed_in_training"] == n_lora
    assert rec["stage1_unchanged"] is (True if "align" in cfg else None)
    assert m["models"]["lora"]["target_modules"] == ["q_proj", "v_proj"] and m["models"]["lora"]["rank"] == 8
    assert {"lora", "projector", "probe_predictions"} <= set(m["artifacts"])
    steps = [json.loads(line) for line in (run_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert steps and all(s["lora_lr"] == pytest.approx(s["lr"] * cfg.llm.lora.lr / cfg.train.lr) for s in steps)


def test_stage1_never_touches_lora_and_stage2_moves_it(lora_runs):
    _, snaps, _ = lora_runs
    assert snaps["stage1_requires_grad"] == {False}  # frozen and therefore outside the Stage 1 optimizer
    before, after = snaps["stage1_before"], snaps["stage1_after"]
    assert all(torch.equal(before[n], after[n]) for n in before)
    assert all(torch.equal(after[n], snaps["stage2_before"][n]) for n in after)
    moved = [n for n in after if not torch.equal(snaps["stage2_after"][n], snaps["stage2_before"][n])]
    assert sorted(moved) == sorted(after)


def test_lora_checkpoint_reloads_through_the_manifest_sha256(lora_runs):
    cfg, run_dir, m = lora_runs[0][TWO_LORA]
    model, _, _ = build_stitched_vlm(cfg, "cpu")
    meta = load_lora(model.llm, run_dir / "lora.pt", m["artifacts"]["lora"]["sha256"])
    assert meta["lora"] == cfg.llm.lora.to_dict() and meta["two_stage"] is True
    _, snaps, _ = lora_runs
    reloaded = lora_state_dict(model.llm)
    assert all(torch.equal(reloaded[n], snaps["stage2_after"][n]) for n in reloaded)


def test_verify_manifest_flags_missing_or_tampered_lora(lora_runs, tmp_path):
    _, run_dir, m = lora_runs[0][TWO_LORA]
    broken = json.loads(json.dumps(m))
    del broken["artifacts"]["lora"]
    assert verify_manifest(broken, run_dir) == ["LLM-LoRA run without the 'lora' artifact (lora.pt)"]
    broken = json.loads(json.dumps(m))
    broken["freeze_audit"]["lora"]["stage1_unchanged"] = None
    assert verify_manifest(broken, run_dir) == ["two-stage LLM-LoRA run without proof that Stage 1 left LoRA "
                                                "unchanged"]
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    with open(copy / "lora.pt", "ab") as fh:
        fh.write(b"\0")
    assert verify_manifest(m, copy) == ["artifact 'lora' SHA256 mismatch"]


def test_a_lora_change_during_stage1_stops_the_run(lora_runs, monkeypatch, tmp_path):
    from src.data.toy_mmad import toy_fetcher
    from src.engine import pipeline as pipeline_mod

    _, _, toy = lora_runs
    real = pipeline_mod.train_stage1

    def stage1_then_nudge(model, *args, **kwargs):
        out = real(model, *args, **kwargs)
        with torch.no_grad():
            model.lora_parameters()[1].add_(1e-3)
        return out

    monkeypatch.setattr(pipeline_mod, "train_stage1", stage1_then_nudge)
    raw = toy_raw(TWO_LORA)
    raw["align"]["stage1"]["epochs"] = 1
    with pytest.raises(AssertionError, match="Stage 1 changed 1 LoRA tensor"):
        pipeline_mod.run(validate_config(raw), tmp_path / "data", tmp_path / "out", "cpu", toy_fetcher(toy), GIT)
    m = json.loads((tmp_path / "out" / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "failed" and "Stage 1 changed" in m["error"]


# ---------------------------------------------------------------- (d) configs

def test_wave5_configs_add_only_llm_lora():
    for name, base in ((LORA, "stitch_dinov2_resampler.yaml"), (TWO_LORA, "stitch_dinov2_resampler_2stage.yaml")):
        new, old = raw_config(name), raw_config(base)
        assert new["llm"].pop("lora") == {"rank": 8, "alpha": 16.0, "dropout": 0.05,
                                          "target_modules": ["q_proj", "v_proj"], "lr": 1.0e-4}
        assert new["run"].pop("name") == name[:-5] and old["run"].pop("name") == base[:-5]
        assert new == old, name


def test_lora_is_optional_and_older_configs_hash_unchanged():
    from src.config import config_sha256

    raw = raw_config("stitch_dinov2_resampler.yaml")
    cfg = validate_config(raw)
    assert "lora" not in cfg.llm and "lora" not in cfg.to_dict()["llm"]
    assert config_sha256(cfg) == config_sha256(validate_config(json.loads(json.dumps(raw))))


@pytest.mark.parametrize("mutate,match", [
    (lambda lo: lo.pop("lr"), r"missing required field.*lr"),
    (lambda lo: lo.pop("target_modules"), r"missing required field.*target_modules"),
    (lambda lo: lo.update(scale=2.0), "unknown field"),
    (lambda lo: lo.update(rank=0), "rank must be >= 1"),
    (lambda lo: lo.update(alpha=0.0), "must be positive"),
    (lambda lo: lo.update(lr=-1e-4), "must be positive"),
    (lambda lo: lo.update(dropout=1.0), r"dropout must be in \[0, 1\)"),
    (lambda lo: lo.update(target_modules=[]), "at least 1 item"),
    (lambda lo: lo.update(target_modules=["q_proj", "q_proj"]), "duplicate"),
    (lambda lo: lo.update(rank=8.5), "expected int"),
])
def test_lora_config_errors(mutate, match):
    raw = raw_config(LORA)
    mutate(raw["llm"]["lora"])
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


def test_lora_section_cannot_be_null():
    raw = raw_config(LORA)
    raw["llm"]["lora"] = None
    with pytest.raises(ConfigError, match="null is not allowed"):
        validate_config(raw)


def test_wave5_configs_take_the_bf16_and_toy_overlays():
    for name in (LORA, TWO_LORA):
        cfg, _ = load_config_with_overlays(CONFIGS / name, [CONFIGS / "overlays" / "bf16.yaml"])
        assert cfg.llm.dtype == "bfloat16" and cfg.llm.lora.rank == 8
        assert validate_config(toy_raw(name)).llm.lora.target_modules == ["q_proj", "v_proj"]


# ---------------------------------------------------------------- (e) compare_sessions.py

@pytest.fixture(scope="module")
def toy_session(tmp_path_factory):
    """A real ``colab_runner.py --toy`` session: probe baseline, main MLP run and both Wave 5 LoRA runs."""
    from colab import colab_runner, pack_for_colab
    from test_colab_roundtrip import fake_repo

    tmp = tmp_path_factory.mktemp("compare")
    zip_path = pack_for_colab.pack(fake_repo(tmp), tmp / "dist", allow_dirty=False,
                                   git={"commit": "c" * 40, "dirty": False, "source": "git"})
    code_dir = tmp / "content" / "finetune_vlm"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(code_dir)
    drive = tmp / "drive"
    configs = ["baseline_dinov2_linear_probe.yaml", "stitch_dinov2_mlp_qwen.yaml", LORA, TWO_LORA]
    rc = colab_runner.main(["--code-dir", str(code_dir), "--drive-root", str(drive), "--device", "cpu", "--toy",
                            "--session", "wave5-toy", "--configs", *[f"configs/{n}" for n in configs]])
    assert rc == 0
    return drive / "runs" / "wave5-toy", tmp


def test_compare_sessions_writes_every_output_on_a_toy_session(toy_session):
    from colab import compare_sessions

    session_dir, tmp = toy_session
    out = tmp / "comparison"
    compare_sessions.main(["--sessions", str(session_dir), "--out-dir", str(out), "--top-k", "5"])
    for f in ("combined_leaderboard.md", "error_cases.md", "per_category_f1_heatmap.png", "macro_f1_vs_swap_dnll.png",
              "comparison_report.json"):
        assert (out / f).stat().st_size > 0, f
    for png in ("per_category_f1_heatmap.png", "macro_f1_vs_swap_dnll.png"):
        assert (out / png).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    report = json.loads((out / "comparison_report.json").read_text(encoding="utf-8"))
    assert len(report["runs"]) == 4 and report["excluded"] == []
    board = (out / "combined_leaderboard.md").read_text(encoding="utf-8")
    assert "cross_attn_resampler + 2-stage + LLM-LoRA r8 q_proj/v_proj" in board
    assert "cross_attn_resampler + LLM-LoRA r8 q_proj/v_proj" in board
    f1s = [row["macro_f1"] for row in report["leaderboard"]]
    assert f1s == sorted(f1s, reverse=True)  # every toy run has a classify (or probe) Macro-F1
    # four runs with classify predictions -> 3 LLM rows; 4 runs wrote probe predictions -> 4 probe rows
    assert len(report["per_category_f1"]) == 3 + 4
    for per in report["per_category_f1"].values():
        assert set(per) == {"widget", "gadget"}
    assert sorted(p["run"] for p in report["scatter"]) == sorted(  # stitch runs only, never the probe run
        r.split("/")[1] for r in report["runs"] if r.split("/")[1].startswith("stitch_"))
    cases = (out / "error_cases.md").read_text(encoding="utf-8")
    assert "## (a)" in cases and "## (b)" in cases
    assert {p["contender"].split("/")[1] for p in report["pairs"]} == {
        "stitch_dinov2_resampler_lora__toy_tiny", "stitch_dinov2_resampler_2stage_lora__toy_tiny"}
    strongest = report["strongest"]
    assert strongest["probe_source"] == strongest["run"]  # the strongest stitch run's own probe predictions
    assert strongest["n_blind_spots"] <= strongest["n_wrong"]
    assert report["notices"] == []


def test_session_summary_names_the_lora_runs(toy_session):
    session_dir, _ = toy_session
    summary = (session_dir / "session_summary.md").read_text(encoding="utf-8")
    assert summary.count("cross_attn_resampler + LLM-LoRA r8") == 2  # single-stage and two-stage LoRA runs
    assert "| mlp2 |" in summary  # runs without LoRA keep their old label


def test_compare_sessions_counts_match_a_direct_recount(toy_session):
    from colab import compare_sessions

    session_dir, _ = toy_session
    runs, _ = compare_sessions.load_sessions([session_dir])
    by_base = {r.base: r for r in runs}
    main, lora = by_base["stitch_dinov2_mlp_qwen"], by_base["stitch_dinov2_resampler_lora"]
    preds = {}
    for run in (main, lora):  # recount from predictions.jsonl letters, without any label reconstruction
        rows = [json.loads(line) for line in (run.run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        preds[run.base] = {r["sample_id"]: r["predicted"] == r["answer"] for r in rows if r["task"] == "classify"}
    wins = sum(preds[lora.base][s] and not preds[main.base][s] for s in preds[main.base])
    shared = compare_sessions.shared_samples(main, lora)
    assert wins == sum(lora.classify[r]["correct"] and not main.classify[r]["correct"] for r in shared)
    assert len(shared) == len(preds[main.base])


def test_per_category_f1_known_answer():
    from colab.compare_sessions import per_category_f1

    rows = {"a1": {"label": "a/good", "predicted_label": "a/good"},
            "a2": {"label": "a/hole", "predicted_label": "a/good"},
            "b1": {"label": "b/good", "predicted_label": "b/good"},
            "b2": {"label": "b/cut", "predicted_label": "a/cut"}}  # a probe may predict another category
    out = per_category_f1(rows, "predicted_label")
    # a: good F1 = 2*1/(2+1+0) = 2/3, hole F1 = 0 -> 1/3;  b: good F1 = 1, cut F1 = 0 -> 1/2
    assert out == {"a": (pytest.approx(1 / 3), 2), "b": (pytest.approx(0.5), 2)}


def test_rebuilt_labels_must_reproduce_the_recorded_answers(toy_session):
    from colab.compare_sessions import parse_classify

    session_dir, _ = toy_session
    run_dir = next(p for p in session_dir.iterdir() if p.name.startswith("stitch_dinov2_mlp_qwen"))
    m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(parse_classify(m, rows)) == m["counts"]["eval_classify"]["actual"]
    cls = next(r for r in rows if r["task"] == "classify")
    cls["answer"] = next(k for k in cls["letter_logprobs"] if k != cls["answer"])
    with pytest.raises(ValueError, match="different letter than the recorded answer"):
        parse_classify(m, rows)
    m["config"]["split"]["seed"] += 1  # a different seed shuffles the options differently
    rows = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    with pytest.raises(ValueError, match="recorded answer"):
        parse_classify(m, rows)


def test_tampered_runs_are_excluded_and_same_names_get_a_session_prefix(toy_session):
    from colab import compare_sessions

    session_dir, tmp = toy_session
    other = tmp / "sessions" / "second"
    shutil.copytree(session_dir, other)
    victim = next(p for p in other.iterdir() if p.name.startswith("stitch_dinov2_resampler_lora"))
    with open(victim / "predictions.jsonl", "a", encoding="utf-8") as fh:
        fh.write("\n")
    report = compare_sessions.compare([session_dir, other], tmp / "two_sessions")
    assert report["excluded"] == [{"session": "second", "run": victim.name,
                                   "problems": ["artifact 'predictions' SHA256 mismatch"]}]
    assert len(report["runs"]) == 7
    labels = [row["run"] for row in report["leaderboard"]]
    assert "wave5-toy:stitch_dinov2_mlp_qwen__toy_tiny" in labels and victim.name in labels  # unique name: no prefix
    board = (tmp / "two_sessions" / "combined_leaderboard.md").read_text(encoding="utf-8")
    assert f"`second/{victim.name}`：artifact 'predictions' SHA256 mismatch" in board
    assert any("2個session" in n for n in report["notices"])


def test_missing_probe_predictions_are_reported_not_silently_skipped(toy_session, tmp_path):
    from colab import compare_sessions

    session_dir, _ = toy_session
    old = tmp_path / "pre-wave5"
    shutil.copytree(session_dir, old)
    for run_dir in old.iterdir():  # what a Wave 1-4 session looks like: no per-image probe predictions
        mpath = run_dir / "run_manifest.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["artifacts"].pop("probe_predictions", None)
        (run_dir / "probe_predictions.jsonl").unlink(missing_ok=True)
        mpath.write_text(json.dumps(m), encoding="utf-8")
    report = compare_sessions.compare([old], tmp_path / "out", top_k=4)
    assert report["strongest"]["probe_source"] is None
    assert len(report["notices"]) == 1 and "probe_predictions.jsonl" in report["notices"][0]
    assert len(report["per_category_f1"]) == 3  # no probe rows without per-image probe predictions
    cases = (tmp_path / "out" / "error_cases.md").read_text(encoding="utf-8")
    assert "未記錄" in cases or report["strongest"]["n_wrong"] == 0


def test_compare_sessions_rejects_empty_or_missing_sessions(tmp_path):
    from colab import compare_sessions

    with pytest.raises(FileNotFoundError, match="does not exist"):
        compare_sessions.compare([tmp_path / "nope"], tmp_path / "out")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no \\*/run_manifest.json"):
        compare_sessions.compare([tmp_path / "empty"], tmp_path / "out")


# ---------------------------------------------------------------- (f) notebook

def test_notebook_runs_wave5_behind_a_switch_and_can_skip_the_base_runs():
    import nbformat

    nb = nbformat.read(REPO / "colab" / "run_colab_gpu.ipynb", as_version=4)
    codes = [c.source for c in nb.cells if c.cell_type == "code"]
    settings = next(c for c in codes if "QUICK = " in c)
    preflight = next(c for c in codes if "'--toy'" in c)
    run_cell = next(c for c in codes if c.startswith("SESSION ="))
    assert "RUN_BASE = True" in settings and "RUN_WAVE5 = False" in settings
    for cell in (preflight, run_cell):
        assert "if RUN_BASE:" in cell and "if RUN_WAVE5:" in cell
        for name in (LORA, TWO_LORA):
            assert f"configs/{name}" in cell, name
    assert "colab/compare_sessions.py" in "\n".join(codes)
