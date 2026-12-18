"""Wave 12: numerical-stability and correctness guardrails from the fp16 / engineering audit (patches P1, P4-P8).

(a) P5: ``mcnemar_exact`` in log space matches an exact rational reference to < 1e-12 relative for every b + c < 50,
    and b + c >= 1024 (600 / 700, 1300 discordant pairs) no longer raises ``OverflowError``, also through
    ``scripts/error_forensics.paired_mcnemar``.
(b) P1: ``train.fp16_scaler`` is optional and validated; fp16 without it starts the GradScaler at 4096, the configured
    values win, bf16 / fp32 get a disabled scaler; every step record carries ``loss_scale``; a tiny fp16 run on CPU
    logs 4096 at its first step and reports the resolved settings. Every existing config keeps its pre-Wave-12 hash.
(c) P6: the option-letter readout runs the output head in fp32; a bf16 head that ties two letters exactly no longer
    does; ``n_logit_ties`` counts top-1 ties in the classify and MCQ metrics; the native scorer reads the lm_head
    input of its own forward pass and removes the hook again.
(d) P4: ``run.deterministic`` is optional, ``set_seed(deterministic=True)`` turns on deterministic algorithms, and the
    dense row sum in ``answer_nll`` equals the old ``index_add`` sums.
(e) P7: LoRA runs log the projector and LoRA pre-clip norms, whose L2 combination is the logged global norm.
(f) P8: a Colab resume reuses a completed run only when its manifest records the bundle's code commit.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from colab import colab_runner
from conftest import CONFIGS, raw_config, toy_raw
from scripts import error_forensics as fx
from src.config import (FP16_SCALER_DEFAULT, ConfigError, apply_overlay, config_sha256, load_config, read_yaml,
                        validate_config)
from src.data.defect_dataset import (IGNORE_INDEX, DefectDataset, build_task_samples, collate, label_space)
from src.engine import pipeline as pipeline_mod
from src.engine.evaluator import NativeVLMScorer, evaluate_samples, is_logit_tie, pick_letter
from src.engine.trainer import grad_scaler_settings, group_grad_norms, make_grad_scaler, train_projector
from src.engine.unseen_eval import mcnemar_exact
from src.models import stitched_vlm as sv
from src.models.stitched_vlm import build_stitched_vlm, fp32_head_logits
from test_native_lora_and_case_rag import StubNativeVLM, StubProcessor, native_samples  # noqa: F401  (fixture)

LORA = "stitch_dinov2_resampler_lora.yaml"
LORA_SECTION = {"rank": 4, "alpha": 8.0, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"], "lr": 1e-2}
# config_sha256 of every configs/*.yaml at commit f7365c7, before Wave 12 added two optional schema fields
HASHES_BEFORE_WAVE12 = {
    "baseline_dinov2_linear_probe.yaml": "b05df0b3f7fcf595879abb2496f22b17409f38dd7f61e627d1658b56beabc512",
    "baseline_native_vlm_lora.yaml": "9e4ab8348bcd1556f7e6992e052dd00a595979a691d848bb4138d603c8d3a732",
    "baseline_native_vlm_zero.yaml": "e05fa8d174cddd1b59d6c56fc90bd9404c966e28f783ea95693724f0e2ab75ef",
    "fewshot3_dinov2_resampler_hires518_2stage_lora.yaml":
        "f2e653a462695521f848f7c653afc992cf8e672c86d691a9efe2c8d89f039ae9",
    "sanity_permuted_captions.yaml": "eac1d2d8cd2266522b39697eaba3a898f0c6821a3f2b30d3d68d03912d7c2ade",
    "stitch_dinov2_linear_ablation.yaml": "0705a09604f453eb0decdce708ce7d38ecd2d1f9e0319eb38c2878cb392636d5",
    "stitch_dinov2_mlp_normgate.yaml": "20852de396c3e8c21b003a34dfe5eb3a40bea9f0eb5d583e034e311c632f9264",
    "stitch_dinov2_mlp_qwen.yaml": "c7a4e8e9685402296f7bb378ac675d91a4da92920ff446b42d136b2e881f8a46",
    "stitch_dinov2_pixelshuffle_hires.yaml": "596718fefc9bebe89c138a313a3e9796efdc800e3b15d81b9881121bb8b4351f",
    "stitch_dinov2_resampler.yaml": "12b4667fd1c31a7707953f0941d680461556303bb7ef0d6b05662237e22fc9ba",
    "stitch_dinov2_resampler_2stage.yaml": "50886775fcf0fbd0b45e20712526448d67bd317f4f4133dbf96f47c7e02fbfdc",
    "stitch_dinov2_resampler_2stage_lora.yaml": "fbf6c139646576ea47de6da4e8373b51c3834034928d8fce6a0950d16e89c058",
    "stitch_dinov2_resampler_hires518_2stage.yaml": "7538fde30cee9ed7168e6d8b1082170e61ce0d9b5ba74a2de8934611091b5e43",
    "stitch_dinov2_resampler_hires518_2stage_lora.yaml":
        "fc2a4ee70b97cc87a84c09453ca592ba9de5e6c29e92daed7f537140e88a6600",
    "stitch_dinov2_resampler_lora.yaml": "138eecc8b638b4d39376f3f74ed071dca5889b1036409aca8722dd20f4d041fb",
    "stitch_dual_eagle_style_seq.yaml": "5ac11dcc71142b932666141249951bd9d0f3eb04f9895a5a86ff9b807b61efca",
    "stitch_dual_siglip_dinov2_concat.yaml": "d25e4d5f6063980a56a8a2289a44750e9e6ef6f0d48434efe14db81bc9a2ae33",
    "stitch_dual_siglip_dinov2_resampler_2stage.yaml":
        "3b81f4c1e284f889ad33dbf5a24aa9d4080992f35914974971fccf39e6b32782",
    "unseen_dinov2_resampler_hires518_2stage.yaml": "8e9c744ac4f715c454ecde04a4d2270d72639b6a4621fb52f6a6def61a93696f",
    "unseen_dinov2_resampler_hires518_2stage_lora.yaml":
        "d5e352ec102eaea953547b42b4c49a3c63464dee7828f7efbbd596f13faa3870",
    "unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml":
        "a2f2f1224f629cff9fb1cbd41c4ac4a8ddedb777dcbe9a598bc78580a3894e6d",
}


def quiet(_msg):
    pass


def build(name: str = "stitch_dinov2_mlp_qwen.yaml", lora: dict | None = None, **train):
    raw = toy_raw(name)
    if lora is not None:
        raw["llm"]["lora"] = dict(lora)
    raw["train"].update(train)
    if raw["train"]["precision"] == "fp16":
        raw["llm"]["dtype"] = "float16"
    cfg = validate_config(raw)
    model, tok, _ = build_stitched_vlm(cfg, "cpu")
    return cfg, model, tok


def train_dataset(cfg, model, tok, records, root, n: int, with_answer: bool = True):
    samples = build_task_samples(records, list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt,
                                 label_space(records), cfg.split.seed)[:n]
    return DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, with_answer)


# ---------------------------------------------------------------- (a) P5: log-space exact McNemar

def mcnemar_reference(b: int, c: int) -> float:
    """2 * sum_{i <= min(b, c)} C(n, i) / 2^n as an exact fraction, rounded once to float."""
    n = b + c
    if n == 0:
        return 1.0
    tail = Fraction(sum(math.comb(n, i) for i in range(min(b, c) + 1)), 2 ** n)
    return float(min(Fraction(1), 2 * tail))


def test_mcnemar_matches_the_exact_reference_for_every_small_table():
    worst = 0.0
    for b in range(50):
        for c in range(50 - b):  # every b + c < 50
            ref = mcnemar_reference(b, c)
            worst = max(worst, abs(mcnemar_exact(b, c) - ref) / ref)
    assert worst < 1e-12


def test_mcnemar_known_answers_and_symmetry():
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(1, 1) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64, rel=1e-12)  # 2 * (1/2)^6
    assert mcnemar_exact(20, 66) == pytest.approx(6.67e-7, rel=1e-3)  # the paper's value
    assert mcnemar_exact(2, 10) == mcnemar_exact(10, 2)
    with pytest.raises(ValueError, match=">= 0"):
        mcnemar_exact(-1, 3)


def test_mcnemar_large_n_no_longer_overflows():
    # b + c = 1300 >= 1024: the old sum(comb) / 2.0 ** n raised OverflowError
    with pytest.raises(OverflowError):
        2.0 ** 1300
    p = mcnemar_exact(600, 700)
    assert math.isfinite(p) and 0.0 < p < 1.0
    assert p == pytest.approx(mcnemar_reference(600, 700), rel=1e-10)
    assert mcnemar_exact(600, 600) == 1.0
    assert mcnemar_exact(5000, 5200) == pytest.approx(mcnemar_reference(5000, 5200), rel=1e-9)
    assert mcnemar_exact(0, 5000) == 0.0  # 2^-4999 underflows to 0.0 instead of raising


def test_error_forensics_paired_mcnemar_runs_on_a_fab_sized_test_set():
    # 1300 discordant images: 600 only run A right, 700 only run B right
    def img(i: int, right: bool) -> dict:
        return {"sample_id": f"s{i}", "label": "widget/crack", "predicted": "widget/crack" if right else "widget/good"}
    a = [img(i, i < 600) for i in range(1300)]
    b = [img(i, i >= 600) for i in range(1300)]
    out = fx.paired_mcnemar(a, b, expected=1300)
    cls = out["classification"]
    assert (cls["only_a_correct"], cls["only_b_correct"]) == (600, 700)
    assert cls["p_value"] == pytest.approx(mcnemar_reference(600, 700), rel=1e-10)


# ---------------------------------------------------------------- (b) P1: configurable GradScaler

def test_every_existing_config_keeps_its_pre_wave12_hash():
    # every pre-Wave-12 config still exists with its hash; configs added in Waves 13-15 are new and not pinned here
    names = sorted(HASHES_BEFORE_WAVE12)
    assert set(names) <= {p.name for p in CONFIGS.glob("*.yaml")}
    for name in names:
        cfg = load_config(CONFIGS / name)
        assert config_sha256(cfg) == HASHES_BEFORE_WAVE12[name], name
        assert "deterministic" not in cfg.run
        assert "train" not in cfg or "fp16_scaler" not in cfg.train


def test_fp16_scaler_section_is_optional_and_validated():
    raw = raw_config("stitch_dinov2_resampler_hires518_2stage_lora.yaml")
    assert raw["train"]["precision"] == "fp16"
    raw["train"]["fp16_scaler"] = {"init_scale": 2048, "growth_interval": 1000}
    cfg = validate_config(raw)
    assert cfg.train.fp16_scaler.to_dict() == {"init_scale": 2048.0, "growth_interval": 1000}
    assert config_sha256(cfg) != HASHES_BEFORE_WAVE12["stitch_dinov2_resampler_hires518_2stage_lora.yaml"]
    for bad, match in [({"init_scale": 0.0, "growth_interval": 1000}, "init_scale > 0"),
                       ({"init_scale": 2048.0, "growth_interval": 0}, "growth_interval >= 1"),
                       ({"init_scale": float("inf"), "growth_interval": 10}, "finite init_scale"),
                       ({"init_scale": 2048.0}, "missing required field"),
                       ({"init_scale": 2048.0, "growth_interval": 10, "backoff": 0.5}, "unknown field"),
                       ({"init_scale": 2048.0, "growth_interval": 10.5}, "expected int")]:
        raw["train"]["fp16_scaler"] = bad
        with pytest.raises(ConfigError, match=match):
            validate_config(raw)


def test_grad_scaler_settings_default_configured_and_inactive():
    fp16 = validate_config(raw_config("stitch_dinov2_resampler_hires518_2stage_lora.yaml"))
    assert grad_scaler_settings(fp16.train) == {**FP16_SCALER_DEFAULT, "source": "default"}
    assert FP16_SCALER_DEFAULT["init_scale"] == 4096.0
    scaler, settings = make_grad_scaler("cpu", fp16.train)
    assert scaler.is_enabled() and scaler.get_scale() == 4096.0 and scaler.get_growth_interval() == 2000
    assert settings["source"] == "default"

    raw = raw_config("stitch_dinov2_resampler_hires518_2stage_lora.yaml")
    raw["train"]["fp16_scaler"] = {"init_scale": 2048.0, "growth_interval": 1000}
    scaler, settings = make_grad_scaler("cpu", validate_config(raw).train)
    assert scaler.get_scale() == 2048.0 and scaler.get_growth_interval() == 1000
    assert settings == {"init_scale": 2048.0, "growth_interval": 1000, "source": "train.fp16_scaler"}

    bf16_raw, _ = apply_overlay(raw, read_yaml(CONFIGS / "overlays" / "bf16.yaml"), "bf16")  # the A100 overlay
    bf16 = validate_config(bf16_raw)
    assert bf16.train.precision == "bf16" and "fp16_scaler" in bf16.train  # kept, but inert under bf16
    assert grad_scaler_settings(bf16.train) is None
    scaler, settings = make_grad_scaler("cpu", bf16.train)
    assert not scaler.is_enabled() and settings is None
    fp32 = validate_config(toy_raw())
    assert fp32.train.precision == "fp32" and grad_scaler_settings(fp32.train) is None


def test_fp32_steps_log_a_null_loss_scale_and_no_scaler(toy_records):
    records, root = toy_records
    cfg, model, tok = build(epochs=1)
    ds = train_dataset(cfg, model, tok, records, root, 8)
    res = train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)
    assert res["grad_scaler"] is None
    assert res["step_log"] and all(rec["loss_scale"] is None and not rec["skipped"] for rec in res["step_log"])
    assert all("grad_norm_projector" not in rec for rec in res["step_log"])  # one group: nothing to split


def test_tiny_fp16_run_starts_at_the_safer_scale(toy_records, tmp_path):
    records, root = toy_records
    cfg, model, tok = build(LORA, lora=LORA_SECTION, precision="fp16", epochs=1, max_overflow_skips=50)
    assert next(model.llm.parameters()).dtype == torch.float16
    ds = train_dataset(cfg, model, tok, records, root, 8)
    steps = tmp_path / "train_steps.jsonl"
    res = train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet, step_log_path=steps,
                          lora_lr=LORA_SECTION["lr"])
    assert res["grad_scaler"] == {**FP16_SCALER_DEFAULT, "source": "default"}
    lines = [json.loads(line) for line in steps.read_text(encoding="utf-8").splitlines()]
    assert lines == res["step_log"] and lines[0]["loss_scale"] == 4096.0
    for prev, rec in zip(lines, lines[1:]):  # the scale only halves on a recorded skip
        assert rec["loss_scale"] == (prev["loss_scale"] / 2 if prev["skipped"] else prev["loss_scale"])
    assert res["overflow_skips"] == sum(rec["skipped"] for rec in lines)


# ---------------------------------------------------------------- (c) P6: fp32 readout and n_logit_ties

def tie_head(dtype: torch.dtype) -> tuple[nn.Linear, torch.Tensor]:
    """Rows 0 and 1 give logits 16 and 16 + 2^-7 for h = e_0 + e_1: exact in fp32, the same value on bf16's 0.125
    grid at magnitude 16 (the case audit F3 measured on 17-92 questions per bf16 run)."""
    head = nn.Linear(4, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[16.0, 0.0, 0.0, 0.0], [16.0, 2.0 ** -7, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
    return head.to(dtype), torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=dtype)


def test_bf16_head_ties_two_letters_and_the_fp32_readout_does_not():
    head, h = tie_head(torch.bfloat16)
    native = head(h).float()
    assert native[0] == native[1] == 16.0  # the head's own bf16 matmul
    scores = {"A": float(native[0]), "B": float(native[1]), "C": float(native[2])}
    assert is_logit_tie(scores) and pick_letter(scores) == "A"  # the tie goes to the lowest letter
    fp32 = fp32_head_logits(head, h)
    assert fp32.dtype == torch.float32 and float(fp32[1] - fp32[0]) == 2.0 ** -7
    scores = {"A": float(fp32[0]), "B": float(fp32[1]), "C": float(fp32[2])}
    assert not is_logit_tie(scores) and pick_letter(scores) == "B"


def test_fp32_head_logits_equals_the_fp32_head_and_is_chunk_invariant(monkeypatch):
    torch.manual_seed(0)
    head = nn.Linear(24, 50, bias=True)
    h = torch.randn(3, 24)
    assert torch.equal(fp32_head_logits(head, h), head(h))  # fp32 weights: one chunk, the same matmul
    monkeypatch.setattr(sv, "HEAD_CHUNK_ROWS", 7)  # 8 chunks, the last one short
    torch.testing.assert_close(fp32_head_logits(head, h), head(h), rtol=0, atol=1e-6)
    bf, hb = head.to(torch.bfloat16), h.to(torch.bfloat16)
    out = fp32_head_logits(bf, hb)
    assert out.dtype == torch.float32 and out.shape == (3, 50)
    torch.testing.assert_close(out, F.linear(hb.float(), bf.weight.float(), bf.bias.float()), rtol=0, atol=1e-6)
    with pytest.raises(TypeError, match="nn.Linear"):
        fp32_head_logits(nn.Sequential(nn.Linear(24, 50)), h)


def test_stitched_next_token_logprobs_unchanged_on_fp32(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    ds = train_dataset(cfg, model, tok, records, root, 4, with_answer=False)
    batch = collate([ds[i] for i in range(len(ds))], tok.pad_token_id, "right")
    with torch.no_grad():
        logp = model.next_token_logprobs(batch)
        hidden = model.hidden_states(batch)
        h = hidden[torch.arange(hidden.shape[0]), batch["prompt_len"] - 1]
        old = torch.log_softmax(model.llm.get_output_embeddings()(h).float(), dim=-1)  # the pre-Wave-12 readout
    assert logp.dtype == torch.float32 and torch.equal(logp, old)


class TieScorer:
    """Ties 'A' and 'B' exactly on every third sample, otherwise prefers the sample's last letter."""

    def letter_scores(self, samples, visual_override=None):
        out = {}
        for i, s in enumerate(samples):
            letters = sorted(s["options"])
            if i % 3 == 0:
                out[s["sample_id"]] = {k: (0.0 if k in ("A", "B") else -2.0) for k in letters}
            else:
                out[s["sample_id"]] = {k: (-0.5 if k == letters[-1] else -1.5) for k in letters}
        return out

    def generate(self, samples):
        return {s["sample_id"]: "scratch at the top" for s in samples}


def test_evaluate_samples_counts_logit_ties(toy_records):
    records, _ = toy_records
    cfg = validate_config(toy_raw())
    samples = build_task_samples(records, ["classify", "mcq"], ["Anomaly Detection"], cfg.prompt,
                                 label_space(records), 0)
    metrics, preds = evaluate_samples(TieScorer(), samples, cfg.eval)
    for task in ("classify", "mcq"):
        items = [s for s in samples if s["task"] == task]
        assert metrics[task]["n_logit_ties"] == math.ceil(len(items) / 3) > 0
        tied = [p for p in preds if p["task"] == task and is_logit_tie(p["letter_logprobs"])]
        assert len(tied) == metrics[task]["n_logit_ties"] and all(p["predicted"] == "A" for p in tied)
    assert not is_logit_tie({"A": -1.0}) and is_logit_tie({"A": -1.0, "B": -1.0, "C": -3.0})


def test_native_scorer_reads_the_lm_head_input_in_fp32_and_removes_its_hook(native_samples):  # noqa: F811
    cfg, samples, image_root = native_samples
    proc = StubProcessor()
    model = StubNativeVLM(proc)
    scorer = NativeVLMScorer(model, proc, image_root, cfg.prompt.system, cfg.eval)
    items = [s for s in samples["test"] if s["task"] in ("classify", "mcq")][:4]
    got = scorer.letter_scores(items)
    assert not model.lm_head._forward_pre_hooks
    for s in items:
        with torch.no_grad():
            logp = torch.log_softmax(model(**scorer._inputs(s)).logits[0, -1].float(), dim=-1)
        ref = {k: float(logp[scorer.letter_ids[k]]) for k in s["options"]}
        assert got[s["sample_id"]] == pytest.approx(ref, rel=1e-6, abs=1e-6)


# ---------------------------------------------------------------- (d) P4: opt-in determinism

def test_run_deterministic_is_an_optional_bool():
    raw = toy_raw()
    raw["run"]["deterministic"] = True
    assert validate_config(raw).run.deterministic is True
    raw["run"]["deterministic"] = "yes"
    with pytest.raises(ConfigError, match="expected bool"):
        validate_config(raw)


def test_set_seed_turns_deterministic_algorithms_on_only_when_asked(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")  # restored after the test; set_seed must not overwrite it
    assert not torch.are_deterministic_algorithms_enabled()
    pipeline_mod.set_seed(0)
    assert not torch.are_deterministic_algorithms_enabled()
    benchmark = torch.backends.cudnn.benchmark
    try:
        pipeline_mod.set_seed(0, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.benchmark is False
        assert pipeline_mod.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = benchmark


def test_dense_row_sum_equals_the_old_index_add(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    ds = train_dataset(cfg, model, tok, records, root, 5)
    batch = collate([ds[i] for i in range(len(ds))], tok.pad_token_id, "right")
    with torch.no_grad():
        sums, counts = model.answer_nll(batch)
        hidden = model.hidden_states(batch)
        targets = batch["labels"][:, 1:]
        mask = targets != IGNORE_INDEX
        token_nll = F.cross_entropy(model.llm.get_output_embeddings()(hidden[:, :-1][mask]).float(), targets[mask],
                                    reduction="none")
        old = torch.zeros(mask.shape[0]).index_add(0, mask.nonzero()[:, 0], token_nll)
    torch.testing.assert_close(sums, old, rtol=1e-6, atol=1e-6)
    assert torch.equal(counts, mask.sum(dim=1))


# ---------------------------------------------------------------- (e) P7: per-group gradient norms

def test_lora_steps_log_projector_and_lora_norms(toy_records):
    records, root = toy_records
    cfg, model, tok = build(LORA, lora=LORA_SECTION, epochs=1)
    ds = train_dataset(cfg, model, tok, records, root, 8)
    res = train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet, lora_lr=LORA_SECTION["lr"])
    for rec in res["step_log"]:
        p, lo = rec["grad_norm_projector"], rec["grad_norm_lora"]
        assert p > 0 and lo > 0
        assert math.hypot(p, lo) == pytest.approx(rec["grad_norm"], rel=1e-4)  # global = L2 of the two groups


def test_group_grad_norms_known_answer_and_non_finite():
    a, b = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(3))
    opt = torch.optim.SGD([{"params": [a]}, {"params": [b]}], lr=0.1)
    a.grad = torch.tensor([3.0, 4.0])
    assert group_grad_norms(opt) == [5.0, 0.0]  # a group without grads has norm 0
    b.grad = torch.tensor([float("inf"), 0.0, 0.0])
    assert group_grad_norms(opt) == [5.0, None]


# ---------------------------------------------------------------- (f) P8: resume never mixes code commits

def test_resume_reuses_a_completed_run_only_from_the_same_commit(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {"status": "completed", "config_sha256": "c" * 64, "git": {"commit": "a" * 40}}
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def ok(_m, _d):
        return []

    assert colab_runner._try_load_completed(run_dir, "c" * 64, ok) == manifest  # no commit given: old behaviour
    assert colab_runner._try_load_completed(run_dir, "c" * 64, ok, "a" * 40) == manifest
    assert colab_runner._try_load_completed(run_dir, "c" * 64, ok, "b" * 40) is None
    assert colab_runner._try_load_completed(run_dir, "d" * 64, ok, "a" * 40) is None
    manifest.pop("git")
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert colab_runner._try_load_completed(run_dir, "c" * 64, ok, "a" * 40) is None
