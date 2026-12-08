"""Wave 11: ``scripts/inspect_cli.py`` (replay / live decisions) and ``scripts/benchmark_latency.py`` (analytic profile)."""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import pytest
import torch

from conftest import CONFIGS, TOY_OVERLAY
from scripts import benchmark_latency as bl
from scripts import inspect_cli as ic
from src.config import load_config_with_overlays
from src.data.defect_dataset import classify_options
from src.utils.manifest import sha256_file

CAT = "widget"
LABELS = [f"{CAT}/good", f"{CAT}/hole", f"{CAT}/scratch"]
SPACE = {CAT: ["good", "hole", "scratch"]}
KEYWORDS = {"location": ["top", "bottom", "left", "center"], "morphology": ["scratch", "hole", "thread"]}
HI, LO = -0.1, -3.0  # log-prob of the chosen option / of every other option

# id, GT defect, VLM defect, probe defect, GT caption (bank), generated caption
IMAGES = [
    ("w1", "scratch", "scratch", "scratch", "a scratch at the top", "a scratch at the top"),      # matched
    ("w2", "scratch", "scratch", "scratch", "a scratch at the top", "scratch on top"),            # matched
    ("w3", "hole", "scratch", "hole", "a hole at the bottom", "a scratch at the top"),            # conflict
    ("w4", "hole", "good", "good", "a hole at the bottom", "No defect is visible."),              # escape
    ("w5", "hole", "good", "hole", "a hole at the bottom", "No defect is visible."),              # probe catches
    ("w6", "good", "good", "good", "No defect is visible.", "No defect is visible."),             # normal
    ("w7", "hole", "hole", "hole", "a hole at the bottom", "a thread on the left"),               # low similarity
]


def sid(i: str) -> str:
    return f"DS/{CAT}/image/{i}.png"


def letters_for(i: str, defect: str) -> tuple[dict, dict, str]:
    opts = classify_options(sid(i), CAT, SPACE, 0)
    pick = next(k for k, v in opts.items() if v == defect)
    return opts, {k: HI if k == pick else LO for k in opts}, pick


def p_good(i: str, defect: str, t: float = 1.0) -> float:
    opts, lp, _ = letters_for(i, defect)
    z = sum(math.exp(v / t) for v in lp.values())
    return math.exp(lp[next(k for k, v in opts.items() if v == "good")] / t) / z


def _register(run, man, name, path):
    man["artifacts"][name] = {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def make_run(root, probe: bool = True, lock: dict | None = None, images=IMAGES):
    """Hand-built stitch run folder that passes ``verify_manifest``. ``lock``: {A, B, T, probe_margin: {id: m}} adds
    ``unseen_report.json`` and ``unseen_predictions.jsonl``."""
    run = root / "run"
    run.mkdir(parents=True)
    preds, probe_lines, unseen_rows = [], [], []
    for i, gt, vlm, pr, ref, gen in images:
        opts, lp, pick = letters_for(i, vlm)
        answer = next(k for k, v in opts.items() if v == gt)
        preds.append({"sample_id": f"{sid(i)}::caption", "task": "caption", "label": f"{CAT}/{gt}",
                      "reference": ref, "generated": gen})
        preds.append({"sample_id": f"{sid(i)}::classify", "task": "classify", "label": f"{CAT}/{gt}",
                      "mcq_type": None, "answer": answer, "predicted": pick, "letter_logprobs": lp})
        probe_lines.append({"sample_id": sid(i), "label": f"{CAT}/{gt}", "predicted": f"{CAT}/{pr}"})
        if lock is not None:
            a, b = 1.0 - p_good(i, vlm), lock["probe_margin"][i]
            unseen_rows.append({"sample_id": sid(i), "split": "test", "label": f"{CAT}/{gt}",
                                "scores": {"A_vlm": a, "B_probe": b},
                                "flags": {"E_vlm_or_probe": a > lock["A"] or b > lock["B"]}})
            unseen_rows.append({"sample_id": "val-only", "split": "val", "scores": {}, "flags": {}})
    man = {"manifest_version": 1, "run_name": "toy_replay", "run_kind": "stitch", "status": "completed", "error": None,
           "config": {"split": {"seed": 0}, "eval": {"split": "test", "keywords": KEYWORDS}},
           "config_sha256": "c" * 64, "git": {"commit": "f" * 40}, "environment": {}, "overlays": [],
           "data": {"split_labels": {"test": LABELS}}, "models": {},
           "counts": {"eval_classify": {"expected": len(images), "actual": len(images)}}, "artifacts": {},
           "freeze_audit": {"parts": ["vision", "llm"], "passed": True, "vision_sha256_before": "a",
                            "vision_sha256_after": "a", "llm_sha256_before": "b", "llm_sha256_after": "b"},
           "metrics": {}, "diagnostics": {}, "deviations": [], "started_at": "x", "finished_at": "y"}
    files = {"predictions": ("predictions.jsonl", preds)}
    if probe:
        files["probe_predictions"] = ("probe_predictions.jsonl", probe_lines)
    if lock is not None:
        files["unseen_predictions"] = ("unseen_predictions.jsonl", unseen_rows)
    for name, (fname, rows) in files.items():
        (run / fname).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        _register(run, man, name, run / fname)
    if lock is not None:
        rep = {"run_name": "toy_replay", "thresholds": {"A_vlm": lock["A"], "B_probe": lock["B"], "C_knn": 0.0},
               "unseen_eval": {"fpr_budget": 0.1}, "calibration": {"status": "fitted_on_val", "temperature": lock["T"]}}
        (run / "unseen_report.json").write_text(json.dumps(rep), encoding="utf-8")
        _register(run, man, "unseen_report", run / "unseen_report.json")
    (run / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return run


def by_id(rep) -> dict:
    return {d.image_path.split("/")[-1][:-4]: d for d in rep["decisions"]}


# ---------------------------------------------------------------- inspect_cli: pure logic

def test_vlm_reading_known_answers_and_temperature():
    opts, lp, _ = letters_for("w1", "scratch")
    v = ic.vlm_reading(lp, opts, CAT, None)
    p_hi = math.exp(HI) / (math.exp(HI) + 2 * math.exp(LO))
    assert v["predicted_label"] == f"{CAT}/scratch"
    assert v["confidence"] == pytest.approx(p_hi) and v["calibrated_confidence"] == pytest.approx(p_hi)
    assert v["anomaly_score"] == pytest.approx(1 - math.exp(LO) / (math.exp(HI) + 2 * math.exp(LO)))
    t = 2.0
    cal = ic.vlm_reading(lp, opts, CAT, t)
    assert cal["calibrated_confidence"] == pytest.approx(math.exp(HI / t) / (math.exp(HI / t) + 2 * math.exp(LO / t)))
    assert cal["anomaly_score"] == v["anomaly_score"]  # the locked score stays at T = 1
    with pytest.raises(ValueError, match="different letters"):
        ic.vlm_reading({"A": 0.0}, opts, CAT, None)
    with pytest.raises(ValueError, match="temperature"):
        ic.option_probs(lp, 0.0)


def test_cascade_verdict_truth_table():
    assert ic.cascade_verdict(True, True) == ic.DEFECT
    assert ic.cascade_verdict(True, False) == ic.ESCALATE == ic.cascade_verdict(False, True)
    assert ic.cascade_verdict(False, False) == ic.PASS
    assert (ic.cascade_verdict(True, None), ic.cascade_verdict(False, None)) == (ic.DEFECT, ic.PASS)


# ---------------------------------------------------------------- inspect_cli: replay

def test_replay_decides_every_image_with_matches_conflicts_and_escapes(tmp_path):
    rep = ic.replay(make_run(tmp_path))
    d = by_id(rep)
    assert rep["counts"]["images"] == {"expected": 7, "actual": 7} and rep["params"]["case_rag_mode"] == "visual_grounded"
    assert {k: (x.cascade_decision, x.case_rag_status) for k, x in d.items()} == {
        "w1": (ic.DEFECT, ic.MATCHED), "w2": (ic.DEFECT, ic.MATCHED), "w3": (ic.DEFECT, ic.CONFLICT),
        "w4": (ic.PASS, ic.SKIPPED), "w5": (ic.ESCALATE, ic.SKIPPED), "w6": (ic.PASS, ic.SKIPPED),
        "w7": (ic.DEFECT, ic.LOW_SIM)}
    assert d["w1"].matched_case_id == sid("w2") and d["w1"].matched_case_score == pytest.approx(1.0)
    assert d["w1"].matched_case_caption == "a scratch at the top" and d["w1"].vlm_explanation == "a scratch at the top"
    assert d["w2"].matched_case_id == sid("w1")  # leave-one-out: never itself
    assert d["w3"].visual_consensus_label == f"{CAT}/hole" and d["w3"].matched_case_id is None
    assert "best score 0.333 < min_score 0.35" in d["w7"].case_rag_reason
    assert all(x.flag_rule == "argmax_label" and x.calibration == "uncalibrated_T1" and x.temperature == 1.0
               and x.probe_anomaly_score is None for x in d.values())
    s = rep["summary"]
    assert s["cascade_decision"] == {ic.PASS: 2, ic.DEFECT: 4, ic.ESCALATE: 1}
    assert s["case_rag_status"] == {ic.MATCHED: 2, ic.CONFLICT: 1, ic.LOW_SIM: 1, ic.SKIPPED: 3}
    assert (s["n_gt_defect"], s["n_escape"], s["n_vlm_miss_flagged_by_probe"], s["n_conflict_on_wrong_vlm_label"]) == \
        (6, 1, 1, 1)


def test_select_filters_by_case_type_image_and_limit(tmp_path):
    decisions = ic.replay(make_run(tmp_path))["decisions"]

    def ids(xs):
        return [x.image_path.split("/")[-1][:-4] for x in xs]

    assert ids(ic.select(decisions, case_type="conflict")) == ["w3"]
    assert ids(ic.select(decisions, case_type="matched")) == ["w1", "w2"]
    assert ids(ic.select(decisions, case_type="escape")) == ["w4"]
    assert ids(ic.select(decisions, image="w5")) == ["w5"] and len(ic.select(decisions, limit=3)) == 3
    assert ids(ic.select(decisions, image="image/w", case_type="matched", limit=1)) == ["w1"]
    with pytest.raises(ValueError, match="no image"):
        ic.select(decisions, image="nope")
    with pytest.raises(ValueError, match="limit"):
        ic.select(decisions, limit=0)


def test_replay_without_probe_runs_text_only_and_the_vlm_alone_decides(tmp_path):
    rep = ic.replay(make_run(tmp_path, probe=False))
    d = by_id(rep)
    assert rep["params"]["case_rag_mode"] == "text_only"
    assert all(x.probe_flag is None and x.probe_pred_label is None for x in d.values())
    assert d["w3"].case_rag_status == ic.MATCHED and d["w3"].cascade_decision == ic.DEFECT  # self-consistent error
    assert d["w5"].cascade_decision == ic.PASS


def test_replay_uses_the_val_lock_thresholds_and_temperature(tmp_path):
    margins = {"w1": 1.0, "w2": -1.0, "w3": 2.0, "w4": -1.0, "w5": 0.5, "w6": -2.0, "w7": 1.0}
    a_thr = 0.5  # VLM flags the images it calls a defect (1 - p_good ~0.96), not the ones it calls good (~0.09)
    run = make_run(tmp_path, lock={"A": a_thr, "B": 0.0, "T": 2.0, "probe_margin": margins})
    d = by_id(ic.replay(run))
    assert all(x.flag_rule == "val_locked_threshold" and x.calibration == "val_temperature" for x in d.values())
    assert d["w2"].probe_flag is False and d["w2"].probe_anomaly_score == -1.0  # the margin, not the label, decides
    assert d["w2"].cascade_decision == ic.ESCALATE and d["w5"].cascade_decision == ic.ESCALATE
    assert d["w1"].calibrated_confidence == pytest.approx(
        math.exp(HI / 2) / (math.exp(HI / 2) + 2 * math.exp(LO / 2)))
    assert d["w4"].vlm_anomaly_score == pytest.approx(1 - p_good("w4", "good"))


def test_replay_refuses_a_foreign_report_a_tampered_score_and_a_broken_run(tmp_path):
    margins = {i[0]: 0.0 for i in IMAGES}
    run = make_run(tmp_path / "a", lock={"A": 0.5, "B": 1.0, "T": 1.5, "probe_margin": margins})
    foreign = tmp_path / "foreign.json"
    rep = json.loads((run / "unseen_report.json").read_text(encoding="utf-8"))
    foreign.write_text(json.dumps({**rep, "run_name": "other_run"}), encoding="utf-8")
    with pytest.raises(ValueError, match="belongs to run 'other_run'"):
        ic.replay(run, unseen_report=foreign)
    rows = [json.loads(x) for x in (run / "unseen_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["scores"]["A_vlm"] += 0.01
    (run / "unseen_predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="verify_manifest"):  # the SHA256 no longer matches
        ic.replay(run)
    man = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    _register(run, man, "unseen_predictions", run / "unseen_predictions.jsonl")
    (run / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(AssertionError, match="A_vlm"):
        ic.replay(run)


def test_cli_prints_blocks_and_writes_json(tmp_path, capsys):
    run = make_run(tmp_path)
    out = tmp_path / "o" / "decisions.json"
    assert ic.main(["--replay-run", str(run), "--case-type", "conflict", "--json-out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "REFUSED_VISUAL_TEXT_CONFLICT" in text and "showing 1" in text and "ESCALATE_REVIEW 1" in text
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["mode"] == "replay" and rep["counts"]["shown"] == 1 and rep["counts"]["images"]["actual"] == 7
    assert rep["filters"] == {"image": None, "case_type": "conflict", "limit": None}
    (dec,) = rep["decisions"]
    assert set(dec) == set(ic.InspectionDecision.__dataclass_fields__)
    assert dec["image_path"] == sid("w3") and dec["probe_pred_label"] == f"{CAT}/hole"
    assert rep["provenance"]["predictions_sha256"] == sha256_file(run / "predictions.jsonl")
    assert ic.main(["--replay-run", str(run), "--json-out", str(out)]) == 2  # never overwrites
    assert "exists" in capsys.readouterr().err
    assert ic.main(["--replay-run", str(run), "--case-type", "matched", "--limit", "1"]) == 0
    assert "SOP case" in capsys.readouterr().out
    assert ic.main(["--replay-run", str(tmp_path / "missing")]) == 2


# ---------------------------------------------------------------- inspect_cli: live

@pytest.fixture(scope="module")
def toy_stitch_run(tmp_path_factory):
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher
    from src.engine import pipeline as pipeline_mod

    root = tmp_path_factory.mktemp("w11_live")
    toy = make_toy_mmad(root / "toy")
    cfg, overlays = load_config_with_overlays(CONFIGS / "stitch_dinov2_mlp_qwen.yaml", [TOY_OVERLAY])
    git = {"commit": "e" * 40, "dirty": False, "source": "test"}
    manifest = pipeline_mod.run(cfg, root / "data", root / "out", "cpu", toy_fetcher(toy), git, overlays=overlays)
    return root / "out", manifest


def test_live_inference_reproduces_the_recorded_prediction(toy_stitch_run, tmp_path):
    out, m = toy_stitch_run
    preds = [json.loads(x) for x in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    cls = next(p for p in preds if p["task"] == "classify")
    rid = cls["sample_id"].rsplit("::", 1)[0]
    image = Path(m["data"]["dataset_dir"], "images", rid)
    rep = ic.live(out, image, device="cpu")
    (d,) = rep["decisions"]
    assert rep["mode"] == "live" and rep["params"]["record_id"] == rid and rep["params"]["left_out_of_bank"] == [rid]
    cat = rid.split("/")[1]
    options = classify_options(rid, cat, ic.case_rag.label_space_from_manifest(m), m["config"]["split"]["seed"])
    assert d.vlm_pred_label == f"{cat}/{options[cls['predicted']]}"
    want = ic.vlm_reading(cls["letter_logprobs"], options, cat, None)["anomaly_score"]
    assert d.vlm_anomaly_score == pytest.approx(want, abs=1e-4)
    assert d.probe_flag is None and d.cascade_decision in (ic.PASS, ic.DEFECT) and isinstance(d.vlm_explanation, str)
    assert rep["provenance"]["image_sha256"] == sha256_file(image)


def test_live_stops_cleanly_without_cached_weights(toy_stitch_run, tmp_path, monkeypatch, capsys):
    out, m = toy_stitch_run
    run = tmp_path / "hf_run"
    shutil.copytree(out, run)
    man = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    man["config"]["run"]["backend"] = "hf"
    del man["config"]["tiny"]
    (run / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    monkeypatch.setattr(ic, "_hf_cached", lambda model_id, revision: False)
    rid = next(json.loads(x) for x in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines())["sample_id"]
    image = Path(m["data"]["dataset_dir"], "images", rid.rsplit("::", 1)[0])
    with pytest.raises(ic.WeightsUnavailableError, match=re.escape(man["config"]["llm"]["model_id"])):
        ic.live(run, image, device="cpu")
    assert ic.main(["--checkpoint", str(run), "--image", str(image), "--device", "cpu"]) == 2
    assert "--allow-download" in capsys.readouterr().err
    assert ic.main(["--checkpoint", str(run), "--image", str(tmp_path / "none.png"), "--device", "cpu"]) == 2
    assert ic.main(["--checkpoint", str(run), "--image", str(image), "--case-type", "escape"]) == 2


# ---------------------------------------------------------------- benchmark_latency: closed forms

def test_closed_forms_equal_hf_module_counts_on_small_configs():
    from transformers import (Dinov2WithRegistersConfig, Dinov2WithRegistersModel, Qwen2_5_VLConfig,
                              Qwen2_5_VLForConditionalGeneration, Qwen2Config, Qwen2ForCausalLM)

    def n(model):
        return sum(p.numel() for p in model.parameters())

    d = {"hidden": 48, "layers": 2, "heads": 4, "intermediate": 192, "patch": 14, "registers": 4,  # mlp_ratio 4
         "pos_embed_image_size": 70}
    q = {"hidden": 64, "layers": 2, "heads": 4, "kv_heads": 2, "head_dim": 16, "intermediate": 80, "vocab": 300,
         "tied_embeddings": True}
    v = {"hidden": 32, "layers": 4, "heads": 2, "intermediate": 40, "patch": 14, "temporal_patch": 2,
         "spatial_merge": 2, "window_patches": 8, "fullatt_blocks": [1, 3], "out_hidden": 64}
    with torch.device("meta"):
        dm = Dinov2WithRegistersModel(Dinov2WithRegistersConfig(
            hidden_size=48, num_hidden_layers=2, num_attention_heads=4, mlp_ratio=4, patch_size=14,
            image_size=70, num_register_tokens=4))
        qm = Qwen2ForCausalLM(Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=80, num_hidden_layers=2,
                                          num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True))
        text = dict(vocab_size=300, hidden_size=64, intermediate_size=80, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, tie_word_embeddings=True)
        vm = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(
            vision_config=dict(depth=4, hidden_size=32, intermediate_size=40, num_heads=2, out_hidden_size=64,
                               patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=112,
                               fullatt_block_indexes=[1, 3], in_channels=3, hidden_act="silu"),
            text_config=text, **text))
    assert bl.dinov2_params(d) == n(dm)
    assert bl.qwen2_params(q) == n(qm) and bl.qwen2_params({**q, "tied_embeddings": False}) == n(qm) + 300 * 64
    assert bl.qwen25_vl_vision_params(v) == n(vm.model.visual)
    assert bl.qwen25_vl_vision_params(v) + bl.qwen2_params(q) == n(vm)


def test_public_checkpoint_sizes_and_lora_counts():
    a = bl.ARCH
    assert bl.dinov2_params(a["facebook/dinov2-with-registers-base"]) == 86_583_552
    assert bl.qwen2_params(a["Qwen/Qwen2.5-1.5B-Instruct"]) == 1_543_714_304
    vl = a["Qwen/Qwen2.5-VL-3B-Instruct"]
    assert bl.qwen25_vl_vision_params(vl["vision"]) == 668_684_288
    assert bl.qwen25_vl_vision_params(vl["vision"]) + bl.qwen2_params(vl["text"]) == 3_754_622_976
    assert bl.lora_params(a["Qwen/Qwen2.5-1.5B-Instruct"], 8, ["q_proj", "v_proj"]) == 1_089_536  # as in the manifests
    assert bl.lora_params(vl["text"], 8, ["q_proj", "v_proj"]) == 36 * 8 * (4096 + 2304)
    with pytest.raises(ValueError, match="gate_proj"):
        bl.lora_params(vl["text"], 8, ["gate_proj"])


def test_geometry_kv_cache_and_flops_known_answers():
    assert bl.smart_resize(224, 224, 28, 3136, 12845056) == (224, 224)
    assert bl.smart_resize(518, 518, 28, 3136, 12845056) == (504, 504)  # round(18.5) = 18
    assert bl.smart_resize(1120, 1120, 28, 3136, 560 * 560) == (560, 560)  # scaled down into max_pixels
    assert bl.smart_resize(28, 28, 28, 56 * 56, 10 ** 7) == (56, 56)  # scaled up to min_pixels
    assert bl.window_square_sum(16, 8) == 128 ** 2 and bl.window_square_sum(36, 8) == 272 ** 2
    q = bl.ARCH["Qwen/Qwen2.5-1.5B-Instruct"]
    p = bl.llm_prefill(q, 192)
    assert p["kv_cache_bytes"] == 2 * 28 * 2 * 128 * 2 * 192 and p["kv_cache_mib"] == pytest.approx(5.25)
    assert p["llm_prefill_attention_gflops"] == pytest.approx(4 * 28 * 192 ** 2 * 1536 / 1e9)
    assert p["llm_prefill_linear_gflops"] == pytest.approx(2 * 192 * 28 * 46_792_704 / 1e9)
    d = bl.ARCH["facebook/dinov2-with-registers-base"]
    assert bl.dinov2_gflops(d, 224) == pytest.approx(
        (2 * 256 * 588 * 768 + 12 * (2 * 261 * (4 * 768 ** 2 + 2 * 768 * 3072) + 4 * 261 ** 2 * 768)) / 1e9)


def test_profile_rows_relative_to_the_champion():
    rows = {r["variant"]: r for r in bl.profile_rows()}
    champ = rows["dinov2_resampler_224_lora"]
    assert champ["champion"] and champ["llm_visual_tokens"] == 64 and champ["llm_seq_len"] == 192
    assert champ["projector_params"] == 5_960_448 and champ["trainable_params"] == 5_960_448 + 1_089_536
    assert all(champ[f"rel_{k}"] == 1.0 for k in bl.REL_KEYS)
    mlp = rows["dinov2_mlp2_224"]
    assert (mlp["llm_visual_tokens"], mlp["projector_params"], mlp["lora_params"]) == (256, 3_542_016, 0)
    assert mlp["rel_kv_cache_bytes"] == 2.0 and mlp["rel_llm_prefill_attention_gflops"] == pytest.approx(4.0)
    hi = rows["dinov2_resampler_518_2stage"]
    assert (hi["vision_patches"], hi["vision_seq_len"], hi["llm_visual_tokens"]) == (1369, 1374, 64)
    assert hi["rel_kv_cache_bytes"] == 1.0 and hi["rel_total_prefill_gflops"] > 1.0  # the cost moves to the ViT
    n224, n518, nrun = (rows[f"native_qwen25_vl_3b_lora@{s}"] for s in ("224", "518", "run_config"))
    assert (n224["llm_visual_tokens"], n518["llm_visual_tokens"], nrun["llm_visual_tokens"]) == (64, 324, 256)
    assert n518["resized_to"] == [504, 504] and nrun["resized_to"] == [448, 448]
    assert nrun["trainable_params"] == nrun["lora_params"] == 1_843_200 and nrun["total_params"] == 3_754_622_976 + 1_843_200
    assert nrun["kv_cache_bytes"] == 2 * 36 * 2 * 128 * 2 * 384
    assert len(bl.profile_rows(text_tokens=1)) == 6
    with pytest.raises(ValueError, match="text_tokens"):
        bl.profile_rows(text_tokens=0)


def _manifest(root, session, name, projector_params, secs=600, lora=None, status="completed"):
    run = root / session / name
    run.mkdir(parents=True)
    m = {"run_name": name, "status": status, "config": {"llm": {"dtype": "bfloat16"}},
         "environment": {"gpu": "Test GPU"}, "started_at": "2026-12-01T00:00:00+00:00",
         "finished_at": f"2026-12-01T00:{secs // 60:02d}:{secs % 60:02d}+00:00",
         "models": {"projector_params": projector_params, "n_visual_tokens": 64,
                    "lora": None if lora is None else {"params": lora}}}
    (run / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")


def test_wall_clock_manifest_check_and_outputs(tmp_path):
    root = tmp_path / "results"
    _manifest(root, "s1", "stitch_dinov2_resampler_2stage_lora__bf16", 5_960_448, secs=939, lora=1_089_536)
    _manifest(root, "s1", "stitch_dinov2_resampler_hires518_2stage__bf16", 5_960_448, secs=1067)
    _manifest(root, "s2", "stitch_dinov2_mlp_qwen__bf16", 3_542_016, status="failed")
    _manifest(root, "s2", "unrelated_run", 1)
    rep = bl.build_profile(root)
    wc = rep["wall_clock"]
    assert wc["dinov2_resampler_224_lora"][0]["seconds"] == 939 and wc["dinov2_resampler_224_lora"][0]["gpu"] == "Test GPU"
    assert wc["dinov2_mlp2_224"] == [] and wc["native_qwen25_vl_3b_lora"] == []  # failed run not counted
    assert len(rep["manifest_check"]) == 2 and all(c["matches"] for c in rep["manifest_check"])
    jpath, mpath = bl.write_outputs(rep, tmp_path / "out")
    assert json.loads(jpath.read_text(encoding="utf-8"))["rows"] == json.loads(json.dumps(rep["rows"]))
    md = mpath.read_bytes().decode("utf-8")
    assert "\r\n" not in md and "dinov2_resampler_224_lora` (冠軍)" in md and "找不到completed manifest" in md
    from scripts.verify_release import BANNED_WORDS, SPACING

    assert not SPACING.search(md) and not any(w in md.lower() for w in BANNED_WORDS)
    _manifest(root, "s3", "stitch_dinov2_resampler_lora_x", 0)  # not a profile run: ignored
    _manifest(root, "s4", "stitch_dinov2_mlp_qwen__bf16", 999)  # completed with a wrong count: refused
    with pytest.raises(AssertionError, match="disagree"):
        bl.build_profile(root)


def test_analytic_cli_writes_both_files(tmp_path, capsys):
    out = tmp_path / "out"
    assert bl.main(["--analytic", "--results-root", str(tmp_path / "empty"), "--out-dir", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["champion"] == "dinov2_resampler_224_lora" and printed["dinov2_mlp2_224"]["rel_attention"] == 4.0
    assert (out / "latency_profile.json").exists() and (out / "latency_profile.md").exists()
    with pytest.raises(SystemExit):
        bl.main(["--out-dir", str(out)])


# ---------------------------------------------------------------- benchmark_latency: GPU bench path

def test_percentiles_known_answer():
    p = bl.percentiles([float(x) for x in range(1, 101)])
    assert (p["p50_ms"], p["mean_ms"], p["n"]) == (50.5, 50.5, 100)
    assert p["p95_ms"] == pytest.approx(95.05) and p["p99_ms"] == pytest.approx(99.01)
    with pytest.raises(ValueError):
        bl.percentiles([])


def test_cuda_bench_code_path_on_cpu_with_a_small_llm(monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    def small(arch, dtype, device):
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=32, hidden_size=arch["hidden"], intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=arch["heads"], num_key_value_heads=arch["kv_heads"])
        return Qwen2ForCausalLM._from_config(cfg, attn_implementation="sdpa", dtype=dtype).to(device).eval()

    monkeypatch.setattr(bl, "build_dummy_llm", small)
    rows = [r for r in bl.profile_rows() if r["variant"] in ("dinov2_resampler_224_lora", "native_qwen25_vl_3b_lora@224")]
    out = bl.cuda_bench(rows, iters=2, warmup=1, device="cpu")
    assert [b["variant"] for b in out["rows"]] == [r["variant"] for r in rows]
    assert [b["with_projector"] for b in out["rows"]] == [True, False]
    assert all(b["n"] == 2 and b["p50_ms"] > 0 and b["max_memory_allocated_mib"] is None for b in out["rows"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        bl.cuda_bench(rows, device="cuda")
