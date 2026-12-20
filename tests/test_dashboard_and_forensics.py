"""Wave 10: ``scripts/error_forensics.py``, ``scripts/aggregate_multiseed.py`` and ``scripts/build_dashboard.py``."""
from __future__ import annotations

import copy
import json
import re
import shutil

import pytest
from PIL import Image
from test_native_lora_and_case_rag import _write_probe, native_lora_run  # noqa: F401  (module-scoped stub run)

from scripts import aggregate_multiseed as ms
from scripts import build_dashboard as bd
from scripts import error_forensics as fx
from src.engine.case_rag import image_level_rows
from src.engine.unseen_eval import aggregate as rule5_aggregate
from src.engine.unseen_eval import mcnemar_exact
from src.utils.manifest import sha256_file, verify_manifest


def img(sid, label, predicted, probe=None, category=None):
    return {"sample_id": sid, "category": category or label.split("/")[0], "label": label, "predicted": predicted,
            "probe_predicted": probe}


# ---------------------------------------------------------------- taxonomy (known answers)

def test_vlm_axis_known_answers():
    assert fx.vlm_class("w/a", "w/a") == "correct"
    assert fx.vlm_class("w/good", "w/good") == "correct"
    assert fx.vlm_class("w/a", "w/good") == "critical_escape"
    assert fx.vlm_class("w/a", "w/normal") == "critical_escape"  # "normal" counts as a normal answer too
    assert fx.vlm_class("w/good", "w/a") == "false_alarm"
    assert fx.vlm_class("w/a", "w/b") == "subtype_confusion"
    assert fx.is_normal("w/normal") and fx.is_normal("w/good") and not fx.is_normal("w/scratch")
    with pytest.raises(ValueError, match="both normal"):
        fx.vlm_class("w/good", "w/normal")
    with pytest.raises(ValueError, match="not <category>/<defect>"):
        fx.is_normal("scratch")


def test_probe_axis_known_answers():
    assert fx.probe_class("w/a", "w/a", "w/a") == "both_correct"
    assert fx.probe_class("w/a", "w/b", "w/a") == "alignment_drop"
    assert fx.probe_class("w/a", "w/a", "w/good") == "vlm_recovery"
    assert fx.probe_class("w/a", "w/good", "w/b") == "vision_blind"


IMAGES = [img("1", "w/a", "w/a", "w/a"), img("2", "w/a", "w/good", "w/a"), img("3", "w/good", "w/b", "w/good"),
          img("4", "w/b", "w/a", "w/c"), img("5", "w/good", "w/good", "w/a"), img("6", "v/x", "v/x", "v/good")]


def test_taxonomy_counts_add_up_on_both_axes():
    t = fx.taxonomy(IMAGES)
    assert t["n_images"] == 6 and (t["n_gt_defect"], t["n_gt_normal"]) == (4, 2)
    assert t["vlm_axis"] == {"correct": 3, "critical_escape": 1, "false_alarm": 1, "subtype_confusion": 1}
    assert t["probe_axis"] == {"both_correct": 1, "alignment_drop": 2, "vlm_recovery": 2, "vision_blind": 1}
    assert t["classification_accuracy"] == pytest.approx(3 / 6) and t["probe_accuracy"] == pytest.approx(3 / 6)
    assert t["anomaly_accuracy"] == pytest.approx(4 / 6)  # images 2 and 3 flip normal / defect
    no_probe = fx.taxonomy([dict(i, probe_predicted=None) for i in IMAGES])
    assert no_probe["probe_axis"] is None and no_probe["probe_accuracy"] is None
    with pytest.raises(AssertionError, match="only part"):
        fx.taxonomy([IMAGES[0], dict(IMAGES[1], probe_predicted=None)])


def test_paired_mcnemar_known_answer_and_alignment_checks():
    a = [img("1", "w/a", "w/a"), img("2", "w/a", "w/a"), img("3", "w/a", "w/b"), img("4", "w/good", "w/good"),
         img("5", "w/a", "w/good")]
    b = [img("5", "w/a", "w/a"), img("4", "w/good", "w/a"), img("3", "w/a", "w/b"), img("2", "w/a", "w/good"),
         img("1", "w/a", "w/a")]  # other order: alignment is by image id
    m = fx.paired_mcnemar(a, b, expected=5)
    c = m["classification"]
    assert m["n_common"] == 5 and (c["only_a_correct"], c["only_b_correct"]) == (2, 1)
    assert (c["both_correct"], c["both_wrong"]) == (1, 1)
    assert c["accuracy_a"] == pytest.approx(3 / 5) and c["accuracy_b"] == pytest.approx(2 / 5)
    assert c["p_value"] == pytest.approx(mcnemar_exact(2, 1)) == pytest.approx(1.0)
    an = m["anomaly"]  # A: wrong on 5 (escape); B: wrong on 4 (false alarm) and 2 (escape)
    assert (an["only_a_correct"], an["only_b_correct"]) == (2, 1)
    with pytest.raises(AssertionError, match="expected 6"):
        fx.paired_mcnemar(a, b, expected=6)
    with pytest.raises(AssertionError, match="different images"):
        fx.paired_mcnemar(a, b[:4])
    with pytest.raises(AssertionError, match="GT"):
        fx.paired_mcnemar(a, [dict(x, label="w/b") if x["sample_id"] == "1" else x for x in b])
    big_a = [img(str(i), "w/a", "w/a") for i in range(12)]
    big_b = [img(str(i), "w/a", "w/b" if i < 10 else "w/a") for i in range(12)]
    assert fx.paired_mcnemar(big_a, big_b)["classification"]["p_value"] == pytest.approx(2 / 2 ** 10)


def test_top_confusions_and_category_deltas():
    images = [img("1", "w/a", "w/b"), img("2", "w/a", "w/b"), img("3", "w/c", "w/good"), img("4", "w/good", "w/a"),
              img("5", "w/a", "w/a"), img("6", "v/x", "v/y")]
    top = fx.top_confusions(images, k=3)
    assert top[0] == {"true": "w/a", "pred": "w/b", "count": 2, "kind": "subtype_confusion"}
    assert [(x["true"], x["pred"]) for x in top[1:]] == [("v/x", "v/y"), ("w/c", "w/good")]  # ties alphabetical
    other = [dict(i, predicted=i["label"]) for i in images]
    rows = fx.category_deltas(images, other)
    assert [r["category"] for r in rows] == ["v", "w"]
    assert rows[1]["n"] == 5 and rows[1]["delta"] == pytest.approx(1 / 5 - 1.0)
    with pytest.raises(AssertionError, match="same images per category"):
        fx.category_deltas(images, other[:-1])


# ---------------------------------------------------------------- forensics on verified stub runs

def _forensics_tree(native_lora_run, root):
    """Two verified runs of the same images (B flips some classify answers, A has a probe) and one failed run."""
    _, src_root, m, _ = native_lora_run
    a = root / "20990101-000000-wa" / "run_a"
    shutil.copytree(src_root / "out", a)
    man_a = json.loads((a / "run_manifest.json").read_text(encoding="utf-8"))
    man_a["run_name"] = "run_a"
    (a / "run_manifest.json").write_text(json.dumps(man_a), encoding="utf-8")
    preds = [json.loads(x) for x in (a / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = image_level_rows(man_a, preds)
    _write_probe(a, [json.dumps({"sample_id": r["sample_id"], "label": r["label"], "predicted": r["label"]})
                     for r in rows])
    b = root / "20990102-000000-wb" / "run_b"
    shutil.copytree(src_root / "out", b)
    flipped = 0
    for p in preds:  # B answers the first two classify questions with another letter than A
        if p["task"] == "classify" and flipped < 2:
            p["predicted"] = sorted(set(p["letter_logprobs"]) - {p["predicted"]})[0]
            flipped += 1
    (b / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")
    man_b = copy.deepcopy(man_a)
    man_b["artifacts"] = json.loads((b / "run_manifest.json").read_text(encoding="utf-8"))["artifacts"]
    man_b["run_name"] = "run_b"
    man_b["artifacts"]["predictions"]["sha256"] = sha256_file(b / "predictions.jsonl")
    man_b["artifacts"]["predictions"]["bytes"] = (b / "predictions.jsonl").stat().st_size
    (b / "run_manifest.json").write_text(json.dumps(man_b), encoding="utf-8")
    assert verify_manifest(man_b, b) == []
    bad = root / "20990103-000000-broken" / "run_bad"
    shutil.copytree(src_root / "out", bad)
    man_bad = dict(man_a, run_name="run_bad", status="failed")
    (bad / "run_manifest.json").write_text(json.dumps(man_bad), encoding="utf-8")
    return a, b, bad, rows


def test_forensics_end_to_end_skips_failed_runs_and_writes_reports(native_lora_run, tmp_path):
    a, b, bad, rows = _forensics_tree(native_lora_run, tmp_path / "results")
    out = tmp_path / "cmp"
    n = len(rows)
    rep = fx.run_forensics(tmp_path / "results", out, champion="run_a", baseline="run_b",
                           pairs=[("run_a", "run_b")], expected_common=n, top_k=5)
    assert rep["counts"] == {"found": 3, "evaluated": 2, "skipped": 1, "with_probe": 1}
    assert rep["skipped"][0]["run_dir"] == bad.as_posix() and "verify_manifest" in rep["skipped"][0]["reason"]
    runs = {r["run"]: r for r in rep["runs"]}
    assert runs["run_a"]["n_images"] == runs["run_b"]["n_images"] == n
    assert runs["run_a"]["probe_axis"]["alignment_drop"] + runs["run_a"]["probe_axis"]["both_correct"] == n
    assert runs["run_a"]["probe_axis"]["vlm_recovery"] == runs["run_a"]["probe_axis"]["vision_blind"] == 0
    assert runs["run_b"]["probe_axis"] is None
    for r in runs.values():
        assert sum(r["vlm_axis"].values()) == n
    m = rep["mcnemar"][0]
    c = m["classification"]
    assert m["n_common"] == n and c["only_a_correct"] + c["only_b_correct"] <= 2
    assert c["only_a_correct"] + c["only_b_correct"] + c["both_correct"] + c["both_wrong"] == n
    assert c["p_value"] == pytest.approx(mcnemar_exact(c["only_a_correct"], c["only_b_correct"]))
    assert c["accuracy_a"] == pytest.approx(runs["run_a"]["classification_accuracy"])
    assert len(rep["category_delta"]["rows"]) == len({r["category"] for r in rows})
    on_disk = json.loads((out / "error_forensics.json").read_text(encoding="utf-8"))
    assert on_disk["mcnemar"] == rep["mcnemar"] and on_disk["forensics_git"]["commit"]
    md = (out / "error_forensics.md").read_text(encoding="utf-8")
    assert "## 成對McNemar" in md and "`run_a` | `run_b`" in md and bad.as_posix() in md
    with pytest.raises(AssertionError, match="expected 999"):
        fx.run_forensics(tmp_path / "results", tmp_path / "x", champion="run_a", baseline="run_b",
                         pairs=[("run_a", "run_b")], expected_common=999)
    with pytest.raises(AssertionError, match="not evaluated"):
        fx.main(["--results-root", str(tmp_path / "results"), "--out-dir", str(tmp_path / "y"),
                 "--champion", "run_a", "--baseline", "run_bad", "--pairs", "run_a,run_b"])


def test_forensics_rejects_a_probe_file_with_other_gt(native_lora_run, tmp_path):
    a, _, _, rows = _forensics_tree(native_lora_run, tmp_path / "results")
    lines = [json.dumps({"sample_id": r["sample_id"], "label": "zz/wrong" if i == 0 else r["label"],
                         "predicted": r["label"]}) for i, r in enumerate(rows)]
    _write_probe(a, lines)
    with pytest.raises(AssertionError, match="disagrees on the GT"):
        fx.load_images(a, json.loads((a / "run_manifest.json").read_text(encoding="utf-8")))


# ---------------------------------------------------------------- multi-seed aggregator

def unseen_report(name="run", seed=0, n_unseen=100, n_seen=80, misses=None, k_shot=None, cal=True, held=("w/a",)):
    """Minimal held-out report: ``misses`` maps detector -> (unseen misses, seen misses)."""
    misses = misses or {"A_vlm": (10, 4), "B_probe": (5, 3), "C_knn": (12, 10), "D_cascade": (2, 2),
                        "E_vlm_or_probe": (1, 1)}

    def rate(k, n):
        return {"n": n, "count": k, "rate": k / n, "ci": [max(0.0, (k - 2) / n), min(1.0, (k + 3) / n)]}

    det = {d: {"miss": {"unseen": rate(u, n_unseen), "seen": rate(s, n_seen)}, "test_fpr": rate(4, 40),
               "val_fpr": rate(4, 40)} for d, (u, s) in misses.items()}
    calibration = {"status": "fitted_on_val", "temperature": 1.3,
                   "val": {k: {"ece": 0.05 + 0.01 * i, "nll": 0.7, "accuracy": 0.8} for i, k in
                           enumerate(("before", "after"))},
                   "test": {"before": {"ece": 0.12 + 0.01 * seed, "nll": 1.1, "accuracy": 0.6},
                            "after": {"ece": 0.08 + 0.01 * seed, "nll": 1.0, "accuracy": 0.6}}} if cal else None
    verdicts = [{"rule": i, "text": f"rule {i}", "holds": i % 2 == 0, "status": "decided"} for i in (1, 2, 3, 4)]
    verdicts.append({"rule": 5, "text": "rule 5", "holds": None, "status": "pending_multi_seed"})
    return {"run_name": name, "run_seed": seed, "split_seed": 0, "held_out_defects": list(held),
            "train_k_shot": k_shot, "unseen_eval": {"fpr_budget": 0.1},
            "n_images": {"test": n_unseen + n_seen + 40, "test_unseen_defect": n_unseen, "test_seen_defect": n_seen,
                         "test_normal": 40},
            "detectors": det, "calibration": calibration, "verdicts": verdicts,
            "mcnemar_D_vs_E": {"unseen": {"n": n_unseen, "only_D_catches": 0, "only_E_catches": 1, "p_value": 1.0}}}


def seed_dir(root, seed, report, f1, via_manifest=False):
    d = root / f"seed{seed}"
    d.mkdir(parents=True)
    (d / "unseen_report.json").write_text(json.dumps(report), encoding="utf-8")
    metrics = {"eval": {"classify": {"macro_f1": f1, "anomaly_accuracy": 0.9}}}
    if via_manifest:
        (d / "run_manifest.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")
    else:
        (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return d


def test_one_seed_is_pending_multi_seed(tmp_path):
    d = seed_dir(tmp_path, 0, unseen_report(), 0.5, via_manifest=True)
    res = ms.aggregate_runs([d])
    assert res["n_seeds"] == 1 and res["verdict"]["status"] == "pending_multi_seed" and res["verdict"]["holds"] is None
    assert res["runs"][0]["metrics_source"] == "run_manifest.json:metrics"
    s = res["stats"]["macro_f1"]
    assert (s["n"], s["mean"], s["std"], s["min"], s["max"]) == (1, 0.5, None, 0.5, 0.5)
    assert res["stats"]["A_vlm.unseen_miss"]["mean"] == pytest.approx(0.1)
    assert res["stats"]["ece_after"]["mean"] == pytest.approx(0.08)


def test_three_seeds_are_decided_with_rule5_gap_and_dominance(tmp_path):
    seeds = [
        unseen_report("r", 0, misses={"A_vlm": (10, 4), "B_probe": (5, 3), "C_knn": (12, 10), "D_cascade": (2, 2),
                                      "E_vlm_or_probe": (1, 1)}),
        unseen_report("r", 1, misses={"A_vlm": (14, 6), "B_probe": (6, 6), "C_knn": (11, 9), "D_cascade": (3, 1),
                                      "E_vlm_or_probe": (2, 0)}),
        unseen_report("r", 2, misses={"A_vlm": (12, 8), "B_probe": (4, 2), "C_knn": (13, 12), "D_cascade": (1, 1),
                                      "E_vlm_or_probe": (0, 2)}),
    ]
    dirs = [seed_dir(tmp_path, i, r, f1) for i, (r, f1) in enumerate(zip(seeds, (0.5, 0.6, 0.7)))]
    res = ms.aggregate_runs(dirs)
    v = res["verdict"]
    assert res["n_seeds"] == 3 and res["seeds"] == [0, 1, 2] and v["status"] == "decided"
    assert {r["metrics_source"] for r in res["runs"]} == {"metrics.json"}
    s = res["stats"]["macro_f1"]
    assert s["mean"] == pytest.approx(0.6) and s["std"] == pytest.approx(0.1) and (s["min"], s["max"]) == (0.5, 0.7)
    # Rule 5 is unseen_eval.aggregate unchanged: seen range A 0.05, C 0.0375 vs unseen gap |0.12 - 0.12| = 0
    assert v["rule5"] == rule5_aggregate(seeds) and v["holds"] is True and v["reading"] == "not distinguishable"
    g = v["gap_consistency"]
    assert g["A_vlm"]["consistent"] and g["A_vlm"]["signs"] == [1, 1, 1]
    assert not g["E_vlm_or_probe"]["consistent"] and g["E_vlm_or_probe"]["signs"] == [-1, 1, -1]
    dom = v["dominance"]
    assert dom["dominant"] == "E_vlm_or_probe" and dom["runner_up"] == "B_probe" and dom["wins_every_seed"]
    assert dom["lead_over_runner_up"] == pytest.approx(0.05 - 0.01)
    assert dom["max_seed_range"] == pytest.approx(0.02) and dom["stable"] is True
    md = ms.multiseed_markdown(res)
    assert "`decided`" in md and "E_vlm_or_probe" in md and "| `macro_f1` | 3 |" in md


def test_aggregator_checks_protocol_and_missing_values(tmp_path):
    a = seed_dir(tmp_path, 0, unseen_report(seed=0), 0.5)
    b = seed_dir(tmp_path, 1, unseen_report(seed=1, held=("w/b",)), 0.5)
    with pytest.raises(ValueError, match="held_out_defects"):
        ms.aggregate_runs([a, b])
    c = seed_dir(tmp_path, 2, unseen_report(seed=0), 0.5)
    with pytest.raises(ValueError, match="duplicate run.seed"):
        ms.aggregate_runs([a, c])
    d = seed_dir(tmp_path, 3, unseen_report(seed=3, cal=False), 0.5)
    res = ms.aggregate_runs([a, d])
    assert res["stats"]["ece_after"] == {"n": 1, "n_missing": 1, "mean": None, "std": None, "min": None, "max": None}
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "unseen_report.json").write_text(json.dumps(unseen_report()), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="neither metrics.json"):
        ms.aggregate_runs([tmp_path / "empty"])
    with pytest.raises(FileNotFoundError, match="no unseen_report.json"):
        ms.aggregate_runs([tmp_path])


def test_aggregator_cli_writes_json_and_markdown(tmp_path):
    dirs = [seed_dir(tmp_path / "runs", i, unseen_report(seed=i), 0.5 + 0.1 * i) for i in range(2)]
    out = tmp_path / "out" / "multiseed.json"
    assert ms.main(["--runs", *map(str, dirs), "--out-json", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["verdict"]["status"] == "decided" and res["n_seeds"] == 2
    assert "## 準則5" in out.with_suffix(".md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- dashboard

LB = (("baseline_dinov2_linear_probe__bf16", "s1", "linear_probe", "NVIDIA L4", {"vision": {"dtype": "bfloat16"}}),
      ("champ", "s2", "stitch", "NVIDIA A100-SXM4-80GB", {"llm": {"dtype": "bfloat16"}, "vision": {"dtype": "bfloat16"}}),
      ("sanity_permuted_captions__bf16", "s1", "stitch", "NVIDIA L4", {"llm": {"dtype": "bfloat16"}}),
      ("native_lora", "s3", "native_vlm", "Tesla T4", {"native_vlm": {"dtype": "float16"}}),
      ("fs_run", "20261207-180548-w6_fewshot3", "stitch", "Tesla T4", {"llm": {"dtype": "float16"}}))


def dashboard_inputs(root):
    """Leaderboard + manifests, Case-RAG suite, forensics, two held-out reports and the four PNG charts."""
    rows = []
    for i, (run, session, kind, gpu, cfg) in enumerate(LB):
        rows.append({"run": run, "session": session, "kind": kind, "connection": f"conn {i}", "n_test": 302,
                     "macro_f1": 0.8 - 0.1 * i, "accuracy": 0.7, "anomaly_accuracy": None if i == 0 else 0.9,
                     "mcq_accuracy": None, "bleu4": None})
        d = root / "results" / session / run
        d.mkdir(parents=True)
        holdout = {"held_out_defects": ["w/a"]} if run == "fs_run" else None
        (d / "run_manifest.json").write_text(json.dumps({"environment": {"gpu": gpu}, "config": cfg,
                                                         "data": {"holdout": holdout}}), encoding="utf-8")
    cmp_path = root / "comparison_report.json"
    cmp_path.write_text(json.dumps({"leaderboard": rows}), encoding="utf-8")

    def mode(f1):
        return {"refusal": {"f1": f1, "precision": 0.5, "recall": 0.5}, "n_defect_correct_match_rate": 0.9,
                "n_defect_wrong_refusal_rate": 0.4, "false_positive_refusal_rate": 0.3, "n_gated": 10, "unseen": None}
    suite = {"runs": [{"run": "champ", "session": "s2", "run_kind": "stitch", "text_only": mode(0.024),
                       "visual_grounded": mode(0.72)},
                      {"run": "native_lora", "session": "s3", "run_kind": "native_vlm", "text_only": mode(0.3),
                       "visual_grounded": None},
                      {"run": "other", "session": "s1", "run_kind": "stitch", "text_only": mode(0.1),
                       "visual_grounded": None}]}
    rag_path = root / "case_rag_suite.json"
    rag_path.write_text(json.dumps(suite), encoding="utf-8")
    pair = {"run_a": "champ", "run_b": "native_lora", "n_common": 302,
            **{k: {"accuracy_a": 0.7, "accuracy_b": 0.5, "only_a_correct": 90, "only_b_correct": 25,
                   "both_correct": 1, "both_wrong": 1, "p_value": 8.4e-10 if k == "classification" else 3.1e-7}
               for k in fx.METRICS}}
    forensics = {"params": {"champion": "champ", "baseline": "native_lora", "vlm_axis": list(fx.VLM_AXIS),
                            "probe_axis": list(fx.PROBE_AXIS)},
                 "counts": {"found": 2, "evaluated": 2, "skipped": 0, "with_probe": 1}, "forensics_git": {"commit": "x"},
                 "mcnemar": [pair],
                 "runs": [{"run": "champ", "session": "s2", "n_images": 6, "held_out": False,
                           "classification_accuracy": 0.5, "anomaly_accuracy": 0.6,
                           "vlm_axis": {"correct": 3, "critical_escape": 1, "false_alarm": 1, "subtype_confusion": 1},
                           "probe_axis": {"both_correct": 1, "alignment_drop": 2, "vlm_recovery": 2,
                                          "vision_blind": 1}}],
                 "top_confusions": {"champ": [{"true": "w/a", "pred": "w/b", "count": 2, "kind": "subtype_confusion"}],
                                    "native_lora": []},
                 "category_delta": {"run_a": "champ", "run_b": "native_lora",
                                    "rows": [{"category": "w", "n": 6, "accuracy_a": 0.5, "accuracy_b": 0.6,
                                              "delta": -0.1}]}}
    fx_path = root / "error_forensics.json"
    fx_path.write_text(json.dumps(forensics), encoding="utf-8")
    unseen = []
    for session, rep in (("20261207-155015-w6_unseen_frozen", unseen_report("frozen_run", 0)),
                         ("20261207-180548-w6_fewshot3", unseen_report("fs_run", 0, n_unseen=214, k_shot=3,
                                                                       misses={"A_vlm": (2, 4), "B_probe": (1, 3),
                                                                               "C_knn": (25, 21), "D_cascade": (0, 3),
                                                                               "E_vlm_or_probe": (0, 0)}))):
        p = root / "results" / session / rep["run_name"] / "unseen_report.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep), encoding="utf-8")
        unseen.append(p)
    charts = root / "charts"
    charts.mkdir()
    for i, (fname, _) in enumerate(bd.CHARTS):
        Image.new("RGB", (8, 6), (40 * i, 80, 120)).save(charts / fname)
    return cmp_path, rag_path, fx_path, unseen, root / "results", charts


SECTIONS = ("kpi-cards", "hardware-banner", "tab-leaderboard", "tab-unseen", "tab-forensics", "tab-case-rag",
            "tab-charts", "zoom-modal", "dash-data", "lb-kind", "lb-hw", "lb-search", "un-select", "fx-mcnemar",
            "fx-delta", "fx-probe", "fx-vlm", "fx-conf", "rag-table")


def test_dashboard_is_offline_and_has_every_section(tmp_path):
    cmp_path, rag_path, fx_path, unseen, results, charts = dashboard_inputs(tmp_path)
    out = tmp_path / "out" / "dash.html"
    res = bd.build_dashboard(cmp_path, rag_path, fx_path, unseen, results, charts, out)
    page = out.read_text(encoding="utf-8")
    assert res["bytes"] == out.stat().st_size and res["n_runs"] == 5 and res["n_charts"] == 4
    assert bd.external_asset_urls(page) == []
    assert not re.search(r"""<(?:script|link|img|iframe)\b[^>]*https?://""", page, re.I)
    assert "http://" not in page and "https://" not in page
    for sid in SECTIONS:
        assert f'id="{sid}"' in page, sid
    assert page.count('src="data:image/png;base64,') == 4
    for opt in ("all", "stitch", "native_vlm", "probe", "sanity", "A100", "L4", "T4"):
        assert f'<option value="{opt}">' in page
    assert "<link" not in page and "<script src" not in page
    data = json.loads(re.search(r'<script type="application/json" id="dash-data">(.*?)</script>', page,
                                re.S).group(1))
    k = data["kpis"]
    assert (k["n_runs"], k["champion_macro_f1"], k["baseline_macro_f1"]) == (5, pytest.approx(0.7), pytest.approx(0.5))
    assert (k["fewshot_e_unseen_misses"], k["fewshot_e_unseen_n"], k["fewshot_k"]) == (0, 214, 3)
    assert (k["rag_f1_text_only"], k["rag_f1_visual_grounded"]) == (0.024, 0.72)
    assert k["mcnemar_classification_p"] == 8.4e-10
    assert "0/214" in page and "0.024 → 0.720" in page and "8.40e-10" in page
    board = {r["run"]: r for r in data["leaderboard"]}
    assert {r["filter_kind"] for r in board.values()} == {"probe", "stitch", "sanity", "native_vlm"}
    assert board["champ"]["gpu_short"] == "A100" and board["native_lora"]["dtype"] == "fp16"
    assert board["fs_run"]["held_out"] and not board["champ"]["held_out"]
    hw = {(g["gpu_short"], g["dtype"]): g["n_runs"] for g in data["hardware"]}
    assert hw == {("L4", "bf16"): 2, ("A100", "bf16"): 1, ("T4", "fp16"): 2}
    assert "A100</b> bf16" in page and "T4</b> fp16" in page and "L4</b> bf16" in page
    assert [r["run"] for r in data["case_rag"]] == ["champ", "native_lora"]
    assert [u["name"] for u in data["unseen"]] == ["unseen_frozen", "fewshot3"]
    u = data["unseen"][0]
    assert set(u["detectors"]) == {d for d, _ in bd.DETECTORS} and len(u["verdicts"]) == 5
    assert u["calibration"]["test"]["after"]["ece"] == pytest.approx(0.08)
    assert "charts" in data and all("data_uri" not in c for c in data["charts"])  # images live in <img> only


def test_external_asset_detection_and_build_refusal(tmp_path, monkeypatch):
    for bad in ('<script src="https://cdn.example/x.js"></script>', "<link rel=stylesheet href='//cdn.x/a.css'>",
                '<img src= "http://x/y.png">', "<style>a{background:url(https://x/y.png)}</style>",
                '<style>@import "https://x/a.css";</style>', '<iframe src="https://x"></iframe>'):
        assert bd.external_asset_urls(bad), bad
    for ok in ('<img src="data:image/png;base64,AAAA">', '<a data-tip="https is fine as text">', "<p>see //x</p>"):
        assert bd.external_asset_urls(ok) == [], ok
    cmp_path, rag_path, fx_path, unseen, results, charts = dashboard_inputs(tmp_path)
    monkeypatch.setattr(bd, "TEMPLATE", bd.TEMPLATE.replace("</head>", '<script src="https://cdn.x/a.js"></script></head>'))
    with pytest.raises(AssertionError, match="external assets"):
        bd.build_dashboard(cmp_path, rag_path, fx_path, unseen, results, charts, tmp_path / "x.html")


def test_dashboard_inputs_fail_loudly(tmp_path):
    cmp_path, rag_path, fx_path, unseen, results, charts = dashboard_inputs(tmp_path)
    assert bd.gpu_short("NVIDIA A100-SXM4-80GB") == "A100" and bd.gpu_short("Tesla T4") == "T4"
    assert bd.gpu_short("NVIDIA H100") == "NVIDIA H100"
    assert bd.precision_of({"llm": {"dtype": "bfloat16"}, "vision": {"dtype": "float16"}}) == "bf16"
    with pytest.raises(ValueError, match="no environment.gpu"):
        bd.gpu_short(None)
    with pytest.raises(ValueError, match="dtype"):
        bd.precision_of({"probe": {}})
    (charts / bd.CHARTS[2][0]).unlink()
    with pytest.raises(FileNotFoundError, match="is missing"):
        bd.build_dashboard(cmp_path, rag_path, fx_path, unseen, results, charts, tmp_path / "x.html")
    (charts / bd.CHARTS[2][0]).write_bytes(b"not a png")
    with pytest.raises(ValueError, match="not a PNG"):
        bd.chart_entries(charts)
    shutil.rmtree(results / "s3")
    with pytest.raises(FileNotFoundError, match="no manifest for leaderboard run 'native_lora'"):
        bd.leaderboard_rows(json.loads(cmp_path.read_text(encoding="utf-8")), results)
    with pytest.raises(ValueError, match="exactly one few-shot"):
        bd.kpis([{"run": "champ", "macro_f1": 0.1}, {"run": "native_lora", "macro_f1": 0.1}],
                json.loads(fx_path.read_text(encoding="utf-8")), [], [])


def test_dashboard_cli(tmp_path):
    cmp_path, rag_path, fx_path, unseen, results, charts = dashboard_inputs(tmp_path)
    out = tmp_path / "cli.html"
    assert bd.main(["--comparison", str(cmp_path), "--case-rag", str(rag_path), "--forensics", str(fx_path),
                    "--unseen-glob", str(results / "20261207-*" / "**" / "unseen_report.json"),
                    "--results-root", str(results), "--charts-dir", str(charts), "--out", str(out)]) == 0
    assert out.is_file() and b"\r\n" not in out.read_bytes()
