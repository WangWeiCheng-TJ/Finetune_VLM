"""Wave 9: ``scripts/eval_case_rag_suite.py`` (multi-run Case-RAG benchmark) and ``scripts/plot_wave_summary.py``."""
from __future__ import annotations

import copy
import json
import shutil

import pytest
from PIL import Image
from test_native_lora_and_case_rag import _write_probe, native_lora_run  # noqa: F401  (module-scoped stub run)

from scripts import eval_case_rag_suite as suite_mod
from scripts import plot_wave_summary as pws
from src.engine.case_rag import (STATUS_CONFLICT, STATUS_MATCH, STATUS_NORMAL, STATUS_REFUSE, image_level_rows,
                                 run_case_rag)


def res(sid, label, predicted, status, top1=None):
    """One ``case_rag_report.json`` result row with the group ``case_rag._group`` would give it."""
    gt_def, pred_def = not label.endswith("/good"), not predicted.endswith("/good")
    if gt_def:
        group = "missed_defect" if not pred_def else ("correct_defect" if predicted == label else "wrong_defect_type")
    else:
        group = "false_positive" if pred_def else "correct_normal"
    return {"sample_id": sid, "label": label, "predicted_label": predicted, "group": group, "status": status,
            "retrieved_cases": [] if top1 is None else [{"label": top1}]}


# 4 correct defects (3 matched, 1 refused), 4 wrong defect types (3 refused: 2 conflict + 1 low score, 1 matched),
# 2 false positives (1 refused, 1 matched), 1 missed defect, 1 correct normal
RESULTS = [
    res("c1", "w/a", "w/a", STATUS_MATCH, "w/a"), res("c2", "w/a", "w/a", STATUS_MATCH, "w/a"),
    res("c3", "w/b", "w/b", STATUS_MATCH, "w/b"), res("c4", "w/b", "w/b", STATUS_REFUSE),
    res("x1", "w/a", "w/b", STATUS_CONFLICT), res("x2", "w/a", "w/b", STATUS_CONFLICT),
    res("x3", "w/b", "w/a", STATUS_REFUSE), res("x4", "w/b", "w/a", STATUS_MATCH, "w/a"),
    res("f1", "w/good", "w/a", STATUS_REFUSE), res("f2", "w/good", "w/b", STATUS_MATCH, "w/b"),
    res("m1", "w/a", "w/good", STATUS_NORMAL), res("n1", "w/good", "w/good", STATUS_NORMAL),
]


# ---------------------------------------------------------------- refusal metrics (known answers)

def test_refusal_metrics_known_answers():
    m = suite_mod.refusal_metrics(RESULTS)
    assert (m["n_images"], m["n_gated"], m["n_missed_defect"], m["n_correct_normal"]) == (12, 10, 1, 1)
    assert m["n_defect_correct"] == 4 and m["n_defect_correct_match_rate"] == pytest.approx(3 / 4)
    assert m["n_defect_wrong"] == 4 and m["n_defect_wrong_refusal_rate"] == pytest.approx(3 / 4)
    assert m["n_false_positive"] == 2 and m["false_positive_refusal_rate"] == pytest.approx(1 / 2)
    # positives: 4 wrong + 2 FP = 6, refused 4 of them; refusals in total 5 (one correct defect over-refused)
    ref = m["refusal"]
    assert (ref["tp"], ref["fp"], ref["fn"], ref["tn"]) == (4, 1, 2, 3)
    assert ref["precision"] == pytest.approx(4 / 5) and ref["recall"] == pytest.approx(4 / 6)
    assert ref["f1"] == pytest.approx(2 * 0.8 * (4 / 6) / (0.8 + 4 / 6))
    assert m["status_counts"] == {STATUS_MATCH: 5, STATUS_REFUSE: 3, STATUS_CONFLICT: 2, STATUS_NORMAL: 2}
    assert m["unseen"] is None  # closed-set run: no held-out list


def test_unseen_defect_refusal_counts_only_gated_held_out_images():
    held = ["w/a"]  # GT w/a: c1, c2 (matched, correct label), x1, x2 (conflict), m1 (missed)
    u = suite_mod.refusal_metrics(RESULTS, held)["unseen"]
    assert (u["n_unseen_defect"], u["n_unseen_gated"], u["n_unseen_missed"], u["n_unseen_label_correct"]) == (5, 4, 1, 2)
    assert u["n_unseen_defect_refusal_rate"] == pytest.approx(2 / 4)
    assert u["unseen_seen_sop_match_rate"] == 0.0  # the two matches retrieve a w/a case: held out, not a seen SOP
    zero_shot = [res("u1", "w/z", "w/a", STATUS_MATCH, "w/a"), res("u2", "w/z", "w/b", STATUS_REFUSE),
                 res("u3", "w/z", "w/a", STATUS_MATCH, "w/z"), res("u4", "w/z", "w/good", STATUS_NORMAL)]
    u = suite_mod.refusal_metrics(zero_shot, ["w/z"])["unseen"]
    assert (u["n_unseen_gated"], u["n_unseen_missed"], u["n_unseen_label_correct"]) == (3, 1, 0)
    assert u["n_unseen_defect_refusal_rate"] == pytest.approx(1 / 3)
    assert u["unseen_seen_sop_match_rate"] == pytest.approx(1 / 3)  # only u1 retrieves a seen type's case


def test_refusal_metrics_edge_cases_and_contradictions():
    never = suite_mod.refusal_metrics([res("c1", "w/a", "w/a", STATUS_MATCH, "w/a"),
                                       res("x1", "w/a", "w/b", STATUS_MATCH, "w/b")])
    assert never["refusal"]["precision"] is None and never["refusal"]["recall"] == 0.0 and never["refusal"]["f1"] is None
    wrong_only = suite_mod.refusal_metrics([res("c1", "w/a", "w/a", STATUS_REFUSE),
                                            res("x1", "w/a", "w/b", STATUS_MATCH, "w/b")])
    assert wrong_only["refusal"]["precision"] == 0.0 and wrong_only["refusal"]["f1"] == 0.0
    empty = suite_mod.refusal_metrics([res("n1", "w/good", "w/good", STATUS_NORMAL)])
    assert empty["n_defect_correct_match_rate"] is None and empty["refusal"]["recall"] is None
    with pytest.raises(AssertionError, match="contradicts group"):
        suite_mod.refusal_metrics([{**res("c1", "w/a", "w/a", STATUS_MATCH, "w/a"), "status": STATUS_NORMAL}])
    with pytest.raises(AssertionError, match="contradicts"):
        suite_mod.refusal_metrics([{**res("c1", "w/a", "w/a", STATUS_MATCH, "w/a"), "predicted_label": "w/b"}])


# ---------------------------------------------------------------- discovery and held-out lists

def test_discover_runs_needs_predictions_and_manifest(tmp_path):
    for rel in ("s1/run_a/predictions.jsonl", "s1/run_a/run_manifest.json", "s1/run_b/predictions.jsonl",
                "s2/run_c/run_manifest.json", "s2/run_c/predictions.jsonl", "all_21_runs_comparison/x.json",
                "s3/deep/run_d/predictions.jsonl", "s3/deep/run_d/run_manifest.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("{}", encoding="utf-8")
    assert suite_mod.discover_runs(tmp_path) == [tmp_path / "s1" / "run_a", tmp_path / "s2" / "run_c"]


def test_unseen_labels_from_manifest_and_report(tmp_path):
    closed = {"data": {}}
    assert suite_mod.unseen_labels(closed, tmp_path) == []
    m = {"data": {"holdout": {"held_out_defects": ["w/b", "w/a"]}}}
    assert suite_mod.unseen_labels(m, tmp_path) == ["w/a", "w/b"]
    (tmp_path / "unseen_report.json").write_text(json.dumps({"held_out_defects": ["w/a", "w/b"]}), encoding="utf-8")
    assert suite_mod.unseen_labels(m, tmp_path) == ["w/a", "w/b"]
    assert suite_mod.unseen_labels(closed, tmp_path) == ["w/a", "w/b"]  # report alone is enough
    (tmp_path / "unseen_report.json").write_text(json.dumps({"held_out_defects": ["w/c"]}), encoding="utf-8")
    with pytest.raises(AssertionError, match="holds out"):
        suite_mod.unseen_labels(m, tmp_path)


# ---------------------------------------------------------------- the whole suite on a verified stub run

def _suite_tree(native_lora_run, root):
    """``root/<session>/<run>``: one verified run with a GT-reading probe and a held-out list, one failed run."""
    _, src_root, m, _ = native_lora_run
    ok = root / "20990101-000000-w6_ok" / m["run_name"]
    shutil.copytree(src_root / "out", ok)
    rows = image_level_rows(m, [json.loads(x) for x in (ok / "predictions.jsonl").read_text(encoding="utf-8").splitlines()])
    _write_probe(ok, [json.dumps({"sample_id": r["sample_id"], "label": r["label"], "predicted": r["label"]})
                      for r in rows])
    # hold out a defect label the VLM calls a defect at least once, so the unseen rate has gated images
    held = sorted({r["label"] for r in rows
                   if not r["label"].endswith("/good") and not r["predicted_label"].endswith("/good")})[:1]
    (ok / "unseen_report.json").write_text(json.dumps({"held_out_defects": held}), encoding="utf-8")
    bad = root / "20990102-000000-broken" / m["run_name"]
    shutil.copytree(src_root / "out", bad)
    man = copy.deepcopy(json.loads((bad / "run_manifest.json").read_text(encoding="utf-8")))
    man["status"] = "failed"
    (bad / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return ok, bad, rows, held


def test_suite_runs_both_modes_skips_a_failed_run_and_reports(native_lora_run, tmp_path):
    ok, bad, rows, held = _suite_tree(native_lora_run, tmp_path / "results")
    name = native_lora_run[2]["run_name"]
    out = tmp_path / "cmp"
    suite = suite_mod.run_suite(tmp_path / "results", out, required=[name])
    assert suite["counts"] == {"found": 2, "evaluated": 1, "skipped": 1, "visual_grounded": 1}
    assert suite["skipped"][0]["run_dir"] == bad.as_posix() and "verify_manifest" in suite["skipped"][0]["reason"]
    assert suite["params"]["bank_source"] == "eval_loo" and suite["params"]["min_score"] == 0.35
    run = suite["runs"][0]
    assert run["run"] == name and run["held_out_defects"] == held and run["visual_skip_reason"] is None
    rep_dir = out / suite_mod.SUITE_DIR / f"{ok.parent.name}__{ok.name}"
    assert run["report_dir"] == rep_dir.as_posix()
    # the suite's numbers are the refusal metrics of the per-run reports it wrote, through the unchanged case_rag API
    for mode in ("text_only", "visual_grounded"):
        rep = json.loads((rep_dir / mode / "case_rag_report.json").read_text(encoding="utf-8"))
        assert rep["params"]["mode"] == mode and len(rep["results"]) == len(rows)
        assert run[mode] == suite_mod.refusal_metrics(rep["results"], held)
        assert run[mode]["n_images"] == len(rows) and sum(run[mode]["status_counts"].values()) == len(rows)
    plain = run_case_rag(ok, tmp_path / "plain")
    assert plain["status_counts"] == run["text_only"]["status_counts"]
    cmp = json.loads((rep_dir / "case_rag_comparison.json").read_text(encoding="utf-8"))
    assert cmp["n_status_changed"] == run["n_status_changed"]
    vis = run["visual_grounded"]
    if vis["n_defect_wrong"]:  # the probe reads the GT: every wrong defect type is a visual conflict
        assert vis["n_defect_wrong_refusal_rate"] == 1.0
    if vis["n_false_positive"]:
        assert vis["false_positive_refusal_rate"] == 1.0
    assert vis["n_defect_wrong"] + vis["n_false_positive"] >= 1 and vis["refusal"]["recall"] == 1.0
    u = vis["unseen"]
    assert u["n_unseen_defect"] == sum(r["label"] in held for r in rows) and u["n_unseen_gated"] >= 1
    assert u["n_unseen_defect_refusal_rate"] is not None
    on_disk = json.loads((out / "case_rag_suite.json").read_text(encoding="utf-8"))
    assert on_disk["runs"][0]["text_only"] == run["text_only"] and on_disk["suite_git"]["commit"]
    md = (out / "case_rag_suite.md").read_text(encoding="utf-8")
    assert f"`{name}` | text_only" in md and f"`{name}` | visual_grounded" in md
    assert "## 未見瑕疵" in md and bad.as_posix() in md and "拒答F1" in md
    with pytest.raises(FileExistsError):
        suite_mod.run_suite(tmp_path / "results", out, required=[name])


def test_suite_without_probe_runs_text_only_and_fails_on_a_missing_required_run(native_lora_run, tmp_path):
    _, src_root, m, _ = native_lora_run
    run_dir = tmp_path / "results" / "20990101-000000-plain" / m["run_name"]
    shutil.copytree(src_root / "out", run_dir)
    out = tmp_path / "cmp"
    with pytest.raises(AssertionError, match="required runs not evaluated"):
        suite_mod.main(["--results-root", str(tmp_path / "results"), "--out-dir", str(out),
                        "--require", m["run_name"], "no_such_run"])
    suite = json.loads((out / "case_rag_suite.json").read_text(encoding="utf-8"))  # written before failing
    run = suite["runs"][0]
    assert run["visual_grounded"] is None and "probe_predictions" in run["visual_skip_reason"]
    assert run["text_only"]["unseen"] is None and run["held_out_defects"] == []
    assert not (out / suite_mod.SUITE_DIR / f"{run_dir.parent.name}__{run_dir.name}" / "visual_grounded").exists()
    assert "只跑text_only的run" in (out / "case_rag_suite.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- summary charts

def leaderboard_report(skip: str | None = None, dup: str | None = None) -> dict:
    rows = []
    for i, (run, _, family) in enumerate(pws.STITCHED_VS_NATIVE):
        if run == skip:
            continue
        rows.append({"run": run, "n_test": 302, "macro_f1": 0.1 * (i + 1),
                     "anomaly_accuracy": None if family == "probe" else 0.5 + 0.05 * i})
    rows.append({"run": "unrelated_run", "n_test": 302, "macro_f1": 0.9, "anomaly_accuracy": 0.9})
    if dup:
        rows.append(dict(next(r for r in rows if r["run"] == dup)))
    return {"leaderboard": rows}


def unseen_report(name: str, n: int, k_shot=None) -> dict:
    det = {key: {"miss": {"unseen": {"n": n, "count": i, "rate": i / n, "ci": [0.0, min(1.0, (i + 3) / n)]}}}
           for i, (key, _) in enumerate(pws.DETECTORS)}
    return {"run_name": name, "train_k_shot": k_shot, "n_images": {"test_unseen_defect": n}, "detectors": det}


def write_unseen(root, session: str, report: dict):
    p = root / session / report["run_name"] / "unseen_report.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(report), encoding="utf-8")
    return p


def test_stitched_vs_native_rows_keep_the_selection_order_and_fail_loudly():
    rows = pws.stitched_vs_native_rows(leaderboard_report())
    assert [r["run"] for r in rows] == [run for run, _, _ in pws.STITCHED_VS_NATIVE]
    assert rows[0]["macro_f1"] == pytest.approx(0.1) and rows[-1]["anomaly_accuracy"] is None
    assert {r["family"] for r in rows} == {"stitched", "native", "probe"}
    with pytest.raises(ValueError, match="0 leaderboard rows"):
        pws.stitched_vs_native_rows(leaderboard_report(skip="baseline_native_vlm_lora"))
    with pytest.raises(ValueError, match="2 leaderboard rows"):
        pws.stitched_vs_native_rows(leaderboard_report(dup="stitch_dinov2_mlp_qwen__bf16"))


def test_unseen_escape_rows_short_names_and_counts(tmp_path):
    paths = [write_unseen(tmp_path, "20261207-171835-w6_unseen_logical", unseen_report("logical_run", 85)),
             write_unseen(tmp_path, "20261207-155015-w6_unseen_frozen", unseen_report("frozen_run", 256)),
             write_unseen(tmp_path, "20261207-180548-w6_fewshot3", unseen_report("fs_run", 214, 3))]
    rows = pws.unseen_escape_rows(paths)
    assert [r["name"] for r in rows] == ["unseen_frozen", "unseen_logical", "fewshot3"]  # session (time) order
    assert rows[2]["train_k_shot"] == 3 and rows[1]["n_unseen"] == 85
    assert rows[0]["detectors"]["C_knn"] == {"rate": 2 / 256, "count": 2, "ci": [0.0, 5 / 256]}
    assert set(rows[0]["detectors"]) == {k for k, _ in pws.DETECTORS}
    bad = unseen_report("bad_run", 10)
    bad["detectors"]["B_probe"]["miss"]["unseen"]["n"] = 9
    with pytest.raises(AssertionError, match="counts 9 unseen"):
        pws.unseen_escape_rows([write_unseen(tmp_path, "20261208-000000-w6_bad", bad)])
    with pytest.raises(ValueError, match="not <YYYYMMDD-HHMMSS>"):
        pws.short_name(tmp_path / "loose" / "run" / "unseen_report.json")
    with pytest.raises(ValueError, match="at least one"):
        pws.unseen_escape_rows([])


def test_plot_wave_summary_cli_writes_both_charts_at_200_dpi(tmp_path):
    cmp_path = tmp_path / "comparison_report.json"
    cmp_path.write_text(json.dumps(leaderboard_report()), encoding="utf-8")
    for session, name, n, k in (("20261207-155015-w6_unseen_frozen", "a", 256, None),
                                ("20261207-163347-w6_unseen_lora", "b", 256, None),
                                ("20261207-171835-w6_unseen_logical", "c", 85, None),
                                ("20261207-180548-w6_fewshot3", "d", 214, 3)):
        write_unseen(tmp_path / "results", session, unseen_report(name, n, k))
    out = tmp_path / "charts"
    assert pws.main(["--comparison", str(cmp_path), "--unseen-glob",
                     str(tmp_path / "results" / "20261207-*" / "**" / "unseen_report.json"),
                     "--out-dir", str(out)]) == 0
    for fname in ("stitched_vs_native_lora.png", "unseen_escape_summary.png"):
        with Image.open(out / fname) as im:
            assert im.format == "PNG" and im.size[0] > 1000
            assert im.info["dpi"] == pytest.approx((pws.DPI, pws.DPI), abs=0.5)
