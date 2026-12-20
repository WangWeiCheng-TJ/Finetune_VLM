"""scripts/reasoning_dimension_report.py (O2) and scripts/unseen_failure_summary.py (O13) on synthetic run folders.

Everything lives in tmp_path (manifest, predictions, report JSON); no torch model, no dataset, no download. Expected
numbers are worked out by hand in the comments, not taken from the code under test.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts import reasoning_dimension_report as rdr
from scripts import unseen_failure_summary as ufs
from src.utils.manifest import REQUIRED_FIELDS, sha256_file


def write_manifest(run: Path, run_name: str, artifacts: dict, counts: dict, metrics: dict, config: dict) -> None:
    manifest = {name: None for name in REQUIRED_FIELDS}
    manifest.update({"manifest_version": 1, "run_name": run_name, "run_kind": "native_vlm", "status": "completed",
                     "config": config, "config_sha256": "c" * 64, "git": {"commit": "abc123"}, "data": {},
                     "models": {}, "counts": counts, "artifacts": artifacts, "freeze_audit": {}, "metrics": metrics,
                     "overlays": [], "deviations": []})
    (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def artifact(run: Path, name: str) -> dict:
    return {"path": name, "sha256": sha256_file(run / name)}


# ================================================================ O2: reasoning dimension report

KEYWORDS = {"location": ["left", "right", "top"], "morphology": ["crack", "hole"]}
# caption 1: "crack on the left side" (5 tokens) generated verbatim; caption 2: "small hole near the top edge" (6)
# verbatim; caption 3: reference "a crack on the left side", generated "a hole on the left side" (6 tokens each).
CAPTIONS = [("crack on the left side", "crack on the left side"),
            ("small hole near the top edge", "small hole near the top edge"),
            ("a crack on the left side", "a hole on the left side")]
# clipped / total n-grams over the corpus: n=1 16/17, n=2 12/14, n=3 9/11, n=4 6/8; hyp_len == ref_len -> BP 1.
BLEU4 = math.exp((math.log(16 / 17) + math.log(12 / 14) + math.log(9 / 11) + math.log(6 / 8)) / 4)
ROUGE = (1 + 1 + 5 / 6) / 3  # caption 3: LCS 5 of 6 -> P = R = 5/6
# keywords: location ref {left},{top},{left} = 3, generated the same = 3, hits 3 -> 1.0 / 1.0
#           morphology ref crack,hole,crack = 3, generated crack,hole,hole = 3, hits 2 -> 2/3 / 2/3
MCQ_TYPES = ["Anomaly Detection", "Defect Classification", "Defect Localization", "Defect Description"]
# (type, answer, predicted): AD 2/2, DC 1/2, DL 0/2, DD 1/2 -> overall 4/8
MCQ = [("Anomaly Detection", "A", "A"), ("Anomaly Detection", "B", "B"),
       ("Defect Classification", "A", "A"), ("Defect Classification", "B", "C"),
       ("Defect Localization", "A", "B"), ("Defect Localization", "C", "A"),
       ("Defect Description", "D", "D"), ("Defect Description", "A", "B")]


def metrics_block() -> dict:
    return {"eval": {
        "caption": {"bleu4": BLEU4, "rouge_l_f1": ROUGE,
                    "keywords_location": {"recall": 1.0, "precision": 1.0, "n_reference_keywords": 3,
                                          "n_generated_keywords": 3},
                    "keywords_morphology": {"recall": 2 / 3, "precision": 2 / 3, "n_reference_keywords": 3,
                                            "n_generated_keywords": 3}},
        "mcq": {"accuracy": 0.5,
                "accuracy_by_type": {"Anomaly Detection": 1.0, "Defect Classification": 0.5,
                                     "Defect Localization": 0.0, "Defect Description": 0.5},
                "n_by_type": {t: 2 for t in MCQ_TYPES},
                "constant_letter_accuracy_by_type": {t: 0.25 for t in MCQ_TYPES},
                "constant_text_accuracy_by_type": {t: 0.3 for t in MCQ_TYPES}},
        "knn_caption_baseline": {"bleu4": 0.1, "rouge_l_f1": 0.2,
                                 "keywords_location": {"recall": 0.5, "precision": 0.5},
                                 "keywords_morphology": {"recall": None, "precision": None}}}}


def make_o2_run(root: Path, session: str, name: str, *, metrics: dict | None = None) -> Path:
    run = root / session / name
    run.mkdir(parents=True)
    rows = [{"sample_id": f"c{i}", "task": "caption", "reference": r, "generated": g}
            for i, (r, g) in enumerate(CAPTIONS)]
    rows += [{"sample_id": f"m{i}", "task": "mcq", "mcq_type": t, "answer": a, "predicted": p}
             for i, (t, a, p) in enumerate(MCQ)]
    write_jsonl(run / "predictions.jsonl", rows)
    write_manifest(run, name, {"predictions": artifact(run, "predictions.jsonl")},
                   {"eval_caption": {"expected": 3, "actual": 3}, "eval_mcq": {"expected": 8, "actual": 8}},
                   metrics_block() if metrics is None else metrics, {"eval": {"keywords": KEYWORDS}})
    return run


def o2_cfg(root: Path, entries: list[dict]) -> dict:
    return {"results_root": str(root), "out_dir": str(root / "out"), "expected_caption": 3, "expected_mcq": 8,
            "mcq_types": MCQ_TYPES, "runs": entries}


MAIN = {"key": "main", "label": "Main run", "run_name": "run_main", "session": "s1", "required": True}
OPT = {"key": "opt", "label": "Optional run", "run_name": "run_opt", "session": "s2", "required": False}
PROBE = {"key": "probe", "label": "Probe", "source": "probe", "run_name": "run_probe", "session": "s3",
         "required": True}


def test_text_metrics_known_answers():
    assert rdr.words("Crack, ON the LEFT-side 2!") == ["crack", "on", "the", "left", "side", "2"]
    assert rdr.corpus_bleu4(["a b c d"], ["a b c d"]) == pytest.approx(1.0)
    assert rdr.corpus_bleu4(["a b c d"], ["x y z w"]) == 0.0
    assert rdr.corpus_bleu4([c[1] for c in CAPTIONS], [c[0] for c in CAPTIONS]) == pytest.approx(BLEU4)
    assert rdr.rouge_l_f1("a hole on the left side", "a crack on the left side") == pytest.approx(5 / 6)
    assert rdr.rouge_l_f1("", "x") == 0.0 and rdr.rouge_l_f1("x", "y") == 0.0
    with pytest.raises(ValueError):
        rdr.corpus_bleu4([], [])
    kw = rdr.keyword_hits(["crack left"], ["crack right"], ["crack", "left", "right"])
    assert kw == {"recall": 0.5, "precision": 0.5, "n_reference_keywords": 2, "n_generated_keywords": 2}
    assert rdr.keyword_hits(["x"], ["y"], ["crack"])["recall"] is None
    with pytest.raises(ValueError, match="single"):
        rdr.keyword_hits(["x"], ["y"], ["two words"])


def test_mcq_by_type_hand_counted():
    rows = [{"mcq_type": t, "answer": a, "predicted": p} for t, a, p in MCQ]
    got = rdr.mcq_by_type(rows, MCQ_TYPES)
    assert got["accuracy"] == 0.5 and got["n"] == 8
    assert got["accuracy_by_type"] == {"Anomaly Detection": 1.0, "Defect Classification": 0.5,
                                       "Defect Localization": 0.0, "Defect Description": 0.5}
    with pytest.raises(AssertionError, match="mcq types"):
        rdr.mcq_by_type(rows[:6], MCQ_TYPES)  # Defect Description missing


def test_recomputed_metrics_match_the_manifest(tmp_path):
    make_o2_run(tmp_path, "s1", "run_main")
    rep = rdr.run_summary(o2_cfg(tmp_path, [MAIN]))
    assert rep["counts"] == {"runs_configured": 1, "runs_evaluated": 1, "runs_skipped": 0, "runs_not_applicable": 0}
    r = rep["runs"][0]
    assert r["audited_against_manifest"] is True and (r["n_caption"], r["n_mcq"]) == (3, 8)
    assert r["caption"]["bleu4"] == pytest.approx(BLEU4) and r["caption"]["rouge_l_f1"] == pytest.approx(ROUGE)
    assert r["caption"]["keywords_location"]["recall"] == 1.0
    assert r["caption"]["keywords_morphology"]["precision"] == pytest.approx(2 / 3)
    assert r["mcq"]["accuracy"] == 0.5 and r["mcq"]["accuracy_by_type"]["Defect Localization"] == 0.0
    assert r["predictions_sha256"] == sha256_file(tmp_path / "s1" / "run_main" / "predictions.jsonl")
    assert r["git_commit"] == "abc123" and r["session"] == "s1"
    assert r["manifest_reference"]["mcq_constant_letter_accuracy_by_type"]["Anomaly Detection"] == 0.25
    assert r["manifest_reference"]["knn_caption_baseline"]["bleu4"] == 0.1  # copied, not recomputed
    assert not rdr.failed_required(rep)
    json.dumps(rep)


def test_a_number_that_differs_from_the_manifest_skips_the_whole_run(tmp_path):
    bad = metrics_block()
    bad["eval"]["caption"]["bleu4"] += 0.01
    make_o2_run(tmp_path, "s1", "run_main", metrics=bad)
    rep = rdr.run_summary(o2_cfg(tmp_path, [MAIN]))
    assert rep["runs"] == [] and rep["counts"]["runs_skipped"] == 1
    assert "caption.bleu4" in rep["skipped_runs"][0]["reason"] and rdr.failed_required(rep)

    bad2 = metrics_block()
    bad2["eval"]["mcq"]["accuracy_by_type"]["Defect Localization"] = 0.5
    make_o2_run(tmp_path, "s2", "run_opt", metrics=bad2)
    rep2 = rdr.run_summary(o2_cfg(tmp_path, [OPT]))
    assert "mcq.accuracy_by_type[Defect Localization]" in rep2["skipped_runs"][0]["reason"]
    assert not rdr.failed_required(rep2)  # optional


def test_a_manifest_without_eval_metrics_is_skipped_not_crashed(tmp_path):
    make_o2_run(tmp_path, "s1", "run_main", metrics={})
    rep = rdr.run_summary(o2_cfg(tmp_path, [MAIN]))
    assert "metrics.eval" in rep["skipped_runs"][0]["reason"]


def test_tampered_predictions_fail_verify_manifest(tmp_path):
    run = make_o2_run(tmp_path, "s1", "run_main")
    with (run / "predictions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    rep = rdr.run_summary(o2_cfg(tmp_path, [MAIN]))
    assert "verify_manifest" in rep["skipped_runs"][0]["reason"] and "SHA256" in rep["skipped_runs"][0]["reason"]


def test_sample_count_mismatch_with_the_expected_config_skips_the_run(tmp_path):
    make_o2_run(tmp_path, "s1", "run_main")
    cfg = o2_cfg(tmp_path, [MAIN]) | {"expected_caption": 302}
    rep = rdr.run_summary(cfg)
    assert "3 caption rows" in rep["skipped_runs"][0]["reason"]


def test_run_name_mismatch_and_missing_keywords_are_skipped(tmp_path):
    run = make_o2_run(tmp_path, "s1", "run_main")
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    manifest["run_name"] = "someone_else"
    (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert "run_name" in rdr.run_summary(o2_cfg(tmp_path, [MAIN]))["skipped_runs"][0]["reason"]
    manifest["run_name"] = "run_main"
    manifest["config"] = {"eval": {"keywords": {"location": ["left"]}}}
    (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert "keywords" in rdr.run_summary(o2_cfg(tmp_path, [MAIN]))["skipped_runs"][0]["reason"]


def test_optional_and_probe_runs_are_skipped_cleanly(tmp_path, capsys):
    make_o2_run(tmp_path, "s1", "run_main")  # run_opt is absent, the probe has no caption / MCQ output
    cfg = o2_cfg(tmp_path, [MAIN, OPT, PROBE])
    rep = rdr.run_summary(cfg)
    assert [r["key"] for r in rep["runs"]] == ["main"]
    assert [s["key"] for s in rep["skipped_runs"]] == ["opt"] and "not found" in rep["skipped_runs"][0]["reason"]
    assert [s["key"] for s in rep["not_applicable"]] == ["probe"]
    assert not rdr.failed_required(rep)
    md = rdr.report_markdown(rep)
    assert "run `opt` (optional) skipped" in md and "run `probe` not applicable" in md and "None." not in md

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert rdr.main(["--config", str(cfg_path)]) == 0  # optional skip and probe do not fail the exit code
    assert "wrote" in capsys.readouterr().out


def test_a_missing_required_run_makes_main_exit_1_but_still_writes_the_report(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(o2_cfg(tmp_path, [MAIN])), encoding="utf-8")
    assert rdr.main(["--config", str(cfg_path), "--out-dir", str(tmp_path / "o")]) == 1
    rep = json.loads((tmp_path / "o" / "reasoning_report.json").read_text(encoding="utf-8"))
    assert rep["skipped_runs"][0]["required"] is True


def test_main_writes_json_and_markdown(tmp_path):
    make_o2_run(tmp_path, "s1", "run_main")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(o2_cfg(tmp_path, [MAIN])), encoding="utf-8")
    out = tmp_path / "report"
    assert rdr.main(["--config", str(cfg_path), "--results-root", str(tmp_path), "--out-dir", str(out)]) == 0
    md = (out / "reasoning_report.md").read_text(encoding="utf-8")
    assert "Main run (`main`)" in md and "Anomaly Detection (n=2)" in md and "constant letter" in md
    assert "| 0.500 |" in md and "None." in md  # overall MCQ accuracy; no deviations
    rep = json.loads((out / "reasoning_report.json").read_text(encoding="utf-8"))
    assert rep["params"]["mcq_types"] == MCQ_TYPES and rep["runs"][0]["mcq"]["accuracy"] == 0.5


def test_default_config_reuses_the_wave13_run_list():
    assert [e["key"] for e in rdr.DEFAULT_CONFIG["runs"]][:2] == ["native_zero", "native_lora_e5"]
    assert rdr.DEFAULT_CONFIG["runs"] is not rdr.w13.DEFAULT_CONFIG["runs"]  # a deep copy, not an alias


# ================================================================ O13: unseen failure summary

GRID = {"top": ["upper", "top"], "bottom": ["lower", "bottom"], "left": ["left"], "right": ["right"],
        "center": ["center", "middle"]}
B, C = "bottle/contamination", "cable/cut"


def urow(sid, label, cell, vlm, caption, knn="center", caught=True, split="test", unseen=True, **extra):
    return {"split": split, "sample_id": sid, "unseen": unseen, "is_anomalous": unseen, "label": label,
            "gt_cell": list(cell) if cell is not None else None, "vlm_predicted": vlm, "caption": caption,
            "knn_caption": knn, "flags": {"detector": caught}, **extra}


# gold directions: u1 {center}, u2 {top,left}, u3 {center}, u4 {bottom,right}, u5 {center}, u6 {top}
UNSEEN = [urow("u1", B, (1, 1), "bottle/broken", "center"),
          urow("u2", B, (0, 0), "bottle/good", "upper left"),
          urow("u3", B, (1, 1), "bottle/broken", "something odd", caught=False),  # no location words, not caught
          urow("u4", C, (2, 2), "cable/good", "lower right"),
          urow("u5", C, (1, 1), "cable/cut", "center"),
          urow("u6", C, (0, 1), "cable/bent_wire", "bottom")]
NORMAL = {"split": "test", "sample_id": "n1", "unseen": False, "is_anomalous": False, "label": "bottle/good",
          "gt_cell": None, "vlm_predicted": "bottle/good", "caption": "", "knn_caption": "", "flags": {"detector": False}}
VAL = urow("v1", B, (1, 1), "bottle/good", "center", split="val", unseen=False)
# caught = u1 u2 u4 u5 u6 (5). VLM claims: center, upper-left, lower-right, center, bottom-row-only.
#   VLM location hits 4 of 5 (u6 misses: GT row 0), both-axes claims 4; kNN says "center" everywhere: hits u1, u5 = 2.
#   Best constant cell claim over the GT cells (1,1) (0,0) (2,2) (1,1) (0,1): column 1 hits 3 -> 0.6.


def report_json() -> dict:
    return {"n_images": {"test": 7, "test_normal": 1, "test_unseen_defect": 6}, "train_k_shot": None,
            "held_out_defects": [B, C], "unseen_eval": {"grid_words": GRID},
            "explanation": {"caught_by": "detector", "n_images": 5,
                            "vlm_misclassification": {B: {"bottle/broken": 2, "bottle/good": 1},
                                                      C: {"cable/good": 1, "cable/cut": 1, "cable/bent_wire": 1}},
                            "location": {"vlm": {"n_images": 5, "n_with_location": 5, "n_hits": 4, "n_both_axes": 4,
                                                 "hit_rate_all": 0.8},
                                         "knn_captions": {"n_images": 5, "n_with_location": 5, "n_hits": 2,
                                                          "n_both_axes": 5, "hit_rate_all": 0.4},
                                         "constant_floor": {"hit_rate": 0.6, "claim": [None, [1]]}}}}


def make_o13_run(root: Path, session: str, name: str, *, report: dict | None = None, rows: list[dict] | None = None,
                 with_files: bool = True) -> Path:
    run = root / session / name
    run.mkdir(parents=True)
    artifacts = {}
    if with_files:
        (run / "unseen_report.json").write_text(json.dumps(report or report_json()), encoding="utf-8")
        write_jsonl(run / "unseen_predictions.jsonl", rows if rows is not None else [*UNSEEN, NORMAL, VAL])
        artifacts = {"unseen_predictions": artifact(run, "unseen_predictions.jsonl")}
    write_manifest(run, name, artifacts, {}, {}, {})
    return run


def o13_cfg(root: Path, entries: list[dict]) -> dict:
    return {"results_root": str(root), "out_dir": str(root / "out"), "top_k": 3, "runs": entries}


U_REQ = {"key": "frozen", "label": "Frozen", "run_name": "unseen_a", "session": "w1", "required": True}
U_OPT = {"key": "extra", "label": "Extra", "run_name": "unseen_b", "session": "w2", "required": False}


def test_direction_sets_of_cells_and_claims():
    assert ufs.cell_directions((1, 1)) == {"center"}
    assert ufs.cell_directions((0, 0)) == {"top", "left"}
    assert ufs.cell_directions((2, 2)) == {"bottom", "right"}
    assert ufs.cell_directions((0, 1)) == {"top"} and ufs.cell_directions((1, 2)) == {"right"}
    claim = ufs.caption_grid_claim
    assert claim("upper left", GRID) == ([0], [0]) and claim("center", GRID) == ([1], [1])
    assert claim("middle left", GRID) == ([1], [0]) and claim("nothing here", GRID) is None
    assert claim("bottom", GRID) == ([2], None)
    assert ufs.claim_directions(([1], [1])) == {"center"}
    assert ufs.claim_directions(([1], [0])) == {"left"}  # "middle left" names left only
    assert ufs.claim_directions(([0], [1])) == {"top"}  # "upper center" names top only
    assert ufs.claim_directions(([0], [0])) == {"top", "left"} and ufs.claim_directions(None) == frozenset()


def test_constant_center_scores_exactly_zero_on_non_center_f1():
    cells = [(1, 1), (0, 0), (2, 2), (1, 1), (0, 1)]
    gold = [ufs.cell_directions(c) for c in cells]
    sc = ufs.direction_scores([frozenset({"center"})] * 5, gold)
    assert sc["macro_f1_non_center"] == 0.0  # exactly, not approximately
    assert sc["per_direction"]["center"]["f1"] == pytest.approx(4 / 7)  # tp 2, fp 3 -> 2*2 / (4 + 3)
    assert sc["macro_f1_5dir"] == pytest.approx(4 / 35) and sc["macro_f1_5dir"] <= 1 / 5
    for d in ufs.NON_CENTER:
        assert sc["per_direction"][d]["f1"] == 0.0 and sc["per_direction"][d]["n_predicted"] == 0


def test_direction_scores_perfect_and_unsupported_direction_conventions():
    gold = [frozenset({"top"}), frozenset({"left"})]
    perfect = ufs.direction_scores(gold, gold)
    assert perfect["macro_f1_non_center"] == 1.0 and perfect["macro_f1_5dir"] == 1.0
    assert perfect["per_direction"]["bottom"]["f1"] is None  # no gold, no prediction: left out of the macro
    wrong = ufs.direction_scores([frozenset({"bottom"})] * 2, gold)
    assert wrong["per_direction"]["bottom"]["f1"] == 0.0  # predicted but never true counts as 0
    with pytest.raises(AssertionError):
        ufs.direction_scores([], [])


def test_best_constant_non_center_and_five_dir():
    gold = [ufs.cell_directions(c) for c in [(1, 1), (0, 0), (2, 2), (1, 1), (0, 1)]]
    best = ufs.best_constant(gold)
    assert best["macro_f1_non_center"]["claim"] == ["top", "bottom", "left", "right"]  # ties go to the smaller set
    assert best["macro_f1_non_center"]["macro_f1_non_center"] == pytest.approx(11 / 28)
    assert best["macro_f1_5dir"]["claim"] == list(ufs.DIRECTIONS)
    assert best["macro_f1_5dir"]["macro_f1_5dir"] == pytest.approx(3 / 7)


def test_misclassification_counts_and_summary_hand_counted():
    assert ufs.misclassification_counts(UNSEEN) == {B: {"bottle/broken": 2, "bottle/good": 1},
                                                    C: {"cable/good": 1, "cable/cut": 1, "cable/bent_wire": 1}}
    m = ufs.misclassification_summary(UNSEEN, top_k=2)
    assert m["n_unseen_test"] == 6 and list(m["types"]) == [B, C]
    b = m["types"][B]
    assert b["n"] == 3 and b["top1_label"] == "bottle/broken" and b["top1_share"] == pytest.approx(2 / 3)
    assert [t["label"] for t in b["top"]] == ["bottle/broken", "bottle/good"]
    assert b["n_called_good"] == 1 and b["share_called_good"] == pytest.approx(1 / 3) and b["n_exact"] == 0
    c = m["types"][C]
    assert c["n_called_good"] == 1 and c["n_exact"] == 1 and len(c["top"]) == 2  # top_k cuts the 3 labels to 2
    assert c["n_distinct_labels"] == 3 and c["top"][0]["label"] == "cable/bent_wire"  # 1-1-1 tie: alphabetical
    assert m["share_called_good"] == pytest.approx(2 / 6) and m["share_exact"] == pytest.approx(1 / 6)
    assert m["top_pairs"][0] == {"unseen": B, "predicted": "bottle/broken", "count": 2, "share_of_type": 2 / 3}


def test_probe_prediction_is_reported_when_present():
    rows = [dict(r, probe_predicted="bottle/good" if r["label"] == B else None) for r in UNSEEN]
    m = ufs.misclassification_summary(rows, 3)
    assert m["types"][B]["probe_top1_label"] == "bottle/good" and m["types"][C]["probe_top1_label"] is None


def test_location_block_on_the_caught_population():
    caught = [r for r in UNSEEN if r["flags"]["detector"]]
    blk = ufs.location_block(caught, GRID)
    assert blk["n_images"] == 5 and blk["gt_direction_counts"] == {"top": 2, "bottom": 1, "left": 1, "right": 1,
                                                                  "center": 2}
    assert blk["old_metric_best_constant_cell_claim"] == {"hit_rate": 0.6, "claim": [None, [1]]}
    vlm, knn, ctr = (blk["methods"][k] for k in ("vlm", "knn_captions", "constant_center"))
    # VLM: top F1 2/3 (u6 missed), bottom 2/3 (u6 wrongly "bottom"), left / right / center 1 -> 13/15 and 5/6
    assert vlm["macro_f1_5dir"] == pytest.approx(13 / 15) and vlm["macro_f1_non_center"] == pytest.approx(5 / 6)
    assert vlm["cell_hit_rate"] == pytest.approx(4 / 5) and vlm["n_with_location"] == 5
    # an always-"center" caption: old cell hit rate 2/5 looks fine, non-center F1 is exactly 0
    for m in (knn, ctr):
        assert m["macro_f1_non_center"] == 0.0 and m["macro_f1_5dir"] == pytest.approx(4 / 35)
        assert m["cell_hit_rate"] == pytest.approx(2 / 5)
    assert ctr["claim"] == ["center"]
    assert blk["beats_best_constant"] == {"vlm": {"macro_f1_5dir": True, "macro_f1_non_center": True},
                                          "knn_captions": {"macro_f1_5dir": False, "macro_f1_non_center": False}}
    assert ufs.location_block([], GRID) == {"n_images": 0, "methods": None}


def test_a_caption_without_location_words_predicts_nothing():
    rows = [urow("a", B, (0, 0), "x", "a scratch", knn="no idea")]
    blk = ufs.location_block(rows, GRID)
    assert blk["methods"]["vlm"]["n_with_location"] == 0 and blk["methods"]["vlm"]["macro_f1_non_center"] == 0.0
    assert blk["methods"]["vlm"]["cell_hit_rate"] == 0.0


def test_run_summary_recomputes_and_matches_the_unseen_report(tmp_path):
    make_o13_run(tmp_path, "w1", "unseen_a")
    rep = ufs.run_summary(o13_cfg(tmp_path, [U_REQ]))
    assert rep["counts"] == {"runs_configured": 1, "runs_evaluated": 1, "runs_skipped": 0}
    r = rep["runs"][0]
    assert r["audited_against_report"] is True and r["caught_by"] == "detector" and r["n_held_out_types"] == 2
    assert r["misclassification"]["n_unseen_test"] == 6
    assert r["location"]["caught"]["n_images"] == 5 and r["location"]["all_unseen"]["n_images"] == 6
    caught = r["location"]["caught"]["methods"]
    assert caught["constant_center"]["macro_f1_non_center"] == 0.0
    assert caught["vlm"]["macro_f1_non_center"] == pytest.approx(5 / 6)
    assert r["location"]["all_unseen"]["methods"]["constant_center"]["macro_f1_non_center"] == 0.0
    assert r["predictions_sha256"] == sha256_file(tmp_path / "w1" / "unseen_a" / "unseen_predictions.jsonl")
    assert not ufs.failed_required(rep)
    json.dumps(rep)


def test_report_mismatches_skip_the_run(tmp_path):
    cases = {"misclassification": lambda r: r["explanation"]["vlm_misclassification"][B].update({"bottle/good": 2}),
             "unseen test defects": lambda r: r["n_images"].update(test_unseen_defect=5),
             "caught": lambda r: r["explanation"].update(n_images=4),
             "location.vlm.n_hits": lambda r: r["explanation"]["location"]["vlm"].update(n_hits=3),
             "constant_floor": lambda r: r["explanation"]["location"]["constant_floor"].update(hit_rate=0.8)}
    for i, (needle, edit) in enumerate(cases.items()):
        report = report_json()
        edit(report)
        make_o13_run(tmp_path, f"w{i}", "unseen_a", report=report)
        rep = ufs.run_summary(o13_cfg(tmp_path, [{**U_REQ, "session": f"w{i}"}]))
        assert rep["runs"] == [] and needle in rep["skipped_runs"][0]["reason"], needle
        assert ufs.failed_required(rep)


def test_missing_files_tampered_predictions_and_bad_rows_skip_the_run(tmp_path):
    make_o13_run(tmp_path, "w1", "unseen_a", with_files=False)
    assert "unseen_report.json not found" in ufs.run_summary(o13_cfg(tmp_path, [U_REQ]))["skipped_runs"][0]["reason"]

    run = make_o13_run(tmp_path, "w2", "unseen_b")
    with (run / "unseen_predictions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(UNSEEN[0]) + "\n")
    reason = ufs.run_summary(o13_cfg(tmp_path, [U_OPT]))["skipped_runs"][0]["reason"]
    assert "verify_manifest" in reason and "SHA256" in reason

    no_cell = [dict(UNSEEN[0], gt_cell=None), *UNSEEN[1:], NORMAL, VAL]
    make_o13_run(tmp_path, "w3", "unseen_c", rows=no_cell)
    entry = {**U_OPT, "run_name": "unseen_c", "session": "w3"}
    assert "gt_cell" in ufs.run_summary(o13_cfg(tmp_path, [entry]))["skipped_runs"][0]["reason"]

    dup = [*UNSEEN, UNSEEN[0], NORMAL]
    make_o13_run(tmp_path, "w4", "unseen_d", rows=dup)
    entry = {**U_OPT, "run_name": "unseen_d", "session": "w4"}
    assert "duplicate" in ufs.run_summary(o13_cfg(tmp_path, [entry]))["skipped_runs"][0]["reason"]


def test_main_exit_codes_and_outputs(tmp_path, capsys):
    make_o13_run(tmp_path, "w1", "unseen_a")
    out = tmp_path / "res"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(o13_cfg(tmp_path, [U_REQ, U_OPT])), encoding="utf-8")
    assert ufs.main(["--config", str(cfg_path), "--out-dir", str(out)]) == 0  # the optional run is absent
    rep = json.loads((out / "unseen_failure_summary.json").read_text(encoding="utf-8"))
    assert rep["counts"]["runs_skipped"] == 1 and rep["skipped_runs"][0]["key"] == "extra"
    assert rep["params"]["directions"] == list(ufs.DIRECTIONS)
    md = (out / "unseen_failure_summary.md").read_text(encoding="utf-8")
    assert "Which label the VLM gives each unseen type" in md and "constant `center`" in md
    assert "run `extra` (optional) skipped" in md and "`bottle/contamination` -> `bottle/broken` 2 (67%)" in md
    assert "wrote" in capsys.readouterr().out

    cfg_path.write_text(json.dumps(o13_cfg(tmp_path, [{**U_REQ, "session": "nowhere"}])), encoding="utf-8")
    assert ufs.main(["--config", str(cfg_path), "--out-dir", str(tmp_path / "res2")]) == 1


def test_default_config_lists_the_four_required_wave6_runs():
    keys = [e["key"] for e in ufs.DEFAULT_CONFIG["runs"]]
    assert keys == ["frozen", "lora", "logical", "fewshot3"]
    assert all(e["required"] for e in ufs.DEFAULT_CONFIG["runs"])
