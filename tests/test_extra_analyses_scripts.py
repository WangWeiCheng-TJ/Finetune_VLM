"""scripts/defect_presence_prf.py and scripts/per_object_breakdown.py on a synthetic MMAD fixture.

Everything is built in tmp_path (a tiny mmad.json, predictions.jsonl and run_manifest.json); no dataset, no model,
no torch is needed. The fixture holds 14 images (bottle / cable / toothbrush) whose confusion counts are worked out by
hand in the comments of IMAGES and AD_FLIPPED, so every expected number below is a known answer, not a re-run of the
code under test. ``classify_options`` of the scripts is a copy; ``TestClassifyOptionsConsistency`` pins it to
``src/data/defect_dataset.py`` (AST extraction, so torch is not imported) and, when importable, to the real import.
"""
from __future__ import annotations

import __future__

import ast
import hashlib
import json
import random
import string
import sys
from pathlib import Path

import pytest

from scripts import defect_presence_prf as prf
from scripts import per_object_breakdown as pob

REPO = Path(__file__).resolve().parents[1]
SUBSET = "DS-MVTec"
SEED = 3
CATEGORIES = ["bottle", "cable", "toothbrush"]

# (category, ground-truth defect, defect the classify answer picks). Image number n = index + 1.
#   defective images (9): 1 2 3 4 | 8 9 | 11 12 14   normal images (5): 5 6 7 | 10 | 13
#   binary detection: TP = 1 3 4 8 9 11 14 (7), FN = 2 12 (2), FP = 6 (1), TN = 5 7 10 13 (4)
#   exact label right on defective images: 1 4 | 8 9 | 11 14
IMAGES = [
    ("bottle", "broken", "broken"),                   # 1
    ("bottle", "broken", "good"),                     # 2
    ("bottle", "contamination", "broken"),            # 3
    ("bottle", "contamination", "contamination"),     # 4
    ("bottle", "good", "good"),                       # 5
    ("bottle", "good", "broken"),                     # 6
    ("bottle", "good", "good"),                       # 7
    ("toothbrush", "defective", "defective"),         # 8
    ("toothbrush", "defective", "defective"),         # 9
    ("toothbrush", "good", "good"),                   # 10
    ("cable", "bent_wire", "bent_wire"),              # 11
    ("cable", "cut", "good"),                         # 12
    ("cable", "good", "good"),                        # 13
    ("cable", "cut", "cut"),                          # 14
]
# Anomaly Detection MCQ: the model answers the truth except on these images (0-based index): 2 and 9 are defective
# answered "No" (FN), 6 and 10 are normal answered "Yes" (FP). MCQ: TP 7, FN 2, FP 2, TN 3.
AD_FLIPPED = {1, 8, 5, 9}
# Toothbrush with every classify answer wrong, to show that type_acc does not look at it.
TOOTHBRUSH_WRONG = [(c, g, {"defective": "good", "good": "defective"}[g] if c == "toothbrush" else p)
                    for c, g, p in IMAGES]


def rid_of(n: int, category: str, defect: str) -> str:
    return f"{SUBSET}/{category}/image/{defect}/{n:03d}.png"


def build_mmad() -> dict:
    mmad = {}
    for n, (cat, gt, _) in enumerate(IMAGES, 1):
        options = {"A": "Yes.", "B": "No."} if n % 2 else {"A": "No.", "B": "Yes."}  # letter order alternates
        truth = "Yes." if gt != "good" else "No."
        conv = [{"type": "Anomaly Detection", "Options": options,
                 "Answer": next(k for k, v in options.items() if v == truth)}]
        if gt != "good":
            conv.append({"type": "Defect Classification", "Options": {"A": gt, "B": "other_x", "C": "other_y"},
                         "Answer": "A"})
        mmad[rid_of(n, cat, gt)] = {"conversation": conv}
    mmad["MVTec-AD/bottle/image/decoy_subset/001.png"] = {"conversation": []}  # other subset: not in the label space
    mmad[f"{SUBSET}/screw/image/decoy_category/001.png"] = {"conversation": []}  # category the run does not use
    return mmad


def build_rows(mmad: dict, space: dict, images=IMAGES, seed: int = SEED, options_fn=None) -> list[dict]:
    options_fn = options_fn or prf.classify_options
    rows = []
    for idx, (cat, gt, pred) in enumerate(images):
        rid = rid_of(idx + 1, cat, gt)
        label = f"{cat}/{gt}"
        rows.append({"sample_id": f"{rid}::caption", "task": "caption", "label": label, "mcq_type": None,
                     "reference": "r", "generated": "g"})
        letter = {v: k for k, v in options_fn(rid, cat, space, seed).items()}
        rows.append({"sample_id": f"{rid}::classify", "task": "classify", "label": label, "mcq_type": None,
                     "answer": letter[gt], "predicted": letter[pred], "letter_logprobs": {}})
        q = mmad[rid]["conversation"][0]
        yes = next(k for k, v in q["Options"].items() if v == "Yes.")
        no = next(k for k, v in q["Options"].items() if v == "No.")
        pred_yes = (gt != "good") != (idx in AD_FLIPPED)
        rows.append({"sample_id": f"{rid}::mcq0", "task": "mcq", "label": label, "mcq_type": "Anomaly Detection",
                     "answer": q["Answer"], "predicted": yes if pred_yes else no, "letter_logprobs": {}})
        if gt != "good":  # Defect Classification: right exactly when the classify answer is right
            rows.append({"sample_id": f"{rid}::mcq1", "task": "mcq", "label": label,
                         "mcq_type": "Defect Classification", "answer": "A",
                         "predicted": "A" if pred == gt else "B", "letter_logprobs": {}})
    return rows


def write_run(root: Path, name: str, rows: list[dict] | None, *, annotation_sha256, seed: int = SEED,
              n_classify: int | None = None) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    if rows is not None:
        (run_dir / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    n_cls = sum(r["task"] == "classify" for r in rows or [])
    n_mcq = sum(r["task"] == "mcq" for r in rows or [])
    manifest = {"run_name": name, "git": {"commit": "abc123"},
                "config": {"data": {"subset": SUBSET, "categories": CATEGORIES,
                                    "annotation_sha256": annotation_sha256},
                           "split": {"seed": seed}},
                "counts": {"eval_classify": {"expected": n_cls, "actual": n_classify if n_classify is not None else n_cls},
                           "eval_mcq": {"expected": n_mcq, "actual": n_mcq}}}
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


@pytest.fixture
def mmad() -> dict:
    return build_mmad()


@pytest.fixture
def space(mmad) -> dict:
    return prf.label_space(mmad, SUBSET, CATEGORIES)


@pytest.fixture
def rows(mmad, space) -> list[dict]:
    return build_rows(mmad, space)


@pytest.fixture
def mmad_file(tmp_path, mmad) -> Path:
    path = tmp_path / "mmad.json"
    path.write_text(json.dumps(mmad), encoding="utf-8")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _no_git(*args, **kwargs):
    raise FileNotFoundError("git is not used in the tests")


def run_prf(monkeypatch, mmad_file: Path, out: Path, *run_dirs: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["defect_presence_prf.py", "--mmad-json", str(mmad_file), "--out", str(out),
                                      *map(str, run_dirs)])
    monkeypatch.setattr(prf.subprocess, "run", _no_git)
    prf.main()


def run_pob(monkeypatch, mmad_file: Path, out: Path, *run_dirs: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["per_object_breakdown.py", "--mmad-json", str(mmad_file), "--out", str(out),
                                      *map(str, run_dirs)])
    monkeypatch.setattr(pob.subprocess, "run", _no_git)
    pob.main()


# ================================================================ defect_presence_prf

def test_label_space_filters_subset_and_category(space):
    assert space == {"bottle": ["broken", "contamination", "good"], "cable": ["bent_wire", "cut", "good"],
                     "toothbrush": ["defective", "good"]}


def test_sha256_file_known_answer(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert prf.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_scores_known_answer_from_hand_counted_lists():
    y = [True, True, True, False, False]
    yh = [True, True, False, False, True]  # tp 2, fn 1, fp 1, tn 1
    s = prf.scores(y, yh)
    assert s["confusion"] == {"tp": 2, "fn": 1, "fp": 1, "tn": 1}
    assert (s["n"], s["n_defective"], s["n_normal"]) == (5, 3, 2)
    assert s["defective"] == {"precision": pytest.approx(2 / 3), "recall": pytest.approx(2 / 3),
                              "f1": pytest.approx(2 / 3)}
    assert s["normal"] == {"precision": pytest.approx(1 / 2), "recall": pytest.approx(1 / 2),
                           "f1": pytest.approx(1 / 2)}
    assert s["accuracy"] == pytest.approx(3 / 5)
    assert s["macro_f1"] == pytest.approx(7 / 12)
    assert s["balanced_accuracy"] == pytest.approx(7 / 12)
    assert s["majority_accuracy"] == pytest.approx(3 / 5)


def test_scores_marks_undefined_precision_and_recall_as_none():
    never_predicts_defective = prf.scores([True, False], [False, False])
    assert never_predicts_defective["defective"]["precision"] is None
    assert never_predicts_defective["defective"]["recall"] == 0.0
    assert never_predicts_defective["defective"]["f1"] == 0.0
    no_defective_in_gold = prf.scores([False, False], [False, False])
    assert no_defective_in_gold["defective"]["recall"] is None and no_defective_in_gold["n_defective"] == 0


def test_binary_pairs_known_answer(rows, space):
    y, yh = prf.binary_pairs(rows, space, SEED)
    assert len(y) == 14 and sum(y) == 9
    s = prf.scores(y, yh)
    assert s["confusion"] == {"tp": 7, "fn": 2, "fp": 1, "tn": 4}
    assert s["defective"]["precision"] == pytest.approx(7 / 8)
    assert s["defective"]["recall"] == pytest.approx(7 / 9)
    assert s["defective"]["f1"] == pytest.approx(14 / 17)
    assert s["normal"]["precision"] == pytest.approx(4 / 6)
    assert s["normal"]["recall"] == pytest.approx(4 / 5)
    assert s["normal"]["f1"] == pytest.approx(8 / 11)
    assert s["balanced_accuracy"] == pytest.approx(71 / 90)
    assert s["macro_f1"] == pytest.approx((14 / 17 + 8 / 11) / 2)
    assert s["accuracy"] == pytest.approx(11 / 14)
    assert s["majority_accuracy"] == pytest.approx(9 / 14)


def test_mcq_pairs_known_answer_with_alternating_option_order(rows, mmad):
    y, yh = prf.mcq_pairs(rows, mmad)
    assert len(y) == 14  # one Anomaly Detection question per image; Defect Classification and captions are skipped
    s = prf.scores(y, yh)
    assert s["confusion"] == {"tp": 7, "fn": 2, "fp": 2, "tn": 3}
    assert s["defective"]["precision"] == pytest.approx(7 / 9)
    assert s["defective"]["recall"] == pytest.approx(7 / 9)
    assert s["normal"]["precision"] == pytest.approx(3 / 5)
    assert s["normal"]["recall"] == pytest.approx(3 / 5)
    assert s["balanced_accuracy"] == pytest.approx(31 / 45)
    assert s["macro_f1"] == pytest.approx(31 / 45)
    assert s["accuracy"] == pytest.approx(10 / 14)


def test_mcq_pairs_maps_letters_through_option_text_not_position():
    rid = rid_of(1, "bottle", "broken")
    mmad = {rid: {"conversation": [{"type": "Anomaly Detection", "Options": {"A": "No", "B": " Yes. "},
                                    "Answer": "B"}]}}
    row = {"sample_id": f"{rid}::mcq0", "task": "mcq", "label": "bottle/broken", "mcq_type": "Anomaly Detection",
           "answer": "B", "predicted": "A"}
    assert prf.mcq_pairs([row], mmad) == ([True], [False])  # gold "B" = yes, predicted "A" = no


def test_mcq_pairs_fail_fast_on_inconsistent_inputs(rows, mmad):
    first = next(r for r in rows if r["task"] == "mcq" and r["mcq_type"] == "Anomaly Detection")
    other = "B" if first["answer"] == "A" else "A"
    with pytest.raises(AssertionError):  # recorded answer differs from mmad.json
        prf.mcq_pairs([dict(first, answer=other)], mmad)
    rid = first["sample_id"].split("::mcq")[0]
    bad = {**mmad, rid: {"conversation": [{"type": "Anomaly Detection", "Options": {"A": "Maybe", "B": "No"},
                                           "Answer": first["answer"]}]}}
    with pytest.raises(AssertionError):  # options are not Yes / No
        prf.mcq_pairs([first], bad)
    with pytest.raises(AssertionError):  # gold Yes, but the row's label says normal
        prf.mcq_pairs([dict(first, label="bottle/good")], mmad)


def test_binary_pairs_fail_fast_when_the_rebuilt_options_contradict_the_answer(rows, space):
    first = next(r for r in rows if r["task"] == "classify")
    wrong = next(k for k in "ABC" if k != first["answer"])
    with pytest.raises(AssertionError, match="option rebuild mismatch"):
        prf.binary_pairs([dict(first, answer=wrong)], space, SEED)


def test_prf_main_writes_the_report(tmp_path, monkeypatch, capsys, rows, mmad_file):
    run_dir = write_run(tmp_path / "runs", "run_a", rows, annotation_sha256=_sha(mmad_file))
    out = tmp_path / "out" / "prf.json"
    run_prf(monkeypatch, mmad_file, out, run_dir)
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["mmad_json_sha256"] == _sha(mmad_file) and rep["git_commit"] is None
    r = rep["runs"][run_dir.as_posix()]
    assert (r["run_name"], r["run_git_commit"], r["classify_seed"]) == ("run_a", "abc123", SEED)
    assert r["predictions_sha256"] == _sha(run_dir / "predictions.jsonl")
    assert r["binary"]["confusion"] == {"tp": 7, "fn": 2, "fp": 1, "tn": 4}
    assert r["binary"]["balanced_accuracy"] == pytest.approx(71 / 90)
    assert r["mcq"]["confusion"] == {"tp": 7, "fn": 2, "fp": 2, "tn": 3}
    assert r["mcq"]["balanced_accuracy"] == pytest.approx(31 / 45)
    printed = capsys.readouterr().out
    assert "run_a" in printed and "binary" in printed and "mcq" in printed and "wrote" in printed


@pytest.mark.parametrize("annotation_sha256", [None, "match"])
def test_prf_main_accepts_absent_or_matching_sha256(tmp_path, monkeypatch, rows, mmad_file, annotation_sha256):
    sha = _sha(mmad_file) if annotation_sha256 == "match" else None
    run_dir = write_run(tmp_path / "runs", "run_a", rows, annotation_sha256=sha)
    out = tmp_path / "prf.json"
    run_prf(monkeypatch, mmad_file, out, run_dir)
    assert out.is_file()


def test_prf_main_sha256_mismatch_fails_fast_before_reading_predictions(tmp_path, monkeypatch, mmad_file):
    # No predictions.jsonl exists: reaching it would raise FileNotFoundError instead of the AssertionError.
    run_dir = write_run(tmp_path / "runs", "stale", None, annotation_sha256="0" * 64)
    out = tmp_path / "prf.json"
    with pytest.raises(AssertionError, match="sha256"):
        run_prf(monkeypatch, mmad_file, out, run_dir)
    assert not out.exists()


def test_prf_main_writes_nothing_when_the_second_run_has_a_stale_mmad(tmp_path, monkeypatch, rows, mmad_file):
    good = write_run(tmp_path / "runs", "good", rows, annotation_sha256=_sha(mmad_file))
    stale = write_run(tmp_path / "runs", "stale", rows, annotation_sha256="f" * 64)
    out = tmp_path / "prf.json"
    with pytest.raises(AssertionError, match="sha256"):
        run_prf(monkeypatch, mmad_file, out, good, stale)
    assert not out.exists()


def test_prf_main_fails_when_the_classify_count_disagrees_with_the_manifest(tmp_path, monkeypatch, rows, mmad_file):
    run_dir = write_run(tmp_path / "runs", "short", rows, annotation_sha256=_sha(mmad_file), n_classify=15)
    with pytest.raises(AssertionError, match="manifest"):
        run_prf(monkeypatch, mmad_file, tmp_path / "prf.json", run_dir)


# ================================================================ per_object_breakdown

def test_detection_known_answer_and_empty_classes():
    d = pob.detection([(True, True), (True, False), (False, False), (False, False), (False, True)])
    assert (d["n_defective"], d["n_normal"]) == (2, 3)
    assert d["defective_recall"] == pytest.approx(1 / 2) and d["normal_recall"] == pytest.approx(2 / 3)
    assert d["balanced_accuracy"] == pytest.approx(7 / 12)
    empty = pob.detection([])
    assert empty["defective_recall"] is None and empty["normal_recall"] is None
    assert empty["balanced_accuracy"] is None
    only_defective = pob.detection([(True, True)])
    assert only_defective["defective_recall"] == 1.0 and only_defective["balanced_accuracy"] is None


def test_fmt_and_ratio():
    assert pob.fmt(None) == "—" and pob.fmt(0.5) == "0.50"
    assert pob.ratio(1, 4) == 0.25 and pob.ratio(1, 0) is None


def test_breakdown_known_answers_per_object(rows, mmad, space):
    per = pob.breakdown(rows, mmad, space, SEED)
    assert list(per) == ["bottle", "cable", "toothbrush"]
    assert [per[o]["n_defect_types"] for o in per] == [2, 2, 1]  # toothbrush: its only defect type is "defective"

    b = per["bottle"]
    assert (b["detection_binary"]["n_defective"], b["detection_binary"]["n_normal"]) == (4, 3)
    assert b["detection_binary"]["defective_recall"] == pytest.approx(3 / 4)
    assert b["detection_binary"]["normal_recall"] == pytest.approx(2 / 3)
    assert b["detection_binary"]["balanced_accuracy"] == pytest.approx(17 / 24)
    assert b["detection_mcq"]["balanced_accuracy"] == pytest.approx(17 / 24)  # 2 and 6 flipped: same counts here
    assert b["identification"] == {"type_acc": pytest.approx(2 / 4), "n_defective": 4,
                                   "mcq_cls_acc": pytest.approx(2 / 4), "n_mcq_cls": 4}

    c = per["cable"]
    assert c["detection_binary"]["balanced_accuracy"] == pytest.approx(5 / 6)  # recall 2/3, normal recall 1
    assert c["detection_mcq"]["balanced_accuracy"] == pytest.approx(1.0)  # no MCQ error on cable
    assert c["identification"]["type_acc"] == pytest.approx(2 / 3) and c["identification"]["n_defective"] == 3

    t = per["toothbrush"]
    assert t["detection_binary"]["balanced_accuracy"] == pytest.approx(1.0)
    assert t["detection_mcq"]["defective_recall"] == pytest.approx(1 / 2)  # image 9 answered "No"
    assert t["detection_mcq"]["normal_recall"] == pytest.approx(0.0)  # image 10 answered "Yes"
    assert t["detection_mcq"]["balanced_accuracy"] == pytest.approx(1 / 4)
    assert t["identification"]["type_acc"] == pytest.approx(1.0) and t["identification"]["n_defective"] == 2


def test_class_average_excludes_the_single_type_toothbrush_from_type_acc(rows, mmad, space):
    ca = pob.class_average(pob.breakdown(rows, mmad, space, SEED))
    assert ca["n_objects"] == 3 and ca["n_objects_type_acc"] == 2
    assert ca["type_acc"] == pytest.approx((1 / 2 + 2 / 3) / 2)  # bottle, cable; toothbrush (1.0) is not in it
    assert ca["type_acc_pooled"] == pytest.approx(4 / 7) and ca["n_defective_type_acc_pooled"] == 7
    assert ca["det_binary_bal"] == pytest.approx((17 / 24 + 5 / 6 + 1) / 3)
    assert ca["det_mcq_bal"] == pytest.approx((17 / 24 + 1 + 1 / 4) / 3)
    assert ca["mcq_cls_acc"] == pytest.approx((1 / 2 + 2 / 3 + 1) / 3)  # all objects count here


def test_type_acc_ignores_every_toothbrush_answer_but_detection_does_not(mmad, space, rows):
    wrong_rows = build_rows(mmad, space, images=TOOTHBRUSH_WRONG)
    base = pob.class_average(pob.breakdown(rows, mmad, space, SEED))
    wrong_per = pob.breakdown(wrong_rows, mmad, space, SEED)
    wrong = pob.class_average(wrong_per)
    assert wrong_per["toothbrush"]["identification"]["type_acc"] == 0.0  # per object it is reported ...
    assert wrong["type_acc"] == pytest.approx(base["type_acc"])  # ... but never enters the averages
    assert wrong["type_acc_pooled"] == pytest.approx(base["type_acc_pooled"])
    assert wrong["n_defective_type_acc_pooled"] == base["n_defective_type_acc_pooled"] == 7
    assert wrong["det_binary_bal"] < base["det_binary_bal"]  # detection counts toothbrush


def test_breakdown_fail_fast_on_inconsistent_rows(rows, mmad, space):
    cls = next(r for r in rows if r["task"] == "classify")
    wrong_letter = next(k for k in "ABC" if k != cls["answer"])
    with pytest.raises(AssertionError, match="option rebuild mismatch"):
        pob.breakdown([dict(cls, answer=wrong_letter)], mmad, space, SEED)
    ad = next(r for r in rows if r["task"] == "mcq" and r["mcq_type"] == "Anomaly Detection")
    with pytest.raises(AssertionError):  # recorded MCQ answer differs from mmad.json
        pob.breakdown([dict(ad, answer="B" if ad["answer"] == "A" else "A")], mmad, space, SEED)
    with pytest.raises(AssertionError):  # mcq_type differs from mmad.json
        pob.breakdown([dict(ad, mcq_type="Defect Classification")], mmad, space, SEED)
    with pytest.raises(AssertionError):  # gold "Yes" on an image whose label says normal
        pob.breakdown([dict(ad, label="bottle/good")], mmad, space, SEED)


def test_pob_main_writes_the_report_and_the_table(tmp_path, monkeypatch, capsys, rows, mmad_file):
    run_dir = write_run(tmp_path / "runs", "run_a", rows, annotation_sha256=_sha(mmad_file))
    out = tmp_path / "out" / "per_object.json"
    run_pob(monkeypatch, mmad_file, out, run_dir)
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["mmad_json_sha256"] == _sha(mmad_file)
    r = rep["runs"][run_dir.as_posix()]
    assert (r["run_name"], r["run_git_commit"], r["classify_seed"]) == ("run_a", "abc123", SEED)
    assert r["predictions_sha256"] == _sha(run_dir / "predictions.jsonl")
    assert set(r["per_object"]) == set(CATEGORIES)
    assert r["class_average"]["type_acc"] == pytest.approx(7 / 12)
    assert r["class_average"]["n_objects_type_acc"] == 2
    printed = capsys.readouterr().out
    assert "| **class avg** |" in printed and "0.58 (2 obj)" in printed and "| toothbrush | 1 |" in printed


def test_pob_main_sha256_mismatch_fails_fast_before_reading_predictions(tmp_path, monkeypatch, mmad_file):
    run_dir = write_run(tmp_path / "runs", "stale", None, annotation_sha256="0" * 64)
    out = tmp_path / "per_object.json"
    with pytest.raises(AssertionError, match="sha256"):
        run_pob(monkeypatch, mmad_file, out, run_dir)
    assert not out.exists()


def test_pob_main_accepts_absent_sha256(tmp_path, monkeypatch, rows, mmad_file):
    run_dir = write_run(tmp_path / "runs", "run_a", rows, annotation_sha256=None)
    out = tmp_path / "per_object.json"
    run_pob(monkeypatch, mmad_file, out, run_dir)
    assert out.is_file()


def test_pob_main_fails_when_the_classify_count_disagrees_with_the_manifest(tmp_path, monkeypatch, rows, mmad_file):
    run_dir = write_run(tmp_path / "runs", "short", rows, annotation_sha256=_sha(mmad_file), n_classify=13)
    with pytest.raises(AssertionError, match="manifest"):
        run_pob(monkeypatch, mmad_file, tmp_path / "per_object.json", run_dir)


# ================================================================ classify_options vs src/data/defect_dataset.py

def _function_def(source: str, name: str) -> ast.FunctionDef:
    return next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)


def _letters_assign(source: str) -> ast.Assign:
    return next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "LETTERS" for t in n.targets))


@pytest.fixture(scope="module")
def real_source() -> str:
    return (REPO / "src" / "data" / "defect_dataset.py").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def real_classify_options(real_source):
    """``classify_options`` and ``LETTERS`` compiled from src/data/defect_dataset.py, without importing torch."""
    module = ast.Module(body=[_letters_assign(real_source), _function_def(real_source, "classify_options")],
                        type_ignores=[])
    namespace = {"random": random}
    exec(compile(module, "defect_dataset.py", "exec", flags=__future__.annotations.compiler_flag,
                 dont_inherit=True), namespace)
    return namespace["classify_options"], namespace["LETTERS"]


class TestClassifyOptionsConsistency:
    BIG_SPACE = {"big": [f"d{i:02d}" for i in range(16)] + ["good"]}

    def test_letters_are_the_same(self, real_classify_options):
        assert prf.LETTERS == real_classify_options[1] == string.ascii_uppercase

    def test_function_body_is_the_same_apart_from_the_label_count_guard(self, real_source):
        script_fn = _function_def((REPO / "scripts" / "defect_presence_prf.py").read_text(encoding="utf-8"),
                                  "classify_options")
        real_fn = _function_def(real_source, "classify_options")

        def core(fn):  # statements without the docstring and the "more labels than letters" guard
            return [ast.dump(s) for s in fn.body
                    if not isinstance(s, ast.If) and not (isinstance(s, ast.Expr)
                                                          and isinstance(s.value, ast.Constant))]

        assert core(script_fn) == core(real_fn) and len(core(real_fn)) == 3
        assert ast.dump(script_fn.args) == ast.dump(real_fn.args)
        assert ast.dump(_letters_assign((REPO / "scripts" / "defect_presence_prf.py").read_text(encoding="utf-8"))) \
            == ast.dump(_letters_assign(real_source))

    @pytest.mark.parametrize("seed", [0, 1, 3, 12345])
    def test_options_are_identical_for_every_category_and_record(self, seed, space, real_classify_options):
        real, _ = real_classify_options
        full_space = {**space, **self.BIG_SPACE}
        ids = [rid_of(n, c, g) for n, (c, g, _) in enumerate(IMAGES, 1)] + ["a", "DS-MVTec/ü/ß.png", "", "7::x"]
        for category in full_space:
            for rid in ids:
                mine = prf.classify_options(rid, category, full_space, seed)
                theirs = real(rid, category, full_space, seed)
                assert list(mine.items()) == list(theirs.items()), (seed, category, rid)  # same order, not only set

    def test_options_cover_every_label_once_under_consecutive_letters(self, space):
        for category, names in space.items():
            opts = prf.classify_options(rid_of(1, category, "x"), category, space, SEED)
            assert list(opts) == list(string.ascii_uppercase[:len(names)])
            assert sorted(opts.values()) == names

    def test_options_depend_on_seed_and_record_id_but_not_on_call_order(self, space):
        ids = [f"id{i}" for i in range(20)]
        orders = [tuple(prf.classify_options(i, "cable", space, SEED).values()) for i in ids]
        assert len(set(orders)) > 1  # the shuffle really varies per record
        assert orders == [tuple(prf.classify_options(i, "cable", space, SEED).values()) for i in ids]
        assert orders != [tuple(prf.classify_options(i, "cable", space, SEED + 1).values()) for i in ids]

    def test_the_input_space_is_not_mutated(self, space):
        before = {k: list(v) for k, v in space.items()}
        prf.classify_options("x", "bottle", space, SEED)
        assert space == before

    def test_scripts_accept_rows_built_with_the_real_function(self, mmad, space, rows, real_classify_options):
        real, _ = real_classify_options
        real_rows = build_rows(mmad, space, options_fn=real)
        assert real_rows == rows  # the letters the model saw are the letters the scripts rebuild
        y, yh = prf.binary_pairs(real_rows, space, SEED)  # raises on any option rebuild mismatch
        assert prf.scores(y, yh)["confusion"] == {"tp": 7, "fn": 2, "fp": 1, "tn": 4}
        assert pob.breakdown(real_rows, mmad, space, SEED)["bottle"]["identification"]["n_defective"] == 4

    def test_a_different_seed_is_caught_as_an_option_rebuild_mismatch(self, mmad, space, rows):
        # With seed + k the shuffles differ for some image, and the first differing one trips the assertion.
        raised = 0
        for k in (1, 2, 3):
            try:
                prf.binary_pairs(rows, space, SEED + k)
            except AssertionError:
                raised += 1
        assert raised >= 1

    def test_direct_import_of_the_real_function_agrees(self, space):
        real_module = pytest.importorskip("src.data.defect_dataset")
        for seed in (0, SEED):
            for category in space:
                for n in range(1, 15):
                    rid = rid_of(n, category, "x")
                    assert (list(prf.classify_options(rid, category, space, seed).items())
                            == list(real_module.classify_options(rid, category, space, seed).items()))
        assert prf.LETTERS == real_module.LETTERS
