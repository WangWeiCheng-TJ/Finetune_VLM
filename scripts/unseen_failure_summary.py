"""Open Item O13 (analysis part): which seen label the VLM gives each unseen defect type, and a location metric that a
constant "center" answer cannot game (read-only, no torch).

    python scripts/unseen_failure_summary.py [--results-root results] [--out-dir results/wave13_summary]
        [--config CONFIG.json]

Input: the completed Wave 6 / 6.5 held-out runs (``runs`` in ``DEFAULT_CONFIG``), each with ``unseen_predictions.jsonl``
(one row per val / test image) and ``unseen_report.json``. A run enters only when ``verify_manifest`` finds no problem
and the numbers recomputed here equal the ones in its ``unseen_report.json`` (image counts, the VLM misclassification
table, and the caption location hits and constant floor of the ``explanation`` block); otherwise the whole run is
skipped and listed with the reason. The exit code is 1 when a required run was skipped.

Misclassification: for each held-out type, the seen labels the classify answer picked on the unseen test images (the
report's ``explanation.vlm_misclassification``, called ``vlm_misclassification`` in the code base), with the top
``top_k`` labels, the share called ``<category>/good`` (an escape) and the share answered with the exact label (only
possible in a few-shot run, where the label is among the options).

Location: the 3 x 3 cell hit rate of ``unseen_eval`` is gamed by always answering "center" (about 0.7 on these sets).
Here the GT mask cell and every caption claim are turned into direction sets over five directions: ``top`` (row 0),
``bottom`` (row 2), ``left`` (column 0), ``right`` (column 2) and ``center`` (cell (1, 1) only); a corner cell holds two
directions, an edge-middle cell one. Per direction the images are scored as a binary decision (a caption without
location words predicts nothing); the headline is the macro-average F1 over the directions with any support or
prediction:

- ``macro_f1_5dir``: all five directions. Always answering "center" gets at most 1/5 of it.
- ``macro_f1_non_center``: the four non-center directions only. Always answering "center" gets exactly 0.

Every table carries the constant-"center" answer and the best constant answer over all 31 non-empty direction sets
(picked on the same images, so an upper bound on any blind constant), next to the VLM caption and the
nearest-training-caption (kNN) caption. Two image populations: all unseen test defects, and those caught by the
detector the report explains on (``explanation.caught_by``, the population of Table 7 in the research note).

Outputs in ``--out-dir``: ``unseen_failure_summary.json`` and ``unseen_failure_summary.md``. Every result-defining
parameter lives in ``DEFAULT_CONFIG`` (or the ``--config`` JSON, whose top-level keys replace the defaults). The
grid-claim functions are torch-free copies of ``src/engine/unseen_eval.py``; ``tests/test_o2_o13_reports.py`` pins
them to the original.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave13_mcnemar_and_two_level as w13  # noqa: E402
from src.utils.manifest import git_info, sha256_file, verify_manifest  # noqa: E402

RunSkip = w13.RunSkip
TOL = 1e-9
DIRECTIONS = ("top", "bottom", "left", "right", "center")
NON_CENTER = ("top", "bottom", "left", "right")
GRID_NAMES = (("upper left", "upper center", "upper right"), ("middle left", "center", "middle right"),
              ("lower left", "lower center", "lower right"))

DEFAULT_CONFIG = {
    "results_root": "results",
    "out_dir": "results/wave13_summary",
    "top_k": 3,
    "runs": [
        {"key": "frozen", "label": "Unseen, frozen LM", "session": "20261207-155015-w6_unseen_frozen",
         "run_name": "unseen_dinov2_resampler_hires518_2stage", "required": True},
        {"key": "lora", "label": "Unseen, + LoRA", "session": "20261207-163347-w6_unseen_lora",
         "run_name": "unseen_dinov2_resampler_hires518_2stage_lora", "required": True},
        {"key": "logical", "label": "Unseen logical, + LoRA", "session": "20261207-171835-w6_unseen_logical",
         "run_name": "unseen_logical_dinov2_resampler_hires518_2stage_lora", "required": True},
        {"key": "fewshot3", "label": "Few-shot (3 per type), + LoRA", "session": "20261207-180548-w6_fewshot3",
         "run_name": "fewshot3_dinov2_resampler_hires518_2stage_lora", "required": True},
    ],
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _mean(vals) -> float | None:
    vals = list(vals)
    return sum(vals) / len(vals) if vals else None


def _close(name: str, got, want) -> None:
    if got is None or want is None:
        _require(got is None and want is None, f"recomputed {name}={got!r} differs from the report's {want!r}")
        return
    _require(abs(got - want) <= TOL, f"recomputed {name}={got!r} differs from the report's {want!r}")


# ---------------------------------------------------------------- 3 x 3 grid claims (torch-free copy of unseen_eval)

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    """Lower-cased ``[a-z0-9]+`` tokens (``src/engine/evaluator.words``)."""
    return _WORD.findall(text.lower())


def caption_grid_claim(caption: str, grid_words: dict) -> tuple[list[int] | None, list[int] | None] | None:
    """Rows / columns of the 3 x 3 grid a caption's location words name; None when it names no location.

    ``top``/``bottom`` words give rows 0/2, ``left``/``right`` words columns 0/2. A ``center`` word fills the
    axis no explicit word set (both axes when none did): "upper center" -> row 0, column 1; "center" -> cell
    (1, 1). An axis left open is returned as None (the claim covers the whole row or column).
    """
    toks = set(words(caption))
    rows, cols = set(), set()
    if toks & set(grid_words["top"]):
        rows.add(0)
    if toks & set(grid_words["bottom"]):
        rows.add(2)
    if toks & set(grid_words["left"]):
        cols.add(0)
    if toks & set(grid_words["right"]):
        cols.add(2)
    if toks & set(grid_words["center"]):
        if not rows:
            rows.add(1)
        if not cols:
            cols.add(1)
    if not rows and not cols:
        return None
    return (sorted(rows) or None, sorted(cols) or None)


def claim_hits(claim, cell: tuple[int, int]) -> bool:
    """A claim hits when every axis it names contains the GT cell's index on that axis (no claim never hits)."""
    if claim is None:
        return False
    rows, cols = claim
    return (rows is None or cell[0] in rows) and (cols is None or cell[1] in cols)


def constant_claim_floor(cells: list[tuple[int, int]]) -> dict:
    """Best hit rate of one constant claim on these GT cells: each of the 9 cells, 3 row-only and 3 column-only
    claims (picked on the same images, so an upper bound on any blind constant answer)."""
    if not cells:
        return {"hit_rate": None, "claim": None}
    claims = ([([r], [c]) for r in range(3) for c in range(3)] + [([r], None) for r in range(3)]
              + [(None, [c]) for c in range(3)])
    best = max(claims, key=lambda cl: sum(claim_hits(cl, x) for x in cells))
    return {"hit_rate": sum(claim_hits(best, x) for x in cells) / len(cells), "claim": list(best)}


def location_report(captions: list[str], cells: list[tuple[int, int]], grid_words: dict) -> dict:
    """Hit rate of the captions' grid claims over all images (no claim = miss) and over the images with a claim."""
    claims = [caption_grid_claim(c, grid_words) for c in captions]
    hits = [claim_hits(cl, cell) for cl, cell in zip(claims, cells, strict=True)]
    n_claim = sum(cl is not None for cl in claims)
    return {"n_images": len(cells), "n_with_location": n_claim, "n_hits": sum(hits),
            "hit_rate_all": sum(hits) / len(cells) if cells else None,
            "hit_rate_with_location": sum(hits) / n_claim if n_claim else None,
            "n_both_axes": sum(cl is not None and cl[0] is not None and cl[1] is not None for cl in claims)}


# ---------------------------------------------------------------- five-direction metric

def cell_directions(cell) -> frozenset[str]:
    """Directions of a 3 x 3 cell (row, col): row 0 top, row 2 bottom, column 0 left, column 2 right; the middle
    cell is ``center``. Always non-empty."""
    row, col = cell
    if (row, col) == (1, 1):
        return frozenset({"center"})
    return frozenset(d for d, on in (("top", row == 0), ("bottom", row == 2), ("left", col == 0),
                                     ("right", col == 2)) if on)


def claim_directions(claim) -> frozenset[str]:
    """Directions a caption's grid claim names (empty without location words). ``center`` only when the claim is
    the middle cell itself: "upper center" names ``top`` only, "middle left" names ``left`` only."""
    if claim is None:
        return frozenset()
    rows, cols = claim
    out = set()
    if rows is not None:
        out |= {d for d, r in (("top", 0), ("bottom", 2)) if r in rows}
    if cols is not None:
        out |= {d for d, c in (("left", 0), ("right", 2)) if c in cols}
    if rows == [1] and cols == [1]:
        out.add("center")
    return frozenset(out)


def direction_scores(pred: list[frozenset[str]], gold: list[frozenset[str]]) -> dict:
    """Per-direction binary precision / recall / F1 over the images, and the macro F1 over each direction group.

    A direction with no gold image and no prediction is left out of the macro average (the convention of
    ``evaluator.macro_f1``); one that is predicted but never true counts as F1 = 0.
    """
    _require(len(pred) == len(gold) and gold, "direction scores need equally long, non-empty lists")
    per = {}
    for d in DIRECTIONS:
        tp = sum(d in p and d in g for p, g in zip(pred, gold))
        fp = sum(d in p and d not in g for p, g in zip(pred, gold))
        fn = sum(d not in p and d in g for p, g in zip(pred, gold))
        per[d] = {"support": tp + fn, "n_predicted": tp + fp, "precision": _ratio(tp, tp + fp),
                  "recall": _ratio(tp, tp + fn), "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}

    def macro(dirs):
        return _mean(per[d]["f1"] for d in dirs if per[d]["f1"] is not None)

    return {"macro_f1_5dir": macro(DIRECTIONS), "macro_f1_non_center": macro(NON_CENTER), "per_direction": per}


def best_constant(gold: list[frozenset[str]]) -> dict:
    """The constant direction set (any of the 31 non-empty subsets) with the highest macro F1, per metric; ties go
    to the smaller set, then to the earlier direction order."""
    subsets = [frozenset(c) for n in range(1, len(DIRECTIONS) + 1) for c in itertools.combinations(DIRECTIONS, n)]
    out = {}
    for metric in ("macro_f1_5dir", "macro_f1_non_center"):
        scored = []
        for s in subsets:
            v = direction_scores([s] * len(gold), gold)[metric]
            scored.append((-(v if v is not None else -1.0), len(s), [DIRECTIONS.index(d) for d in DIRECTIONS if d in s],
                           s, v))
        best = min(scored, key=lambda t: t[:3])
        out[metric] = {"claim": [d for d in DIRECTIONS if d in best[3]], metric: best[4]}
    return out


def location_block(rows: list[dict], grid_words: dict) -> dict:
    """Five-direction scores of the VLM caption, the kNN caption and the constant answers on ``rows`` (unseen test
    defects with ``gt_cell``, ``caption``, ``knn_caption``)."""
    if not rows:
        return {"n_images": 0, "methods": None}
    cells = [tuple(r["gt_cell"]) for r in rows]
    gold = [cell_directions(c) for c in cells]
    methods = {}
    for name, field in (("vlm", "caption"), ("knn_captions", "knn_caption")):
        claims = [caption_grid_claim(r[field], grid_words) for r in rows]
        rec = direction_scores([claim_directions(cl) for cl in claims], gold)
        rec["n_with_location"] = sum(cl is not None for cl in claims)
        rec["cell_hit_rate"] = sum(claim_hits(cl, c) for cl, c in zip(claims, cells)) / len(rows)
        methods[name] = rec
    center = direction_scores([frozenset({"center"})] * len(rows), gold)
    center["claim"] = ["center"]
    center["cell_hit_rate"] = sum(claim_hits(([1], [1]), c) for c in cells) / len(rows)
    methods["constant_center"] = center
    best = best_constant(gold)
    methods["best_constant_5dir"] = best["macro_f1_5dir"]
    methods["best_constant_non_center"] = best["macro_f1_non_center"]
    beats = {}
    for name in ("vlm", "knn_captions"):
        beats[name] = {m: methods[name][m] is not None and methods[name][m] > best[m][m] for m in best}
    return {"n_images": len(rows),
            "gt_direction_counts": {d: sum(d in g for g in gold) for d in DIRECTIONS},
            "gt_cells": {GRID_NAMES[r][c]: n for (r, c), n in sorted(Counter(cells).items())},
            "old_metric_best_constant_cell_claim": constant_claim_floor(cells),
            "methods": methods, "beats_best_constant": beats}


# ---------------------------------------------------------------- misclassification

def misclassification_summary(rows: list[dict], top_k: int) -> dict:
    """Per held-out type: the labels the VLM picked on its unseen test images (top ``top_k``), the exact-label and
    called-``good`` shares; pooled over the types: the most frequent (unseen type -> picked label) pairs."""
    by_type: dict[str, Counter] = defaultdict(Counter)
    probe_by_type: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_type[r["label"]][r["vlm_predicted"]] += 1
        if r.get("probe_predicted") is not None:
            probe_by_type[r["label"]][r["probe_predicted"]] += 1
    types = {}
    for label in sorted(by_type):
        c = by_type[label]
        n = sum(c.values())
        ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
        good = f"{label.partition('/')[0]}/good"
        probe_top = sorted(probe_by_type[label].items(), key=lambda kv: (-kv[1], kv[0]))[:1]
        types[label] = {"n": n, "top": [{"label": lab, "count": k, "share": k / n} for lab, k in ranked[:top_k]],
                        "n_distinct_labels": len(c), "top1_label": ranked[0][0], "top1_share": ranked[0][1] / n,
                        "n_called_good": c.get(good, 0), "share_called_good": c.get(good, 0) / n,
                        "n_exact": c.get(label, 0), "share_exact": c.get(label, 0) / n,
                        "probe_top1_label": probe_top[0][0] if probe_top else None}
    n_all = sum(t["n"] for t in types.values())
    pairs = sorted(((lab, pred, k) for lab, c in by_type.items() for pred, k in c.items()),
                   key=lambda t: (-t[2], t[0], t[1]))
    return {"n_unseen_test": n_all, "types": types,
            "share_called_good": _ratio(sum(t["n_called_good"] for t in types.values()), n_all),
            "share_exact": _ratio(sum(t["n_exact"] for t in types.values()), n_all),
            "top_pairs": [{"unseen": a, "predicted": b, "count": k, "share_of_type": k / types[a]["n"]}
                          for a, b, k in pairs[:10]]}


def misclassification_counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    """held-out label -> {predicted label: count}, the shape of the report's ``vlm_misclassification``."""
    out: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        out[r["label"]][r["vlm_predicted"]] += 1
    return {lab: dict(c) for lab, c in sorted(out.items())}


# ---------------------------------------------------------------- run loading

def audit_against_report(rep: dict, test: list[dict], unseen: list[dict], caught: list[dict]) -> None:
    n = rep["n_images"]
    _require(len(test) == n["test"], f"{len(test)} test rows, report says {n['test']}")
    _require(sum(not r["is_anomalous"] for r in test) == n["test_normal"], "test_normal count differs from the report")
    _require(len(unseen) == n["test_unseen_defect"],
             f"{len(unseen)} unseen test defects, report says {n['test_unseen_defect']}")
    expl = rep["explanation"]
    _require(misclassification_counts(unseen) == {k: dict(v) for k, v in expl["vlm_misclassification"].items()},
             "recomputed VLM misclassification table differs from the report's")
    _require(len(caught) == expl["n_images"], f"{len(caught)} caught unseen defects, report says {expl['n_images']}")
    if not caught:
        return
    gw, cells = rep["unseen_eval"]["grid_words"], [tuple(r["gt_cell"]) for r in caught]
    loc = expl["location"]
    for who, field in (("vlm", "caption"), ("knn_captions", "knn_caption")):
        mine = location_report([r[field] for r in caught], cells, gw)
        for key in ("n_images", "n_with_location", "n_hits", "n_both_axes"):
            _require(mine[key] == loc[who][key], f"recomputed location.{who}.{key}={mine[key]} != report "
                                                  f"{loc[who][key]}")
        _close(f"location.{who}.hit_rate_all", mine["hit_rate_all"], loc[who]["hit_rate_all"])
    floor = constant_claim_floor(cells)
    _close("location.constant_floor.hit_rate", floor["hit_rate"], loc["constant_floor"]["hit_rate"])
    _require(floor["claim"] == loc["constant_floor"]["claim"], "constant floor claim differs from the report's")


def load_run(entry: dict, cfg: dict, root: Path) -> dict:
    """Verified run -> record (misclassification table, five-direction location metric, provenance)."""
    run_dir = w13.locate_run(root, entry)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise RunSkip(f"verify_manifest: {problems[:3]}")
    _require(manifest["run_name"] == entry["run_name"], f"{run_dir}: manifest run_name is {manifest['run_name']!r}")
    for name in ("unseen_report.json", "unseen_predictions.jsonl"):
        if not (run_dir / name).is_file():
            raise RunSkip(f"{name} not found in {run_dir.as_posix()}")
    rep = json.loads((run_dir / "unseen_report.json").read_text(encoding="utf-8"))
    pred_path = run_dir / "unseen_predictions.jsonl"
    rows = w13._read_jsonl(pred_path)
    _require(len({(r["split"], r["sample_id"]) for r in rows}) == len(rows), f"{run_dir}: duplicate rows")
    test = [r for r in rows if r["split"] == "test"]
    unseen = [r for r in test if r["unseen"]]
    _require(all(r["is_anomalous"] and r.get("gt_cell") is not None for r in unseen),
             f"{run_dir}: an unseen test row is not a defect or has no gt_cell")
    caught_by = rep["explanation"]["caught_by"]
    caught = [r for r in unseen if r["flags"][caught_by]]
    audit_against_report(rep, test, unseen, caught)
    gw = rep["unseen_eval"]["grid_words"]
    return {"key": entry["key"], "label": entry["label"], "run_name": entry["run_name"],
            "required": bool(entry.get("required", False)), "run_dir": run_dir.as_posix(),
            "session": run_dir.parent.name, "git_commit": (manifest.get("git") or {}).get("commit"),
            "train_k_shot": rep["train_k_shot"], "n_held_out_types": len(rep["held_out_defects"]),
            "predictions_file": pred_path.name, "predictions_sha256": sha256_file(pred_path),
            "n_images": rep["n_images"], "caught_by": caught_by, "audited_against_report": True,
            "misclassification": misclassification_summary(unseen, cfg["top_k"]),
            "location": {"all_unseen": location_block(unseen, gw), "caught": location_block(caught, gw)}}


# ---------------------------------------------------------------- driver

def run_summary(cfg: dict) -> dict:
    root = Path(cfg["results_root"])
    runs, skipped = [], []
    for entry in cfg["runs"]:
        try:
            runs.append(load_run(entry, cfg, root))
        except (RunSkip, AssertionError) as e:
            skipped.append({"key": entry["key"], "run_name": entry["run_name"],
                            "required": bool(entry.get("required", False)), "reason": str(e)})
    return {"script": "scripts/unseen_failure_summary.py", "git": git_info(REPO_ROOT),
            "params": {k: v for k, v in cfg.items() if k != "runs"} | {
                "runs": copy.deepcopy(cfg["runs"]), "directions": list(DIRECTIONS),
                "non_center_directions": list(NON_CENTER)},
            "counts": {"runs_configured": len(cfg["runs"]), "runs_evaluated": len(runs),
                       "runs_skipped": len(skipped)},
            "runs": runs, "skipped_runs": skipped}


def failed_required(report: dict) -> bool:
    return any(s["required"] for s in report["skipped_runs"])


def _f(v, nd: int = 3) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _pick(t: dict, i: int) -> str:
    return f"{t['top'][i]['label']} {t['top'][i]['count']} ({t['top'][i]['share']:.0%})" if i < len(t["top"]) else "-"


def report_markdown(rep: dict) -> str:
    c, k = rep["counts"], rep["params"]["top_k"]
    lines = ["# Unseen defects: failure labels and a location metric that beats the \"center\" floor (O13)", "",
             f"- Runs: {c['runs_evaluated']} of {c['runs_configured']} evaluated, {c['runs_skipped']} skipped.",
             f"- Evaluation code commit: `{(rep['git'] or {}).get('commit')}`.",
             "- Every count is recomputed from `unseen_predictions.jsonl` and equals the run's `unseen_report.json` "
             "(image counts, VLM misclassification table, caption location hits, constant floor).",
             "- Location metric: GT mask cell and caption claim become direction sets over top / bottom / left / right "
             "/ center (a corner holds two directions; `center` only for the middle cell). Macro F1 over the "
             "directions: `5-dir` uses all five, `non-center` the four edge directions (a constant \"center\" answer "
             "scores exactly 0 there). *cell hit* is the old 3 x 3 hit rate, shown to expose the gaming.",
             "- Constant rows: `center` = always \"center\"; `best const` = best of all 31 constant direction sets "
             "picked on the same images (an upper bound on any blind answer).", ""]
    for r in rep["runs"]:
        m = r["misclassification"]
        shot = "" if r["train_k_shot"] is None else f", {r['train_k_shot']}-shot"
        lines += [f"## {r['label']} (`{r['key']}`{shot})", "",
                  f"Run `{r['run_name']}`, session `{r['session']}`; {m['n_unseen_test']} unseen test defects of "
                  f"{r['n_held_out_types']} held-out types; called `good` (escape) {_f(m['share_called_good'])}, "
                  f"exact label {_f(m['share_exact'])}.", "",
                  f"### Which label the VLM gives each unseen type (top {k})", "",
                  "| Unseen type | n | " + " | ".join(f"#{i + 1}" for i in range(k)) + " | called good | exact |",
                  "| :--- | ---: | " + " | ".join(":---" for _ in range(k)) + " | ---: | ---: |"]
        for lab, t in m["types"].items():
            lines.append(f"| `{lab}` | {t['n']} | " + " | ".join(_pick(t, i) for i in range(k))
                         + f" | {t['n_called_good']} ({t['share_called_good']:.0%}) | {t['n_exact']} |")
        lines += ["", "Most frequent confusions: " + "; ".join(
            f"`{p['unseen']}` -> `{p['predicted']}` {p['count']} ({p['share_of_type']:.0%})" for p in m["top_pairs"][:5]),
            "", "### Location (five-direction macro F1)", "",
            "| Population | n | Method | 5-dir macro F1 | non-center macro F1 | cell hit |",
            "| :--- | ---: | :--- | ---: | ---: | ---: |"]
        for pop, title in (("caught", f"caught by `{r['caught_by']}`"), ("all_unseen", "all unseen")):
            blk = r["location"][pop]
            if not blk["methods"]:
                lines.append(f"| {title} | 0 | - | - | - | - |")
                continue
            for name, label in (("vlm", "VLM caption"), ("knn_captions", "kNN caption"),
                                ("constant_center", "constant `center`")):
                x = blk["methods"][name]
                lines.append(f"| {title} | {blk['n_images']} | {label} | {_f(x['macro_f1_5dir'])} | "
                             f"{_f(x['macro_f1_non_center'])} | {_f(x['cell_hit_rate'])} |")
            b5, bn = blk["methods"]["best_constant_5dir"], blk["methods"]["best_constant_non_center"]
            lines.append(f"| {title} | {blk['n_images']} | best const (5-dir: {'+'.join(b5['claim'])}) | "
                         f"{_f(b5['macro_f1_5dir'])} | - | - |")
            lines.append(f"| {title} | {blk['n_images']} | best const (non-center: {'+'.join(bn['claim'])}) | - | "
                         f"{_f(bn['macro_f1_non_center'])} | - |")
            lines.append(f"| {title} | {blk['n_images']} | old-metric best cell claim | - | - | "
                         f"{_f(blk['old_metric_best_constant_cell_claim']['hit_rate'])} |")
        lines += [""]
    lines += ["## Deviations from spec", ""]
    lines += [f"- run `{s['key']}` ({'required' if s['required'] else 'optional'}) skipped: {s['reason']}"
              for s in rep["skipped_runs"]]
    if not rep["skipped_runs"]:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "unseen_failure_summary.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    (out_dir / "unseen_failure_summary.md").write_text(report_markdown(rep), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="O13: unseen-defect failure labels and a five-direction location metric.")
    ap.add_argument("--results-root")
    ap.add_argument("--out-dir")
    ap.add_argument("--config", type=Path, help="JSON whose top-level keys replace DEFAULT_CONFIG's")
    args = ap.parse_args(argv)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config:
        cfg.update(json.loads(args.config.read_text(encoding="utf-8")))
    if args.results_root:
        cfg["results_root"] = args.results_root
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    rep = run_summary(cfg)
    write_report(rep, Path(cfg["out_dir"]))
    print(json.dumps({"counts": rep["counts"], "skipped_runs": [(s["key"], s["reason"]) for s in rep["skipped_runs"]]},
                     indent=1, ensure_ascii=False))
    print(f"wrote {Path(cfg['out_dir']).as_posix()}/unseen_failure_summary.json and unseen_failure_summary.md")
    return 1 if failed_required(rep) else 0


if __name__ == "__main__":
    sys.exit(main())
