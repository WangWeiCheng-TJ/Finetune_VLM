"""Wave 10: per-image failure taxonomy and exact paired McNemar tests over the verified runs (read-only).

    python scripts/error_forensics.py [--results-root results] [--out-dir results/all_21_runs_comparison]
        [--champion stitch_dinov2_resampler_2stage_lora__bf16] [--baseline baseline_native_vlm_lora]
        [--pairs RUN_A,RUN_B ...] [--expected-common 302] [--top-k 10]

A run is a ``<results-root>/<session>/<run>/`` folder holding ``predictions.jsonl`` and ``run_manifest.json``; it
enters only when ``verify_manifest`` finds no problem, otherwise the whole run is skipped and listed with the reason
(no image is ever skipped inside a run). Image-level rows come from the classify question through
``case_rag.image_level_rows`` (options rebuilt from the run's split seed, every GT letter cross-checked), so the
predicted label is the one the leaderboard's Macro-F1 was computed on.

Failure taxonomy, two axes per image (``normal`` = defect part ``good`` or ``normal``):

- VLM axis (every run), exclusive and exhaustive: ``correct`` (exact label match), ``critical_escape`` (GT defect,
  predicted normal), ``false_alarm`` (GT normal, predicted defect), ``subtype_confusion`` (GT defect, predicted
  another defect type).
- Probe axis (runs with a ``probe_predictions`` artifact): ``both_correct``, ``alignment_drop`` (probe correct, VLM
  wrong: the projector / LLM loses what the frozen features hold), ``vlm_recovery`` (probe wrong, VLM correct),
  ``vision_blind`` (both wrong).

Paired tests: for each pair in ``--pairs`` both runs must cover the same image ids (``--expected-common`` of them);
classification correctness (exact label) and anomaly correctness (normal vs defect) are compared image by image with
the two-sided exact McNemar test of ``unseen_eval.mcnemar_exact``. Top confusions (``true -> pred``, wrong images only)
are listed for ``--champion`` and ``--baseline``, with the per-category accuracy delta champion - baseline.

Outputs in ``--out-dir``: ``error_forensics.json`` and ``error_forensics.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine.case_rag import image_level_rows  # noqa: E402
from src.engine.unseen_eval import mcnemar_exact  # noqa: E402
from src.utils.manifest import git_info, verify_manifest  # noqa: E402

CHAMPION = "stitch_dinov2_resampler_2stage_lora__bf16"
BASELINE = "baseline_native_vlm_lora"
DEFAULT_PAIRS = (
    (CHAMPION, BASELINE),
    ("stitch_dinov2_resampler_hires518_2stage__bf16", BASELINE),
    (CHAMPION, "stitch_dinov2_resampler_hires518_2stage__bf16"),
    (CHAMPION, "stitch_dinov2_resampler_lora__bf16"),
)
EXPECTED_COMMON = 302
NORMAL_NAMES = ("good", "normal")
VLM_AXIS = ("correct", "critical_escape", "false_alarm", "subtype_confusion")
PROBE_AXIS = ("both_correct", "alignment_drop", "vlm_recovery", "vision_blind")
METRICS = ("classification", "anomaly")


def is_normal(label: str) -> bool:
    """``<category>/<defect>`` with defect ``good`` or ``normal``."""
    cat, sep, defect = label.partition("/")
    if not sep or not cat or not defect:
        raise ValueError(f"label {label!r} is not <category>/<defect>")
    return defect in NORMAL_NAMES


def vlm_class(label: str, predicted: str) -> str:
    """VLM axis of the taxonomy for one image."""
    if predicted == label:
        return "correct"
    gt_normal, pred_normal = is_normal(label), is_normal(predicted)
    if not gt_normal and pred_normal:
        return "critical_escape"
    if gt_normal and not pred_normal:
        return "false_alarm"
    if gt_normal and pred_normal:  # "good" vs "normal" spelling of the same answer cannot occur in one label space
        raise ValueError(f"GT {label!r} and prediction {predicted!r} are both normal but differ")
    return "subtype_confusion"


def probe_class(label: str, predicted: str, probe_predicted: str) -> str:
    """Probe axis of the taxonomy for one image."""
    vlm_ok, probe_ok = predicted == label, probe_predicted == label
    if vlm_ok and probe_ok:
        return "both_correct"
    if probe_ok:
        return "alignment_drop"
    if vlm_ok:
        return "vlm_recovery"
    return "vision_blind"


def anomaly_correct(label: str, predicted: str) -> bool:
    return is_normal(label) == is_normal(predicted)


def discover_runs(results_root) -> list[Path]:
    """``<results_root>/<session>/<run>/`` folders with both ``predictions.jsonl`` and ``run_manifest.json``."""
    root = Path(results_root)
    return sorted({p.parent for p in root.glob("*/*/predictions.jsonl") if (p.parent / "run_manifest.json").is_file()})


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_images(run_dir, manifest: dict) -> list[dict]:
    """One row per test image: ``sample_id``, ``category``, ``label``, ``predicted`` and ``probe_predicted`` (None
    without a probe artifact). The image count must equal the manifest's ``eval_classify`` count."""
    run_dir = Path(run_dir)
    rows = image_level_rows(manifest, _read_jsonl(run_dir / "predictions.jsonl"))
    expected = manifest["counts"].get("eval_classify", {}).get("actual")
    if expected is not None and len(rows) != expected:
        raise AssertionError(f"{run_dir}: {len(rows)} classify images, the manifest counts {expected}")
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise AssertionError(f"{run_dir}: duplicate image ids in predictions.jsonl")
    probe = None
    art = manifest["artifacts"].get("probe_predictions")
    if art is not None:
        probe = {p["sample_id"]: p for p in _read_jsonl(run_dir / art["path"])}
        missing = [i for i in ids if i not in probe]
        if missing:
            raise AssertionError(f"{run_dir}: probe_predictions.jsonl misses {len(missing)} images, e.g. {missing[:3]}")
        bad = [r["sample_id"] for r in rows if probe[r["sample_id"]]["label"] != r["label"]]
        if bad:
            raise AssertionError(f"{run_dir}: probe_predictions.jsonl disagrees on the GT of {bad[:3]}")
    return [{"sample_id": r["sample_id"], "category": r["category"], "label": r["label"],
             "predicted": r["predicted_label"],
             "probe_predicted": None if probe is None else probe[r["sample_id"]]["predicted"]} for r in rows]


def taxonomy(images: list[dict]) -> dict:
    """Counts of both axes (probe axis None when no image carries a probe prediction) and the accuracies."""
    vlm = Counter(vlm_class(i["label"], i["predicted"]) for i in images)
    with_probe = [i for i in images if i["probe_predicted"] is not None]
    if with_probe and len(with_probe) != len(images):
        raise AssertionError("probe predictions cover only part of the run")
    probe = Counter(probe_class(i["label"], i["predicted"], i["probe_predicted"]) for i in with_probe)
    n = len(images)
    out = {"n_images": n, "vlm_axis": {k: vlm.get(k, 0) for k in VLM_AXIS},
           "probe_axis": {k: probe.get(k, 0) for k in PROBE_AXIS} if with_probe else None,
           "classification_accuracy": vlm["correct"] / n if n else None,
           "anomaly_accuracy": sum(anomaly_correct(i["label"], i["predicted"]) for i in images) / n if n else None,
           "probe_accuracy": (sum(i["probe_predicted"] == i["label"] for i in with_probe) / n) if with_probe else None,
           "n_gt_defect": sum(not is_normal(i["label"]) for i in images),
           "n_gt_normal": sum(is_normal(i["label"]) for i in images)}
    if sum(out["vlm_axis"].values()) != n or (with_probe and sum(out["probe_axis"].values()) != n):
        raise AssertionError(f"taxonomy counts do not add up to {n} images")
    return out


def _correct(image: dict, metric: str) -> bool:
    if metric == "classification":
        return image["predicted"] == image["label"]
    return anomaly_correct(image["label"], image["predicted"])


def paired_mcnemar(images_a: list[dict], images_b: list[dict], expected: int | None = None) -> dict:
    """Exact McNemar of run A vs run B on both metrics, aligned by image id; both runs must cover the same images
    with the same GT (and ``expected`` of them when given)."""
    a, b = {i["sample_id"]: i for i in images_a}, {i["sample_id"]: i for i in images_b}
    if set(a) != set(b):
        raise AssertionError(f"runs cover different images: {len(set(a) - set(b))} only in A, "
                             f"{len(set(b) - set(a))} only in B")
    if expected is not None and len(a) != expected:
        raise AssertionError(f"paired test on {len(a)} common images, expected {expected}")
    gt = [s for s in a if a[s]["label"] != b[s]["label"]]
    if gt:
        raise AssertionError(f"runs disagree on the GT of {gt[:3]}")
    out = {"n_common": len(a)}
    for metric in METRICS:
        ca = {s: _correct(a[s], metric) for s in a}
        cb = {s: _correct(b[s], metric) for s in a}
        only_a = sum(ca[s] and not cb[s] for s in a)
        only_b = sum(cb[s] and not ca[s] for s in a)
        out[metric] = {"accuracy_a": sum(ca.values()) / len(a), "accuracy_b": sum(cb.values()) / len(a),
                       "both_correct": sum(ca[s] and cb[s] for s in a),
                       "both_wrong": sum(not ca[s] and not cb[s] for s in a),
                       "only_a_correct": only_a, "only_b_correct": only_b, "p_value": mcnemar_exact(only_a, only_b)}
    return out


def top_confusions(images: list[dict], k: int) -> list[dict]:
    """The ``k`` most frequent ``true -> pred`` pairs among wrong images (ties by label pair, alphabetically)."""
    c = Counter((i["label"], i["predicted"]) for i in images if i["predicted"] != i["label"])
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return [{"true": t, "pred": p, "count": n, "kind": vlm_class(t, p)} for (t, p), n in ranked]


def per_category_accuracy(images: list[dict]) -> dict[str, dict]:
    cats: dict[str, list[dict]] = {}
    for i in images:
        cats.setdefault(i["category"], []).append(i)
    return {c: {"n": len(v), "accuracy": sum(x["predicted"] == x["label"] for x in v) / len(v)}
            for c, v in sorted(cats.items())}


def category_deltas(images_a: list[dict], images_b: list[dict]) -> list[dict]:
    """Per-category classification accuracy of A and B and the delta A - B (same images per category)."""
    pa, pb = per_category_accuracy(images_a), per_category_accuracy(images_b)
    if set(pa) != set(pb) or any(pa[c]["n"] != pb[c]["n"] for c in pa):
        raise AssertionError("the two runs do not cover the same images per category")
    return [{"category": c, "n": pa[c]["n"], "accuracy_a": pa[c]["accuracy"], "accuracy_b": pb[c]["accuracy"],
             "delta": pa[c]["accuracy"] - pb[c]["accuracy"]} for c in sorted(pa)]


def run_forensics(results_root, out_dir, champion: str = CHAMPION, baseline: str = BASELINE,
                  pairs=DEFAULT_PAIRS, expected_common: int | None = EXPECTED_COMMON, top_k: int = 10) -> dict:
    """Every verified run's taxonomy, the paired tests, top confusions and category deltas; writes JSON + Markdown."""
    out_dir = Path(out_dir)
    found = discover_runs(results_root)
    runs, images, skipped = [], {}, []
    for run_dir in found:
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        problems = verify_manifest(manifest, run_dir)
        if problems:
            skipped.append({"run_dir": run_dir.as_posix(), "run": manifest.get("run_name"),
                            "reason": f"verify_manifest: {problems[:3]}"})
            continue
        name = manifest["run_name"]
        if name in images:
            raise AssertionError(f"duplicate run name across sessions: {name}")
        images[name] = load_images(run_dir, manifest)
        runs.append({"run": name, "session": run_dir.parent.name, "run_kind": manifest["run_kind"],
                     "run_dir": run_dir.as_posix(), "git_commit": manifest["git"].get("commit"),
                     "held_out": bool((manifest["data"].get("holdout") or {}).get("held_out_defects")),
                     **taxonomy(images[name])})
    if len(found) != len(runs) + len(skipped):
        raise AssertionError("run accounting does not add up")
    needed = sorted({champion, baseline, *(x for p in pairs for x in p)} - set(images))
    if needed:
        raise AssertionError(f"runs needed by the head-to-head analysis were not evaluated: {needed}")
    paired = [{"run_a": a, "run_b": b, **paired_mcnemar(images[a], images[b], expected_common)} for a, b in pairs]
    report = {
        "results_root": Path(results_root).as_posix(),
        "params": {"champion": champion, "baseline": baseline, "pairs": [list(p) for p in pairs],
                   "expected_common": expected_common, "top_k": top_k, "normal_names": list(NORMAL_NAMES),
                   "vlm_axis": list(VLM_AXIS), "probe_axis": list(PROBE_AXIS),
                   "test": "two-sided exact McNemar on discordant pairs (unseen_eval.mcnemar_exact)"},
        "forensics_git": git_info(REPO_ROOT),
        "counts": {"found": len(found), "evaluated": len(runs), "skipped": len(skipped),
                   "with_probe": sum(r["probe_axis"] is not None for r in runs)},
        "runs": runs, "skipped": skipped, "mcnemar": paired,
        "top_confusions": {champion: top_confusions(images[champion], top_k),
                           baseline: top_confusions(images[baseline], top_k)},
        "category_delta": {"run_a": champion, "run_b": baseline,
                           "rows": category_deltas(images[champion], images[baseline])},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_forensics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "error_forensics.md").write_text(forensics_markdown(report), encoding="utf-8")
    return report


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def _p(v: float) -> str:
    return f"{v:.3g}" if v >= 1e-3 else f"{v:.2e}"


def forensics_markdown(rep: dict) -> str:
    p, c = rep["params"], rep["counts"]
    lines = ["# 錯誤鑑識與成對McNemar(Wave 10)", "",
             f"- run：找到{c['found']}個、分析{c['evaluated']}個、跳過{c['skipped']}個；"
             f"其中{c['with_probe']}個有`probe_predictions.jsonl`",
             "- VLM軸：`correct`、`critical_escape`(瑕疵判成正常)、`false_alarm`(正常判成瑕疵)、"
             "`subtype_confusion`(瑕疵類型判錯)，四類互斥、加總等於張數",
             "- probe軸：`both_correct`、`alignment_drop`(probe對、VLM錯)、`vlm_recovery`(probe錯、VLM對)、"
             "`vision_blind`(兩邊都錯)",
             f"- 成對檢定：{p['test']}，每組兩個run必須是同一批圖(預期{p['expected_common']}張)", "",
             "## 成對McNemar", "",
             "| A | B | N | 指標 | Acc A | Acc B | 只有A對 | 只有B對 | p |",
             "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |"]
    for m in rep["mcnemar"]:
        for metric in METRICS:
            x = m[metric]
            lines.append(f"| `{m['run_a']}` | `{m['run_b']}` | {m['n_common']} | {metric} | "
                         f"{x['accuracy_a']:.3f} | {x['accuracy_b']:.3f} | {x['only_a_correct']} | "
                         f"{x['only_b_correct']} | {_p(x['p_value'])} |")
    lines += ["", "## 失敗分類(每個run)", "",
              "| run | N | correct | critical_escape | false_alarm | subtype_confusion | both_correct | "
              "alignment_drop | vlm_recovery | vision_blind |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["runs"]:
        v, pr = r["vlm_axis"], r["probe_axis"]
        probe_cells = " | ".join(str(pr[k]) for k in PROBE_AXIS) if pr else " | ".join("-" for _ in PROBE_AXIS)
        lines.append(f"| `{r['run']}`{'(held-out)' if r['held_out'] else ''} | {r['n_images']} | "
                     + " | ".join(str(v[k]) for k in VLM_AXIS) + f" | {probe_cells} |")
    lines += ["", "held-out run的test含classify選項以外的未見類型，這些圖在VLM軸上不可能是`correct`。"]
    for run, conf in rep["top_confusions"].items():
        lines += ["", f"## 最常見的混淆：`{run}`", "", "| 次數 | GT | 預測 | 類型 |", "| ---: | :--- | :--- | :--- |"]
        lines += [f"| {x['count']} | `{x['true']}` | `{x['pred']}` | {x['kind']} |" for x in conf]
    cd = rep["category_delta"]
    lines += ["", f"## 各類別分類Acc差(`{cd['run_a']}` - `{cd['run_b']}`)", "",
              "| 類別 | N | Acc A | Acc B | 差 |", "| :--- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r['category']} | {r['n']} | {_pct(r['accuracy_a'])} | {_pct(r['accuracy_b'])} | "
              f"{100 * r['delta']:+.1f} |" for r in cd["rows"]]
    lines += ["", "## 跳過的run", ""]
    lines += [f"- `{s['run_dir']}`：{s['reason']}" for s in rep["skipped"]] or ["無"]
    return "\n".join(lines) + "\n"


def _pair(text: str) -> tuple[str, str]:
    a, sep, b = text.partition(",")
    if not sep or not a or not b:
        raise argparse.ArgumentTypeError(f"pair {text!r} is not RUN_A,RUN_B")
    return a, b


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Failure taxonomy and paired McNemar tests over the verified runs.")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--out-dir", default="results/all_21_runs_comparison")
    ap.add_argument("--champion", default=CHAMPION)
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--pairs", nargs="+", type=_pair, default=list(DEFAULT_PAIRS), help="RUN_A,RUN_B ...")
    ap.add_argument("--expected-common", type=int, default=EXPECTED_COMMON)
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args(argv)
    rep = run_forensics(args.results_root, args.out_dir, args.champion, args.baseline, [tuple(p) for p in args.pairs],
                        args.expected_common, args.top_k)
    print(json.dumps({"counts": rep["counts"],
                      "mcnemar": [{"a": m["run_a"], "b": m["run_b"], "n": m["n_common"],
                                   **{k: {"only_a": m[k]["only_a_correct"], "only_b": m[k]["only_b_correct"],
                                          "p": m[k]["p_value"]} for k in METRICS}} for m in rep["mcnemar"]],
                      "taxonomy": {r["run"]: {**r["vlm_axis"], **(r["probe_axis"] or {})} for r in rep["runs"]}},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
