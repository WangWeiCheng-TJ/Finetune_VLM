"""Wave 13: two-level metrics and exact paired McNemar tests over the completed L4/bf16 run folders (read-only, no torch).

    python scripts/wave13_mcnemar_and_two_level.py [--results-root results] [--out-dir results/wave13_summary]
        [--config CONFIG.json]

Runs are looked up by ``run_name`` under ``<results-root>/<session>/<run_name>/`` (``session`` is pinned for the runs
that exist; Runs 5/6/7 are searched in every session and are optional). A run enters only when ``verify_manifest``
finds no problem and its recomputed numbers match the manifest; otherwise the whole run is skipped and listed with the
reason (no image is ever skipped inside a run). The exit code is 1 when a required run or pair was skipped.

Two levels per run (positive class = defective, image level, from the classify question with options rebuilt from the
run's split seed, every GT letter cross-checked):

- Detection: binary ``good`` vs. any defect label. Defective recall, normal recall, balanced accuracy.
- Identification: ``type_acc`` = exact label accuracy on defective images only, categories in
  ``type_acc_exclude_categories`` (toothbrush: its only defect type is ``defective``) left out; plus the 86-way
  Macro-F1, classify accuracy, MCQ accuracy and caption ROUGE-L (taken from the manifest).

Paired tests (``pairs`` in the config): two-sided exact McNemar on the discordant pairs, summed in log space exactly like
``unseen_eval.mcnemar_exact`` / ``scripts/error_forensics.py``, on classification (exact label), anomaly (normal vs
defect), type_id (exact label, defective non-excluded images) and MCQ (same question ids). Both runs must cover the
same ids and the same GT.

Outputs in ``--out-dir``: ``wave13_report.json`` and ``wave13_report.md``. Every result-defining parameter lives in
``DEFAULT_CONFIG`` (or the ``--config`` JSON, whose top-level keys replace the defaults).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from defect_presence_prf import classify_options  # noqa: E402  (torch-free copy of src.data.defect_dataset)
from src.utils.manifest import git_info, sha256_file, verify_manifest  # noqa: E402

NORMAL_NAME = "good"
TOL = 1e-9
PAIR_METRICS = ("classification", "anomaly", "type_id", "mcq")

NATIVE_LORA = "baseline_native_vlm_lora__bf16__epochs5"
STITCH_FROZEN = "stitch_dinov2_resampler_2stage_vl3b__bf16"
STITCH_LORA = "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5"

DEFAULT_CONFIG = {
    "results_root": "results",
    "out_dir": "results/wave13_summary",
    "expected_common_images": 302,
    "expected_common_mcq": 946,
    "expected_label_space": 86,
    "type_acc_exclude_categories": ["toothbrush"],
    "alpha": 0.05,
    "runs": [
        {"key": "native_zero", "label": "Native VL-3B zero-shot", "run_name": "baseline_native_vlm_zero__bf16",
         "session": "20261201-071440-full", "required": True},
        {"key": "native_lora_e5", "label": "Native VL-3B + LoRA 5ep", "run_name": NATIVE_LORA,
         "session": "w13l4-native-lora-e5", "required": True},
        {"key": "qwen_probe", "label": "Qwen2.5-VL ViT ridge probe", "source": "probe",
         "run_name": "baseline_qwen25_vl_linear_probe__bf16", "session": "w13l4-qwen-probe", "required": True},
        {"key": "stitch_vl3b_frozen", "label": "Stitch VL-3B frozen", "run_name": STITCH_FROZEN,
         "session": "w13l4-vl3b-2stage", "required": True},
        {"key": "stitch_vl3b_lora_e5", "label": "Stitch VL-3B + LoRA 5ep", "run_name": STITCH_LORA,
         "session": "w13l4-vl3b-2stage-lora-e5", "required": True},
        {"key": "dinov2_inrun_probe", "label": "DINOv2 in-run ridge probe", "source": "probe",
         "run_name": STITCH_FROZEN, "session": "w13l4-vl3b-2stage", "required": False},
        {"key": "run5_hires518", "label": "Run 5: 518px + VL-3B + LoRA 5ep",
         "run_name": "stitch_dinov2_resampler_hires518_2stage_lora_vl3b__bf16__epochs5", "required": False},
        {"key": "run6_stage1_infonce", "label": "Run 6: Stage 1 InfoNCE-only",
         "run_name": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_infonce_only__epochs5",
         "required": False},
        {"key": "run7_stage1_ce", "label": "Run 7: Stage 1 CE-only",
         "run_name": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_ce_only__epochs5", "required": False},
    ],
    "pairs": [
        {"a": "stitch_vl3b_lora_e5", "b": "native_lora_e5", "required": True},
        {"a": "stitch_vl3b_frozen", "b": "native_lora_e5", "required": True},
        {"a": "run5_hires518", "b": "native_lora_e5", "required": False},
        {"a": "run6_stage1_infonce", "b": "native_lora_e5", "required": False},
        {"a": "run7_stage1_ce", "b": "native_lora_e5", "required": False},
    ],
}


class RunSkip(Exception):
    """The run (or pair) cannot be evaluated as configured; it is skipped as a whole and the reason reported."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- statistics (torch-free copy of unseen_eval)

def _log_binom_pmf(i: int, n: int, p: float) -> float:
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p)
            + (n - i) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return min(1.0, sum(math.exp(_log_binom_pmf(i, n, p)) for i in range(k + 1)))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pairs: 2 * P(X <= min(b, c)), X ~ Bin(b + c, 1/2)."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be >= 0")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * binom_cdf(min(b, c), n, 0.5))


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    """Mean per-label F1 over ``labels``; a label with no support and no predictions is left out."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("macro_f1 needs equally long, non-empty label lists")
    scores = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        if tp + fp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _mean(vals) -> float | None:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------- run loading

def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_defective(label: str) -> bool:
    cat, sep, defect = label.partition("/")
    if not sep or not cat or not defect:
        raise ValueError(f"label {label!r} is not <category>/<defect>")
    return defect != NORMAL_NAME


def label_space_from_manifest(manifest: dict) -> dict[str, list[str]]:
    """category -> sorted defect names of the classify options (same rule as ``case_rag.label_space_from_manifest``)."""
    holdout = manifest["data"].get("holdout") or {}
    held = set(holdout.get("held_out_defects", [])) if holdout.get("train_k_shot") is None else set()
    space: dict[str, set[str]] = {}
    for labels in manifest["data"]["split_labels"].values():
        for lab in labels:
            if lab not in held:
                cat, _, defect = lab.partition("/")
                space.setdefault(cat, set()).add(defect)
    return {c: sorted(v) for c, v in space.items()}


def classify_images(rows: list[dict], space: dict[str, list[str]], seed: int) -> list[dict]:
    """One row per classify question: ``sample_id``, ``category``, GT ``label`` and ``predicted`` label."""
    images = []
    for r in rows:
        if r["task"] != "classify":
            continue
        rid = r["sample_id"].rsplit("::", 1)[0]
        cat, _, defect = r["label"].partition("/")
        options = classify_options(rid, cat, space, seed)
        _require(r["answer"] is not None and options[r["answer"]] == defect,
                 f"{rid}: rebuilt classify options contradict the recorded answer {r['answer']!r}")
        images.append({"sample_id": rid, "category": cat, "label": r["label"],
                       "predicted": f"{cat}/{options[r['predicted']]}"})
    return images


def probe_images(rows: list[dict]) -> list[dict]:
    return [{"sample_id": r["sample_id"], "category": r["label"].partition("/")[0], "label": r["label"],
             "predicted": r["predicted"]} for r in rows]


def locate_run(root: Path, entry: dict) -> Path:
    name = entry["run_name"]
    if entry.get("session"):
        found = [root / entry["session"] / name]
    else:
        found = sorted(p.parent for p in root.glob(f"*/{name}/run_manifest.json"))
    found = [p for p in found if (p / "run_manifest.json").is_file()]
    if not found:
        raise RunSkip(f"run folder {name} not found under {root.as_posix()}")
    if len(found) > 1:
        raise RunSkip(f"run {name} found in several sessions: {[p.parent.name for p in found]}")
    return found[0]


# ---------------------------------------------------------------- metrics

def detection_metrics(images: list[dict]) -> dict:
    tp = sum(is_defective(i["label"]) and is_defective(i["predicted"]) for i in images)
    fn = sum(is_defective(i["label"]) and not is_defective(i["predicted"]) for i in images)
    fp = sum(not is_defective(i["label"]) and is_defective(i["predicted"]) for i in images)
    tn = len(images) - tp - fn - fp
    rd, rn = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    return {"n_defective": tp + fn, "n_normal": tn + fp, "defective_recall": rd, "normal_recall": rn,
            "defective_precision": _ratio(tp, tp + fp),
            "balanced_accuracy": (rd + rn) / 2 if rd is not None and rn is not None else None,
            "accuracy": (tp + tn) / len(images), "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn}}


def identification_metrics(images: list[dict], exclude: set[str]) -> dict:
    """type_acc: exact label accuracy on defective images outside ``exclude`` (pooled, and the mean over categories)."""
    scored = [i for i in images if is_defective(i["label"]) and i["category"] not in exclude]
    per_cat: dict[str, list[bool]] = {}
    for i in scored:
        per_cat.setdefault(i["category"], []).append(i["predicted"] == i["label"])
    return {"type_acc": _ratio(sum(i["predicted"] == i["label"] for i in scored), len(scored)),
            "n_scored": len(scored), "n_excluded_defective": sum(is_defective(i["label"]) for i in images) - len(scored),
            "type_acc_class_avg": _mean(_ratio(sum(v), len(v)) for v in per_cat.values()),
            "n_categories": len(per_cat), "excluded_categories": sorted(exclude)}


def classify_metrics(images: list[dict], n_label_space: int) -> dict:
    y_true, y_pred = [i["label"] for i in images], [i["predicted"] for i in images]
    labels = sorted(set(y_true))
    return {"macro_f1": macro_f1(y_true, y_pred, labels), "n_labels_scored": len(labels),
            "n_label_space": n_label_space, "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / len(images),
            "anomaly_accuracy": sum(is_defective(t) == is_defective(p) for t, p in zip(y_true, y_pred)) / len(images)}


def mcq_metrics(mcq: list[dict]) -> dict | None:
    if not mcq:
        return None
    by_type: dict[str, list[bool]] = {}
    for r in mcq:
        by_type.setdefault(r["mcq_type"], []).append(r["predicted"] == r["answer"])
    return {"accuracy": sum(r["predicted"] == r["answer"] for r in mcq) / len(mcq), "n": len(mcq),
            "accuracy_by_type": {k: sum(v) / len(v) for k, v in sorted(by_type.items())},
            "n_by_type": {k: len(v) for k, v in sorted(by_type.items())}}


def _close(name: str, got: float, want: float) -> None:
    _require(abs(got - want) <= TOL, f"recomputed {name}={got!r} differs from the manifest's {want!r}")


def audit_against_manifest(metrics: dict, manifest: dict) -> None:
    ev = (manifest.get("metrics") or {}).get("eval")
    if ev is None:
        raise RunSkip("manifest has no metrics.eval to audit the recomputed numbers against")
    for key in ("macro_f1", "accuracy", "anomaly_accuracy"):
        if key not in ev.get("classify", {}):
            raise RunSkip(f"manifest metrics.eval.classify lacks {key}")
        _close(f"classify.{key}", metrics["classify"][key], ev["classify"][key])
    if metrics["mcq"] is not None and "mcq" in ev:
        _close("mcq.accuracy", metrics["mcq"]["accuracy"], ev["mcq"]["accuracy"])


def load_run(entry: dict, cfg: dict, root: Path) -> dict:
    """Verified run -> record (metrics + provenance) plus the image / MCQ rows kept for the paired tests."""
    run_dir = locate_run(root, entry)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise RunSkip(f"verify_manifest: {problems[:3]}")
    _require(manifest["run_name"] == entry["run_name"], f"{run_dir}: manifest run_name is {manifest['run_name']!r}")
    seed = manifest["config"]["split"]["seed"]
    space = label_space_from_manifest(manifest)
    source = entry.get("source", "predictions")
    mcq: list[dict] = []
    if source == "predictions":
        used = run_dir / "predictions.jsonl"
        rows = _read_jsonl(used)
        images = classify_images(rows, space, seed)
        mcq = [r for r in rows if r["task"] == "mcq"]
        expected = manifest["counts"]["eval_classify"]["actual"]
        if mcq:
            _require(len(mcq) == manifest["counts"]["eval_mcq"]["actual"], f"{run_dir}: mcq count != manifest")
    elif source == "probe":
        art = manifest["artifacts"].get("probe_predictions")
        if art is None:
            raise RunSkip("manifest has no probe_predictions artifact")
        used = run_dir / art["path"]
        images = probe_images(_read_jsonl(used))
        expected = manifest["counts"].get("probe_features_test", {}).get("actual", cfg["expected_common_images"])
    else:
        raise RunSkip(f"unknown source {source!r}")
    n = len(images)
    ids = [i["sample_id"] for i in images]
    _require(len(set(ids)) == n, f"{run_dir}: duplicate image ids in {used.name}")
    _require(n == expected == cfg["expected_common_images"],
             f"{run_dir}: {n} images, manifest counts {expected}, expected {cfg['expected_common_images']}")
    if mcq:
        _require(len(mcq) == cfg["expected_common_mcq"], f"{run_dir}: {len(mcq)} mcq rows, expected "
                                                          f"{cfg['expected_common_mcq']}")
    n_space = sum(len(v) for v in space.values())
    _require(n_space == cfg["expected_label_space"], f"{run_dir}: label space has {n_space} labels")
    exclude = set(cfg["type_acc_exclude_categories"])
    single = {c for c, names in space.items() if len([x for x in names if x != NORMAL_NAME]) == 1}
    _require(single == exclude, f"single-defect-type categories {sorted(single)} != excluded {sorted(exclude)}")

    metrics = {"detection": detection_metrics(images), "identification": identification_metrics(images, exclude),
               "classify": classify_metrics(images, n_space), "mcq": mcq_metrics(mcq)}
    if source == "predictions":
        audit_against_manifest(metrics, manifest)
        rouge = (((manifest["metrics"]["eval"].get("caption")) or {}).get("rouge_l_f1"))
    else:
        rouge = None
    record = {"key": entry["key"], "label": entry["label"], "run_name": entry["run_name"], "source": source,
              "required": bool(entry.get("required", False)), "run_dir": run_dir.as_posix(),
              "session": run_dir.parent.name, "run_kind": manifest["run_kind"],
              "git_commit": (manifest.get("git") or {}).get("commit"), "classify_seed": seed,
              "predictions_file": used.name, "predictions_sha256": sha256_file(used),
              "n_images": n, "audited_against_manifest": source == "predictions",
              "caption_rouge_l_f1": rouge, **metrics}
    return {"record": record, "images": images, "mcq": mcq}


# ---------------------------------------------------------------- paired tests

def _correct(image: dict, metric: str) -> bool:
    if metric == "anomaly":
        return is_defective(image["label"]) == is_defective(image["predicted"])
    return image["predicted"] == image["label"]  # classification, type_id


def paired_mcnemar(correct_a: dict[str, bool], correct_b: dict[str, bool], expected: int | None,
                   alpha: float) -> dict:
    _require(set(correct_a) == set(correct_b),
             f"runs cover different ids: {len(set(correct_a) - set(correct_b))} only in A, "
             f"{len(set(correct_b) - set(correct_a))} only in B")
    n = len(correct_a)
    if expected is not None:
        _require(n == expected, f"paired test on {n} common ids, expected {expected}")
    only_a = sum(correct_a[s] and not correct_b[s] for s in correct_a)
    only_b = sum(correct_b[s] and not correct_a[s] for s in correct_a)
    p = mcnemar_exact(only_a, only_b)
    return {"n": n, "accuracy_a": sum(correct_a.values()) / n, "accuracy_b": sum(correct_b.values()) / n,
            "both_correct": sum(correct_a[s] and correct_b[s] for s in correct_a),
            "both_wrong": sum(not correct_a[s] and not correct_b[s] for s in correct_a),
            "only_a_correct": only_a, "only_b_correct": only_b, "p_value": p, "significant": p < alpha}


def paired_report(a: dict, b: dict, cfg: dict) -> dict:
    ia, ib = {i["sample_id"]: i for i in a["images"]}, {i["sample_id"]: i for i in b["images"]}
    _require(set(ia) == set(ib), "runs cover different images")
    bad = [s for s in ia if ia[s]["label"] != ib[s]["label"]]
    _require(not bad, f"runs disagree on the GT of {bad[:3]}")
    exclude = set(cfg["type_acc_exclude_categories"])
    type_ids = [s for s in ia if is_defective(ia[s]["label"]) and ia[s]["category"] not in exclude]
    out = {"n_common": len(ia), "metrics": {}}
    for metric in ("classification", "anomaly"):
        out["metrics"][metric] = paired_mcnemar({s: _correct(ia[s], metric) for s in ia},
                                                {s: _correct(ib[s], metric) for s in ia},
                                                cfg["expected_common_images"], cfg["alpha"])
    out["metrics"]["type_id"] = paired_mcnemar({s: _correct(ia[s], "type_id") for s in type_ids},
                                               {s: _correct(ib[s], "type_id") for s in type_ids}, None, cfg["alpha"])
    if a["mcq"] and b["mcq"]:
        ma = {r["sample_id"]: r["predicted"] == r["answer"] for r in a["mcq"]}
        mb = {r["sample_id"]: r["predicted"] == r["answer"] for r in b["mcq"]}
        out["metrics"]["mcq"] = paired_mcnemar(ma, mb, cfg["expected_common_mcq"], cfg["alpha"])
    return out


# ---------------------------------------------------------------- driver

def run_summary(cfg: dict) -> dict:
    root = Path(cfg["results_root"])
    loaded, skipped_runs = {}, []
    for entry in cfg["runs"]:
        try:
            loaded[entry["key"]] = load_run(entry, cfg, root)
        except (RunSkip, AssertionError) as e:
            skipped_runs.append({"key": entry["key"], "run_name": entry["run_name"],
                                 "required": bool(entry.get("required", False)), "reason": str(e)})
    pairs, skipped_pairs = [], []
    for spec in cfg["pairs"]:
        missing = [k for k in (spec["a"], spec["b"]) if k not in loaded]
        if missing:
            skipped_pairs.append({"a": spec["a"], "b": spec["b"], "required": bool(spec.get("required", False)),
                                  "reason": f"run(s) not evaluated: {missing}"})
            continue
        try:
            pairs.append({"a": spec["a"], "b": spec["b"], "label_a": loaded[spec["a"]]["record"]["label"],
                          "label_b": loaded[spec["b"]]["record"]["label"], "required": bool(spec.get("required", False)),
                          **paired_report(loaded[spec["a"]], loaded[spec["b"]], cfg)})
        except AssertionError as e:
            skipped_pairs.append({"a": spec["a"], "b": spec["b"], "required": bool(spec.get("required", False)),
                                  "reason": str(e)})
    return {
        "script": "scripts/wave13_mcnemar_and_two_level.py",
        "git": git_info(REPO_ROOT),
        "params": {k: v for k, v in cfg.items() if k not in ("runs", "pairs")} | {
            "test": "two-sided exact McNemar on discordant pairs, log-space binomial (unseen_eval.mcnemar_exact)",
            "pairs": copy.deepcopy(cfg["pairs"]), "runs": copy.deepcopy(cfg["runs"])},
        "counts": {"runs_configured": len(cfg["runs"]), "runs_evaluated": len(loaded),
                   "runs_skipped": len(skipped_runs), "pairs_evaluated": len(pairs),
                   "pairs_skipped": len(skipped_pairs)},
        "runs": [loaded[e["key"]]["record"] for e in cfg["runs"] if e["key"] in loaded],
        "skipped_runs": skipped_runs, "pairs": pairs, "skipped_pairs": skipped_pairs,
    }


def failed_required(report: dict) -> bool:
    return any(s["required"] for s in report["skipped_runs"] + report["skipped_pairs"])


def _f(v, nd: int = 3) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _p(v: float) -> str:
    return f"{v:.3g}" if v >= 1e-3 else f"{v:.2e}"


def report_markdown(rep: dict) -> str:
    c, alpha = rep["counts"], rep["params"]["alpha"]
    lines = ["# Wave 13 two-level metrics and paired McNemar", "",
             f"- Runs: {c['runs_evaluated']} of {c['runs_configured']} evaluated, {c['runs_skipped']} skipped; "
             f"pairs: {c['pairs_evaluated']} evaluated, {c['pairs_skipped']} skipped.",
             f"- Evaluation code commit: `{(rep['git'] or {}).get('commit')}`.",
             "- Detection = `good` vs. any defect label from the classify answer (positive = defective). "
             "type_acc = exact label accuracy on defective images, categories "
             f"{rep['params']['type_acc_exclude_categories']} excluded (single defect type).",
             f"- McNemar: {rep['params']['test']}; significance at alpha = {alpha}.", "",
             "## Two-level metrics", "",
             "| Run | Det BalAcc | Defective recall | Normal recall | type_acc (excl.) | 86-way Macro-F1 | "
             "Classify Acc | MCQ Acc | ROUGE-L |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["runs"]:
        d, i, k, m = r["detection"], r["identification"], r["classify"], r["mcq"]
        lines.append(f"| {r['label']} (`{r['key']}`) | {_f(d['balanced_accuracy'])} | {_f(d['defective_recall'])} | "
                     f"{_f(d['normal_recall'])} | {_f(i['type_acc'])} | {_f(k['macro_f1'])} | {_f(k['accuracy'])} | "
                     f"{_f(m['accuracy'] if m else None)} | {_f(r['caption_rouge_l_f1'])} |")
    lines += ["", "## Paired McNemar (A vs. B)", "",
              "| A | B | Metric | N | Acc A | Acc B | only A correct | only B correct | p | sig. |",
              "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"]
    for pr in rep["pairs"]:
        for metric in PAIR_METRICS:
            x = pr["metrics"].get(metric)
            if x is None:
                continue
            lines.append(f"| `{pr['a']}` | `{pr['b']}` | {metric} | {x['n']} | {_f(x['accuracy_a'])} | "
                         f"{_f(x['accuracy_b'])} | {x['only_a_correct']} | {x['only_b_correct']} | "
                         f"{_p(x['p_value'])} | {'yes' if x['significant'] else 'no'} |")
    lines += ["", "## Deviations from spec", ""]
    lines += [f"- run `{s['key']}` ({'required' if s['required'] else 'optional'}) skipped: {s['reason']}"
              for s in rep["skipped_runs"]]
    lines += [f"- pair `{s['a']}` vs `{s['b']}` ({'required' if s['required'] else 'optional'}) skipped: "
              f"{s['reason']}" for s in rep["skipped_pairs"]]
    if not rep["skipped_runs"] and not rep["skipped_pairs"]:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wave13_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "wave13_report.md").write_text(report_markdown(rep), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 13 two-level metrics and exact paired McNemar tests.")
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
    print(json.dumps({"counts": rep["counts"],
                      "skipped_runs": [(s["key"], s["reason"]) for s in rep["skipped_runs"]],
                      "skipped_pairs": [(s["a"], s["b"], s["reason"]) for s in rep["skipped_pairs"]],
                      "mcnemar": [{"a": p["a"], "b": p["b"],
                                   **{m: {"only_a": x["only_a_correct"], "only_b": x["only_b_correct"],
                                          "p": x["p_value"]} for m, x in p["metrics"].items()}}
                                  for p in rep["pairs"]]}, indent=1, ensure_ascii=False))
    print(f"wrote {Path(cfg['out_dir']).as_posix()}/wave13_report.json and wave13_report.md")
    return 1 if failed_required(rep) else 0


if __name__ == "__main__":
    sys.exit(main())
