"""Seen-defect binary detection AUROC (defective = positive, normal = negative) on the seed-0 DS-MVTec test split.

    python scripts/seen_detection_auroc.py --device cuda [--config-json configs/eval/seen_detection_auroc.json]

One split (``source_image`` group split, seed 0, 302 test images), one metric, every detector:

- ``knn_{px}``      PatchCore-style DINOv2 patch kNN: max over the image's patches of the distance to the nearest
                    patch of the same category's *training* normal images (``unseen_eval.knn_max_patch_scores``).
- ``dinov2_probe_{px}``  ridge probe on frozen pooled DINOv2 features (base YAML ``baseline_dinov2_linear_probe``,
                    only ``vision.image_size`` overridden), lambda picked on val Macro-F1 (``run_probe``), score =
                    max over the category's defect labels of score(d) - score(<category>/good)
                    (``unseen_eval.probe_margin_scores``).
- hard-label probes (``hard_label_probes``): only the argmax label is saved, so the score is binary
                    (predicted label != <category>/good) and its AUROC equals its balanced accuracy.
- VLM runs (``vlm_runs``): 1 - p(good) of the saved classify letter log-probs, softmax over the sample's own options
                    at T = 1 (``unseen_eval.p_good``); options rebuilt with ``classify_options`` and checked against
                    every saved ``answer`` letter. No model is loaded.

Reported: pooled AUROC over the 302 images, per-object AUROC and their macro mean over the 15 categories (MVTec AD
convention), and binary balanced accuracy at each detector's own operating point: argmax for the VLMs and the
hard-label probes, margin > 0 for the ridge probes, and for kNN one global threshold picked on val (max balanced
accuracy) and applied once to test. Every result-defining parameter lives in ``configs/eval/seen_detection_auroc.json``.
A detector that cannot be computed as configured is skipped as a whole and listed with the reason (exit code 1).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from o8_matched_probes import matched_config  # noqa: E402  (base YAML + image_size override, re-validated)
from spatial_coordinate_probe import make_split, no_fetch  # noqa: E402  (same seed-0 group split, cache-only data)
from src.engine.unseen_eval import auroc, knn_max_patch_scores, p_good, probe_margin_scores  # noqa: E402
from src.utils.manifest import git_info, sha256_file  # noqa: E402

SPLITS = ("train", "val", "test")
DATA_KEYS = ("source", "hf_repo_id", "hf_revision", "annotation_file", "annotation_sha256", "subset", "archive_file",
             "archive_sha256", "categories", "max_images_per_label", "selection_seed", "caption_source",
             "caption_file", "normal_caption")


class RunSkip(Exception):
    """A detector that cannot be evaluated as configured; skipped whole, reason recorded."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def balanced_accuracy(flag, positive) -> float:
    flag, positive = np.asarray(flag, dtype=bool), np.asarray(positive, dtype=bool)
    return float(0.5 * (flag[positive].mean() + (~flag[~positive]).mean()))


def summarise(scores: np.ndarray, flags: np.ndarray, test: list[dict]) -> dict:
    """Pooled AUROC, per-object AUROC + macro mean, balanced accuracy, TPR / TNR on the test records."""
    pos = np.array([r["is_anomalous"] for r in test])
    cats = np.array([r["category"] for r in test])
    per_obj = {}
    for c in sorted(set(cats)):
        m = cats == c
        a = auroc(scores[m], pos[m])
        _require(a is not None, f"category {c}: test split lacks normal or defective images")
        per_obj[c] = a
    return {"pooled_auroc": auroc(scores, pos), "per_object_mean_auroc": float(np.mean(list(per_obj.values()))),
            "balanced_accuracy": balanced_accuracy(flags, pos), "tpr": float(flags[pos].mean()),
            "tnr": float((~flags[~pos]).mean()), "per_object_auroc": per_obj}


def best_threshold(scores: np.ndarray, positive: np.ndarray) -> float:
    """Threshold t (flag = score > t) maximising balanced accuracy; ties go to the larger t."""
    cands = np.concatenate([[-np.inf], np.unique(scores)])
    bas = [balanced_accuracy(scores > t, positive) for t in cands]
    best = max(range(len(cands)), key=lambda i: (bas[i], cands[i]))
    return float(cands[best])


# ---------------------------------------------------------------- DINOv2 detectors (GPU, frozen tower only)

def dinov2_detectors(base_raw: dict, px: int, splits: dict, image_root: Path, cfg: dict, device: str) -> list[dict]:
    import torch
    from torch.utils.data import DataLoader

    from src.config import config_sha256
    from src.data.defect_dataset import ImageRecordDataset, collate_images
    from src.models.dinov2_probe import extract_features, run_probe
    from src.models.stitched_vlm import build_vision_tower

    mcfg, diff = matched_config(base_raw, px, list(base_raw["probe"]["pooling"]))
    tower, _, vinfo = build_vision_tower(mcfg, device)
    prov = {"config_diff_vs_base": diff, "config_sha256": config_sha256(mcfg), "vision": mcfg.vision.to_dict(),
            "tower_info": vinfo}
    test = splits["test"]
    out = []

    feats = {}
    for split in SPLITS:
        loader = DataLoader(ImageRecordDataset(splits[split], image_root, mcfg.vision),
                            batch_size=cfg["feature_batch_size"], shuffle=False, collate_fn=collate_images)
        x, samples = extract_features(tower, loader, list(mcfg.probe.pooling), device)
        _require([s["sample_id"] for s in samples] == [r["sample_id"] for r in splits[split]],
                 f"{split}: extracted images differ from the split records")
        feats[split] = x
    labels = {s: [r["label"] for r in splits[s]] for s in SPLITS}
    probe = run_probe((feats["train"], labels["train"]), (feats["val"], labels["val"]),
                      (feats["test"], labels["test"]), mcfg.probe, mcfg.run.seed)
    margin = probe_margin_scores(feats["train"], labels["train"], feats["test"], [r["category"] for r in test],
                                 mcfg.probe, probe["best_lambda"], mcfg.run.seed)
    hard_defect = np.array([not p.endswith("/good") for p in probe["test_predictions"]])
    s = summarise(margin, margin > 0, test)
    s["argmax_86way_balanced_accuracy"] = balanced_accuracy(hard_defect, [r["is_anomalous"] for r in test])
    out.append({"key": f"dinov2_probe_{px}", "family": "probe",
                "label": f"DINOv2 ridge probe ({px} px, {'+'.join(mcfg.probe.pooling)})",
                "score": "max_d score(d) - score(good), own category", "operating_point": "margin > 0",
                "best_lambda": probe["best_lambda"], "test_macro_f1_86way": probe["test_macro_f1"],
                "n_test": len(test), **s, "provenance": prov})

    eval_recs = splits["val"] + test
    knn = knn_max_patch_scores(tower, mcfg.vision, splits["train"], eval_recs, image_root, cfg["knn_batch_size"], device)
    _require(len(knn) == len(eval_recs), "kNN count mismatch")
    val_s = np.array([knn[r["sample_id"]] for r in splits["val"]])
    t = best_threshold(val_s, np.array([r["is_anomalous"] for r in splits["val"]]))
    test_s = np.array([knn[r["sample_id"]] for r in test])
    out.append({"key": f"knn_{px}", "family": "knn", "label": f"DINOv2 patch kNN, PatchCore-style ({px} px)",
                "score": "max patch distance to same-category train normal bank",
                "operating_point": f"val-tuned global threshold {t:.4f}", "n_test": len(test),
                **summarise(test_s, test_s > t, test), "provenance": prov})
    del tower
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- saved outputs (no model)

def run_dir(entry: dict, results_root: Path) -> Path:
    d = results_root / entry["session"] / entry["run_name"]
    if not d.is_dir():
        raise RunSkip(f"run folder {d.as_posix()} not found")
    return d


def check_manifest(d: Path, ref_raw: dict) -> dict:
    """The run's data section (download-defining keys) and split section must equal the reference config's."""
    mpath = d / "run_manifest.json"
    if not mpath.exists():
        raise RunSkip("run_manifest.json missing")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    c = m["config"]
    for k in DATA_KEYS:
        if c["data"].get(k) != ref_raw["data"].get(k):
            raise RunSkip(f"data.{k} differs from the reference config: {c['data'].get(k)!r}")
    for k in ("group_key", "ratios", "seed", "k_shot"):
        if c["split"].get(k) != ref_raw["split"].get(k):
            raise RunSkip(f"split.{k} differs from the reference config: {c['split'].get(k)!r}")
    if c["split"].get("holdout_defects") or c["run"].get("sanity", "none") != "none":
        raise RunSkip("run uses held-out defects or a sanity shuffle")
    return {"run_dir": d.as_posix(), "manifest_sha256": sha256_file(mpath), "status": m.get("status"),
            "git": m.get("git")}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def vlm_detector(entry: dict, results_root: Path, ref_raw: dict, test: list[dict], space: dict, seed: int) -> dict:
    from src.data.defect_dataset import classify_options

    d = run_dir(entry, results_root)
    prov = check_manifest(d, ref_raw)
    ppath = d / "predictions.jsonl"
    rows = {r["sample_id"]: r for r in read_jsonl(ppath) if r.get("task") == "classify"}
    _require(len(rows) == len(test), f"{entry['key']}: {len(rows)} classify rows, expected {len(test)}")
    scores, flags = [], []
    for r in test:
        row = rows.get(f"{r['sample_id']}::classify")
        _require(row is not None, f"{entry['key']}: no classify row for {r['sample_id']}")
        lp = row.get("letter_logprobs")
        if not lp:
            raise RunSkip("classify rows carry no letter_logprobs")
        opts = classify_options(r["sample_id"], r["category"], space, seed)
        truth = [k for k, v in opts.items() if v == r["defect"]]
        _require(truth == [row["answer"]], f"{entry['key']}: rebuilt options disagree with the saved answer letter "
                                           f"for {r['sample_id']} ({opts}, answer {row['answer']})")
        pg = p_good(lp, opts)
        top = max(lp, key=lp.get)
        _require(top == row["predicted"], f"{entry['key']}: argmax letter != saved prediction for {r['sample_id']}")
        scores.append(1.0 - pg)
        flags.append(opts[top] != "good")
    s = summarise(np.array(scores), np.array(flags), test)
    return {"key": entry["key"], "family": "vlm", "label": entry["run_name"], "score": "1 - p(good), T = 1",
            "operating_point": "argmax option letter != good", "n_test": len(test), **s,
            "provenance": {**prov, "predictions_sha256": sha256_file(ppath)}}


def hard_probe_detector(entry: dict, results_root: Path, ref_raw: dict, test: list[dict]) -> dict:
    d = run_dir(entry, results_root)
    prov = check_manifest(d, ref_raw)
    ppath = d / "probe_predictions.jsonl"
    rows = {r["sample_id"]: r for r in read_jsonl(ppath)}
    _require(len(rows) == len(test), f"{entry['key']}: {len(rows)} probe rows, expected {len(test)}")
    flags = []
    for r in test:
        row = rows.get(r["sample_id"])
        _require(row is not None and row["label"] == r["label"], f"{entry['key']}: row mismatch at {r['sample_id']}")
        flags.append(not row["predicted"].endswith("/good"))
    flags = np.array(flags)
    return {"key": entry["key"], "family": "probe_hard", "label": entry["label"],
            "score": "binary (argmax label != good); AUROC = balanced accuracy",
            "operating_point": "argmax 86-way label != <category>/good", "n_test": len(test),
            **summarise(flags.astype(np.float64), flags, test),
            "provenance": {**prov, "probe_predictions_sha256": sha256_file(ppath)}}


# ---------------------------------------------------------------- driver and report

def run_all(cfg: dict, device: str) -> dict:
    import torch

    from src.config import data_signature, read_yaml, validate_config
    from src.data.defect_dataset import label_space
    from src.data.download_mmad import dataset_dir, prepare_dataset

    ref_path = REPO_ROOT / cfg["reference_config"]
    ref_raw = read_yaml(ref_path)
    ref = validate_config(ref_raw)
    records, data_manifest = prepare_dataset(ref, cfg["data_dir"], no_fetch)
    image_root = dataset_dir(ref, cfg["data_dir"])
    splits = make_split(ref, records, cfg["expected_split_seed"])
    sizes = {s: len(splits[s]) for s in SPLITS}
    _require(sizes == cfg["expected_split_sizes"], f"split sizes {sizes} != expected {cfg['expected_split_sizes']}")
    test = splits["test"]
    space = label_space(records)
    results_root = REPO_ROOT / cfg["results_root"]

    detectors, skipped = [], []
    for px in cfg["dinov2_image_sizes"]:
        try:
            detectors += dinov2_detectors(ref_raw, px, splits, image_root, cfg, device)
        except (OSError, torch.cuda.OutOfMemoryError) as exc:
            skipped.append({"key": f"dinov2_probe_{px} + knn_{px}", "reason": repr(exc)})
            if device == "cuda":
                torch.cuda.empty_cache()
    for e in cfg["hard_label_probes"]:
        try:
            detectors.append(hard_probe_detector(e, results_root, ref_raw, test))
        except RunSkip as exc:
            skipped.append({"key": e["key"], "reason": str(exc)})
    for e in cfg["vlm_runs"]:
        try:
            detectors.append(vlm_detector(e, results_root, ref_raw, test, space, ref.split.seed))
        except RunSkip as exc:
            skipped.append({"key": e["key"], "reason": str(exc)})

    n_pos = sum(r["is_anomalous"] for r in test)
    per_cat = defaultdict(lambda: [0, 0])
    for r in test:
        per_cat[r["category"]][int(r["is_anomalous"])] += 1
    n_configured = 2 * len(cfg["dinov2_image_sizes"]) + len(cfg["hard_label_probes"]) + len(cfg["vlm_runs"])
    return {"config": cfg, "git": git_info(REPO_ROOT),
            "data": {"dataset_dir": image_root.as_posix(), "data_signature": data_signature(ref),
                     "records_sha256": data_manifest.get("records_sha256"), "n_records": len(records),
                     "split_seed": ref.split.seed, "split_sizes": sizes, "n_test_defective": n_pos,
                     "n_test_normal": len(test) - n_pos,
                     "test_per_category_normal_defective": {c: v for c, v in sorted(per_cat.items())}},
            "detectors": detectors, "skipped": skipped,
            "counts": {"configured": n_configured, "done": len(detectors), "skipped": len(skipped)}}


def report_markdown(rep: dict) -> str:
    d = rep["data"]
    lines = ["# Seen-defect binary detection AUROC (DS-MVTec, seed-0 test split)", "",
             f"- Code commit `{(rep['git'] or {}).get('commit')}` (dirty: {(rep['git'] or {}).get('dirty')}).",
             f"- Split `source_image`, seed {d['split_seed']}; test = {d['split_sizes']['test']} images "
             f"({d['n_test_defective']} defective, {d['n_test_normal']} normal), 15 categories.",
             f"- Dataset cache `{d['dataset_dir']}` (signature `{d['data_signature']}`).",
             "- Positive = defective. Per-object mean = macro mean of the 15 per-category AUROCs (MVTec AD convention).",
             "", "| Detector | Score | Pooled AUROC | Per-object mean AUROC | Balanced acc | TPR | TNR | Operating point |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for x in rep["detectors"]:
        lines.append(f"| `{x['key']}` | {x['score']} | {x['pooled_auroc']:.3f} | {x['per_object_mean_auroc']:.3f} | "
                     f"{x['balanced_accuracy']:.3f} | {x['tpr']:.3f} | {x['tnr']:.3f} | {x['operating_point']} |")
    cats = sorted(rep["data"]["test_per_category_normal_defective"])
    lines += ["", "## Per-object AUROC", "",
              "| Category | n normal / defective | " + " | ".join(f"`{x['key']}`" for x in rep["detectors"]) + " |",
              "| :--- | ---: | " + " | ".join("---:" for _ in rep["detectors"]) + " |"]
    for c in cats:
        nn, nd = rep["data"]["test_per_category_normal_defective"][c]
        lines.append(f"| {c} | {nn} / {nd} | " + " | ".join(f"{x['per_object_auroc'][c]:.3f}" for x in rep["detectors"])
                     + " |")
    lines += ["", "## Notes", ""]
    for x in rep["detectors"]:
        if x["family"] == "probe":
            lines.append(f"- `{x['key']}`: lambda {x['best_lambda']}, 86-way test Macro-F1 {x['test_macro_f1_86way']:.3f}; "
                         f"balanced acc of the 86-way argmax (any label != good) {x['argmax_86way_balanced_accuracy']:.3f}.")
    lines += ["", "## Deviations from spec", ""]
    lines += [f"- `{s['key']}` skipped: {s['reason']}" for s in rep["skipped"]] or ["None."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seen-defect binary detection AUROC on the seed-0 DS-MVTec test split.")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--config-json", type=Path, default=REPO_ROOT / "configs/eval/seen_detection_auroc.json")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
    rep = run_all(cfg, args.device)
    rep["config_path"] = args.config_json.as_posix()
    rep["config_sha256"] = sha256_file(args.config_json)
    out = REPO_ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "seen_detection_auroc_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "seen_detection_auroc_report.md").write_text(report_markdown(rep), encoding="utf-8")
    print(report_markdown(rep))
    return 1 if rep["skipped"] else 0


if __name__ == "__main__":
    sys.exit(main())
