"""O8: frozen-feature ridge probes of Qwen2.5-VL post-merger tokens vs DINOv2 patches under MATCHED pooling and resolution.

    python scripts/o8_matched_probes.py --data-dir DATA_DIR --device cuda [--config-json CFG.json] [--out-dir DIR]

The Wave 13 baselines were not comparable: ``baseline_qwen25_vl_linear_probe`` pooled ``[mean, max]`` at 448 px,
``baseline_dinov2_linear_probe`` pooled ``[cls, mean, max]`` at 224 px. Here both towers get the same pooling (``mean``
+ ``max`` of the output tokens; Qwen2.5-VL has no CLS) and the same input sizes (224 and 448 px), on the exact
``source_image`` group split of seed 0 (no held-out types, no k-shot). Each tower keeps its own pre-processing
(mean / std) and checkpoint from its base YAML; only ``vision.image_size`` and ``probe.pooling`` are overridden, and the
overridden config is re-validated. Token grids: Qwen2.5-VL (px / 28)^2 merged tokens, DINOv2 (px / 14)^2 patches.

Probe: ``src.models.dinov2_probe.run_probe`` (closed-form ridge on one-hot 86-way category/defect labels, train-only
standardisation, lambda on val Macro-F1, test scored once), i.e. the same code path as the ``linear_probe`` runs.

Outputs in ``--out-dir``: ``o8_report.json`` (per run: config SHA256, tower checkpoint commit, expected / actual
counts, lambda sweep, test metrics, per-image test predictions) and ``o8_report.md``. Every result-defining parameter
lives in ``DEFAULT_CONFIG`` (or ``--config-json``, whose top-level keys replace the defaults) or the base YAMLs it
names. A run that cannot be evaluated as configured (weights fail to load, out of memory) is skipped as a whole and
listed with the reason; the exit code is 1 when any run was skipped.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from spatial_coordinate_probe import make_split, no_fetch  # noqa: E402  (same seed-0 group split, cache-only data)
from src.utils.manifest import git_info  # noqa: E402

SPLITS = ("train", "val", "test")

DEFAULT_CONFIG = {
    "towers": [
        {"key": "qwen25_vl", "label": "Qwen2.5-VL-3B vision (post-merger)",
         "config": "configs/baseline_qwen25_vl_linear_probe.yaml"},
        {"key": "dinov2", "label": "DINOv2-B/14 with registers",
         "config": "configs/baseline_dinov2_linear_probe.yaml"},
    ],
    "image_sizes": [224, 448],
    "pooling": ["mean", "max"],
    "expected_split_seed": 0,
    "feature_batch_size": 32,
    "out_dir": "results/o8_matched_probes",
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def matched_config(base_raw: dict, image_size: int, pooling: list[str]):
    """Base YAML with only ``vision.image_size`` / ``probe.pooling`` replaced, re-validated; returns (Cfg, diff)."""
    from src.config import validate_config

    raw = copy.deepcopy(base_raw)
    diff = {}
    if raw["vision"]["image_size"] != image_size:
        diff["vision.image_size"] = [raw["vision"]["image_size"], image_size]
    if list(raw["probe"]["pooling"]) != list(pooling):
        diff["probe.pooling"] = [list(raw["probe"]["pooling"]), list(pooling)]
    raw["vision"]["image_size"] = image_size
    raw["probe"]["pooling"] = list(pooling)
    raw["run"]["name"] = f"{raw['run']['name']}__o8_{image_size}px"
    return validate_config(raw), diff


def token_grid(family: str, image_size: int) -> int:
    """Tokens per image the probe pools over: merged 28 px cells for Qwen2.5-VL, 14 px patches for DINOv2."""
    unit = {"qwen25_vl": 28, "dinov2": 14}[family]
    _require(image_size % unit == 0, f"{family}: image_size {image_size} is not a multiple of {unit}")
    return (image_size // unit) ** 2


def probe_one(tower, cfg, splits: dict, image_root: Path, device: str, batch_size: int) -> dict:
    """Features of every split (counts and sample order asserted) -> ridge probe of ``run_probe``."""
    from torch.utils.data import DataLoader

    from src.data.defect_dataset import ImageRecordDataset, collate_images
    from src.models.dinov2_probe import extract_features, run_probe

    feats, counts = {}, {}
    for split in SPLITS:
        loader = DataLoader(ImageRecordDataset(splits[split], image_root, cfg.vision), batch_size=batch_size,
                            shuffle=False, collate_fn=collate_images)
        x, samples = extract_features(tower, loader, list(cfg.probe.pooling), device)
        counts[split] = {"expected": len(splits[split]), "actual": len(samples)}
        _require(len(samples) == len(splits[split]) == x.shape[0], f"{split}: {counts[split]}")
        _require([s["sample_id"] for s in samples] == [r["sample_id"] for r in splits[split]],
                 f"{split}: extracted images differ from the split records")
        feats[split] = (x, [s["label"] for s in samples])
    probe = run_probe(feats["train"], feats["val"], feats["test"], cfg.probe, cfg.run.seed)
    probe["test_predictions"] = [{"sample_id": r["sample_id"], "label": r["label"], "predicted": p}
                                 for r, p in zip(splits["test"], probe["test_predictions"], strict=True)]
    probe["counts"] = counts
    return probe


def run_all(cfg: dict, data_dir: str | Path, device: str, repo_root: Path = REPO_ROOT) -> dict:
    import torch

    from src.config import config_sha256, data_signature, read_yaml, validate_config
    from src.data.download_mmad import dataset_dir, prepare_dataset
    from src.models.stitched_vlm import build_vision_tower

    bases = {}
    for t in cfg["towers"]:
        path = Path(t["config"])
        path = path if path.is_absolute() else repo_root / path
        raw = read_yaml(path)
        bases[t["key"]] = (path, raw, validate_config(raw))
    ref_path, _, ref = next(iter(bases.values()))
    for key, (path, _, base) in bases.items():
        _require(data_signature(base) == data_signature(ref), f"{key}: data section differs from {ref_path.name}")
        _require(base.split.to_dict() == ref.split.to_dict(), f"{key}: split section differs from {ref_path.name}")
        _require(base.run.seed == ref.run.seed, f"{key}: run.seed differs from {ref_path.name}")

    records, _ = prepare_dataset(ref, data_dir, no_fetch)
    splits = make_split(ref, records, cfg["expected_split_seed"])
    image_root = dataset_dir(ref, data_dir)
    split_sizes = {s: len(splits[s]) for s in SPLITS}

    runs, skipped = [], []
    for t in cfg["towers"]:
        path, raw, base = bases[t["key"]]
        try:
            tower, _, vinfo = build_vision_tower(base, device)
        except (OSError, torch.cuda.OutOfMemoryError) as exc:  # whole tower skipped, reason recorded
            skipped += [{"key": f"{t['key']}@{px}px", "reason": f"tower load failed: {exc!r}"}
                        for px in cfg["image_sizes"]]
            continue
        for px in cfg["image_sizes"]:
            key = f"{t['key']}@{px}px"
            mcfg, diff = matched_config(raw, px, cfg["pooling"])
            try:
                probe = probe_one(tower, mcfg, splits, image_root, device, cfg["feature_batch_size"])
            except torch.cuda.OutOfMemoryError as exc:
                skipped.append({"key": key, "reason": f"out of memory: {exc!r}"})
                torch.cuda.empty_cache()
                continue
            runs.append({"key": key, "tower": t["key"], "label": t["label"], "family": mcfg.vision.family,
                         "image_size": px, "n_tokens": token_grid(mcfg.vision.family, px),
                         "base_config": {"path": path.as_posix(), "sha256": config_sha256(base)},
                         "config_sha256": config_sha256(mcfg), "config_diff_vs_base": diff,
                         "vision": mcfg.vision.to_dict(), "tower_info": vinfo, **probe})
        del tower
        if device == "cuda":
            torch.cuda.empty_cache()

    by_key = {r["key"]: r for r in runs}
    deltas = []
    for px in cfg["image_sizes"]:
        q, d = by_key.get(f"qwen25_vl@{px}px"), by_key.get(f"dinov2@{px}px")
        if q and d:
            _require(q["labels"] == d["labels"], f"{px}px: label sets differ")
            deltas.append({"image_size": px, "dinov2_minus_qwen_test_macro_f1": d["test_macro_f1"] - q["test_macro_f1"],
                           "dinov2_minus_qwen_test_accuracy": d["test_accuracy"] - q["test_accuracy"]})
    return {"config": cfg, "git": git_info(repo_root),
            "data": {"dataset_dir": image_root.as_posix(), "n_records": len(records), "split_sizes": split_sizes,
                     "split_seed": ref.split.seed, "data_signature": data_signature(ref)},
            "runs": runs, "matched_deltas": deltas, "skipped_runs": skipped,
            "counts": {"runs_configured": len(cfg["towers"]) * len(cfg["image_sizes"]), "runs_done": len(runs),
                       "runs_skipped": len(skipped)}}


def report_markdown(rep: dict) -> str:
    d = rep["data"]
    pool = " + ".join(rep["config"]["pooling"])
    lines = ["# O8: matched-pooling, matched-resolution frozen-feature probes", "",
             f"- Code commit: `{(rep['git'] or {}).get('commit')}`.",
             f"- Split `source_image`, seed {d['split_seed']}; train / val / test = {d['split_sizes']['train']} / "
             f"{d['split_sizes']['val']} / {d['split_sizes']['test']} images.",
             f"- Pooling `{pool}` for both towers; ridge on 86-way category/defect labels, lambda on val Macro-F1, "
             "test scored once (`src.models.dinov2_probe.run_probe`).", "",
             "## Test", "",
             "| Tower | px | Tokens | Feat dim | lambda | Val F1 (best) | Test Macro-F1 | Test Acc | Majority Acc |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["runs"]:
        lines.append(f"| {r['label']} | {r['image_size']} | {r['n_tokens']} | {r['feature_dim']} | {r['best_lambda']} | "
                     f"{r['val_macro_f1_by_lambda'][str(r['best_lambda'])]:.3f} | {r['test_macro_f1']:.3f} | "
                     f"{r['test_accuracy']:.3f} | {r['majority_class_accuracy']:.3f} |")
    lines += ["", "## DINOv2 minus Qwen2.5-VL at matched resolution", "",
              "| px | Delta Macro-F1 | Delta Acc |", "| ---: | ---: | ---: |"]
    lines += [f"| {x['image_size']} | {x['dinov2_minus_qwen_test_macro_f1']:+.3f} | "
              f"{x['dinov2_minus_qwen_test_accuracy']:+.3f} |" for x in rep["matched_deltas"]]
    lines += ["", "## Provenance", ""]
    lines += [f"- `{r['key']}`: base `{r['base_config']['path']}`, overrides {r['config_diff_vs_base'] or 'none'}, "
              f"config SHA256 `{r['config_sha256']}`, checkpoint `{r['tower_info'].get('model_id')}` commit "
              f"`{r['tower_info'].get('commit')}`." for r in rep["runs"]]
    lines += ["", "## Deviations from spec", ""]
    lines += [f"- run `{s['key']}` skipped: {s['reason']}" for s in rep["skipped_runs"]] or ["None."]
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "o8_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "o8_report.md").write_text(report_markdown(rep), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="O8 matched-pooling / matched-resolution probes: Qwen2.5-VL vs DINOv2.")
    ap.add_argument("--data-dir", required=True, help="dataset cache root of the experiments (read-only, no download)")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--out-dir")
    ap.add_argument("--config-json", type=Path, help="JSON whose top-level keys replace DEFAULT_CONFIG's")
    args = ap.parse_args(argv)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config_json:
        cfg.update(json.loads(args.config_json.read_text(encoding="utf-8")))
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    rep = run_all(cfg, args.data_dir, args.device)
    write_report(rep, Path(cfg["out_dir"]))
    print(json.dumps({"counts": rep["counts"], "skipped_runs": rep["skipped_runs"]}, indent=1, ensure_ascii=False))
    print(f"wrote {Path(cfg['out_dir']).as_posix()}/o8_report.json and o8_report.md")
    return 1 if rep["skipped_runs"] else 0


if __name__ == "__main__":
    sys.exit(main())
