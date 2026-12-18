"""Evaluate Stage-1-only projectors (attached directly to frozen VL-3B LM, no Stage 2 / no LoRA).

    python scripts/eval_stage1_only.py --data-dir DATA_DIR --device cuda
        [--results-root results] [--out-dir results/stage1_only_eval]

Per run of ``RUNS``: ``run_manifest.json`` must verify, ``stage1_projector.pt`` must hash to the manifest's SHA256,
the dataset cache must be the run's (``records_sha256``) and the rebuilt eval samples must equal the manifest's
``eval_<task>`` counts. The StitchedVLM is rebuilt from the manifest's config with ``llm.lora`` removed (Stage 1 never
trains LoRA and ``lora_B`` starts at zero, so the Stage 1 model had an identity LoRA), the Stage 1 projector is
loaded, and the eval split, the projected-token cosine, the ``different_label`` swap and the label-free swap are run
on the same samples / subset as ``pipeline.run_stitch``.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.config import config_sha256, validate_config
from src.data.defect_dataset import DefectDataset, build_task_samples, label_space
from src.data.download_mmad import dataset_dir, prepare_dataset
from src.engine.diagnostics import (
    collect_tokens,
    cosine_report,
    diagnose_sample_subset,
    image_swap_reports,
    label_free_swap_report,
)
from src.engine.evaluator import StitchedScorer, evaluate_samples
from src.engine.pipeline import split_with_holdout
from src.engine.trainer import load_projector
from src.models.stitched_vlm import build_stitched_vlm
from src.utils.manifest import git_info, sha256_file, verify_manifest

RUNS = [
    (
        "resampler_2stage_frozen_s1",
        "w14l4-vl3b-2stage-frozen-e5",
        "stitch_dinov2_resampler_2stage_vl3b__bf16__epochs5",
    ),
    (
        "mlp_2stage_frozen_s1",
        "w15l4-vl3b-mlp-2stage-e5",
        "stitch_dinov2_mlp_2stage_vl3b__bf16__epochs5",
    ),
    (
        "resampler_2stage_lora_s1",
        "w13l4-vl3b-2stage-lora-e5",
        "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5",
    ),
]


def no_fetch(filename: str):
    raise FileNotFoundError(f"{filename}: this script reads the cached dataset only (run download_mmad first)")


def _compute_binary_and_type_acc(preds: list[dict], samples: list[dict]) -> dict:
    """Classify predictions (``predicted`` is the option letter) -> binary good / defective and defect-type acc."""
    by_id = {s["sample_id"]: s for s in samples}
    cls_preds = [p for p in preds if p.get("task") == "classify"]
    tp = fn = fp = tn = 0
    type_ok = type_total = 0
    for p in cls_preds:
        s = by_id[p["sample_id"]]
        gt = p["label"]
        pr = f"{s['category']}/{s['options'][p['predicted']]}"
        gt_is_good = gt.endswith("/good")
        pr_is_good = pr.endswith("/good")
        if not gt_is_good and not pr_is_good:
            tp += 1
        elif not gt_is_good and pr_is_good:
            fn += 1
        elif gt_is_good and not pr_is_good:
            fp += 1
        else:
            tn += 1
        # type acc: defective images only, excluding toothbrush (1 defect type)
        if not gt_is_good and not gt.startswith("toothbrush/"):
            type_total += 1
            if pr == gt:
                type_ok += 1
    def_rec = tp / max(tp + fn, 1)
    norm_rec = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (def_rec + norm_rec)
    bin_acc = (tp + tn) / max(tp + fn + fp + tn, 1)
    type_acc = type_ok / max(type_total, 1)
    return {
        "binary_acc": bin_acc,
        "det_bal_acc": bal_acc,
        "defective_recall": def_rec,
        "normal_recall": norm_rec,
        "type_acc": type_acc,
        "type_n": type_total,
        "tp_fn_fp_tn": [tp, fn, fp, tn],
    }


def eval_one(key: str, session: str, run_name: str, results_root: Path, data_dir: Path, device: str, out_dir: Path) -> dict:
    run_dir = results_root / session / run_name
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # only run_manifest.json + stage1_projector.pt travel to Colab: other artifacts may be absent (not mismatched)
    absent = tuple(f"artifact '{n}' missing at" for n in manifest["artifacts"] if n != "stage1_projector")
    problems = [p for p in verify_manifest(manifest, run_dir) if not p.startswith(absent)]
    if problems:
        raise ValueError(f"{key}: manifest does not verify: {problems}")
    cfg_dict = copy.deepcopy(manifest["config"])
    # Ensure LoRA is NOT applied (pure Stage 1 projector + frozen LM)
    cfg_dict["llm"].pop("lora", None)
    cfg = validate_config(cfg_dict)

    s1_art = manifest["artifacts"]["stage1_projector"]
    s1_path = run_dir / s1_art["path"]
    s1_sha = s1_art["sha256"]
    got_sha = sha256_file(s1_path)
    if got_sha != s1_sha:
        raise ValueError(f"stage1_projector.pt sha mismatch for {key}: {got_sha} != {s1_sha}")

    records, data_manifest = prepare_dataset(cfg, data_dir, no_fetch)
    if data_manifest["records_sha256"] != manifest["data"]["data_manifest"]["records_sha256"]:
        raise ValueError(f"{key}: the dataset cache is not the run's dataset (records_sha256 differs)")
    image_root = dataset_dir(cfg, data_dir)
    splits, holdout = split_with_holdout(cfg, records)
    if holdout is not None:
        raise ValueError(f"{key}: held-out defect run, not supported here")
    eval_samples = build_task_samples(splits[cfg.eval.split], list(cfg.data.tasks), list(cfg.data.mcq_types),
                                      cfg.prompt, label_space(records), cfg.split.seed)
    counts: dict[str, int] = {}
    for s in eval_samples:
        counts[s["task"]] = counts.get(s["task"], 0) + 1
    expected = {k[len("eval_"):]: c["actual"] for k, c in manifest["counts"].items() if k.startswith("eval_")}
    assert counts == expected, f"{key}: rebuilt eval samples per task {counts} != manifest {expected}"

    model, tokenizer, info = build_stitched_vlm(cfg, device)
    for part in ("vision", "llm"):
        recorded = manifest["models"][part].get("commit")
        if recorded is not None and info[part]["commit"] != recorded:
            raise ValueError(f"{key}: {part} commit {info[part]['commit']} != the run's {recorded}")
    assert model.n_visual == manifest["models"]["n_visual_tokens"], f"{key}: visual token count differs"
    s1_meta = load_projector(model.projector, s1_path, s1_sha)
    if s1_meta.get("config_sha256") != manifest["config_sha256"]:
        raise ValueError(f"{key}: stage1_projector.pt was trained under config {s1_meta.get('config_sha256')}, "
                         f"the manifest says {manifest['config_sha256']}")
    model.eval()

    semantic_view = cfg.vision_semantic if "vision_semantic" in cfg else None

    def make_dataset(items, with_answer):
        return DefectDataset(items, image_root, tokenizer, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual,
                             with_answer, semantic_view)

    scorer = StitchedScorer(model, tokenizer, make_dataset, cfg.eval, cfg.chat.answer_suffix)
    metrics, preds = evaluate_samples(scorer, eval_samples, cfg.eval)
    assert metrics["n_samples"] == expected, f"{key}: scored {metrics['n_samples']} != expected {expected}"

    # Save predictions
    pred_path = out_dir / f"predictions_{key}.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    bin_type = _compute_binary_and_type_acc(preds, eval_samples)

    # Diagnostics: cosine + swap + label-free swap (same subset as pipeline.run_stitch)
    d = cfg.diagnostics
    diag = diagnose_sample_subset([s for s in eval_samples if s["answer"] is not None], d.n_images, d.swap_seed)
    first_per_image = list({s["image_relpath"]: s for s in reversed(diag)}.values())
    raw, proj, tok_samples, _ = collect_tokens(
        model, scorer.loader(first_per_image, False, "right", cfg.eval.batch_size)
    )
    assert len(tok_samples) == len(first_per_image), f"{key}: cosine covered {len(tok_samples)} images"
    labels = [s["label"] for s in tok_samples]
    cos_rep = cosine_report(proj, labels)
    swap_reports, _ = image_swap_reports(scorer, diag, ["different_label"], d.swap_seed, records)
    lf_rep, _ = label_free_swap_report(scorer, diag, d.swap_seed, records)
    assert swap_reports["different_label"]["n_samples"] == lf_rep["n_samples"] == len(diag)

    del model, scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mcq_by_type = metrics.get("mcq", {}).get("accuracy_by_type", {})
    cls_m = metrics.get("classify", {})
    cap_m = metrics.get("caption", {})

    return {
        "key": key,
        "session": session,
        "run_name": run_name,
        "run_manifest_sha256": sha256_file(manifest_path),
        "config_sha256_trained": manifest["config_sha256"],
        "config_sha256_eval_no_lora": config_sha256(cfg),
        "stage1_projector_sha256": s1_sha,
        "models": {k: info[k] for k in ("vision", "llm")},
        "n_visual_tokens": info["n_visual_tokens"],
        "counts": {"eval": {"expected": expected, "actual": metrics["n_samples"]},
                   "swap_samples": {"expected": len(diag), "actual": lf_rep["n_samples"]},
                   "cosine_images": {"expected": len(first_per_image), "actual": len(tok_samples)}},
        "det_bal_acc": bin_type["det_bal_acc"],
        "binary_acc": bin_type["binary_acc"],
        "normal_recall": bin_type["normal_recall"],
        "defective_recall": bin_type["defective_recall"],
        "type_acc": bin_type["type_acc"],
        "type_n": bin_type["type_n"],
        "tp_fn_fp_tn": bin_type["tp_fn_fp_tn"],
        "macro_f1": cls_m.get("macro_f1"),
        "mcq_anomaly": mcq_by_type.get("Anomaly Detection"),
        "mcq_cls": mcq_by_type.get("Defect Classification"),
        "mcq_loc": mcq_by_type.get("Defect Localization"),
        "mcq_desc": mcq_by_type.get("Defect Description"),
        "caption_bleu4": cap_m.get("bleu4"),
        "caption_rouge_l": cap_m.get("rouge_l"),
        "cross_image_cos": cos_rep.get("pooled_cosine_mean"),
        "swap_delta_nll": swap_reports["different_label"]["delta_nll_mean"],
        "label_free_swap_delta_nll": lf_rep["delta_nll_mean"],
        "label_free_flip_rate": lf_rep.get("flip_rate"),
        "metrics_eval": metrics,
        "swap_different_label": swap_reports["different_label"],
        "label_free_swap": lf_rep,
        "cosine_projected": cos_rep,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage1_only_eval"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, session, run_name in RUNS:
        print(f"=== Evaluating Stage-1-only: {key} ({session}/{run_name}) ===", flush=True)
        row = eval_one(key, session, run_name, args.results_root, args.data_dir, args.device, args.out_dir)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items()
                          if k not in ("metrics_eval", "swap_different_label", "label_free_swap", "cosine_projected")},
                         indent=2), flush=True)

    (args.out_dir / "stage1_only_report.json").write_text(
        json.dumps({"git": git_info(REPO_ROOT), "runs": rows}, indent=2), encoding="utf-8"
    )

    lines = [
        "# Stage-1-Only + Frozen VL-3B LM Evaluation",
        "",
        "| run | Det. bal. acc | Binary acc | type acc | MCQ cls | 86-way macro-F1 | cross-image cos | swap ΔNLL | label-free swap ΔNLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['key']}` | {r['det_bal_acc']:.3f} | {r['binary_acc']:.3f} | {r['type_acc']:.3f} | "
            f"{(r['mcq_cls'] or 0):.3f} | {(r['macro_f1'] or 0):.3f} | {(r['cross_image_cos'] or 0):.3f} | "
            f"{r['swap_delta_nll']:.3f} | {r['label_free_swap_delta_nll']:.3f} |"
        )
    (args.out_dir / "stage1_only_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
