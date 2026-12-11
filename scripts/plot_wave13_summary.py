"""Wave 13: two public-facing figures from the completed same-LM (Qwen2.5-VL-3B) L4 / bf16 run manifests.

    python scripts/plot_wave13_summary.py [--results-dir results] [--out-dir docs/figures]

1. ``wave13_same_lm_comparison.png``: 86-way classify Macro-F1 and caption ROUGE-L side by side for the runs in
   ``RUNS`` (native zero-shot, native LoRA 5 epochs, Qwen2.5-VL probe ceiling, stitched VL-3B frozen, stitched VL-3B
   LoRA 5 epochs, DINOv2 probe ceiling). Probe ceilings have no generated caption: their ROUGE-L bar is the
   kNN-caption baseline of the probe features (hatched, a retrieval number, not a generation number).
2. ``wave13_convergence_curves.png``: per-epoch validation NLL of the 5-epoch LoRA runs in ``CURVES``.

Every number is read from ``<results-dir>/<session>/<run name>/run_manifest.json``. A required run must exist exactly
once with ``status == "completed"``; the optional Runs 5 / 6 / 7 are drawn when their manifest is completed and are
left out (and reported under ``skipped``) while absent or still running. Every run must report the same number of
test images (``--expect-n``, default 302), and that number is printed in both figures.

English labels only (no CJK font on a stock Windows matplotlib). 600 dpi.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from colab.plot_diagnostics import INK, INK_2, SURFACE, _style  # noqa: E402

DPI = 600
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
FAMILY_COLOR = {"native": PALETTE[1], "stitch": PALETTE[0], "probe": PALETTE[2]}
FAMILY_NAME = {"native": "Native Qwen2.5-VL-3B (ViT + merger + LM)",
               "stitch": "Stitched DINOv2 + Resampler -> same Qwen2.5-VL-3B LM",
               "probe": "Linear-probe ceiling (no LM; ROUGE-L = kNN caption)"}
# key, run_name, axis label, family, where the metrics sit ("eval": generative run, "probe": ridge probe), required,
# and the run whose manifest carries the metrics when it is not the run itself (the DINOv2 probe runs in-run).
RUNS = (
    {"key": "native_zero", "run": "baseline_native_vlm_zero__bf16", "label": "Native zero-shot",
     "family": "native", "metrics": "eval", "required": True},
    {"key": "native_lora", "run": "baseline_native_vlm_lora__bf16__epochs5", "label": "Native LoRA 5ep",
     "family": "native", "metrics": "eval", "required": True},
    {"key": "qwen_probe", "run": "baseline_qwen25_vl_linear_probe__bf16", "label": "Qwen2.5-VL probe (ceiling)",
     "family": "probe", "metrics": "probe", "required": True},
    {"key": "stitch_frozen", "run": "stitch_dinov2_resampler_2stage_vl3b__bf16", "label": "Stitch VL-3B frozen",
     "family": "stitch", "metrics": "eval", "required": True},
    {"key": "stitch_lora", "run": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5",
     "label": "Stitch VL-3B LoRA 5ep", "family": "stitch", "metrics": "eval", "required": True},
    {"key": "dino_probe", "run": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5",
     "label": "DINOv2 probe (ceiling)", "family": "probe", "metrics": "probe", "required": True},
    {"key": "stitch_hires518", "run": "stitch_dinov2_resampler_hires518_2stage_lora_vl3b__bf16__epochs5",
     "label": "Stitch 518px LoRA 5ep (Run 5)", "family": "stitch", "metrics": "eval", "required": False},
    {"key": "stage1_infonce", "run": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_infonce_only__epochs5",
     "label": "Stitch stage-1 InfoNCE-only (Run 6)", "family": "stitch", "metrics": "eval", "required": False},
    {"key": "stage1_ce", "run": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_ce_only__epochs5",
     "label": "Stitch stage-1 CE-only (Run 7)", "family": "stitch", "metrics": "eval", "required": False},
)
# Runs whose per-epoch val NLL is drawn: (run_name, legend label, colour, required)
CURVES = (
    ("baseline_native_vlm_lora__bf16__epochs5", "Native LoRA 5ep", PALETTE[1], True),
    ("stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5", "Stitch VL-3B LoRA 5ep", PALETTE[0], True),
    ("stitch_dinov2_resampler_hires518_2stage_lora_vl3b__bf16__epochs5", "Stitch 518px LoRA 5ep (Run 5)",
     PALETTE[3], False),
    ("stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_infonce_only__epochs5",
     "Stitch stage-1 InfoNCE-only (Run 6)", PALETTE[4], False),
    ("stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_ce_only__epochs5", "Stitch stage-1 CE-only (Run 7)",
     PALETTE[2], False),
)


def find_manifest(results_dir: Path, run_name: str, required: bool) -> dict | None:
    """The one completed ``run_manifest.json`` of ``run_name``; ``None`` for an absent or unfinished optional run."""
    paths = sorted(Path(results_dir).glob(f"*/{run_name}/run_manifest.json"))
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    done = [(p, m) for p, m in zip(paths, manifests) if m.get("status") == "completed"]
    if len(done) > 1:
        raise ValueError(f"{run_name}: {len(done)} completed manifests ({[p.as_posix() for p, _ in done]}), need 1")
    if not done:
        if required:
            state = [m.get("status") for m in manifests] or "no manifest"
            raise FileNotFoundError(f"{run_name}: no completed manifest under {results_dir} ({state})")
        return None
    return done[0][1]


def run_metrics(manifest: dict, kind: str) -> dict:
    """Macro-F1, ROUGE-L and the test-image count of one manifest, from its generative eval or its ridge probe."""
    m = manifest["metrics"]
    if kind == "eval":
        return {"macro_f1": m["eval"]["classify"]["macro_f1"], "rouge_l": m["eval"]["caption"]["rouge_l_f1"],
                "n_test": m["eval"]["n_samples"]["classify"]}
    p = m["probe"]
    return {"macro_f1": p["test_macro_f1"], "rouge_l": p["knn_caption_baseline"]["rouge_l_f1"], "n_test": p["n_test"]}


def comparison_rows(results_dir, expect_n: int, runs=RUNS) -> tuple[list[dict], list[str]]:
    """Rows in ``runs`` order plus the keys of optional runs left out; raises when a test-image count differs."""
    rows, skipped = [], []
    for spec in runs:
        manifest = find_manifest(results_dir, spec["run"], spec["required"])
        if manifest is None:
            skipped.append(spec["key"])
            continue
        row = {**spec, **run_metrics(manifest, spec["metrics"]), "commit": manifest["git"]["commit"][:10]}
        if row["n_test"] != expect_n:
            raise AssertionError(f"{spec['run']}: {row['n_test']} test images, expected {expect_n}")
        rows.append(row)
    return rows, skipped


def curve_rows(results_dir, curves=CURVES) -> tuple[list[dict], list[str]]:
    """Per-epoch val NLL of each run in ``curves``; optional runs that are not completed are reported as skipped."""
    rows, skipped = [], []
    for run, label, color, required in curves:
        manifest = find_manifest(results_dir, run, required)
        if manifest is None:
            skipped.append(run)
            continue
        hist = manifest["metrics"]["train"]["history"]
        rows.append({"run": run, "label": label, "color": color, "epochs": [h["epoch"] + 1 for h in hist],
                     "val_nll": [h["val_nll"] for h in hist], "best": manifest["metrics"]["train"]["best_val_nll"]})
    return rows, skipped


def plot_comparison(rows: list[dict], n_test: int, path) -> None:
    _style()
    metrics = (("macro_f1", "86-way classify Macro-F1"), ("rouge_l", "Caption ROUGE-L"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.55 * len(rows) + 2.2), sharey=True)
    ys = list(range(len(rows)))[::-1]
    for ax, (key, title) in zip(axes, metrics):
        for y, r in zip(ys, rows):
            v = r[key]
            hatch = "////" if r["family"] == "probe" and key == "rouge_l" else None
            ax.barh(y, v, height=0.62, color=FAMILY_COLOR[r["family"]], edgecolor=SURFACE, linewidth=2, hatch=hatch)
            ax.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=8.5, color=INK)
        ax.set_xlim(0.0, 1.0)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [r["label"] for r in rows])
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in FAMILY_NAME]
    fig.legend(handles, list(FAMILY_NAME.values()), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               fontsize=8.5)
    fig.suptitle(f"Same language model, different eyes: Qwen2.5-VL-3B LM behind each front end "
                 f"(DS-MVTec test, N={n_test} images, seed 0, L4 / bf16)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(curves: list[dict], path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for c in curves:
        ax.plot(c["epochs"], c["val_nll"], marker="o", color=c["color"], linewidth=2.0, label=c["label"])
        best = min(range(len(c["val_nll"])), key=c["val_nll"].__getitem__)
        ax.plot(c["epochs"][best], c["val_nll"][best], marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.4)
        ax.annotate(f"{c['val_nll'][-1]:.3f}", (c["epochs"][-1], c["val_nll"][-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.annotate(f"{c['val_nll'][0]:.3f}", (c["epochs"][0], c["val_nll"][0]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8.5, color=INK_2)
    last = max(e for c in curves for e in c["epochs"])
    ax.set_xticks(range(1, last + 1))
    ax.set_xlim(0.7, last + 0.45)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation NLL (lower is better)")
    ax.set_axisbelow(True)
    ax.set_title("5-epoch validation NLL, same Qwen2.5-VL-3B LM + LoRA r8 (ring = best epoch, selected by val NLL)",
                 loc="left", fontsize=10)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 13 same-LM comparison and convergence figures.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="docs/figures")
    ap.add_argument("--expect-n", type=int, default=302, help="test images every run must report")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, skipped_runs = comparison_rows(args.results_dir, args.expect_n)
    curves, skipped_curves = curve_rows(args.results_dir)
    plot_comparison(rows, args.expect_n, out / "wave13_same_lm_comparison.png")
    plot_convergence(curves, out / "wave13_convergence_curves.png")
    print(json.dumps({"n_test": args.expect_n,
                      "wave13_same_lm_comparison.png": {r["key"]: {"macro_f1": r["macro_f1"], "rouge_l": r["rouge_l"],
                                                                   "commit": r["commit"]} for r in rows},
                      "wave13_convergence_curves.png": {c["label"]: c["val_nll"] for c in curves},
                      "skipped": {"comparison": skipped_runs, "curves": skipped_curves}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
