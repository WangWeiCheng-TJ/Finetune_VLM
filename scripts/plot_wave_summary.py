"""Wave 9: two summary charts from the 21-run comparison and the Wave 6 / 6.5 held-out reports (read-only inputs).

    python scripts/plot_wave_summary.py [--comparison results/all_21_runs_comparison/comparison_report.json]
        [--unseen-glob "results/20261207-*/**/unseen_report.json"] [--out-dir results/all_21_runs_comparison]

1. ``stitched_vs_native_lora.png``: classify Macro-F1 and anomaly accuracy (two panels, one axis each) of the runs
   in ``STITCHED_VS_NATIVE``, read from ``leaderboard`` of ``comparison_report.json``: the 1.5B stitched
   progression, the 3B native Qwen2.5-VL (zero-shot, LoRA) and the DINOv2 linear probe ceiling. A missing run is an
   error; a metric the run does not have (the probe has no anomaly question) is drawn as ``n/a``.
2. ``unseen_escape_summary.png``: unseen-defect miss rate of the five detectors ``DETECTORS`` in each held-out run
   (``detectors.<D>.miss.unseen`` of ``unseen_report.json``), with its Clopper-Pearson 95% interval. Runs are named
   by their session folder without the timestamp and the ``w6_`` prefix (``unseen_frozen``, ``unseen_lora``,
   ``unseen_logical``, ``fewshot3``); every x label carries the number of unseen test images N.

English labels only (no CJK font on a stock Windows matplotlib). 200 dpi.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from colab.plot_diagnostics import INK, INK_2, SURFACE, _style  # noqa: E402

DPI = 200
# Reference categorical palette, slots 1-5 in fixed order (adjacent-pair CVD / normal-vision checks pass; slots 3-5
# sit below 3:1 contrast on the surface, so every bar carries a visible value label).
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
FAMILY_COLOR = {"stitched": PALETTE[0], "native": PALETTE[1], "probe": PALETTE[2]}
FAMILY_NAME = {"stitched": "1.5B stitched (DINOv2 + Qwen2.5-1.5B)", "native": "3B native Qwen2.5-VL",
               "probe": "DINOv2 linear probe (ceiling)"}
# (run name in comparison_report.json, axis label, family), top to bottom
STITCHED_VS_NATIVE = (
    ("stitch_dinov2_mlp_qwen__bf16", "Stitched: 2-layer MLP", "stitched"),
    ("stitch_dinov2_resampler__bf16", "Stitched: Resampler, 1-stage", "stitched"),
    ("stitch_dinov2_resampler_lora__bf16", "Stitched: Resampler + LoRA, 1-stage (collapse)", "stitched"),
    ("stitch_dinov2_resampler_hires518_2stage__bf16", "Stitched: Resampler 518px, 2-stage, frozen LLM", "stitched"),
    ("stitch_dinov2_resampler_2stage_lora__bf16", "Stitched: Resampler 224px, 2-stage + LoRA", "stitched"),
    ("baseline_native_vlm_zero__bf16", "Native Qwen2.5-VL-3B: zero-shot", "native"),
    ("baseline_native_vlm_lora", "Native Qwen2.5-VL-3B: LoRA, 2 epochs", "native"),
    ("baseline_dinov2_linear_probe__bf16", "DINOv2 linear probe (86 labels, no category given)", "probe"),
)
METRICS = (("macro_f1", "Classify Macro-F1"), ("anomaly_accuracy", "Anomaly accuracy"))
DETECTORS = (("A_vlm", "A: VLM 1-p(good)"), ("B_probe", "B: DINOv2 probe"), ("C_knn", "C: kNN-to-normal"),
             ("D_cascade", "D: A OR C"), ("E_vlm_or_probe", "E: A OR B"))
SESSION = re.compile(r"^\d{8}-\d{6}-(?:w\d+_)?(.+)$")


def stitched_vs_native_rows(report: dict, selection=STITCHED_VS_NATIVE) -> list[dict]:
    """The selected leaderboard rows in ``selection`` order; raises when a run is absent or listed twice."""
    board: dict[str, list[dict]] = {}
    for row in report["leaderboard"]:
        board.setdefault(row["run"], []).append(row)
    rows = []
    for run, label, family in selection:
        found = board.get(run, [])
        if len(found) != 1:
            raise ValueError(f"comparison_report.json has {len(found)} leaderboard rows for {run!r}, need exactly 1")
        r = found[0]
        rows.append({"run": run, "label": label, "family": family, "n_test": r["n_test"],
                     **{k: r[k] for k, _ in METRICS}})
    return rows


def plot_stitched_vs_native(rows: list[dict], path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.5 * len(rows) + 1.9), sharey=True)
    ys = list(range(len(rows)))[::-1]
    for ax, (key, title) in zip(axes, METRICS):
        for y, r in zip(ys, rows):
            v = r[key]
            if v is None:
                ax.text(0.01, y, "n/a", va="center", ha="left", fontsize=8, color=INK_2)
                continue
            ax.barh(y, v, height=0.62, color=FAMILY_COLOR[r["family"]], edgecolor=SURFACE, linewidth=2)
            ax.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=8, color=INK)
        ax.set_xlim(0.0, 1.08)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [r["label"] for r in rows])
    ns = sorted({r["n_test"] for r in rows})
    n_text = f"N={ns[0]}" if len(ns) == 1 else f"N={ns[0]}-{ns[-1]}"
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in FAMILY_NAME]
    fig.legend(handles, list(FAMILY_NAME.values()), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Stitched 1.5B vs native 3B Qwen2.5-VL vs DINOv2 probe (DS-MVTec test, {n_text} images, seed 0)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def short_name(report_path) -> str:
    """Session folder of a held-out run (``<session>/<run>/unseen_report.json``) without timestamp and wave prefix."""
    session = Path(report_path).parent.parent.name
    m = SESSION.match(session)
    if m is None:
        raise ValueError(f"{report_path}: session folder {session!r} is not <YYYYMMDD-HHMMSS>-<name>")
    return m.group(1)


def unseen_escape_rows(paths) -> list[dict]:
    """One row per held-out run: name, run name, k-shot, N unseen and every detector's unseen miss record."""
    rows = []
    for p in sorted(Path(x) for x in paths):
        rep = json.loads(p.read_text(encoding="utf-8"))
        n = rep["n_images"]["test_unseen_defect"]
        det = {}
        for key, _ in DETECTORS:
            miss = rep["detectors"][key]["miss"]["unseen"]
            if miss["n"] != n:
                raise AssertionError(f"{p}: {key} counts {miss['n']} unseen images, the report {n}")
            det[key] = {"rate": miss["rate"], "count": miss["count"], "ci": miss["ci"]}
        rows.append({"name": short_name(p), "run": rep["run_name"], "train_k_shot": rep["train_k_shot"],
                     "n_unseen": n, "detectors": det})
    names = [r["name"] for r in rows]
    if not rows or len(set(names)) != len(names):
        raise ValueError(f"need at least one held-out report with distinct session names, got {names}")
    return rows


def plot_unseen_escape(rows: list[dict], path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    width = 0.8 / len(DETECTORS)
    top = 0.0
    for i, (key, label) in enumerate(DETECTORS):
        xs = [g + (i - (len(DETECTORS) - 1) / 2) * width for g in range(len(rows))]
        vals = [100 * r["detectors"][key]["rate"] for r in rows]
        lo = [v - 100 * r["detectors"][key]["ci"][0] for v, r in zip(vals, rows)]
        hi = [100 * r["detectors"][key]["ci"][1] - v for v, r in zip(vals, rows)]
        ax.bar(xs, vals, width=width, color=PALETTE[i], edgecolor=SURFACE, linewidth=2, label=label)
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=1.0, capsize=2)
        for x, v, r in zip(xs, vals, rows):
            up = 100 * r["detectors"][key]["ci"][1]
            top = max(top, up)
            ax.text(x, up + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(rows)), [f"{r['name']}\n{r['train_k_shot'] or 0}-shot, N={r['n_unseen']} unseen"
                                     for r in rows])
    ax.set_ylim(0.0, top + 6.0)
    ax.set_ylabel("unseen-defect miss rate (%), whiskers: 95% Clopper-Pearson")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=5)
    ax.set_title("Unseen-defect escapes per detector, thresholds locked on val normals at 10% FPR budget (seed 0)",
                 loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 9 summary charts (stitched vs native, unseen escapes).")
    ap.add_argument("--comparison", default="results/all_21_runs_comparison/comparison_report.json")
    ap.add_argument("--unseen-glob", default="results/20261207-*/**/unseen_report.json")
    ap.add_argument("--out-dir", default="results/all_21_runs_comparison")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = stitched_vs_native_rows(json.loads(Path(args.comparison).read_text(encoding="utf-8")))
    plot_stitched_vs_native(rows, out / "stitched_vs_native_lora.png")
    paths = glob.glob(args.unseen_glob, recursive=True)
    unseen = unseen_escape_rows(paths)
    plot_unseen_escape(unseen, out / "unseen_escape_summary.png")
    print(json.dumps({"stitched_vs_native_lora.png": {r["run"]: {k: r[k] for k, _ in METRICS} for r in rows},
                      "unseen_escape_summary.png": {r["name"]: {k: v["rate"] for k, v in r["detectors"].items()}
                                                    for r in unseen}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
