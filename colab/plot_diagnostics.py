"""Charts for a Colab session, and the DINOv2 patch heatmap tool.

    python colab/plot_diagnostics.py session --session-dir results/<session>
    python colab/plot_diagnostics.py heatmap --config configs/stitch_dinov2_mlp_qwen.yaml [--overlay ...] \
        --data-dir /content/data --out-dir <session>/plots --n-images 8 --device cuda [--local-mirror DIR]

``session`` is read-only on the run folders: every number comes from ``run_manifest.json``,
``train_steps.jsonl`` or ``diagnostics_arrays.npz``. Nothing is filtered; every panel states its
sample count N, and a run whose input file is missing is listed on the figure (and in
``plots/plot_report.json``) instead of being dropped.

``heatmap`` runs the frozen vision tower of a config (eager attention, so attention maps exist) on
test-split defect images and draws, per image, three patch maps over the photo and its GT mask:
(1) patch-token L2 norm, (2) last-layer CLS->patch attention (mean over heads, registers excluded),
(3) distance of each patch to its nearest patch among the *training* normal images of the same
category (a PatchCore-style memory bank). Per map it reports patch-level AUROC against the mask and
whether the map's maximum falls inside the mask ("pointing game"). These maps only answer whether
DINOv2's patch features react to the defect at this resolution; they are not an evaluation metric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Reference palette of the dataviz method: categorical slots in fixed order, one blue sequential ramp.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # blue, orange, aqua: the 3 slots that validate all-pairs
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#0d366b"])
SWAP_MODES = ("normal", "different_label", "random", "zero")


def _style() -> None:
    """Recessive hairline grid, neutral ink for text, 2px lines (dataviz mark specs)."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.linewidth": 1.0, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.labelsize": 9, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
        "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 8, "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "font.size": 9,
    })


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_session_runs(session_dir: Path) -> tuple[dict, dict[str, dict], dict[str, list[str]]]:
    """Completed runs of a session: name -> manifest; plus the files each run is missing for plotting."""
    session = json.loads((session_dir / "colab_session.json").read_text(encoding="utf-8"))
    runs, missing = {}, {}
    for r in session["runs"]:
        if r["status"] != "completed":
            continue
        run_dir = session_dir / r["run_name"]
        runs[r["run_name"]] = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if runs[r["run_name"]]["run_kind"] == "stitch":
            absent = [f for f in ("train_steps.jsonl", "diagnostics_arrays.npz") if not (run_dir / f).exists()]
            if absent:
                missing[r["run_name"]] = absent
    return session, runs, missing


def _count(m: dict, name: str):
    """Actual sample count recorded under ``name`` in a manifest, or None."""
    c = m.get("counts", {}).get(name)
    return None if c is None else c["actual"]


def plot_training_curves(session_dir: Path, runs: dict[str, dict], missing: dict[str, list[str]]):
    """(a) Per stitch run: per-step train loss and per-epoch val NLL on one NLL axis."""
    stitch = [n for n, m in runs.items() if m["run_kind"] == "stitch"]
    fig, axes = plt.subplots(1, max(1, len(stitch)), figsize=(4.2 * max(1, len(stitch)), 3.2), squeeze=False)
    for ax, name in zip(axes[0], stitch):
        m = runs[name]
        n_train, n_val = _count(m, "train_epoch0_samples"), _count(m, "val_epoch0_samples")
        ax.set_title(f"{name}\nN train={n_train} / val={n_val} samples per epoch", loc="left")
        if "train_steps.jsonl" in missing.get(name, []):
            ax.text(0.5, 0.5, "missing: train_steps.jsonl", transform=ax.transAxes, ha="center", color=INK_2)
            continue
        steps = _read_jsonl(session_dir / name / "train_steps.jsonl")
        ax.plot([s["step"] for s in steps], [s["loss"] for s in steps], color=SERIES[0], label="train loss (step)")
        hist = m["metrics"]["train"]["history"]
        ax.plot([h["optimizer_steps"] for h in hist], [h["val_nll"] for h in hist], color=SERIES[1], marker="o",
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=2, label="val NLL (epoch)")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("answer NLL (nats/token)")
        ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_comparison(runs: dict[str, dict]):
    """(b) Classification Macro-F1 (probe vs stitched runs) and MCQ accuracy against the blind-guess floors."""
    rows = []
    for name, m in runs.items():
        probe_f1 = m.get("metrics", {}).get("probe", {}).get("test_macro_f1")
        n_test = m.get("data", {}).get("split_sizes", {}).get("test")
        if m["run_kind"] == "linear_probe" and probe_f1 is not None:
            rows.append((f"{name} (linear probe)", probe_f1, n_test))
        cls = m.get("metrics", {}).get("eval", {}).get("classify")
        if cls:
            rows.append((name, cls["macro_f1"], _count(m, "eval_classify")))
    mcq = [(n, m["metrics"]["eval"]["mcq"], _count(m, "eval_mcq")) for n, m in runs.items()
           if m.get("metrics", {}).get("eval", {}).get("mcq")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.55 * max(len(rows), len(mcq), 3) + 1.6))
    for ax, title in ((a1, "Defect-type Macro-F1 (test)"), (a2, "MCQ accuracy (test)")):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    if rows:
        y = np.arange(len(rows))
        a1.barh(y, [r[1] for r in rows], height=0.3, color=SERIES[0])
        a1.set_yticks(y, [f"{r[0]}\nN={r[2]}" for r in rows])
        for yi, r in zip(y, rows):
            a1.text(r[1] + 0.01, yi, f"{r[1]:.3f}", va="center", color=INK, fontsize=8)
        a1.set_xlim(0, 1.08)
        a1.invert_yaxis()
    if mcq:
        y = np.arange(len(mcq))
        acc = [v["accuracy"] for _, v, _ in mcq]
        floor = []
        for _, v, n in mcq:  # blind floor over all MCQs: always answering each type's most common answer text
            per = v.get("constant_text_accuracy_by_type", {})
            counts = v.get("n_by_type", {})
            floor.append(sum(per[t] * counts[t] for t in per) / max(1, sum(counts.values())) if per else None)
        a2.barh(y, acc, height=0.3, color=SERIES[0], label="model")
        fy = [yi for yi, f in zip(y, floor) if f is not None]
        a2.scatter([f for f in floor if f is not None], fy, color=SERIES[1], s=60, zorder=3, edgecolor=SURFACE,
                   linewidth=2, label="blind floor: constant answer text")
        a2.set_yticks(y, [f"{n}\nN={k}" for n, _, k in mcq])
        for yi, a in zip(y, acc):
            a2.text(a + 0.01, yi, f"{a:.3f}", va="center", color=INK, fontsize=8)
        a2.set_xlim(0, 1.08)
        a2.invert_yaxis()
        a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    return fig


def plot_run_diagnostics(session_dir: Path, name: str, m: dict, missing: dict[str, list[str]]):
    """(c) One stitch run: per-image norm ratio, cross-image cosine before/after the projector, swap ΔNLL."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    fig.suptitle(name, x=0.01, ha="left", color=INK, fontsize=11)
    if "diagnostics_arrays.npz" in missing.get(name, []):
        for ax in axes:
            ax.text(0.5, 0.5, "missing: diagnostics_arrays.npz", transform=ax.transAxes, ha="center", color=INK_2)
        return fig
    arr = np.load(session_dir / name / "diagnostics_arrays.npz")
    th = m["config"]["diagnostics"]["thresholds"]
    ratio = arr["visual_norm"] / arr["text_norm"]
    ax = axes[0]
    lr = np.log10(ratio)
    lo = min(float(lr.min()), np.log10(th["norm_ratio_low"])) - 0.25
    hi = max(float(lr.max()), np.log10(th["norm_ratio_high"])) + 0.25
    ax.hist(lr, bins=np.linspace(lo, hi, 31), color=SERIES[0])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    for v in (th["norm_ratio_low"], th["norm_ratio_high"]):
        ax.axvline(np.log10(v), color=INK_2, linewidth=1)
    ax.axvline(0.0, color=INK, linewidth=1)
    ax.set_title(f"visual / text token norm, per image (N={len(ratio)})", loc="left")
    ax.set_xlabel("log10 ratio (0 = same scale; grey lines = thresholds)")
    ax.set_ylabel("images")

    ax = axes[1]
    iu = np.triu_indices(arr["cosine_vision"].shape[0], k=1)
    bins = np.linspace(-1, 1, 41)
    series = [(arr["cosine_vision"][iu], SERIES[0], "DINOv2 tokens"),
              (arr["cosine_projected"][iu], SERIES[1], "after projector")]
    if "cosine_vision_semantic" in arr.files:  # dual-encoder run: the SigLIP / CLIP tower in the third slot
        family = m["config"]["vision_semantic"]["family"]
        series.append((arr["cosine_vision_semantic"][iu], SERIES[2], f"{family} tokens"))
    for vals, color, label in series:
        ax.hist(vals, bins=bins, histtype="stepfilled", color=color, alpha=0.12)
        ax.hist(vals, bins=bins, histtype="step", color=color, linewidth=2, label=label)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.axvline(th["collapse_cosine"], color=INK_2, linewidth=1)
    ax.set_title(f"cross-image cosine of pooled tokens (N={len(iu[0])} pairs)", loc="left")
    ax.set_xlabel("cosine (grey line = collapse threshold)")
    ax.set_ylabel("image pairs")
    ax.legend(loc="upper left")

    ax = axes[2]
    modes = [mo for mo in SWAP_MODES if f"swap_delta_{mo}" in arr.files]
    data = [arr[f"swap_delta_{mo}"] for mo in modes]
    # vertical boxes: no orientation keyword, which changed between matplotlib 3.9 and 3.10
    ax.boxplot(data, widths=0.5, patch_artist=True, whis=(0, 100),  # whiskers span min..max: no point hidden
               boxprops={"facecolor": "#cde2fb", "edgecolor": SERIES[0]}, medianprops={"color": SERIES[0]},
               whiskerprops={"color": SERIES[0]}, capprops={"color": SERIES[0]})
    ax.set_xticks(np.arange(1, len(modes) + 1), modes)
    ax.axhline(th["swap_delta_nll_min"], color=INK_2, linewidth=1)
    ax.axhline(0.0, color=INK, linewidth=1)
    n = len(data[0]) if data else 0
    ax.set_title("image swap ΔNLL per sample\n" + f"N={n}; whiskers = min / max, no point hidden", loc="left")
    ax.set_ylabel("NLL(swapped) - NLL(true image)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_session(session_dir: Path) -> dict:
    """Write every session chart into ``<session_dir>/plots`` and return a report of what was drawn."""
    _style()
    session_dir = Path(session_dir)
    out = session_dir / "plots"
    out.mkdir(exist_ok=True)
    _, runs, missing = load_session_runs(session_dir)
    figures = {"training_curves.png": plot_training_curves(session_dir, runs, missing),
               "comparison.png": plot_comparison(runs)}
    for name, m in runs.items():
        if m["run_kind"] == "stitch":
            figures[f"diagnostics_{name}.png"] = plot_run_diagnostics(session_dir, name, m, missing)
    for fname, fig in figures.items():
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)
    report = {"figures": sorted(figures), "runs": sorted(runs), "missing_inputs": missing}
    (out / "plot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------- heatmap tool

def average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties averaged."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=ranks) / counts)[inv]


def auroc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Mann-Whitney AUROC of ``scores`` for the boolean ``positive``; None if one class is empty."""
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    r = average_ranks(np.asarray(scores, dtype=np.float64))
    return float((r[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def patch_mask(mask_path: Path, image_size: int, grid: int) -> np.ndarray:
    """GT mask -> [grid, grid] bool: a patch is positive if any of its pixels is masked."""
    from PIL import Image

    with Image.open(mask_path) as im:
        m = np.asarray(im.convert("L").resize((image_size, image_size), Image.NEAREST)) > 0
    p = image_size // grid
    return m[: grid * p, : grid * p].reshape(grid, p, grid, p).any(axis=(1, 3))


def pick_heatmap_images(test: list[dict], n: int) -> list[dict]:
    """Up to ``n`` test defect images with a mask, round-robin over categories in sorted order."""
    by_cat: dict[str, list[dict]] = {}
    for r in sorted(test, key=lambda r: r["sample_id"]):
        if r["is_anomalous"] and r.get("mask_relpath"):
            by_cat.setdefault(r["category"], []).append(r)
    picked, i = [], 0
    while len(picked) < n and any(i < len(v) for v in by_cat.values()):
        for cat in sorted(by_cat):
            if i < len(by_cat[cat]) and len(picked) < n:
                picked.append(by_cat[cat][i])
        i += 1
    return picked


def heatmaps(cfg, records: list[dict], splits: dict, image_root: Path, device: str, n_images: int) -> tuple[list, dict]:
    """Compute the three patch maps for up to ``n_images`` test defect images. Returns (rows, stats)."""
    import torch

    from src.data.defect_dataset import load_image
    from src.engine.unseen_eval import knn_to_normal_map
    from src.models.stitched_vlm import build_vision_tower

    tower, _, info = build_vision_tower(cfg, device, attn_implementation="eager")
    dtype = next(tower.parameters()).dtype
    size = cfg.vision.image_size

    @torch.no_grad()
    def tokens(rec):
        px = load_image(image_root / rec["image_relpath"], cfg.vision)[None].to(device, dtype)
        out = tower.model(pixel_values=px, output_attentions=True)
        n_prefix = 1 + tower.num_registers
        patches = out.last_hidden_state[0, n_prefix:].float()                      # [g*g, D]
        cls_attn = out.attentions[-1][0, :, 0, n_prefix:].float().mean(dim=0)       # [g*g]
        return px, patches, cls_attn

    chosen = pick_heatmap_images(splits["test"], n_images)
    if not chosen:
        raise ValueError("no test defect image with a GT mask to draw")
    banks: dict[str, torch.Tensor] = {}
    rows = []
    for rec in chosen:
        if rec["category"] not in banks:  # memory bank: patches of the training normal images of this category
            normals = [r for r in splits["train"] if r["category"] == rec["category"] and not r["is_anomalous"]]
            if not normals:
                raise ValueError(f"no normal training image for category {rec['category']}")
            banks[rec["category"]] = torch.cat([tokens(r)[1] for r in normals])
        px, patches, cls_attn = tokens(rec)
        g = int(round(patches.shape[0] ** 0.5))
        knn = knn_to_normal_map(patches, banks[rec["category"]])                         # [g*g]
        maps = {"patch_norm": patches.norm(dim=-1), "cls_attention": cls_attn, "knn_to_normal": knn}
        maps = {k: v.reshape(g, g).cpu().numpy() for k, v in maps.items()}
        pos = patch_mask(image_root / rec["mask_relpath"], size, g)
        stats = {k: {"auroc": auroc(v.ravel(), pos.ravel()), "max_in_mask": bool(pos.ravel()[v.argmax()])}
                 for k, v in maps.items()}
        rows.append({"record": rec, "pixels": px[0].float().cpu().numpy(), "maps": maps, "mask": pos, "stats": stats})
    summary = {}
    for k in ("patch_norm", "cls_attention", "knn_to_normal"):
        aucs = [r["stats"][k]["auroc"] for r in rows if r["stats"][k]["auroc"] is not None]
        summary[k] = {"mean_auroc": float(np.mean(aucs)) if aucs else None, "n_auroc": len(aucs),
                      "pointing_hit_rate": float(np.mean([r["stats"][k]["max_in_mask"] for r in rows]))}
    return rows, {"model": info, "image_size": size, "n_images": len(rows), "summary": summary,
                  "memory_bank_images": {c: int(b.shape[0] // (rows[0]["mask"].size)) for c, b in banks.items()},
                  "per_image": [{"sample_id": r["record"]["sample_id"], **r["stats"]} for r in rows]}


def plot_heatmaps(rows: list, stats: dict, cfg, title: str):
    """(d) Rows = images; columns = photo + GT mask, then the three patch maps over the photo."""
    _style()
    mean, std = np.array(cfg.vision.image_mean)[:, None, None], np.array(cfg.vision.image_std)[:, None, None]
    cols = ("patch_norm", "cls_attention", "knn_to_normal")
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3 * len(rows)), squeeze=False)
    s = stats["summary"]
    fig.suptitle(f"{title}: DINOv2 patch maps vs GT mask (N={stats['n_images']} test defect images)\n"
                 + "   ".join(f"{k}: AUROC {fmt(s[k]['mean_auroc'])}, max-in-mask {s[k]['pointing_hit_rate']:.2f}"
                            for k in cols), x=0.01, ha="left", color=INK, fontsize=10)
    for row, r in zip(axes, rows):
        photo = np.clip((r["pixels"] * std + mean).transpose(1, 2, 0), 0, 1)
        size, g = photo.shape[0], r["mask"].shape[0]
        mask_px = np.kron(r["mask"], np.ones((size // g, size // g)))  # patch mask at pixel resolution
        xy = np.arange(mask_px.shape[0])  # contour in imshow pixel coordinates: row r sits at y=r
        row[0].imshow(photo)
        row[0].contour(xy, xy, mask_px, levels=[0.5], colors=[SERIES[1]], linewidths=1.5)
        row[0].set_title(f"{r['record']['label']}\nGT mask (orange)", loc="left", fontsize=8)
        for ax, k in zip(row[1:], cols):
            ax.imshow(photo.mean(axis=2), cmap="gray", vmin=0, vmax=1)
            ax.imshow(r["maps"][k], cmap=BLUES, alpha=0.6, extent=(-0.5, size - 0.5, size - 0.5, -0.5),
                      interpolation="nearest")
            ax.contour(xy, xy, mask_px, levels=[0.5], colors=[SERIES[1]], linewidths=1.0)
            st = r["stats"][k]
            ax.set_title(f"{k}\nAUROC {fmt(st['auroc'])}, max in mask: {'yes' if st['max_in_mask'] else 'no'}",
                         loc="left", fontsize=8)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.tight_layout()
    return fig


def fmt(x) -> str:
    """3 decimals, '-' for None."""
    return "-" if x is None else f"{x:.3f}"


def heatmap_main(args) -> dict:
    from src.config import load_config_with_overlays
    from src.data.download_mmad import dataset_dir, hf_fetcher, prepare_dataset
    from src.data.split_guard import group_split
    from src.engine.pipeline import local_mirror_fetcher

    cfg, _ = load_config_with_overlays(args.config, args.overlay)
    fetch = (local_mirror_fetcher(args.local_mirror) if args.local_mirror
             else hf_fetcher(cfg.data.hf_repo_id, cfg.data.hf_revision, None))
    records, _ = prepare_dataset(cfg, args.data_dir, fetch)  # reuses the SHA256-checked cache of the runs
    # Plain group split: the same test images as every run of this config. k-shot and the sanity-run
    # permutation only change train, and a permuted "normal" record may carry a defect image, which would
    # poison the normal-image memory bank.
    splits = group_split(records, cfg.split.ratios.to_dict(), cfg.split.seed)
    rows, stats = heatmaps(cfg, records, splits, dataset_dir(cfg, args.data_dir), args.device, args.n_images)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = plot_heatmaps(rows, stats, cfg, cfg.run.name)
    fig.savefig(out / f"heatmap_{cfg.run.name}.png", dpi=110)
    plt.close(fig)
    (out / f"heatmap_{cfg.run.name}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Session charts and DINOv2 patch heatmaps.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("session")
    s.add_argument("--session-dir", required=True)
    h = sub.add_parser("heatmap")
    h.add_argument("--config", required=True)
    h.add_argument("--overlay", action="append", default=[])
    h.add_argument("--data-dir", required=True)
    h.add_argument("--out-dir", required=True)
    h.add_argument("--n-images", type=int, required=True)
    h.add_argument("--device", required=True, choices=["cuda", "cpu"])
    h.add_argument("--local-mirror", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "session":
        print(json.dumps(plot_session(Path(args.session_dir)), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(heatmap_main(args)["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
