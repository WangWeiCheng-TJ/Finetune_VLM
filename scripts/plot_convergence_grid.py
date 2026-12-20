"""Small multiples of training curves: one panel per run, per-step train loss (raw + moving average)
and per-epoch val NLL, all on one shared y scale.

Reads <run_dir>/train_steps.jsonl and <run_dir>/run_manifest.json (metrics.train) for every run in the config.
The logged step loss is the answer-token NLL only (auxiliary Stage 2 terms are logged apart), so it is on the
same scale as val NLL. No model, no GPU.

Usage:
  python scripts/plot_convergence_grid.py --config configs/eval/convergence_grid.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Reference palette (dataviz skill, light mode), same two slots as plot_train_curve.py.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def moving_average(xs: list[float], k: int) -> list[float]:
    out, acc = [], 0.0
    for i, x in enumerate(xs):
        acc += x
        if i >= k:
            acc -= xs[i - k]
        out.append(acc / min(i + 1, k))
    return out


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_run(run_dir: Path, cfg: dict) -> dict:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    train = manifest["metrics"]["train"]
    steps = [json.loads(l) for l in (run_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    assert len(steps) == train["optimizer_steps"] == cfg["expected_steps"], \
        f"{run_dir}: {len(steps)} step rows, {train['optimizer_steps']} steps, expected {cfg['expected_steps']}"
    hist = train["history"]
    assert len(hist) == cfg["expected_epochs"], f"{run_dir}: {len(hist)} epochs, expected {cfg['expected_epochs']}"
    kept = [s for s in steps if not s["skipped"]]
    epoch_end = {}
    for s in steps:
        epoch_end[s["epoch"]] = s["step"]
    best = train["best_val_nll"]
    vy = [h["val_nll"] for h in hist]
    assert min(vy) == best, f"{run_dir}: best_val_nll {best} is not the minimum of history {vy}"
    return {
        "run_name": manifest["run_name"],
        "x": [s["step"] for s in kept],
        "y": [s["loss"] for s in kept],
        "skipped": len(steps) - len(kept),
        "vx": [epoch_end[h["epoch"]] for h in hist],
        "vy": vy,
        "best": best,
        "best_epoch": vy.index(best) + 1,
        "epoch_end": epoch_end,
        "sha256": {"run_manifest.json": sha256(run_dir / "run_manifest.json"),
                   "train_steps.jsonl": sha256(run_dir / "train_steps.jsonl")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    runs = [(r["label"], load_run(Path(r["run_dir"]), cfg)) for r in cfg["runs"]]
    n_rows, n_cols = cfg["grid"]
    assert len(runs) <= n_rows * n_cols, f"{len(runs)} runs do not fit grid {n_rows}x{n_cols}"
    k = cfg["smooth"]

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.0 * n_cols, 2.7 * n_rows), dpi=200, sharex=True, sharey=True,
                             squeeze=False)
    y_lo, y_hi = cfg["ylim"]
    clipped = sum(sum(v > y_hi for v in r["y"]) for _, r in runs)
    for ax, (label, r) in zip(axes.flat, runs):
        ax.plot(r["x"], r["y"], color=BLUE, lw=0.5, alpha=0.25)
        ax.plot(r["x"], moving_average(r["y"], k), color=BLUE, lw=1.6)
        ax.plot(r["vx"], r["vy"], color=ORANGE, lw=1.8, marker="o", ms=5, mec="white", mew=1.2, zorder=3)
        bi = r["best_epoch"] - 1
        ax.plot(r["vx"][bi], r["vy"][bi], marker="o", ms=11, mfc="none", mec=ORANGE, mew=1.6, zorder=4, clip_on=False)
        for xi, yi in zip(r["vx"], r["vy"]):
            ax.annotate(f"{yi:.3f}", (xi, yi), xytext=(-4, 7), textcoords="offset points", ha="right", color=INK,
                        fontsize=7)
        for e, s in sorted(r["epoch_end"].items())[:-1]:
            ax.axvline(s + 0.5, color=AXIS, lw=0.8, ls="--")
        ax.set_title(f"{label}  (best val NLL {r['best']:.3f}, epoch {r['best_epoch']})", loc="left", color=INK,
                     fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_xlim(0, cfg["expected_steps"] + 30)
        ax.set_ylim(y_lo, y_hi)
    # the lowest drawn panel of each column carries the x labels (a column may end above an empty slot)
    for col in range(n_cols):
        drawn = [axes[r_, col] for r_ in range(n_rows) if r_ * n_cols + col < len(runs)]
        ax = drawn[-1]
        ax.xaxis.set_tick_params(labelbottom=True)
        ax.set_xlabel("optimizer step (dashed lines = epoch boundaries)", color=INK2, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("answer-token NLL", color=INK2, fontsize=8)

    # free slots: the first holds the shared legend, any others are hidden
    free = list(axes.flat)[len(runs):]
    for ax in free:
        ax.axis("off")
    handles = [Line2D([], [], color=BLUE, lw=0.6, alpha=0.4, label="train loss (per step)"),
               Line2D([], [], color=BLUE, lw=1.6, label=f"train loss ({k}-step moving avg)"),
               Line2D([], [], color=ORANGE, lw=1.8, marker="o", ms=5, mec="white", label="val NLL (end of epoch)"),
               Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=ORANGE, mew=1.6,
                      label="best epoch (checkpoint kept)")]
    owner = free[0] if free else fig
    owner.legend(handles=handles, loc="center", frameon=False, fontsize=9, labelcolor=INK2)
    skipped = sum(r["skipped"] for _, r in runs)
    fig.suptitle(cfg["title"], x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.005, f"Effective batch 16, cosine LR, L4 / bf16. Skipped steps omitted: {skipped}. "
             f"Per-step losses above {y_hi:g} clipped at the top: {clipped} of {len(runs) * cfg['expected_steps']}.",
             color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    values = {"config": str(a.config), "config_sha256": sha256(a.config), "git_commit": commit,
              "runs": [{"label": l, "run_dir": c["run_dir"], "run_name": r["run_name"], "val_nll": r["vy"],
                        "best_val_nll": r["best"], "best_epoch": r["best_epoch"], "skipped_steps": r["skipped"],
                        "sha256": r["sha256"]} for (l, r), c in zip(runs, cfg["runs"])]}
    vo = Path(cfg["values_out"])
    vo.parent.mkdir(parents=True, exist_ok=True)
    vo.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} and {vo} ({len(runs)} runs, skipped steps {skipped})")
    for l, r in runs:
        print(f"  {l}: best {r['best']:.3f} @ epoch {r['best_epoch']}")


if __name__ == "__main__":
    main()
