"""Training curve of one run: per-step train loss (raw + moving average) and per-epoch val NLL.

Reads <run_dir>/train_steps.jsonl and <run_dir>/run_manifest.json (metrics.train.history); writes a PNG.
No model, no GPU.

Usage:
  python scripts/plot_train_curve.py RUN_DIR --out docs/figures/NAME.png [--smooth 20]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (dataviz skill, light mode); slots 1-2 validated together.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--smooth", type=int, default=20, help="moving-average window in optimizer steps")
    a = ap.parse_args()

    manifest = json.loads((a.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    train = manifest["metrics"]["train"]
    steps = [json.loads(l) for l in (a.run_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    assert len(steps) == train["optimizer_steps"], f"{len(steps)} step rows != {train['optimizer_steps']} steps"
    kept = [s for s in steps if not s["skipped"]]
    x = [s["step"] for s in kept]
    y = [s["loss"] for s in kept]

    # val NLL is computed at the end of each epoch: place it at that epoch's last optimizer step
    epoch_end = {}
    for s in steps:
        epoch_end[s["epoch"]] = s["step"]
    hist = train["history"]
    vx = [epoch_end[h["epoch"]] for h in hist]
    vy = [h["val_nll"] for h in hist]
    best = train["best_val_nll"]

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    ax.plot(x, y, color=BLUE, lw=0.6, alpha=0.25, label="train loss (per step)")
    ax.plot(x, moving_average(y, a.smooth), color=BLUE, lw=2, label=f"train loss ({a.smooth}-step moving avg)")
    ax.plot(vx, vy, color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=2, label="val NLL (end of epoch)",
            zorder=3)
    for xi, yi in zip(vx, vy):
        tag = f"{yi:.3f}" + (" (best)" if abs(yi - best) < 1e-12 else "")
        ax.annotate(tag, (xi, yi), xytext=(-6, 10), textcoords="offset points", ha="right", color=INK, fontsize=8)
    for e, s in sorted(epoch_end.items())[:-1]:
        ax.axvline(s + 0.5, color=AXIS, lw=1, ls="--")
        ax.text(s + 4, max(y) * 0.98, f"epoch {e + 2} →", color=INK2, fontsize=8, va="top")

    ax.set_title(f"{manifest['run_name']}: train loss and val NLL ({len(hist)} epochs, {len(steps)} optimizer steps)",
                 loc="left", color=INK, fontsize=10)
    ax.set_xlabel("optimizer step", color=INK2)
    ax.set_ylabel("loss (answer-token NLL)", color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2)
    ax.set_xlim(0, len(steps) + 5)
    ax.legend(frameon=False, loc="upper right", fontsize=8, labelcolor=INK2)
    skipped = len(steps) - len(kept)
    fig.text(0.01, 0.01, f"Skipped (fp16 overflow) steps omitted: {skipped}. Effective batch 16, cosine LR, "
             f"epoch chosen by val NLL.", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(f"wrote {a.out}  (steps={len(steps)}, skipped={skipped}, val_nll={vy}, best={best})")


if __name__ == "__main__":
    main()
