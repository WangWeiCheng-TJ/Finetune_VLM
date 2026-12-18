"""Threshold sweep for the layered gate of research note v2 Section 4.3 (no GPU, no torch).

    python scripts/sweep_layered_gate.py --config configs/eval/layered_gate_sweep.json

The layers are the ones of the Table 11 setting and stay fixed: detection by the VLM-or-probe cascade, a flagged image
goes to a human when the probe's label differs from the VLM's (or neither names a defect), every other flagged image is
accepted with the VLM's label, and humans decide correctly. Only the first-layer threshold slides: the false-alarm
budget ``b`` on validation normal images runs over ``budgets`` (a budget that leaves no threshold flags every image).
The replay is ``scripts/simulate_layered_gate.py``'s, whose loaders, threshold rule and scenario weighting are reused.

Per run the points form one curve, review load against defects passing without review per 10,000 parts, in budget
order. Its area over the review window ``auc_window`` (linear between points) is divided by the worst case, every
defect passing, times the window width: 0 = no defect passes anywhere in the window, 1 = every defect passes.
Writes ``layered_gate_sweep.json`` to ``out_dir`` and the figure to ``figure``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_spec = importlib.util.spec_from_file_location("slg", Path(__file__).with_name("simulate_layered_gate.py"))
slg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(slg)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def threshold(scores, b):
    s = sorted(scores, reverse=True)
    k = math.floor(b * len(s))
    return -math.inf if k >= len(s) else s[k]


def replay(rows, probe, cfg, b):
    cal = [r for r in rows if r["split"] == cfg["calibration_split"] and not r["is_anomalous"]]
    ta = threshold([r["scores"]["A_vlm"] for r in cal], b)
    tb = threshold([r["scores"]["B_probe"] for r in cal], b)
    counts = {c: {"n": 0, "auto_pass": 0, "human": 0, "auto_right": 0, "auto_wrong": 0} for c in slg.CLASSES}
    for r in rows:
        if r["split"] != cfg["split"]:
            continue
        c = slg.image_class(r)
        counts[c]["n"] += 1
        if not (r["scores"]["A_vlm"] > ta or r["scores"]["B_probe"] > tb):
            counts[c]["auto_pass"] += 1
            continue
        vlm_lab, pr = r["vlm_predicted"], probe[r["sample_id"]]["predicted"]
        auto_lab = vlm_lab if not vlm_lab.endswith("/good") else pr
        if pr != vlm_lab or auto_lab.endswith("/good"):
            counts[c]["human"] += 1
        elif c != "normal" and auto_lab == r["label"]:
            counts[c]["auto_right"] += 1
        else:
            counts[c]["auto_wrong"] += 1
    return counts


def curve_auc(pts, scenario, window):
    lo, hi = window
    worst = (scenario["seen_defect"] + scenario["unseen_defect"]) * 1e4
    xs = [p["human_load"] for p in pts]
    ys = [p["leak_per_10k"] for p in pts]
    assert all(x1 >= x0 - 1e-12 for x0, x1 in zip(xs, xs[1:])), "review load is not monotone in the budget"
    assert xs[0] <= lo and xs[-1] >= hi, f"curve covers {xs[0]:.3f}..{xs[-1]:.3f}, window {lo}..{hi}"

    def y_at(x):
        for x0, y0, x1, y1 in zip(xs, ys, xs[1:], ys[1:]):
            if x0 <= x <= x1:
                return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        raise ValueError(x)

    grid = [lo] + [x for x in xs if lo < x < hi] + [hi]
    area = sum((x1 - x0) * (y_at(x0) + y_at(x1)) / 2 for x0, x1 in zip(grid, grid[1:]))
    return area / (worst * (hi - lo))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    sc = cfg["scenario"]
    assert abs(sum(sc[c] for c in slg.CLASSES) - 1) < 1e-9
    out = {"config": str(a.config), "config_sha256": hashlib.sha256(a.config.read_bytes()).hexdigest(),
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "scenario": sc, "runs": []}
    n_runs = len(cfg["runs"])
    fig, axes = plt.subplots(1, n_runs, figsize=tuple(cfg["figsize_inches"]), dpi=cfg["dpi"], squeeze=False)
    for ax, run in zip(axes[0], cfg["runs"]):
        rows, extra = slg.load_run(run)
        pts = []
        for b in cfg["budgets"]:
            counts = replay(rows, extra["probe"], cfg, b)
            w = slg.weigh(slg.rates(counts), sc)
            n_flag_normal = counts["normal"]["n"] - counts["normal"]["auto_pass"]
            n_missed = counts["seen_defect"]["auto_pass"] + counts["unseen_defect"]["auto_pass"]
            pts.append({"budget": b, "human_load": w["human_load"], "leak_per_10k": w["leak_per_10k"],
                        "normal_flagged": n_flag_normal, "defects_missed": n_missed, "counts": counts})
        auc = curve_auc(pts, sc, cfg["auc_window"])
        fewest = min(p["normal_flagged"] for p in pts)
        p_fa = max((p for p in pts if p["normal_flagged"] == fewest), key=lambda p: p["budget"])
        no_miss = [p for p in pts if p["defects_missed"] == 0]
        p_miss = min(no_miss, key=lambda p: p["budget"]) if no_miss else None
        out["runs"].append({"key": run["key"], "label": run["label"], "input_sha256": extra["hashes"], "points": pts,
                            "auc": auc, "fewest_false_alarms": p_fa, "no_missed_detection": p_miss})
        ax.axvspan(100 * cfg["auc_window"][0], 100 * cfg["auc_window"][1], color="#f2f2f2", zorder=0)
        ax.plot([100 * p["human_load"] for p in pts], [p["leak_per_10k"] for p in pts], color=BLUE, lw=1.8,
                marker="o", ms=2.2, zorder=3, label="sliding the first-tier threshold")
        for b in cfg["marked_budgets"]:
            p = next(p for p in pts if abs(p["budget"] - b) < 1e-12)
            ax.annotate(f"{b:.0%}", (100 * p["human_load"], p["leak_per_10k"]), xytext=(3, 4), textcoords="offset points",
                        fontsize=6, color=INK2)
        fa_label = "no false alarm" if fewest == 0 else "fewest false alarms"
        ax.scatter([100 * p_fa["human_load"]], [p_fa["leak_per_10k"]], s=30, color=ORANGE, edgecolor="white", lw=1.2,
                   zorder=5, label="strictest threshold (no / fewest false alarms)")
        ax.annotate(f"{fa_label}\n{p_fa['normal_flagged']}/{p_fa['counts']['normal']['n']} normal flagged",
                    (100 * p_fa["human_load"], p_fa["leak_per_10k"]), xytext=(6, -2), textcoords="offset points",
                    fontsize=6, color=INK, va="top")
        if p_miss:
            ax.scatter([100 * p_miss["human_load"]], [p_miss["leak_per_10k"]], s=45, marker="*", color=INK, zorder=5,
                       label="no missed detection")
            y_top = max(p["leak_per_10k"] for p in pts) * 1.15
            below = p_miss["leak_per_10k"] / y_top > 0.3  # room under the star: label below, else above
            ax.annotate(f"no missed detection\n{100 * p_miss['human_load']:.0f}% reviewed",
                        (100 * p_miss["human_load"], p_miss["leak_per_10k"]), xytext=(0, -7 if below else 7),
                        textcoords="offset points", fontsize=6, color=INK, ha="center", va="top" if below else "bottom")
        ax.set_title(f"{run['label']}\narea under curve {auc:.3f}", loc="left", fontsize=8, color=INK)
        ax.set_xlabel("parts sent to human review (%)", color=INK2, fontsize=7)
        ax.grid(color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=7)
        ax.set_xlim(0, cfg["x_max_percent"])
        ax.set_ylim(0, max(p["leak_per_10k"] for p in pts) * 1.15)
    axes[0][0].set_ylabel("defects passing without review\n(per 10000 parts)", color=INK2, fontsize=7)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=7, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    png = Path(cfg["figure"])
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, facecolor="white")
    od = Path(cfg["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    (od / "layered_gate_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in out["runs"]:
        fa, nm = r["fewest_false_alarms"], r["no_missed_detection"]
        print(f"{r['label']}: area {r['auc']:.4f}; strictest: budget {fa['budget']}, {fa['normal_flagged']} normal flagged, "
              f"review {100*fa['human_load']:.1f}%, passing {fa['leak_per_10k']:.1f}; "
              + (f"no missed detection: budget {nm['budget']}, review {100*nm['human_load']:.1f}%, passing {nm['leak_per_10k']:.1f}" if nm else "no budget without missed detection"))
    print("wrote", png)


if __name__ == "__main__":
    main()
