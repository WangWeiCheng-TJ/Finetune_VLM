"""Progressive per-task scatter plots (defect presence, defect type, two reasoning views).

Every value is read from the summary reports named in the config (no numbers in this file); chance lines are
computed from a reference run's predictions.jsonl:
  - MCQ: uniform guess over the answer letters of each question, averaged per MCQ type.
  - type acc: uniform guess over the object's labels incl. `good`, 1 / (#types + 1), averaged over scored
    defective images (same definition as note N6).
  - caption keyword recall: the reference caption of a random other image (derangement), averaged over
    `caption_random_permutations` seeds.

Outputs one PNG per (figure, step), one side-by-side review sheet per figure, and a values JSON that records the
plotted numbers, source sha256 and git commit.

Usage:
  python scripts/plot_task_scatter.py --config configs/eval/task_scatter.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import subprocess
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reasoning_dimension_report import keyword_hits  # noqa: E402

# Encoding (identity, not data): family -> colour/marker, LM -> fill, 518 -> star.
COLOUR = {"native": "#D55E00", "dinov2": "#0072B2"}
MARKER = {"native": "s", "dinov2": "o"}
GREY = "#B8B8B8"
INK = "#222222"
MUTED = "#666666"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    return out.stdout.strip() + ("-dirty" if dirty.strip() else "")


def dig(d: dict, path: list[str]):
    for k in path:
        d = d[k]
    return d


# ---------------------------------------------------------------- data

def load_runs(cfg: dict) -> dict[str, dict]:
    """{source_name: {run_key: run_entry}}; asserts every configured run is present with the expected counts."""
    out = {}
    for name, rel in cfg["sources"].items():
        rep = json.loads(Path(rel).read_text(encoding="utf-8"))
        if isinstance(rep["runs"], dict):  # defect_presence_prf output: keyed by run dir, matched on run_name
            by_name = {r["run_name"]: r for r in rep["runs"].values()}
            runs = {k: by_name[v["run_name"]] for k, v in cfg["runs"].items() if v["run_name"] in by_name}
        else:
            runs = {r["key"]: r for r in rep["runs"]}
        missing = [k for k in cfg["runs"] if k not in runs]
        assert not missing, f"{rel}: runs missing {missing}"
        exp = cfg["expected"]
        for k in cfg["runs"]:
            r = runs[k]
            if name == "prf":
                for readout in ("binary", "mcq"):
                    assert r[readout]["n"] == exp["n_images"], (k, readout, r[readout]["n"])
            elif name == "w13":
                assert r["n_images"] == exp["n_images"], (k, r["n_images"])
                assert r["identification"]["n_scored"] == exp["n_type_scored"], (k, r["identification"]["n_scored"])
                assert r["mcq"]["n"] == exp["n_mcq"], (k, r["mcq"]["n"])
            else:
                assert r["n_caption"] == exp["n_caption"], (k, r["n_caption"])
                assert r["n_mcq"] == exp["n_mcq"], (k, r["n_mcq"])
        out[name] = runs
    return out


def compute_chance(cfg: dict) -> dict[str, float]:
    ch = cfg["chance"]
    run_dir = Path(ch["reference_run_dir"])
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    keywords = manifest["config"]["eval"]["keywords"]
    rows = [json.loads(line) for line in (run_dir / "predictions.jsonl").open(encoding="utf-8")]

    out: dict[str, float] = {}
    # MCQ uniform guess per type
    per_type = defaultdict(list)
    for r in rows:
        if r["task"] == "mcq":
            lp = r["letter_logprobs"]
            lp = ast.literal_eval(lp) if isinstance(lp, str) else lp
            per_type[r["mcq_type"]].append(1 / len(lp))
    assert sum(len(v) for v in per_type.values()) == cfg["expected"]["n_mcq"]
    for t, v in per_type.items():
        out[f"mcq_uniform:{t}"] = sum(v) / len(v)

    # type acc uniform guess over the object's labels incl. good
    labels = defaultdict(set)
    scored = []
    excl = set(ch["type_acc_exclude_categories"])
    for r in rows:
        if r["task"] == "classify":
            obj, typ = r["label"].split("/")
            labels[obj].add(typ)
            if typ != "good" and obj not in excl:
                scored.append(obj)
    assert len(scored) == cfg["expected"]["n_type_scored"], len(scored)
    out["type_acc_uniform"] = sum(1 / len(labels[o]) for o in scored) / len(scored)
    out["balanced_random"] = 0.5  # balanced accuracy of any input-independent guess

    # caption keyword recall with a random other image's reference caption
    refs = [r["reference"] for r in rows if r["task"] == "caption"]
    assert len(refs) == cfg["expected"]["n_caption"], len(refs)
    for kind in ("location", "morphology"):
        vals = []
        for s in range(ch["caption_random_permutations"]):
            rng = random.Random(ch["caption_random_seed"] + s)
            idx = list(range(len(refs)))
            while True:
                rng.shuffle(idx)
                if all(i != j for i, j in enumerate(idx)):
                    break
            vals.append(keyword_hits([refs[j] for j in idx], refs, keywords[kind])["recall"])
        out[f"caption_random:{kind}"] = sum(vals) / len(vals)
    return out


# ---------------------------------------------------------------- drawing

def style(run: dict, state: str, fs: float = 1.0, ms: float | None = None) -> dict:
    """state: new | keep | grey. ms scales marker area (ms**2, default fs); fs scales the edge width."""
    ms = fs if ms is None else ms
    fam = run["family"]
    colour = GREY if state == "grey" else COLOUR[fam]
    marker = "*" if run["res"] == 518 else MARKER[fam]
    size = {"*": 260, "s": 90, "o": 100}[marker]
    filled = run["lm"] == "lora"
    return dict(marker=marker, s=size * ms ** 2 * (0.75 if state == "grey" else 1.0),
                facecolors=colour if filled else "white", edgecolors=colour,
                linewidths=(1.8 if not filled else 1.0) * fs, zorder={"grey": 3, "keep": 4, "new": 5}[state])


def draw_chance(ax, spec: dict, chance: dict, xlim, ylim, fs: float = 1.0, wrap: int | None = None):
    kw = dict(color=MUTED, linestyle="--", linewidth=1.0 * fs, zorder=1)
    if spec["kind"] == "diagonal_sum_one":
        ax.plot([0, 1], [1, 0], **kw)
        # label sits on the visible part of the diagonal; the angle follows the axes' aspect
        x0 = max(xlim[0], 1 - ylim[1])
        x1 = min(xlim[1], 1 - ylim[0])
        tx = x0 + 0.45 * (x1 - x0)
        ax.text(tx, 1 - tx, spec["label"], rotation=-45, rotation_mode="anchor", fontsize=8 * fs, color=MUTED,
                ha="center", va="bottom", transform_rotates_text=True)
        return
    cx, cy = chance[spec["x"]], chance[spec["y"]]
    ax.axvline(cx, **kw)
    ax.axhline(cy, **kw)
    def fmt(v):
        return f"{v:.3f}".rstrip("0").rstrip(".")

    xtxt = f" random {fmt(cx)}"
    if spec.get("x_note"):
        xtxt += f"\n ({spec['x_note']})"
    ax.text(cx, ylim[1] - 0.005, xtxt, fontsize=7.5 * fs, color=MUTED, ha="left", va="top")
    ytxt = f"random {fmt(cy)}"
    if spec.get("y_note"):
        ytxt += ("\n" + textwrap.fill(f"({spec['y_note']})", wrap) if wrap else f" ({spec['y_note']})")
    ax.text(xlim[1], cy, ytxt + " ", fontsize=7.5 * fs, color=MUTED, ha="right", va="bottom",
            multialignment="right")


def run_handles(cfg, pts, shown, with_xy=True, fs=1.0, ms=None):
    """One legend entry per shown run: its marker and (x, y). Points carry no text labels."""
    handles, keys = [], [k for k in cfg["runs"] if k in shown]
    for k in keys:
        st = style(cfg["runs"][k], shown[k], fs, ms)
        x, y = pts[k]
        handles.append(Line2D([], [], linestyle="none", marker=st["marker"],
                              markersize={"*": 13, "s": 8, "o": 8.5}[st["marker"]] * (fs if ms is None else ms),
                              markerfacecolor=st["facecolors"], markeredgecolor=st["edgecolors"],
                              markeredgewidth=st["linewidths"],
                              label=f"{cfg['runs'][k]['label']}  ({x:.2f}, {y:.2f})" if with_xy
                              else cfg["runs"][k]["label"]))
    return handles, keys


def add_legend(owner, cfg, pts, shown, ncol, anchor, loc, with_xy=True, fs=1.0, ms=None):
    handles, keys = run_handles(cfg, pts, shown, with_xy, fs, ms)
    leg = owner.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncol=ncol, fontsize=8 * fs, frameon=False,
                       handletextpad=0.5, columnspacing=1.8, borderaxespad=0.0)
    for txt, k in zip(leg.get_texts(), keys):
        txt.set_color("#999999" if shown[k] == "grey" else INK)


def draw_step(ax, fig, fcfg, cfg, data, chance, step_idx, show_title=True, legend=True, fs=1.0, wrap=None,
              short=False, ms=None):
    """fs scales every font, marker and line; wrap (chars) breaks long axis labels onto several lines;
    short uses an axis's optional ``sheet_label`` (the full wording then belongs in the figure caption)."""
    step = cfg["steps"][step_idx]
    xs, ys = fcfg["x"], fcfg["y"]
    xlim, ylim = fcfg["xlim"], fcfg["ylim"]
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    def lab(t):
        return textwrap.fill(t, wrap) if wrap else t

    key = "sheet_label" if short else "label"
    ax.set_xlabel(lab(xs.get(key, xs["label"])), color=INK, fontsize=9 * fs)
    ax.set_ylabel(lab(ys.get(key, ys["label"])), color=INK, fontsize=9 * fs)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=8 * fs, width=0.8 * fs, length=3.5 * fs)
    ax.grid(True, color="#E6E6E6", linewidth=0.6 * fs)
    ax.set_axisbelow(True)
    draw_chance(ax, fcfg["chance"], chance, xlim, ylim, fs, wrap)

    # earlier steps' runs that this step does not mention stay grey
    shown = {}
    for s in cfg["steps"][:step_idx]:
        for k in s["new"]:
            shown[k] = "grey"
    for k in step["grey"]:
        shown[k] = "grey"
    for k in step["keep"]:
        shown[k] = "keep"
    for k in step["new"]:
        shown[k] = "new"

    pts = {}
    for k, state in shown.items():
        x = dig(data[xs["source"]][k], xs["path"])
        y = dig(data[ys["source"]][k], ys["path"])
        pts[k] = (x, y)
        ax.scatter([x], [y], **style(cfg["runs"][k], state, fs, ms))

    for src, dst, text in step["arrows"]:
        (x0, y0), (x1, y1) = pts[src], pts[dst]
        ax.annotate("", (x1, y1), (x0, y0), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, shrinkA=9, shrinkB=9,
                                    connectionstyle="arc3,rad=0.15"))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, fontsize=7.5, color=MUTED, style="italic",
                    ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))

    if legend:
        add_legend(ax, cfg, pts, shown, ncol=2, anchor=(0.0, -0.13), loc="upper left")
    if show_title:
        ax.set_title(f"{fcfg['title']}\n{step['title']}", fontsize=10.5, color=INK, loc="left")
    return pts, shown


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    data = load_runs(cfg)
    if "prf" in data and "w13" in data:  # same predictions.jsonl behind both reports
        for k in cfg["runs"]:
            assert data["prf"][k]["predictions_sha256"] == data["w13"][k]["predictions_sha256"], k
    chance = compute_chance(cfg)
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    values = {"script": "scripts/plot_task_scatter.py", "config": args.config, "git_commit": git_commit(),
              "sources": {n: {"path": p, "sha256": sha256(Path(p))} for n, p in cfg["sources"].items()},
              "chance": chance, "figures": {}, "outputs": []}
    n_steps = len(cfg["steps"])
    for fname, fcfg in cfg["figures"].items():
        for i in range(n_steps):
            fig, ax = plt.subplots(figsize=(5.6, 6.0), dpi=200)
            pts, _ = draw_step(ax, fig, fcfg, cfg, data, chance, i)
            fig.tight_layout()
            p = out_dir / f"{fname}_{cfg['steps'][i]['name']}.png"
            fig.savefig(p, facecolor="white")
            plt.close(fig)
            values["outputs"].append(str(p))
        values["figures"][fname] = {k: list(v) for k, v in pts.items()}

    # one sheet per step: task figures on a grid, one shared legend column on the right
    n_rows, n_cols = cfg["sheet_grid"]
    n_fig = len(cfg["figures"])
    assert n_rows * n_cols == n_fig, f"sheet_grid {n_rows}x{n_cols} does not fit {n_fig} figures"
    # sheet_legend: "right" (one column beside the grid) or "bottom" (one row under the grid);
    # sheet_suptitle: False drops the step title, e.g. when the paper caption carries it
    # sheet_panel_inch / sheet_font_scale / sheet_label_wrap: draw the sheet at its printed size (e.g. one row of
    # four panels across a two-column page) instead of shrinking a large figure, so fonts stay legible.
    legend_pos = cfg.get("sheet_legend", "right")
    assert legend_pos in ("right", "bottom"), legend_pos
    with_suptitle = cfg.get("sheet_suptitle", True)
    panel = cfg.get("sheet_panel_inch", 4.6)
    fs = cfg.get("sheet_font_scale", 1.0)
    ms = cfg.get("sheet_marker_scale", fs)  # marker size, independent of the font scale
    wrap = cfg.get("sheet_label_wrap")
    short = cfg.get("sheet_short_labels", False)
    gap = cfg.get("sheet_gap_inch", 0.55)  # bottom legend: left margin and gap between panels (room for y labels)
    row_gap = cfg.get("sheet_row_gap_inch", 0.3 * panel)  # bottom legend: gap between rows (x label + panel title)
    leg_ncol = cfg.get("sheet_legend_ncol")  # bottom legend: columns per row (default: all entries in one row)
    for i, step in enumerate(cfg["steps"]):
        extra_w = 2.4 * fs if legend_pos == "right" else 0.0
        extra_h = 0.6 * fs if legend_pos == "right" else (0.66 if wrap else 0.7) * fs + (0.5 * fs if with_suptitle else 0.0)
        leg_rows = 1
        if legend_pos == "bottom" and leg_ncol:
            leg_rows = -(-(len(step["new"]) + len(step["keep"])) // leg_ncol)
            extra_h += (leg_rows - 1) * 0.22 * fs + (n_rows - 1) * row_gap
        fw, fh = panel * n_cols + extra_w, panel * n_rows + extra_h
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fw, fh), dpi=300 if panel < 3 else 150, squeeze=False)
        for ax, (fname, fcfg) in zip(axes.flat, cfg["figures"].items()):
            pts, shown = draw_step(ax, fig, fcfg, cfg, data, chance, i, show_title=False, legend=False, fs=fs,
                                   wrap=wrap, short=short, ms=ms)
            ax.set_title(fcfg["title"], fontsize=10.5 * fs, color=INK, loc="left")
        if with_suptitle:
            fig.suptitle(step["title"], x=0.01, ha="left", fontsize=13 * fs, fontweight="bold", color=INK)
        # fixed margins instead of tight_layout so every panel gets exactly the same box size
        if legend_pos == "right":
            right = 1 - extra_w / fw
            fig.subplots_adjust(left=0.06, right=right, bottom=0.06, top=0.91 if with_suptitle else 0.96,
                                wspace=0.25, hspace=0.3)
            add_legend(fig, cfg, pts, shown, ncol=1, anchor=(right + 0.01, 0.5), loc="center left",
                       with_xy=False, fs=fs, ms=ms)
        else:
            # margins in inches: x label (one or two lines) plus one legend row below, panel title above
            bottom = ((0.98 if wrap else 1.05) * fs + (leg_rows - 1) * 0.22 * fs) / fh
            top = 1 - ((0.75 if with_suptitle else 0.3) * fs) / fh
            right_in = cfg.get("sheet_right_margin_in", 0.08)  # room for a left-aligned title on the last panel
            axes_w = (fw - gap - right_in - (n_cols - 1) * gap) / n_cols
            fig.subplots_adjust(left=gap / fw, right=1 - right_in / fw, bottom=bottom, top=top,
                                wspace=gap / axes_w, hspace=(row_gap / panel) if n_rows > 1 else 0.3)
            add_legend(fig, cfg, pts, shown, ncol=leg_ncol or len(shown), anchor=(0.5, 0.004), loc="lower center",
                       with_xy=False, fs=fs, ms=ms)
        p = out_dir / f"step{i + 1}_{step['name']}.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        values["outputs"].append(str(p))

    vo = Path(cfg["values_out"])
    vo.parent.mkdir(parents=True, exist_ok=True)
    vo.write_text(json.dumps(values, indent=2), encoding="utf-8")
    print(json.dumps({"chance": chance, "figures": values["figures"]}, indent=1))
    print(f"wrote {len(values['outputs'])} images to {out_dir}, values to {vo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
