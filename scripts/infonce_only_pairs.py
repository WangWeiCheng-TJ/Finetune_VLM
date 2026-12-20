"""InfoNCE-only Stage 1 vs. the full recipe (InfoNCE + 86-way CE), paired per setting.

    python scripts/infonce_only_pairs.py configs/eval/infonce_only_pairs.json

Reads finished runs only (no model, no GPU). Per pair: task metrics from each run's session_summary.md,
best val NLL from run_manifest.json, paired exact McNemar on binary, type and the four MMAD MCQ types
(scripts/paired_mcnemar_runs.py). Writes a JSON + markdown table and a relative-change figure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_mcnemar_runs as M  # noqa: E402

MCQ = ["Anomaly Detection", "Defect Classification", "Defect Description", "Defect Localization"]


def table_rows(md: str, section: str, run: str) -> list[list[str]]:
    part = md.split(section, 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in part.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == run:
            rows.append(cells)
    assert rows, f"{run} not in {section}"
    return rows


def summary_metrics(run_dir: Path) -> dict:
    md = (run_dir.parent / "session_summary.md").read_text(encoding="utf-8")
    run = run_dir.name
    r2 = table_rows(md, "## 2.", run)[0]
    r4 = table_rows(md, "## 4.", run)[0]
    assert int(r2[1]) == 302, f"{run}: expected 302 test images, got {r2[1]}"
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    vals = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "val_nll" and isinstance(v, (int, float)):
                    vals.append(v)
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    walk(man)
    assert vals, f"{run}: no val_nll in manifest"
    return {"macro_f1": float(r2[2]), "rouge_l": float(r2[8]), "loc_recall": float(r2[9]),
            "morph_recall": float(r2[10]), "proj_cos": float(r4[4]), "swap_dnll": float(r4[6]),
            "best_val_nll": min(vals)}


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    mmad = json.loads(Path(cfg["mmad_json"]).expanduser().read_text(encoding="utf-8"))
    out = []
    for p in cfg["pairs"]:
        full, info = Path(p["full"]), Path(p["infonce"])
        cf, ci = M.correctness(full, mmad), M.correctness(info, mmad)
        assert cf.keys() == ci.keys(), f"{p['key']}: sample ids differ"
        paired = {}
        for task in sorted({k[0] for k in cf}):
            keys = [k for k in cf if k[0] == task]
            a = sum(ci[k] and not cf[k] for k in keys)
            b = sum(cf[k] and not ci[k] for k in keys)
            paired[task] = {"n": len(keys), "infonce": sum(ci[k] for k in keys) / len(keys),
                            "full": sum(cf[k] for k in keys) / len(keys),
                            "infonce_only_correct": a, "full_only_correct": b, "p": M.exact_p(a, b)}
        out.append({**p, "paired": paired, "full_metrics": summary_metrics(full),
                    "infonce_metrics": summary_metrics(info)})
    od = Path(cfg["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    (od / "infonce_only_pairs.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    cols = [("binary", "Binary acc"), ("type", "type acc")] + [(f"mcq:{t}", f"MCQ {t.split()[-1]}") for t in MCQ]
    extra = [("macro_f1", "86-way macro-F1"), ("rouge_l", "ROUGE-L"), ("loc_recall", "loc. recall"),
             ("morph_recall", "morph. recall"), ("proj_cos", "cross-image cos"), ("swap_dnll", "swap ΔNLL"),
             ("best_val_nll", "best val NLL")]
    lines = ["| setting | Stage 1 | " + " | ".join(c for _, c in cols + extra) + " |",
             "|---|---|" + "---|" * (len(cols) + len(extra))]
    for r in out:
        for arm, mk in (("InfoNCE + CE", "full"), ("InfoNCE only", "infonce")):
            nums = [(r['paired'][k][mk], r['paired'][k]['full']) for k, _ in cols]
            nums += [(r[mk + '_metrics'][k], r['full_metrics'][k]) for k, _ in extra]
            vals = [f"{v:.3f}" + ("" if mk == "full" else " ↑" if round(v, 3) > round(f, 3)
                                  else " ↓" if round(v, 3) < round(f, 3) else " =") for v, f in nums]
            lines.append(f"| {r['label'] if mk == 'full' else ''} | {arm} | " + " | ".join(vals) + " |")
    lines += ["", "| setting | " + " | ".join(c for _, c in cols) + " |", "|---|" + "---|" * len(cols)]
    for r in out:
        cells = []
        for k, _ in cols:
            q = r["paired"][k]
            cells.append(f"{q['infonce_only_correct']} / {q['full_only_correct']}, p = {q['p']:.3f}")
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    (od / "infonce_only_pairs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot(out, cols, extra[:4], Path(cfg["figure"]))


def plot(out, cols, extra, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    names = [c for _, c in cols + extra]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    ax.axhline(0, color=ink2, lw=0.8)
    w = 0.18
    for i, r in enumerate(out):
        ys, sig = [], []
        for k, _ in cols:
            q = r["paired"][k]
            ys.append(100 * (q["infonce"] - q["full"]) / q["full"])
            sig.append(q["p"] < 0.05)
        for k, _ in extra:
            f, n = r["full_metrics"][k], r["infonce_metrics"][k]
            ys.append(100 * (n - f) / f)
            sig.append(None)
        xs = [j + (i - 1.5) * w for j in range(len(names))]
        for x, y, s in zip(xs, ys, sig):
            ax.scatter(x, y, s=34, marker="o" if s is not None else "D",
                       facecolor=colors[i] if s in (True, None) else "white", edgecolor=colors[i], lw=1.4, zorder=3)
        ax.scatter([], [], s=34, color=colors[i], label=r["label"])
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=7, color=ink)
    ax.set_ylabel("InfoNCE-only vs. InfoNCE + CE (%)", fontsize=8, color=ink)
    ax.tick_params(axis="y", labelsize=7, colors=ink)
    ax.grid(axis="y", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.text(1.0, -0.42, "circle: paired McNemar, filled p < 0.05, hollow n.s.; diamond: no paired test",
            transform=ax.transAxes, ha="right", fontsize=6, color=ink2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    main()
