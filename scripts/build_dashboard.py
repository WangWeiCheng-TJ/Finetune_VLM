"""Wave 10: one self-contained offline HTML dashboard over the 21-run comparison (read-only inputs).

    python scripts/build_dashboard.py [--comparison results/all_21_runs_comparison/comparison_report.json]
        [--case-rag results/all_21_runs_comparison/case_rag_suite.json]
        [--forensics results/all_21_runs_comparison/error_forensics.json]
        [--unseen-glob "results/20261207-*/**/unseen_report.json"] [--results-root results]
        [--charts-dir results/all_21_runs_comparison] [--out results/all_21_runs_comparison/tsmc_vlm_dashboard.html]

Inputs: ``comparison_report.json`` (leaderboard), ``case_rag_suite.json`` (Wave 9), ``error_forensics.json``
(Wave 10), the held-out ``unseen_report.json`` files, every leaderboard run's ``run_manifest.json`` (GPU name from
``environment.gpu``, precision from the first of ``llm.dtype`` / ``native_vlm.dtype`` / ``vision.dtype`` of its
config) and the PNG charts in ``CHARTS``. A missing input or a leaderboard run without a manifest raises.

The page carries everything inline: CSS, JS, the data as one ``application/json`` block, the charts as base64
``data:`` URIs. ``external_asset_urls`` lists every ``src`` / ``href`` / CSS ``url()`` / ``@import`` that points to
the network; the build fails when that list is not empty.

Panels: executive KPI cards and the hardware / precision banner; the 21-run leaderboard (sort by any column, filter by
kind and GPU, search); the held-out tab (A-E miss rates with 95% intervals, test FPR, val temperature scaling ECE
before / after, Rules 1-5); the forensics tab (paired McNemar, category deltas, taxonomy, top confusions); the
Case-RAG tab (``text_only`` vs ``visual_grounded``); the chart gallery with click-to-zoom.
"""
from __future__ import annotations

import argparse
import base64
import glob
import html
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CHARTS = (("stitched_vs_native_lora.png", "Stitched 1.5B vs native 3B vs DINOv2 probe"),
          ("unseen_escape_summary.png", "Unseen-defect escapes per detector"),
          ("macro_f1_vs_swap_dnll.png", "Macro-F1 vs image-swap delta NLL"),
          ("per_category_f1_heatmap.png", "Per-category Macro-F1 heatmap"))
DETECTORS = (("A_vlm", "A: VLM 1-p(good)"), ("B_probe", "B: DINOv2 probe"), ("C_knn", "C: kNN-to-normal"),
             ("D_cascade", "D: A OR C"), ("E_vlm_or_probe", "E: A OR B"))
GPU_SHORT = (("A100", "A100"), ("L4", "L4"), ("T4", "T4"))
DTYPE_SHORT = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
SESSION = re.compile(r"^\d{8}-\d{6}-(?:w\d+_)?(.+)$")
EXTERNAL = re.compile(r"""(?:\b(?:src|href|action|poster|data)\s*=\s*["']?\s*(?:https?:)?//)"""
                      r"""|(?:url\(\s*["']?\s*(?:https?:)?//)|(?:@import\s+(?:url\()?\s*["']?\s*(?:https?:)?//)""",
                      re.I)


def external_asset_urls(page: str) -> list[str]:
    """Every attribute / CSS reference in ``page`` that would load something over the network."""
    return [m.group(0) for m in EXTERNAL.finditer(page)]


def gpu_short(name: str | None) -> str:
    if not name:
        raise ValueError("run manifest has no environment.gpu")
    for key, short in GPU_SHORT:
        if key in name:
            return short
    return name


def precision_of(config: dict) -> str:
    """Model weight dtype of a run: ``llm.dtype``, else ``native_vlm.dtype``, else ``vision.dtype``."""
    for section in ("llm", "native_vlm", "vision"):
        dt = config.get(section, {}).get("dtype")
        if dt:
            return DTYPE_SHORT.get(dt, dt)
    raise ValueError("config has no llm / native_vlm / vision dtype")


def filter_kind(row: dict) -> str:
    """Leaderboard filter group: ``probe``, ``native_vlm``, ``sanity`` or ``stitch``."""
    if row["kind"] == "linear_probe":
        return "probe"
    if row["kind"] == "native_vlm":
        return "native_vlm"
    return "sanity" if "sanity" in row["run"] else "stitch"


def leaderboard_rows(report: dict, results_root) -> list[dict]:
    """Leaderboard rows in report order, each with GPU and precision read from the run's manifest."""
    rows = []
    for rank, r in enumerate(report["leaderboard"], 1):
        folder = r["run"].split(":", 1)[-1]
        path = Path(results_root) / r["session"] / folder / "run_manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"no manifest for leaderboard run {r['run']!r} at {path}")
        m = json.loads(path.read_text(encoding="utf-8"))
        gpu = m["environment"].get("gpu")
        rows.append({"rank": rank, "run": r["run"], "session": r["session"], "kind": r["kind"],
                     "filter_kind": filter_kind(r), "connection": r["connection"], "n_test": r["n_test"],
                     "macro_f1": r["macro_f1"], "accuracy": r["accuracy"], "anomaly_accuracy": r["anomaly_accuracy"],
                     "mcq_accuracy": r["mcq_accuracy"], "bleu4": r["bleu4"], "gpu": gpu, "gpu_short": gpu_short(gpu),
                     "dtype": precision_of(m["config"]), "held_out": bool((m["data"].get("holdout") or {})
                                                                          .get("held_out_defects"))})
    return rows


def hardware_groups(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[str]] = {}
    for r in rows:
        groups.setdefault((r["gpu_short"], r["dtype"], r["gpu"]), []).append(r["run"])
    return [{"gpu_short": g, "dtype": d, "gpu": full, "n_runs": len(v), "runs": v}
            for (g, d, full), v in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))]


def short_name(report_path) -> str:
    session = Path(report_path).parent.parent.name
    m = SESSION.match(session)
    if m is None:
        raise ValueError(f"{report_path}: session folder {session!r} is not <YYYYMMDD-HHMMSS>-<name>")
    return m.group(1)


def unseen_panel(paths) -> list[dict]:
    """One entry per held-out report: detectors (unseen / seen miss, test FPR), calibration and Rules 1-5."""
    out = []
    for p in sorted(Path(x) for x in paths):
        rep = json.loads(p.read_text(encoding="utf-8"))
        n = rep["n_images"]
        det = {}
        for key, label in DETECTORS:
            d = rep["detectors"][key]
            if d["miss"]["unseen"]["n"] != n["test_unseen_defect"]:
                raise AssertionError(f"{p}: {key} counts {d['miss']['unseen']['n']} unseen images, "
                                     f"the report {n['test_unseen_defect']}")
            det[key] = {"label": label, "unseen": d["miss"]["unseen"], "seen": d["miss"]["seen"],
                        "test_fpr": d["test_fpr"], "val_fpr": d["val_fpr"]}
        cal = rep.get("calibration") or {}
        calib = None
        if cal:
            calib = {"status": cal["status"], "temperature": cal["temperature"],
                     **{split: None if not cal.get(split) else
                        {k: {"ece": cal[split][k]["ece"], "nll": cal[split][k]["nll"],
                             "accuracy": cal[split][k]["accuracy"]} for k in ("before", "after")}
                        for split in ("val", "test")}}
        out.append({"name": short_name(p), "run": rep["run_name"], "train_k_shot": rep["train_k_shot"],
                    "n_images": n, "held_out_defects": rep["held_out_defects"], "detectors": det,
                    "calibration": calib, "mcnemar_D_vs_E": rep.get("mcnemar_D_vs_E"),
                    "verdicts": [{k: v[k] for k in ("rule", "text", "holds", "status")} for v in rep["verdicts"]]})
    names = [u["name"] for u in out]
    if not out or len(set(names)) != len(names):
        raise ValueError(f"need at least one held-out report with distinct session names, got {names}")
    return out


def case_rag_rows(suite: dict, baseline: str) -> list[dict]:
    """Every run with a ``visual_grounded`` mode, then ``baseline`` (text only)."""
    def mode(m):
        if m is None:
            return None
        return {"f1": m["refusal"]["f1"], "precision": m["refusal"]["precision"], "recall": m["refusal"]["recall"],
                "correct_match": m["n_defect_correct_match_rate"], "wrong_refusal": m["n_defect_wrong_refusal_rate"],
                "fp_refusal": m["false_positive_refusal_rate"], "n_gated": m["n_gated"],
                "unseen_refusal": (m["unseen"] or {}).get("n_unseen_defect_refusal_rate")}
    rows = [r for r in suite["runs"] if r["visual_grounded"] is not None]
    rows += [r for r in suite["runs"] if r["run"] == baseline and r["visual_grounded"] is None]
    if not any(r["run"] == baseline for r in rows):
        raise ValueError(f"case_rag_suite.json has no run {baseline!r}")
    return [{"run": r["run"], "session": r["session"], "run_kind": r["run_kind"], "text_only": mode(r["text_only"]),
             "visual_grounded": mode(r["visual_grounded"])} for r in rows]


def kpis(board: list[dict], forensics: dict, unseen: list[dict], rag: list[dict]) -> dict:
    """The headline numbers, each read from its source file."""
    champ, base = forensics["params"]["champion"], forensics["params"]["baseline"]
    by_run = {r["run"]: r for r in board}
    for name in (champ, base):
        if name not in by_run:
            raise ValueError(f"leaderboard has no run {name!r}")
    pair = [m for m in forensics["mcnemar"] if (m["run_a"], m["run_b"]) == (champ, base)]
    if len(pair) != 1:
        raise ValueError(f"error_forensics.json needs exactly one McNemar pair {champ} vs {base}")
    fewshot = [u for u in unseen if u["train_k_shot"]]
    if len(fewshot) != 1:
        raise ValueError(f"need exactly one few-shot held-out report, got {[u['name'] for u in fewshot]}")
    e = fewshot[0]["detectors"]["E_vlm_or_probe"]["unseen"]
    rag_champ = [r for r in rag if r["run"] == champ]
    if len(rag_champ) != 1 or rag_champ[0]["visual_grounded"] is None:
        raise ValueError(f"case_rag_suite.json has no visual_grounded record of {champ!r}")
    return {"n_runs": len(board), "champion": champ, "baseline": base,
            "champion_macro_f1": by_run[champ]["macro_f1"], "baseline_macro_f1": by_run[base]["macro_f1"],
            "mcnemar_classification_p": pair[0]["classification"]["p_value"],
            "mcnemar_anomaly_p": pair[0]["anomaly"]["p_value"], "mcnemar_n": pair[0]["n_common"],
            "fewshot_run": fewshot[0]["name"], "fewshot_k": fewshot[0]["train_k_shot"],
            "fewshot_e_unseen_misses": e["count"], "fewshot_e_unseen_n": e["n"], "fewshot_e_unseen_ci": e["ci"],
            "rag_f1_text_only": rag_champ[0]["text_only"]["f1"],
            "rag_f1_visual_grounded": rag_champ[0]["visual_grounded"]["f1"]}


def chart_entries(charts_dir) -> list[dict]:
    out = []
    for fname, title in CHARTS:
        path = Path(charts_dir) / fname
        if not path.is_file():
            raise FileNotFoundError(f"chart {path} is missing")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"{path} is not a PNG file")
        out.append({"file": fname, "title": title, "bytes": len(data),
                    "data_uri": "data:image/png;base64," + base64.b64encode(data).decode("ascii")})
    return out


def collect(comparison, case_rag, forensics, unseen_paths, results_root, charts_dir) -> dict:
    """Every number the page shows, from the input files."""
    report = json.loads(Path(comparison).read_text(encoding="utf-8"))
    suite = json.loads(Path(case_rag).read_text(encoding="utf-8"))
    fx = json.loads(Path(forensics).read_text(encoding="utf-8"))
    board = leaderboard_rows(report, results_root)
    unseen = unseen_panel(unseen_paths)
    rag = case_rag_rows(suite, fx["params"]["baseline"])
    return {"sources": {"comparison": Path(comparison).as_posix(), "case_rag": Path(case_rag).as_posix(),
                        "forensics": Path(forensics).as_posix(),
                        "unseen_reports": sorted(Path(p).as_posix() for p in unseen_paths),
                        "forensics_git": fx.get("forensics_git", {}).get("commit")},
            "kpis": kpis(board, fx, unseen, rag), "hardware": hardware_groups(board), "leaderboard": board,
            "unseen": unseen, "case_rag": rag,
            "forensics": {"params": fx["params"], "counts": fx["counts"], "mcnemar": fx["mcnemar"],
                          "runs": [{k: r[k] for k in ("run", "session", "n_images", "vlm_axis", "probe_axis",
                                                      "classification_accuracy", "anomaly_accuracy", "held_out")}
                                   for r in fx["runs"]],
                          "top_confusions": fx["top_confusions"], "category_delta": fx["category_delta"]},
            "charts": chart_entries(charts_dir)}


def _e(text) -> str:
    return html.escape(str(text), quote=True)


def _p(v: float) -> str:
    return f"{v:.3g}" if v >= 1e-3 else f"{v:.2e}"


def kpi_html(k: dict) -> str:
    cards = [
        ("Verified runs", f"{k['n_runs']}", "pass verify_manifest, one leaderboard"),
        ("Champion Macro-F1", f"{k['champion_macro_f1']:.3f}", f"{k['champion']}"),
        ("Native 3B + LoRA Macro-F1", f"{k['baseline_macro_f1']:.3f}", f"{k['baseline']}"),
        ("Paired McNemar p (classify)", _p(k["mcnemar_classification_p"]),
         f"champion vs native LoRA, N={k['mcnemar_n']}; anomaly p={_p(k['mcnemar_anomaly_p'])}"),
        (f"{k['fewshot_k']}-shot unseen escapes (E)", f"{k['fewshot_e_unseen_misses']}/{k['fewshot_e_unseen_n']}",
         f"{k['fewshot_run']}, 95% CI up to {100 * k['fewshot_e_unseen_ci'][1]:.1f}%"),
        ("Case-RAG refusal F1", f"{k['rag_f1_text_only']:.3f} → {k['rag_f1_visual_grounded']:.3f}",
         "text_only → visual_grounded, champion run"),
    ]
    return "\n".join(f'<div class="kpi"><div class="kpi-label">{_e(t)}</div><div class="kpi-value">{_e(v)}</div>'
                     f'<div class="kpi-note">{_e(n)}</div></div>' for t, v, n in cards)


def hardware_html(groups: list[dict]) -> str:
    chips = "".join(f'<span class="hw-chip" title="{_e(", ".join(g["runs"]))}"><b>{_e(g["gpu_short"])}</b> '
                    f'{_e(g["dtype"])} &middot; {g["n_runs"]} runs <small>({_e(g["gpu"])})</small></span>'
                    for g in groups)
    return (f'<strong>Hardware &amp; precision audit</strong> {chips}<span class="hw-note">Runs on different GPUs '
            'and dtypes share data, split and questions, not numerics: compare within a group first.</span>')


def gallery_html(charts: list[dict]) -> str:
    return "\n".join(f'<figure class="thumb" data-zoom="{i}"><img alt="{_e(c["title"])}" src="{c["data_uri"]}">'
                     f'<figcaption>{_e(c["title"])} <small>({_e(c["file"])})</small></figcaption></figure>'
                     for i, c in enumerate(charts))


def build_html(data: dict) -> str:
    payload = {k: v for k, v in data.items() if k != "charts"}
    payload["charts"] = [{k: c[k] for k in ("file", "title")} for c in data["charts"]]
    blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    page = (TEMPLATE.replace("__KPIS__", kpi_html(data["kpis"]))
            .replace("__HARDWARE__", hardware_html(data["hardware"]))
            .replace("__GALLERY__", gallery_html(data["charts"]))
            .replace("__DATA__", blob))
    bad = external_asset_urls(page)
    if bad:
        raise AssertionError(f"dashboard would load external assets: {bad[:3]}")
    return page


def build_dashboard(comparison, case_rag, forensics, unseen_paths, results_root, charts_dir, out) -> dict:
    data = collect(comparison, case_rag, forensics, unseen_paths, results_root, charts_dir)
    page = build_html(data)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    return {"out": out.as_posix(), "bytes": out.stat().st_size, "n_runs": len(data["leaderboard"]),
            "n_unseen_reports": len(data["unseen"]), "n_charts": len(data["charts"]), "kpis": data["kpis"]}


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Industrial VLM defect inspection: 21-run dashboard</title>
<style>
:root{color-scheme:light;--surface-0:#f4f4f2;--surface-1:#fcfcfb;--border:#dcdbd6;--text-primary:#0b0b0b;
--text-secondary:#52514e;--text-muted:#77766f;--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;
--series-4:#eda100;--pos:#2a78d6;--neg:#e34948;--mid:#c9c8c2;--good:#0ca30c;--critical:#d03b3b;--warning:#fab219}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface-0:#111110;--surface-1:#1a1a19;--border:#383835;
--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#9a998f;--series-1:#3987e5;--series-2:#d95926;
--series-3:#199e70;--series-4:#c98500;--pos:#3987e5;--neg:#e66767;--mid:#4a4a46}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--surface-0);
color:var(--text-primary)}
header{padding:18px 24px 6px}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:16px;margin:18px 0 8px}
.sub{color:var(--text-secondary);margin:0}
main{padding:0 24px 32px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:12px 0}
.kpi{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.kpi-label{color:var(--text-secondary);font-size:12px}
.kpi-value{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums;margin:2px 0}
.kpi-note{color:var(--text-muted);font-size:11.5px;overflow-wrap:anywhere}
.banner{background:var(--surface-1);border:1px solid var(--border);border-left:4px solid var(--series-1);
border-radius:6px;padding:8px 12px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.hw-chip{border:1px solid var(--border);border-radius:999px;padding:2px 10px}
.hw-chip small,.hw-note{color:var(--text-muted)}
.hw-note{font-size:12px;flex-basis:100%}
nav.tabs{display:flex;flex-wrap:wrap;gap:4px;margin:16px 0 0;border-bottom:1px solid var(--border)}
nav.tabs button{background:none;border:0;border-bottom:2px solid transparent;padding:8px 12px;cursor:pointer;
color:var(--text-secondary);font:inherit}
nav.tabs button[aria-selected=true]{color:var(--text-primary);border-bottom-color:var(--series-1);font-weight:600}
section.tab{display:none;background:var(--surface-1);border:1px solid var(--border);border-top:0;padding:12px 16px;
border-radius:0 0 8px 8px}
section.tab.active{display:block}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px}
.controls label{color:var(--text-secondary);font-size:12.5px}
select,input[type=search]{font:inherit;padding:4px 8px;border:1px solid var(--border);border-radius:6px;
background:var(--surface-1);color:var(--text-primary)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--text-secondary);font-size:12.5px;white-space:nowrap}
th.sortable{cursor:pointer}
th.sortable:after{content:" \2195";color:var(--text-muted)}
th[aria-sort=ascending]:after{content:" \2191"}
th[aria-sort=descending]:after{content:" \2193"}
td.num,th.num{text-align:right}
td code{font-size:12px}
.wrap{overflow-x:auto}
.badge{display:inline-block;border-radius:4px;padding:1px 6px;font-size:11.5px;border:1px solid var(--border)}
.badge.yes{border-color:var(--good)}.badge.no{border-color:var(--critical)}.badge.pending{border-color:var(--warning)}
.bar-row{display:grid;grid-template-columns:200px 1fr 230px;gap:8px;align-items:center;margin:4px 0}
.bar-track{position:relative;height:16px}
.bar{position:absolute;top:2px;height:12px;border-radius:0 4px 4px 0;background:var(--series-1)}
.ci{position:absolute;top:7px;height:2px;background:var(--text-secondary)}
.ci:before,.ci:after{content:"";position:absolute;top:-4px;width:1px;height:10px;background:var(--text-secondary)}
.ci:before{left:0}.ci:after{right:0}
.bar-val{color:var(--text-secondary);font-size:12px}
.delta-row{display:grid;grid-template-columns:110px 1fr 70px;gap:8px;align-items:center;margin:3px 0}
.delta-track{position:relative;height:16px}
.delta-axis{position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--mid)}
.delta-bar{position:absolute;top:2px;height:12px}
.stack-row{display:grid;grid-template-columns:minmax(260px,400px) 1fr 190px;gap:8px;align-items:center;margin:4px 0}
.stack-row code{font-size:11.5px;overflow-wrap:anywhere}
.stack{display:flex;height:16px;gap:2px}
.stack span{display:block;height:100%}
.stack span:first-child{border-radius:4px 0 0 4px}.stack span:last-child{border-radius:0 4px 4px 0}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--text-secondary);margin:6px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.thumb{margin:0;border:1px solid var(--border);border-radius:6px;padding:6px;cursor:zoom-in;background:#fff}
.thumb img{width:100%;display:block}
.thumb figcaption{color:#333;font-size:12px;margin-top:4px}
#zoom-modal{position:fixed;inset:0;background:rgba(0,0,0,.82);display:none;align-items:center;justify-content:center;
z-index:20;cursor:zoom-out;padding:24px}
#zoom-modal.open{display:flex}
#zoom-modal img{max-width:100%;max-height:100%;background:#fff}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
border:1px solid var(--border);border-radius:6px;padding:5px 8px;font-size:12px;display:none;z-index:30;
max-width:360px;box-shadow:0 2px 8px rgba(0,0,0,.18)}
.muted{color:var(--text-muted)}
</style>
</head>
<body>
<header>
<h1>Industrial VLM defect inspection: 21-run evidence dashboard</h1>
<p class="sub">DS-MVTec (MMAD), group split by source image, seed 0. Offline single file: every number below is read
from the run outputs at build time.</p>
</header>
<main>
<div id="kpi-cards" class="kpis">
__KPIS__
</div>
<div id="hardware-banner" class="banner">
__HARDWARE__
</div>
<noscript><p>The tables below need JavaScript; the raw data sits in the dash-data block of this file.</p></noscript>
<nav class="tabs" role="tablist">
<button role="tab" data-tab="tab-leaderboard" aria-selected="true">21-run leaderboard</button>
<button role="tab" data-tab="tab-unseen" aria-selected="false">Unseen defects &amp; 3-shot</button>
<button role="tab" data-tab="tab-forensics" aria-selected="false">Error forensics &amp; head-to-head</button>
<button role="tab" data-tab="tab-case-rag" aria-selected="false">Visual-grounded Case-RAG</button>
<button role="tab" data-tab="tab-charts" aria-selected="false">Charts</button>
</nav>
<section id="tab-leaderboard" class="tab active" role="tabpanel">
<div class="controls">
<label>Kind <select id="lb-kind"><option value="all">all</option><option value="stitch">stitch</option>
<option value="native_vlm">native_vlm</option><option value="probe">probe</option><option value="sanity">sanity</option>
</select></label>
<label>Hardware <select id="lb-hw"><option value="all">all</option><option value="A100">A100</option>
<option value="L4">L4</option><option value="T4">T4</option></select></label>
<label>Search <input id="lb-search" type="search" placeholder="run, connection, session"></label>
<span id="lb-count" class="muted"></span>
</div>
<div class="wrap"><table id="lb-table"><thead><tr></tr></thead><tbody></tbody></table></div>
<p class="muted">Held-out runs (marked) test 372-513 images with seen labels only as classify options; their
Macro-F1 is not comparable with the 302-image closed-set runs.</p>
</section>
<section id="tab-unseen" class="tab" role="tabpanel">
<div class="controls"><label>Held-out run <select id="un-select"></select></label><span id="un-meta" class="muted"></span></div>
<div class="grid2">
<div><h2>Unseen-defect miss rate, 95% Clopper-Pearson</h2><div id="un-bars"></div>
<h2>Seen-defect miss rate and test FPR</h2><div class="wrap"><table id="un-table"></table></div></div>
<div><h2>Val-only temperature scaling (classify)</h2><div class="wrap"><table id="un-cal"></table></div>
<h2>Pre-registered reading rules</h2><div class="wrap"><table id="un-rules"></table></div></div>
</div>
</section>
<section id="tab-forensics" class="tab" role="tabpanel">
<h2>Exact paired McNemar (same test images)</h2><div class="wrap"><table id="fx-mcnemar"></table></div>
<div class="grid2">
<div><h2 id="fx-delta-title">Per-category classify accuracy delta</h2><div id="fx-delta"></div></div>
<div><h2>Top confusions</h2><div class="controls"><select id="fx-conf-run"></select></div>
<div class="wrap"><table id="fx-conf"></table></div></div>
</div>
<h2>Failure taxonomy, probe axis (runs with probe_predictions.jsonl)</h2>
<div id="fx-probe-legend" class="legend"></div><div id="fx-probe"></div>
<h2>Failure taxonomy, VLM axis (every run)</h2>
<div id="fx-vlm-legend" class="legend"></div><div id="fx-vlm"></div>
<h2>Taxonomy counts</h2><div class="wrap"><table id="fx-tax"></table></div>
</section>
<section id="tab-case-rag" class="tab" role="tabpanel">
<h2>Refusal gate: text_only vs visual_grounded</h2>
<p class="muted">Positive class: a gated image whose VLM label differs from GT. visual_grounded compares the VLM label
with the run's frozen DINOv2 probe; runs without a probe only have text_only.</p>
<div class="wrap"><table id="rag-table"></table></div>
</section>
<section id="tab-charts" class="tab" role="tabpanel">
<div class="gallery">
__GALLERY__
</div>
</section>
</main>
<div id="zoom-modal" role="dialog" aria-label="Zoomed chart"><img id="zoom-img" alt=""></div>
<div id="tip"></div>
<script type="application/json" id="dash-data">__DATA__</script>
<script>
(function(){
"use strict";
var D=JSON.parse(document.getElementById("dash-data").textContent);
function esc(s){return String(s).replace(/[&<>"']/g,function(c){return{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c];});}
function f3(v){return v===null||v===undefined?"-":Number(v).toFixed(3);}
function pct(v){return v===null||v===undefined?"-":(100*v).toFixed(1)+"%";}
function pv(v){return v>=1e-3?Number(v).toPrecision(3):Number(v).toExponential(2);}
function el(id){return document.getElementById(id);}
var tip=el("tip");
document.addEventListener("mouseover",function(e){var t=e.target.closest("[data-tip]");if(!t){tip.style.display="none";return;}
tip.textContent=t.getAttribute("data-tip");tip.style.display="block";});
document.addEventListener("mousemove",function(e){if(tip.style.display==="block"){tip.style.left=(e.clientX+14)+"px";tip.style.top=(e.clientY+12)+"px";}});
Array.prototype.forEach.call(document.querySelectorAll("nav.tabs button"),function(b){b.addEventListener("click",function(){
Array.prototype.forEach.call(document.querySelectorAll("nav.tabs button"),function(x){x.setAttribute("aria-selected",x===b?"true":"false");});
Array.prototype.forEach.call(document.querySelectorAll("section.tab"),function(s){s.classList.toggle("active",s.id===b.getAttribute("data-tab"));});});});
/* leaderboard */
var COLS=[["rank","#",1],["run","Run",0],["filter_kind","Kind",0],["connection","Connection",0],["n_test","N",1],
["macro_f1","Macro-F1",1],["accuracy","Acc",1],["anomaly_accuracy","Anomaly Acc",1],["mcq_accuracy","MCQ Acc",1],
["bleu4","BLEU-4",1],["gpu_short","GPU",0],["dtype","dtype",0]];
var sortKey="rank",sortDir=1;
var head=el("lb-table").querySelector("thead tr");
head.innerHTML=COLS.map(function(c){return '<th class="sortable'+(c[2]?" num":"")+'" data-k="'+c[0]+'">'+esc(c[1])+"</th>";}).join("");
Array.prototype.forEach.call(head.children,function(th){th.addEventListener("click",function(){var k=th.getAttribute("data-k");
if(k===sortKey){sortDir=-sortDir;}else{sortKey=k;sortDir=(k==="rank"||k==="run")?1:-1;}renderLB();});});
function renderLB(){
var kind=el("lb-kind").value,hw=el("lb-hw").value,q=el("lb-search").value.trim().toLowerCase();
var rows=D.leaderboard.filter(function(r){return(kind==="all"||r.filter_kind===kind)&&(hw==="all"||r.gpu_short===hw)&&
(!q||(r.run+" "+r.connection+" "+r.session).toLowerCase().indexOf(q)>=0);});
rows.sort(function(a,b){var x=a[sortKey],y=b[sortKey];if(x===null||x===undefined)return 1;if(y===null||y===undefined)return -1;
return(x<y?-1:x>y?1:0)*sortDir;});
el("lb-table").querySelector("tbody").innerHTML=rows.map(function(r){return "<tr><td class=num>"+r.rank+"</td><td><code>"+esc(r.run)+"</code>"+
(r.held_out?' <span class="badge">held-out</span>':"")+"</td><td>"+esc(r.filter_kind)+"</td><td>"+esc(r.connection)+"</td><td class=num>"+r.n_test+
"</td><td class=num>"+f3(r.macro_f1)+"</td><td class=num>"+f3(r.accuracy)+"</td><td class=num>"+f3(r.anomaly_accuracy)+"</td><td class=num>"+
f3(r.mcq_accuracy)+"</td><td class=num>"+f3(r.bleu4)+'</td><td data-tip="'+esc(r.gpu)+'">'+esc(r.gpu_short)+"</td><td>"+esc(r.dtype)+"</td></tr>";}).join("");
Array.prototype.forEach.call(head.children,function(th){th.setAttribute("aria-sort",th.getAttribute("data-k")===sortKey?(sortDir>0?"ascending":"descending"):"none");});
el("lb-count").textContent=rows.length+" of "+D.leaderboard.length+" runs";}
["lb-kind","lb-hw","lb-search"].forEach(function(id){el(id).addEventListener("input",renderLB);});
renderLB();
/* unseen */
var us=el("un-select");
us.innerHTML=D.unseen.map(function(u,i){return '<option value="'+i+'">'+esc(u.name)+"</option>";}).join("");
function badge(v){if(v.status!=="decided")return '<span class="badge pending">'+esc(v.status)+"</span>";
return v.holds?'<span class="badge yes">holds</span>':'<span class="badge no">does not hold</span>';}
function renderUnseen(){var u=D.unseen[+us.value];var n=u.n_images;
el("un-meta").textContent=u.run+" | "+(u.train_k_shot||0)+"-shot | test "+n.test+" images: "+n.test_unseen_defect+" unseen, "+
n.test_seen_defect+" seen defects, "+n.test_normal+" normal";
var max=0;Object.keys(u.detectors).forEach(function(k){var m=u.detectors[k].unseen;if(m.ci)max=Math.max(max,m.ci[1]);});max=Math.max(max,0.05);
el("un-bars").innerHTML=Object.keys(u.detectors).map(function(k){var d=u.detectors[k],m=d.unseen;if(m.rate===null)return "";
var w=100*m.rate/max,lo=100*m.ci[0]/max,hi=100*m.ci[1]/max;
return '<div class="bar-row" data-tip="'+esc(d.label+": "+m.count+"/"+m.n+" unseen missed, 95% CI "+pct(m.ci[0])+"-"+pct(m.ci[1]))+'"><span>'+esc(d.label)+
'</span><div class="bar-track"><div class="bar" style="width:'+w+'%"></div><div class="ci" style="left:'+lo+"%;width:"+(hi-lo)+'%"></div></div><span class="bar-val">'+
pct(m.rate)+" ("+m.count+"/"+m.n+") CI "+pct(m.ci[0])+"-"+pct(m.ci[1])+"</span></div>";}).join("");
el("un-table").innerHTML="<tr><th>Detector</th><th class=num>Unseen miss</th><th class=num>Seen miss</th><th class=num>Test FPR</th><th class=num>Val FPR</th></tr>"+
Object.keys(u.detectors).map(function(k){var d=u.detectors[k];function c(m){return m.rate===null?"-":pct(m.rate)+" ("+m.count+"/"+m.n+")";}
return "<tr><td>"+esc(d.label)+"</td><td class=num>"+c(d.unseen)+"</td><td class=num>"+c(d.seen)+"</td><td class=num>"+c(d.test_fpr)+"</td><td class=num>"+c(d.val_fpr)+"</td></tr>";}).join("");
var c=u.calibration;
el("un-cal").innerHTML=!c?"<tr><td>No calibration record.</td></tr>":"<tr><th>Split</th><th class=num>ECE before</th><th class=num>ECE after</th><th class=num>NLL before</th><th class=num>NLL after</th><th class=num>Acc</th></tr>"+
["val","test"].filter(function(s){return c[s];}).map(function(s){var b=c[s].before,a=c[s].after;return "<tr><td>"+s+"</td><td class=num>"+f3(b.ece)+"</td><td class=num>"+f3(a.ece)+
"</td><td class=num>"+f3(b.nll)+"</td><td class=num>"+f3(a.nll)+"</td><td class=num>"+f3(a.accuracy)+"</td></tr>";}).join("")+
'<tr><td colspan=6 class="muted">T = '+f3(c.temperature)+" fitted on val only ("+esc(c.status)+")</td></tr>";
el("un-rules").innerHTML="<tr><th>Rule</th><th>Verdict</th><th>Statement</th></tr>"+u.verdicts.map(function(v){return "<tr><td>"+v.rule+"</td><td>"+badge(v)+"</td><td>"+esc(v.text)+"</td></tr>";}).join("");}
us.addEventListener("change",renderUnseen);renderUnseen();
/* forensics */
var F=D.forensics;
el("fx-mcnemar").innerHTML="<tr><th>Run A</th><th>Run B</th><th class=num>N</th><th>Metric</th><th class=num>Acc A</th><th class=num>Acc B</th><th class=num>Only A right</th><th class=num>Only B right</th><th class=num>p (exact)</th></tr>"+
F.mcnemar.map(function(m){return ["classification","anomaly"].map(function(k){var x=m[k];return "<tr><td><code>"+esc(m.run_a)+"</code></td><td><code>"+esc(m.run_b)+"</code></td><td class=num>"+m.n_common+
"</td><td>"+k+"</td><td class=num>"+f3(x.accuracy_a)+"</td><td class=num>"+f3(x.accuracy_b)+"</td><td class=num>"+x.only_a_correct+"</td><td class=num>"+x.only_b_correct+"</td><td class=num>"+pv(x.p_value)+"</td></tr>";}).join("");}).join("");
var cd=F.category_delta;el("fx-delta-title").textContent="Per-category classify accuracy: "+cd.run_a+" minus "+cd.run_b;
var dm=Math.max.apply(null,cd.rows.map(function(r){return Math.abs(r.delta);}).concat([0.05]));
el("fx-delta").innerHTML=cd.rows.map(function(r){var w=50*Math.abs(r.delta)/dm;var pos=r.delta>=0;
return '<div class="delta-row" data-tip="'+esc(r.category+" (N="+r.n+"): "+pct(r.accuracy_a)+" vs "+pct(r.accuracy_b))+'"><span>'+esc(r.category)+
'</span><div class="delta-track"><div class="delta-axis"></div><div class="delta-bar" style="'+(pos?"left:50%;border-radius:0 4px 4px 0;background:var(--pos);":"right:50%;border-radius:4px 0 0 4px;background:var(--neg);")+"width:"+w+'%"></div></div><span class="bar-val">'+
(r.delta>=0?"+":"")+(100*r.delta).toFixed(1)+" pt</span></div>";}).join("")+'<div class="legend"><span><i style="background:var(--pos)"></i>champion ahead</span><span><i style="background:var(--neg)"></i>baseline ahead</span></div>';
var cr=el("fx-conf-run");cr.innerHTML=Object.keys(F.top_confusions).map(function(k){return '<option value="'+esc(k)+'">'+esc(k)+"</option>";}).join("");
function renderConf(){el("fx-conf").innerHTML="<tr><th class=num>Count</th><th>GT</th><th>Predicted</th><th>Kind</th></tr>"+F.top_confusions[cr.value].map(function(x){
return "<tr><td class=num>"+x.count+"</td><td><code>"+esc(x.true)+"</code></td><td><code>"+esc(x.pred)+"</code></td><td>"+esc(x.kind)+"</td></tr>";}).join("");}
cr.addEventListener("change",renderConf);renderConf();
function stacks(axisKey,keys,target,legend){var cols=["var(--series-1)","var(--series-2)","var(--series-3)","var(--series-4)"];
el(legend).innerHTML=keys.map(function(k,i){return '<span><i style="background:'+cols[i]+'"></i>'+esc(k)+"</span>";}).join("");
el(target).innerHTML=F.runs.filter(function(r){return r[axisKey];}).map(function(r){var a=r[axisKey];
return '<div class="stack-row"><span><code>'+esc(r.run)+"</code></span><div class=\"stack\">"+keys.map(function(k,i){var v=a[k];if(!v)return "";
return '<span style="width:'+(100*v/r.n_images)+"%;background:"+cols[i]+'" data-tip="'+esc(r.run+" | "+k+": "+v+"/"+r.n_images+" ("+pct(v/r.n_images)+")")+'"></span>';}).join("")+
'</div><span class="bar-val">'+keys.map(function(k){return a[k];}).join(" / ")+" of "+r.n_images+"</span></div>";}).join("");}
stacks("probe_axis",F.params.probe_axis,"fx-probe","fx-probe-legend");
stacks("vlm_axis",F.params.vlm_axis,"fx-vlm","fx-vlm-legend");
el("fx-tax").innerHTML="<tr><th>Run</th><th class=num>N</th>"+F.params.vlm_axis.concat(F.params.probe_axis).map(function(k){return "<th class=num>"+esc(k)+"</th>";}).join("")+"</tr>"+
F.runs.map(function(r){return "<tr><td><code>"+esc(r.run)+"</code>"+(r.held_out?' <span class="badge">held-out</span>':"")+"</td><td class=num>"+r.n_images+"</td>"+
F.params.vlm_axis.map(function(k){return "<td class=num>"+r.vlm_axis[k]+"</td>";}).join("")+F.params.probe_axis.map(function(k){return "<td class=num>"+(r.probe_axis?r.probe_axis[k]:"-")+"</td>";}).join("")+"</tr>";}).join("");
/* case-rag */
el("rag-table").innerHTML="<tr><th>Run</th><th>Mode</th><th class=num>Gated</th><th class=num>Correct-type match</th><th class=num>Wrong-type refused</th><th class=num>False-alarm refused</th><th class=num>Unseen refused</th><th class=num>Refusal P</th><th class=num>Refusal R</th><th class=num>Refusal F1</th></tr>"+
D.case_rag.map(function(r){return ["text_only","visual_grounded"].map(function(m,i){var x=r[m];var name=i===0?"<code>"+esc(r.run)+"</code>":"";
if(!x)return "<tr><td>"+name+"</td><td>"+m+'</td><td colspan=8 class="muted">no probe_predictions.jsonl: text_only only</td></tr>';
return "<tr><td>"+name+"</td><td>"+m+"</td><td class=num>"+x.n_gated+"</td><td class=num>"+pct(x.correct_match)+"</td><td class=num>"+pct(x.wrong_refusal)+"</td><td class=num>"+pct(x.fp_refusal)+
"</td><td class=num>"+pct(x.unseen_refusal)+"</td><td class=num>"+f3(x.precision)+"</td><td class=num>"+f3(x.recall)+"</td><td class=num><b>"+f3(x.f1)+"</b></td></tr>";}).join("");}).join("");
/* deep link: #tab-forensics etc. opens that tab */
var deep=document.querySelector('nav.tabs button[data-tab="'+location.hash.slice(1)+'"]');if(deep)deep.click();
/* gallery */
var modal=el("zoom-modal"),zimg=el("zoom-img");
Array.prototype.forEach.call(document.querySelectorAll(".thumb"),function(t){t.addEventListener("click",function(){var img=t.querySelector("img");
zimg.src=img.src;zimg.alt=img.alt;modal.classList.add("open");});});
modal.addEventListener("click",function(){modal.classList.remove("open");});
document.addEventListener("keydown",function(e){if(e.key==="Escape")modal.classList.remove("open");});
})();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Self-contained offline HTML dashboard of the 21-run comparison.")
    base = "results/all_21_runs_comparison"
    ap.add_argument("--comparison", default=f"{base}/comparison_report.json")
    ap.add_argument("--case-rag", default=f"{base}/case_rag_suite.json")
    ap.add_argument("--forensics", default=f"{base}/error_forensics.json")
    ap.add_argument("--unseen-glob", default="results/20261207-*/**/unseen_report.json")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--charts-dir", default=base)
    ap.add_argument("--out", default=f"{base}/tsmc_vlm_dashboard.html")
    args = ap.parse_args(argv)
    paths = glob.glob(args.unseen_glob, recursive=True)
    res = build_dashboard(args.comparison, args.case_rag, args.forensics, paths, args.results_root, args.charts_dir,
                          args.out)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
