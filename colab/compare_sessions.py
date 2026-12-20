"""Cross-session leaderboard, per-category F1 heatmap and failure-case inspector.

    python colab/compare_sessions.py --sessions results/20261201-071440-full [results/<wave5> ...] \
        --out-dir results/comparison [--main-run stitch_dinov2_mlp_qwen] [--top-k 10] [--cases-per-run 3]

Read-only on the session folders. A run enters the comparison only if its ``run_manifest.json`` says
``completed`` and ``verify_manifest`` finds no problem (every artifact SHA256, every count, the freeze audit);
any other run is listed with its problems in ``combined_leaderboard.md`` and ``comparison_report.json``.

Outputs in ``--out-dir``:

- ``combined_leaderboard.md``: every verified run of every session, sorted by classify Macro-F1 (a linear
  probe run is ranked by its probe Macro-F1), with the connection, visual tokens, letter / caption metrics and
  the three diagnostics (norm ratio, cross-image cosine of the projected tokens, different-label swap ΔNLL).
- ``per_category_f1_heatmap.png``: classify Macro-F1 per MVTec category (columns, with the test count N) and
  per run (rows); runs that wrote ``probe_predictions.jsonl`` add a probe row.
- ``macro_f1_vs_swap_dnll.png``: classify Macro-F1 against the different-label swap ΔNLL of every stitch run.
- ``error_cases.md``: (a) per contender, classify samples it gets right and the main run (``--main-run``,
  matched on the config name without overlay suffix) gets wrong, with GT label, GT caption and both outputs;
  (b) the strongest stitch run's wrong answers that its DINOv2 probe gets right (residual alignment blind
  spots, Top-``--top-k`` by the model's confidence). Without ``probe_predictions.jsonl`` (sessions before
  Wave 5) section (b) says so and lists the strongest run's most confident errors with the probe unknown.
- ``comparison_report.json``: the numbers behind every output, plus the excluded runs and notices.

``predictions.jsonl`` stores only the predicted option letter of a classify question. The letter is mapped
back to its label with ``defect_dataset.classify_options`` (the same seeded shuffle the run used, rebuilt
from the manifest's split seed and label lists); every row's GT letter and each run's overall Macro-F1 must
come out exactly as recorded, otherwise the tool stops.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from colab.plot_diagnostics import BLUES, INK, INK_2, SERIES, SURFACE, _style  # noqa: E402
from src.data.defect_dataset import classify_options  # noqa: E402
from src.engine.evaluator import macro_f1  # noqa: E402
from src.utils.manifest import verify_manifest  # noqa: E402

MAIN_RUN = "stitch_dinov2_mlp_qwen"  # Wave 1 main experiment (2-layer MLP), the reference of section (a)
F1_TOLERANCE = 1e-9  # recomputed vs. recorded Macro-F1 (same formula, same labels: only float noise allowed)


@dataclass
class Run:
    """One verified run: manifest plus per-image classify / caption / probe rows keyed by record id."""

    session: str
    name: str
    run_dir: Path
    manifest: dict
    label: str = ""
    classify: dict[str, dict] = field(default_factory=dict)
    captions: dict[str, dict] = field(default_factory=dict)
    probe: dict[str, dict] | None = None

    @property
    def key(self) -> str:
        return f"{self.session}/{self.name}"

    @property
    def base(self) -> str:
        """Config name without overlay suffixes (``stitch_dinov2_mlp_qwen__bf16`` -> ``stitch_dinov2_mlp_qwen``)."""
        return self.name.split("__", 1)[0]

    @property
    def kind(self) -> str:
        return self.manifest["run_kind"]

    @property
    def sanity(self) -> bool:
        return self.manifest["config"]["run"]["sanity"] != "none"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _softmax(logprobs: dict[str, float]) -> dict[str, float]:
    """Probabilities renormalised over the sample's own option letters."""
    top = max(logprobs.values())
    exp = {k: math.exp(v - top) for k, v in logprobs.items()}
    z = sum(exp.values())
    return {k: v / z for k, v in exp.items()}


def label_space_from_manifest(m: dict) -> dict[str, list[str]]:
    """category -> sorted defect names, from the labels the manifest lists for train / val / test (the held-out
    types of a zero-shot Wave 6 run are left out: they were never classify options; a ``train_k_shot`` run keeps
    them)."""
    holdout = m["data"].get("holdout") or {}
    held = set(holdout.get("held_out_defects", [])) if holdout.get("train_k_shot") is None else set()
    space: dict[str, set[str]] = {}
    for labels in m["data"]["split_labels"].values():
        for lab in labels:
            if lab in held:
                continue
            cat, defect = lab.split("/", 1)
            space.setdefault(cat, set()).add(defect)
    return {c: sorted(v) for c, v in space.items()}


def parse_classify(m: dict, rows: list[dict]) -> dict[str, dict]:
    """record id -> GT / predicted label, correctness and option probabilities of the classify rows.

    Raises if a rebuilt option list does not reproduce a row's GT letter, or if the Macro-F1 recomputed from
    the rebuilt labels differs from ``metrics.eval.classify.macro_f1``."""
    seed, space = m["config"]["split"]["seed"], label_space_from_manifest(m)
    out = {}
    for r in rows:
        if r["task"] != "classify":
            continue
        rid = r["sample_id"].rsplit("::", 1)[0]
        cat, defect = r["label"].split("/", 1)
        options = classify_options(rid, cat, space, seed)
        if r["answer"] is None:  # Wave 6 held-out type: no option is correct, 'good' is the escape
            probs = _softmax(r["letter_logprobs"])
            out[rid] = {"label": r["label"], "category": cat, "predicted_label": f"{cat}/{options[r['predicted']]}",
                        "correct": False, "p_pred": probs[r["predicted"]], "p_true": None, "held_out": True}
            continue
        if options[r["answer"]] != defect:
            raise ValueError(f"{m['run_name']}: rebuilt classify options of {rid} put {defect!r} under a different "
                             f"letter than the recorded answer {r['answer']!r}")
        probs = _softmax(r["letter_logprobs"])
        out[rid] = {"label": r["label"], "category": cat, "predicted_label": f"{cat}/{options[r['predicted']]}",
                    "correct": r["predicted"] == r["answer"], "p_pred": probs[r["predicted"]],
                    "p_true": probs[r["answer"]]}
    if out:
        y_true = [v["label"] for v in out.values()]
        answerable = sorted({v["label"] for v in out.values() if not v.get("held_out")})
        f1 = macro_f1(y_true, [v["predicted_label"] for v in out.values()], answerable)
        recorded = m["metrics"]["eval"]["classify"]["macro_f1"]
        if abs(f1 - recorded) > F1_TOLERANCE:
            raise ValueError(f"{m['run_name']}: Macro-F1 from rebuilt labels {f1} != recorded {recorded}")
    return out


def load_run(session: str, run_dir: Path, manifest: dict) -> Run:
    """Parse the prediction files a verified run has (classify, caption rows; the probe's predictions)."""
    run = Run(session, manifest["run_name"], run_dir, manifest)
    arts = manifest["artifacts"]
    if "predictions" in arts:
        rows = _read_jsonl(run_dir / arts["predictions"]["path"])
        run.classify = parse_classify(manifest, rows)
        run.captions = {r["sample_id"].rsplit("::", 1)[0]: {"reference": r["reference"], "generated": r["generated"]}
                        for r in rows if r["task"] == "caption"}
    if "probe_predictions" in arts:
        run.probe = {r["sample_id"]: r for r in _read_jsonl(run_dir / arts["probe_predictions"]["path"])}
    return run


def load_sessions(session_dirs: list[Path]) -> tuple[list[Run], list[dict]]:
    """Verified runs of every session (session order, then folder name) and the excluded runs with reasons."""
    runs, excluded = [], []
    for sdir in session_dirs:
        if not sdir.is_dir():
            raise FileNotFoundError(f"session folder {sdir} does not exist")
        manifests = sorted(sdir.glob("*/run_manifest.json"))
        if not manifests:
            raise FileNotFoundError(f"no */run_manifest.json under {sdir}")
        for mpath in manifests:
            m = json.loads(mpath.read_text(encoding="utf-8"))
            problems = verify_manifest(m, mpath.parent)
            if problems:
                excluded.append({"session": sdir.name, "run": mpath.parent.name, "problems": problems})
                continue
            runs.append(load_run(sdir.name, mpath.parent, m))
    names = [r.name for r in runs]
    for r in runs:  # the session prefix only when the same run name occurs in several sessions
        r.label = r.name if names.count(r.name) == 1 else f"{r.session}:{r.name}"
    return runs, excluded


# ---------------------------------------------------------------- leaderboard

def connection(run: Run) -> str:
    """Short description of how the vision side reaches the LLM."""
    c = run.manifest["config"]
    if run.kind == "linear_probe":
        return f"frozen-feature {c['probe']['kind']} probe"
    if run.kind == "native_vlm":
        lo = c["native_vlm"].get("lora")  # Wave 7: the fine-tuned native counterpart
        tail = f" + LoRA r{lo['rank']} {'/'.join(lo['target_modules'])}" if lo else ""
        return f"native {c['native_vlm']['model_id']}{tail}"
    parts = [c["projector"]["kind"]]
    if c["projector"]["output_norm"] != "none":
        parts.append(c["projector"]["output_norm"])
    if "fusion" in c:
        parts.append(f"{c['fusion']['kind']} ({c['vision_semantic']['family']} + dinov2)")
    if "align" in c:
        parts.append("2-stage")
    if "lora" in c["llm"]:
        lo = c["llm"]["lora"]
        parts.append(f"LLM-LoRA r{lo['rank']} {'/'.join(lo['target_modules'])}")
    if run.sanity:
        parts.append(f"sanity: {c['run']['sanity']}")
    return " + ".join(parts)


def leaderboard_row(run: Run) -> dict:
    """Every leaderboard number of one run (None where the run kind has no such metric)."""
    m = run.manifest
    ev, diag = m["metrics"].get("eval", {}), m.get("diagnostics", {})
    cls, mcq, cap = ev.get("classify"), ev.get("mcq"), ev.get("caption")
    probe = m["metrics"].get("probe")
    if run.kind == "linear_probe":
        f1, acc = probe["test_macro_f1"], probe["test_accuracy"]
        n = probe["n_test"]
    else:
        f1, acc = (cls["macro_f1"], cls["accuracy"]) if cls else (None, None)
        n = m["counts"].get("eval_classify", {}).get("actual")
    return {
        "run": run.label, "session": run.session, "kind": run.kind, "connection": connection(run),
        "visual_tokens": m["models"].get("n_visual_tokens") if run.kind == "stitch" else None, "n_test": n,
        "macro_f1": f1, "accuracy": acc, "anomaly_accuracy": cls["anomaly_accuracy"] if cls else None,
        "mcq_accuracy": mcq["accuracy"] if mcq else None, "bleu4": cap["bleu4"] if cap else None,
        "rouge_l": cap["rouge_l_f1"] if cap else None,
        "norm_ratio": diag.get("norm", {}).get("ratio_visual_to_text"),
        "cross_image_cosine": diag.get("cosine", {}).get("projected", {}).get("pooled_cosine_mean"),
        "swap_dnll_different_label": diag.get("swap", {}).get("different_label", {}).get("delta_nll_mean"),
        "verdict": list(diag.get("verdict", [])), "git_commit": m["git"].get("commit"),
    }


def _fmt(v, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{digits}f}"


def leaderboard_markdown(rows: list[dict], excluded: list[dict], sessions: list[str]) -> str:
    lines = ["# 跨session總排行", "", f"- session：{', '.join(f'`{s}`' for s in sessions)}",
             f"- 納入：{len(rows)}個`completed`且通過`verify_manifest`的run；排除：{len(excluded)}個",
             "- 排序：分類Macro-F1由高到低(linear probe以probe的test Macro-F1排序，不是LLM輸出)",
             "- norm比=視覺token/文字token平均L2 norm；跨圖cosine=projector輸出的pooled跨圖cosine；"
             "swap ΔNLL=換成不同標籤圖片後答案NLL的平均增加量", "",
             "| # | run | 接法 | 視覺token | N(test圖) | 分類Macro-F1 | 分類Acc | 異常判定Acc | MCQ Acc | BLEU-4 | "
             "ROUGE-L | norm比 | 跨圖cosine | swap ΔNLL(diff-label) | verdict |",
             "|" + " ---: |" + " :--- |" * 2 + " ---: |" * 11 + " :--- |"]
    for i, r in enumerate(rows, 1):
        verdict = "; ".join(r["verdict"]) if r["verdict"] else "-"
        lines.append(f"| {i} | {r['run']} | {r['connection']} | {_fmt(r['visual_tokens'])} | {_fmt(r['n_test'])} | "
                     f"{_fmt(r['macro_f1'])} | {_fmt(r['accuracy'])} | {_fmt(r['anomaly_accuracy'])} | "
                     f"{_fmt(r['mcq_accuracy'])} | {_fmt(r['bleu4'])} | {_fmt(r['rouge_l'])} | "
                     f"{_fmt(r['norm_ratio'], 1)} | {_fmt(r['cross_image_cosine'])} | "
                     f"{_fmt(r['swap_dnll_different_label'], 4)} | {verdict} |")
    lines += ["", "## 排除的run", ""]
    if excluded:
        lines += [f"- `{e['session']}/{e['run']}`：{'; '.join(e['problems'])}" for e in excluded]
    else:
        lines.append("無")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- per-category heatmap and scatter

def per_category_f1(rows: dict[str, dict], key: str) -> dict[str, tuple[float, int]]:
    """category -> (Macro-F1 over that category's GT labels, number of test images). ``key`` names the
    predicted-label field. A prediction outside the category counts as a miss of the GT label."""
    by_cat: dict[str, list[dict]] = {}
    for v in rows.values():
        by_cat.setdefault(v["label"].split("/", 1)[0], []).append(v)
    out = {}
    for cat, items in sorted(by_cat.items()):
        y_true = [v["label"] for v in items]
        out[cat] = (macro_f1(y_true, [v[key] for v in items], sorted(set(y_true))), len(items))
    return out


def heatmap_rows(runs: list[Run]) -> list[tuple[str, dict[str, tuple[float, int]]]]:
    """One row per run with classify predictions, plus one per run that wrote probe predictions."""
    rows = [(r.label, per_category_f1(r.classify, "predicted_label")) for r in runs if r.classify]
    rows += [(f"{r.label} (probe)", per_category_f1(r.probe, "predicted")) for r in runs if r.probe]
    return rows


def plot_heatmap(rows: list[tuple[str, dict]], path: Path) -> None:
    _style()
    cats = sorted({c for _, per in rows for c in per})
    fig, ax = plt.subplots(figsize=(0.62 * max(len(cats), 1) + 4.8, 0.42 * max(len(rows), 1) + 2.0))
    ax.grid(False)
    if not rows:
        ax.text(0.5, 0.5, "no run with classify or probe predictions", transform=ax.transAxes, ha="center",
                color=INK_2)
        ax.set_axis_off()
    else:
        grid = np.full((len(rows), len(cats)), np.nan)
        for i, (_, per) in enumerate(rows):
            for j, c in enumerate(cats):
                if c in per:
                    grid[i, j] = per[c][0]
        im = ax.imshow(np.ma.masked_invalid(grid), cmap=BLUES, vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(cats)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color=SURFACE if grid[i, j] > 0.6 else INK)
        col_labels = []
        for c in cats:  # N per category; a range when the runs were evaluated on different test sets
            ns = sorted({per[c][1] for _, per in rows if c in per})
            col_labels.append(f"{c}\nN={ns[0]}" if len(ns) == 1 else f"{c}\nN={ns[0]}-{ns[-1]}")
        ax.set_xticks(range(len(cats)), col_labels, rotation=45, ha="right")
        ax.set_yticks(range(len(rows)), [name for name, _ in rows])
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="Macro-F1")
    ax.set_title("Classify Macro-F1 per category (test images per category: N)", loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def scatter_points(runs: list[Run], board: dict[str, dict]) -> list[dict]:
    """Stitch runs that have both a classify Macro-F1 and a different-label swap ΔNLL."""
    pts = []
    for r in runs:
        row = board[r.key]
        if r.kind == "stitch" and row["macro_f1"] is not None and row["swap_dnll_different_label"] is not None:
            n = r.manifest["diagnostics"]["swap"]["different_label"]["n_samples"]
            pts.append({"run": r.label, "x": row["swap_dnll_different_label"], "y": row["macro_f1"], "n_swap": n,
                        "sanity": r.sanity})
    return pts


def plot_scatter(points: list[dict], probes: list[tuple[str, float]], path: Path) -> None:
    """Numbered points (key in a side panel, since many runs sit close together); symlog x because ΔNLL spans
    two orders of magnitude and can be slightly negative (sanity run)."""
    _style()
    fig, (ax, key) = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw={"width_ratios": [3, 2]})
    key.set_axis_off()
    ax.set_xlabel("different-label swap dNLL: answer-NLL increase with another label's image (nats/token, symlog)")
    ax.set_ylabel("classify Macro-F1 (test)")
    if not points:
        ax.text(0.5, 0.5, "no stitch run with both metrics", transform=ax.transAxes, ha="center", color=INK_2)
        ax.set_title("Classify Macro-F1 vs different-label swap dNLL", loc="left")
    else:
        ordered = sorted(points, key=lambda p: (-p["y"], p["run"]))
        for i, p in enumerate(ordered, 1):
            ax.scatter(p["x"], p["y"], s=60, zorder=3, edgecolor=SURFACE, linewidth=2,
                       color=SERIES[1] if p["sanity"] else SERIES[0])
            ax.annotate(str(i), (p["x"], p["y"]), textcoords="offset points", xytext=(5, 3), fontsize=8, color=INK)
        ax.set_xscale("symlog", linthresh=0.01)
        for name, f1 in probes:
            ax.axhline(f1, color=INK_2, linewidth=1.0, linestyle="--")
            ax.annotate(f"{name}: {f1:.3f}", (0.01, f1), xycoords=("axes fraction", "data"), va="bottom",
                        fontsize=7, color=INK_2)
        ns = sorted({p["n_swap"] for p in points})
        n_text = f"N={ns[0]}" if len(ns) == 1 else f"N={ns[0]}-{ns[-1]}"
        ax.set_title(f"Classify Macro-F1 vs swap dNLL ({len(points)} stitch runs, {n_text} swap samples each)",
                     loc="left")
        lines = [f"{i:>2}  {p['run']}{'  [sanity]' if p['sanity'] else ''}\n    F1 {p['y']:.3f}  dNLL {p['x']:.4f}"
                 for i, p in enumerate(ordered, 1)]
        key.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7.5, family="monospace", color=INK,
                 transform=key.transAxes)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- error cases

def _md(text: str) -> str:
    """One-line Markdown-safe text."""
    return " ".join(str(text).split()).replace("|", "\\|")


def _pick_cases(rids: list[str], score, category, k: int) -> list[str]:
    """Top ``k`` by ``score`` (desc, ties by id), one per category first, then the next best ones."""
    ranked = sorted(rids, key=lambda rid: (-score(rid), rid))
    picked, seen = [], set()
    for rid in ranked:
        if category(rid) not in seen:
            picked.append(rid)
            seen.add(category(rid))
        if len(picked) == k:
            return picked
    return picked + [rid for rid in ranked if rid not in picked][:k - len(picked)]


def shared_samples(a: Run, b: Run) -> list[str]:
    """Record ids both runs classified; the GT label of every shared id must agree."""
    shared = sorted(set(a.classify) & set(b.classify))
    bad = [rid for rid in shared if a.classify[rid]["label"] != b.classify[rid]["label"]]
    if bad:
        raise ValueError(f"{a.key} and {b.key} disagree on the GT label of {len(bad)} sample(s), e.g. {bad[0]}")
    return shared


def _output_line(rid: str, run: Run, verdict: str) -> str:
    """One bullet: the run's predicted label, its option probability and its generated caption."""
    c = run.classify[rid]
    cap = run.captions.get(rid, {}).get("generated")
    return f"- {run.label}({verdict})：`{c['predicted_label']}`(p={c['p_pred']:.2f})；caption：{_md(cap) if cap else '-'}"


def _gt_caption(rid: str, *runs: Run) -> str:
    for r in runs:
        if rid in r.captions:
            return _md(r.captions[rid]["reference"])
    return "-"


def section_contenders(runs: list[Run], main_run: str, k: int, report: dict) -> list[str]:
    lines = [f"## (a) 對照組贏過主實驗`{main_run}`的案例(分類題)", ""]
    mains = [r for r in runs if r.base == main_run and r.classify]
    if not mains:
        note = f"找不到主實驗`{main_run}`(有分類預測的run：{sorted({r.base for r in runs if r.classify})})，(a)不產出"
        report["notices"].append(note)
        return lines + [note, ""]
    main = mains[0]
    if len(mains) > 1:
        note = f"主實驗在{len(mains)}個session出現，取第一個`{main.key}`"
        report["notices"].append(note)
        lines += [note, ""]
    contenders = [r for r in runs if r.classify and r is not main and not r.sanity]
    lines += [f"主實驗：`{main.key}`(分類Acc {sum(v['correct'] for v in main.classify.values()) / len(main.classify):.3f}，"
              f"N={len(main.classify)})。每個對照組列出它答對、主實驗答錯的樣本數，並挑{k}個典型案例："
              "依對照組給正確選項的機率排序，先每個類別各取一個。", "",
              "| 對照組 | 接法 | 共同樣本N | 對照組對、主實驗錯 | 主實驗對、對照組錯 | 淨差 |",
              "| :--- | :--- | ---: | ---: | ---: | ---: |"]
    blocks, pairs = [], []
    for c in contenders:
        shared = shared_samples(main, c)
        wins = [rid for rid in shared if c.classify[rid]["correct"] and not main.classify[rid]["correct"]]
        losses = [rid for rid in shared if main.classify[rid]["correct"] and not c.classify[rid]["correct"]]
        pairs.append({"contender": c.key, "main": main.key, "n_shared": len(shared),
                      "contender_only_correct": len(wins), "main_only_correct": len(losses)})
        lines.append(f"| {c.label} | {connection(c)} | {len(shared)} | {len(wins)} | {len(losses)} | "
                     f"{len(wins) - len(losses):+d} |")
        if not shared:
            continue
        picked = _pick_cases(wins, lambda rid: c.classify[rid]["p_true"], lambda rid: c.classify[rid]["category"], k)
        blocks += [f"### {c.label}贏、{main.label}輸({len(wins)}個中的{len(picked)}個)", ""]
        for i, rid in enumerate(picked, 1):
            blocks += [f"#### {i}. `{rid}`", f"- GT：`{c.classify[rid]['label']}`；caption：{_gt_caption(rid, main, c)}",
                       _output_line(rid, c, "對"), _output_line(rid, main, "錯"), ""]
    report["pairs"] = pairs
    return lines + [""] + blocks


def section_blind_spots(runs: list[Run], k: int, report: dict) -> list[str]:
    lines = ["## (b) 殘餘alignment盲點：最強stitch模型答錯、DINOv2 probe答對", ""]
    cands = [r for r in runs if r.kind == "stitch" and r.classify and not r.sanity]
    if not cands:
        note = "沒有非sanity的stitch run有分類預測，(b)不產出"
        report["notices"].append(note)
        return lines + [note, ""]
    best = max(cands, key=lambda r: (r.manifest["metrics"]["eval"]["classify"]["macro_f1"], r.key))
    probe_src = best if best.probe else next((r for r in runs if r.kind == "linear_probe" and r.probe
                                              and r.session == best.session), None)
    wrong = [rid for rid, v in best.classify.items() if not v["correct"]]
    f1 = best.manifest["metrics"]["eval"]["classify"]["macro_f1"]
    lines += [f"最強模型：`{best.key}`(分類Macro-F1 {f1:.3f}，{connection(best)})，分類答錯{len(wrong)}/{len(best.classify)}張。", ""]
    report["strongest"] = {"run": best.key, "macro_f1": f1, "n_wrong": len(wrong), "n": len(best.classify),
                           "probe_source": probe_src.key if probe_src else None}
    if probe_src is None:
        note = (f"`{best.session}`沒有`probe_predictions.jsonl`(Wave 5之前的run只在manifest存probe的整體指標，"
                "沒存逐張預測)，無法判斷probe是否答對；下面改列最強模型最有把握的錯誤，probe欄為「未記錄」。"
                "重跑後(pipeline已寫出`probe_predictions.jsonl`)本節會自動只列probe答對的樣本。")
        report["notices"].append(note)
        lines += [note, ""]
        chosen = sorted(wrong, key=lambda rid: (-best.classify[rid]["p_pred"], rid))[:k]
        probe_cell = lambda rid: "未記錄"  # noqa: E731
    else:
        missing = [rid for rid in wrong if rid not in probe_src.probe]
        if missing:
            raise ValueError(f"{probe_src.key} has no probe prediction for {len(missing)} test image(s), "
                             f"e.g. {missing[0]}")
        blind = [rid for rid in wrong if probe_src.probe[rid]["predicted"] == probe_src.probe[rid]["label"]]
        lines += [f"probe來源：`{probe_src.key}`。最強模型答錯的{len(wrong)}張中，probe答對{len(blind)}張"
                  f"(兩者都錯{len(wrong) - len(blind)}張)；依最強模型對錯誤答案的機率排序取Top-{k}。", ""]
        report["strongest"]["n_blind_spots"] = len(blind)
        chosen = sorted(blind, key=lambda rid: (-best.classify[rid]["p_pred"], rid))[:k]
        probe_cell = lambda rid: f"`{probe_src.probe[rid]['predicted']}`(對)"  # noqa: E731
    lines += ["| # | 樣本 | GT label | 最強模型輸出 | p | probe輸出 | GT caption | 最強模型caption |",
              "| ---: | :--- | :--- | :--- | ---: | :--- | :--- | :--- |"]
    for i, rid in enumerate(chosen, 1):
        v = best.classify[rid]
        gen = best.captions.get(rid, {}).get("generated")
        lines.append(f"| {i} | `{rid}` | `{v['label']}` | `{v['predicted_label']}` | {v['p_pred']:.2f} | "
                     f"{probe_cell(rid)} | "
                     f"{_gt_caption(rid, best)} | {_md(gen) if gen else '-'} |")
    report["blind_spot_cases"] = chosen
    return lines + [""]


def error_cases_markdown(runs: list[Run], main_run: str, top_k: int, per_run: int, report: dict) -> str:
    lines = ["# 錯誤案例分析", "",
             "分類題的預測字母已依各run的split seed還原成label(每列GT字母與整體Macro-F1都與run紀錄逐一核對)。"
             "p是模型在該題選項字母上重新正規化後的機率。", ""]
    lines += section_contenders(runs, main_run, per_run, report)
    lines += section_blind_spots(runs, top_k, report)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- entry point

def compare(session_dirs: list[Path], out_dir: Path, main_run: str = MAIN_RUN, top_k: int = 10,
            cases_per_run: int = 3) -> dict:
    """Write the five outputs into ``out_dir`` and return the report dict."""
    runs, excluded = load_sessions(session_dirs)
    if not runs:
        raise ValueError(f"no verified run in {[str(s) for s in session_dirs]}; excluded: {excluded}")
    out_dir.mkdir(parents=True, exist_ok=True)
    board = {r.key: leaderboard_row(r) for r in runs}
    ordered = sorted(board.values(), key=lambda row: (row["macro_f1"] is None, -(row["macro_f1"] or 0.0), row["run"]))
    sessions = [s.name for s in session_dirs]
    (out_dir / "combined_leaderboard.md").write_text(leaderboard_markdown(ordered, excluded, sessions),
                                                     encoding="utf-8")

    hm = heatmap_rows(runs)
    plot_heatmap(hm, out_dir / "per_category_f1_heatmap.png")
    points = scatter_points(runs, board)
    probes = [(r.label, board[r.key]["macro_f1"]) for r in runs if r.kind == "linear_probe"]
    plot_scatter(points, probes, out_dir / "macro_f1_vs_swap_dnll.png")

    report = {"sessions": sessions, "main_run": main_run, "top_k": top_k, "cases_per_run": cases_per_run,
              "runs": [r.key for r in runs], "excluded": excluded, "leaderboard": ordered,
              "per_category_f1": {name: {c: {"macro_f1": f, "n": n} for c, (f, n) in per.items()} for name, per in hm},
              "scatter": points, "notices": []}
    (out_dir / "error_cases.md").write_text(error_cases_markdown(runs, main_run, top_k, cases_per_run, report),
                                            encoding="utf-8")
    (out_dir / "comparison_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Compare verified runs across Colab sessions.")
    ap.add_argument("--sessions", nargs="+", required=True, help="session folders pulled with pull_from_colab.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--main-run", default=MAIN_RUN, help="config name of the reference run in error_cases.md (a)")
    ap.add_argument("--top-k", type=int, default=10, help="blind-spot cases in error_cases.md (b)")
    ap.add_argument("--cases-per-run", type=int, default=3, help="cases per contender in error_cases.md (a)")
    args = ap.parse_args(argv)
    report = compare([Path(s) for s in args.sessions], Path(args.out_dir), args.main_run, args.top_k,
                     args.cases_per_run)
    print(json.dumps({"runs": len(report["runs"]), "excluded": len(report["excluded"]), "notices": report["notices"],
                      "out_dir": args.out_dir}, ensure_ascii=False))


if __name__ == "__main__":
    main()
