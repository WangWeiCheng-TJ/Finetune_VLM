"""Wave 9: the Case-RAG refusal gate of ``src/engine/case_rag.py`` on every completed run, both modes, one table.

    python scripts/eval_case_rag_suite.py [--results-root results] [--out-dir results/all_21_runs_comparison]
        [--min-score 0.35] [--top-k 3] [--require <RUN_NAME> ...]

Read-only on the run folders. A run is a ``<results-root>/<session>/<run>/`` folder holding ``predictions.jsonl`` and
``run_manifest.json``; it enters the suite only when its manifest says ``completed`` and ``verify_manifest`` finds no
problem, otherwise the whole run is skipped and listed with the reason (no image is ever skipped inside a run).

Every run goes through ``case_rag.run_case_rag`` unchanged (``bank_source=eval_loo``: the eval split's own GT captions,
leave-one-image-out):

- ``text_only``: always.
- ``visual_grounded`` (``visual_source=probe``): only when the manifest lists a ``probe_predictions`` artifact; the
  suite records why the mode is absent otherwise.

Per run and mode (``refusal_metrics``). The gate only sees images the VLM calls a defect; "refused" is
``INSUFFICIENT_EVIDENCE_MANUAL_REVIEW`` or ``REFUSED_VISUAL_TEXT_CONFLICT``.

- ``n_defect_correct_match_rate``: VLM label == GT defect -> share answered ``CASE_MATCHED`` (not over-refused).
- ``n_defect_wrong_refusal_rate``: GT is a defect, VLM names another defect type -> share refused.
- ``false_positive_refusal_rate``: GT normal, VLM names a defect -> share refused.
- ``n_unseen_defect_refusal_rate``: runs with a held-out list (``data.holdout.held_out_defects`` of the manifest,
  cross-checked against ``unseen_report.json``): GT defect held out of the 0-shot train split -> share refused among
  those that reach the gate; ``unseen_seen_sop_match_rate`` is the share that instead retrieves a top-1 case of a
  seen type. The ``eval_loo`` bank also holds the other test images of the same held-out type; a history with seen
  types only has fewer candidates, so its top score can only drop and these refusal rates are lower bounds.
- Refusal precision / recall / F1 over the gated images, positive class = "VLM label != GT label" (wrong defect
  type and false positive), predicted positive = refused. Missed defects (VLM says ``good``) never reach the gate;
  they are counted separately in ``n_missed_defect`` and are not false negatives of the gate.

Outputs in ``--out-dir``: ``case_rag_suite.json`` (parameters, provenance, every run's metrics, skipped runs),
``case_rag_suite.md`` and ``case_rag_suite/<session>__<run>/`` with the per-run reports ``case_rag.run_case_rag``
writes (``text_only/``, ``visual_grounded/`` and ``case_rag_comparison.json`` / ``.md``). That folder must not exist
yet. Every run named by ``--require`` must be evaluated, otherwise the script fails after writing the outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import case_rag  # noqa: E402
from src.engine.case_rag import REFUSAL_STATUSES, STATUS_MATCH, STATUS_NORMAL  # noqa: E402
from src.utils.manifest import git_info, verify_manifest  # noqa: E402

DEFAULT_REQUIRED = ("stitch_dinov2_resampler_2stage_lora__bf16", "stitch_dinov2_resampler_hires518_2stage__bf16",
                    "unseen_dinov2_resampler_hires518_2stage", "unseen_dinov2_resampler_hires518_2stage_lora",
                    "unseen_logical_dinov2_resampler_hires518_2stage_lora",
                    "fewshot3_dinov2_resampler_hires518_2stage_lora", "baseline_native_vlm_lora")
BANK_SOURCE = "eval_loo"
VISUAL_SOURCE = "probe"
SUITE_DIR = "case_rag_suite"
GATED_GROUPS = ("correct_defect", "wrong_defect_type", "false_positive")


def _rate(num: int, den: int):
    return num / den if den else None


def discover_runs(results_root) -> list[Path]:
    """``<results_root>/<session>/<run>/`` folders with both ``predictions.jsonl`` and ``run_manifest.json``."""
    root = Path(results_root)
    return sorted({p.parent for p in root.glob("*/*/predictions.jsonl") if (p.parent / "run_manifest.json").is_file()})


def unseen_labels(manifest: dict, run_dir) -> list[str]:
    """Held-out defect labels of a Wave 6 / 6.5 run: the manifest's ``data.holdout.held_out_defects``, which must
    equal ``held_out_defects`` of ``unseen_report.json`` when the run wrote one. Empty for a closed-set run."""
    held = sorted((manifest["data"].get("holdout") or {}).get("held_out_defects", []))
    report = Path(run_dir) / "unseen_report.json"
    if report.is_file():
        rep = sorted(json.loads(report.read_text(encoding="utf-8"))["held_out_defects"])
        if held and rep != held:
            raise AssertionError(f"{run_dir}: unseen_report.json holds out {rep}, the manifest {held}")
        held = rep
    return held


def refusal_metrics(results: list[dict], unseen: list[str] | tuple = ()) -> dict:
    """Gate metrics of one mode from ``case_rag_report.json`` ``results`` rows (``label``, ``predicted_label``,
    ``group``, ``status``, ``retrieved_cases``). See the module docstring for the definitions."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(r["group"], []).append(r)
        gated = r["status"] != STATUS_NORMAL
        if gated != (r["group"] in GATED_GROUPS):
            raise AssertionError(f"{r['sample_id']}: status {r['status']} contradicts group {r['group']}")
        if gated and (r["predicted_label"] != r["label"]) != (r["group"] != "correct_defect"):
            raise AssertionError(f"{r['sample_id']}: group {r['group']} contradicts {r['predicted_label']} vs {r['label']}")

    def refused(r):
        return r["status"] in REFUSAL_STATUSES

    def n_refused(rs):
        return sum(refused(r) for r in rs)

    correct, wrong, fp = (groups.get(g, []) for g in GATED_GROUPS)
    gated = correct + wrong + fp
    tp = n_refused(wrong) + n_refused(fp)
    n_pos = len(wrong) + len(fp)
    n_ref = n_refused(gated)
    precision, recall = _rate(tp, n_ref), _rate(tp, n_pos)
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {
        "n_images": len(results), "n_gated": len(gated),
        "n_missed_defect": len(groups.get("missed_defect", [])), "n_correct_normal": len(groups.get("correct_normal", [])),
        "status_counts": {s: sum(r["status"] == s for r in results) for s in case_rag.STATUSES},
        "n_defect_correct": len(correct),
        "n_defect_correct_match_rate": _rate(sum(r["status"] == STATUS_MATCH for r in correct), len(correct)),
        "n_defect_wrong": len(wrong), "n_defect_wrong_refusal_rate": _rate(n_refused(wrong), len(wrong)),
        "n_false_positive": len(fp), "false_positive_refusal_rate": _rate(n_refused(fp), len(fp)),
        "refusal": {"tp": tp, "fp": n_ref - tp, "fn": n_pos - tp, "tn": len(correct) - n_refused(correct),
                    "precision": precision, "recall": recall, "f1": f1},
    }
    held = set(unseen)
    if held:
        rs = [r for r in results if r["label"] in held]
        on_gate = [r for r in rs if r["status"] != STATUS_NORMAL]
        seen_sop = [r for r in on_gate if r["status"] == STATUS_MATCH and r["retrieved_cases"][0]["label"] not in held]
        out["unseen"] = {"n_unseen_defect": len(rs), "n_unseen_gated": len(on_gate),
                         "n_unseen_missed": len(rs) - len(on_gate),
                         "n_unseen_label_correct": sum(r["predicted_label"] == r["label"] for r in on_gate),
                         "n_unseen_defect_refusal_rate": _rate(n_refused(on_gate), len(on_gate)),
                         "unseen_seen_sop_match_rate": _rate(len(seen_sop), len(on_gate))}
    else:
        out["unseen"] = None
    return out


def evaluate_run(run_dir, out_dir, min_score: float, top_k: int) -> dict:
    """Both modes of ``case_rag.run_case_rag`` on one verified run (visual only with a probe artifact)."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    held = unseen_labels(manifest, run_dir)
    common = {"min_score": min_score, "top_k": top_k, "bank_source": BANK_SOURCE}
    text = case_rag.run_case_rag(run_dir, out_dir / "text_only", mode="text_only", **common)
    modes = {"text_only": refusal_metrics(text["results"], held)}
    visual_reason = None
    if "probe_predictions" in manifest["artifacts"]:
        vis = case_rag.run_case_rag(run_dir, out_dir / "visual_grounded", mode="visual_grounded",
                                    visual_source=VISUAL_SOURCE, **common)
        cmp = case_rag.compare_modes(text, vis)
        (out_dir / "case_rag_comparison.json").write_text(json.dumps(cmp, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
        (out_dir / "case_rag_comparison.md").write_text(case_rag.comparison_markdown(cmp), encoding="utf-8")
        modes["visual_grounded"] = refusal_metrics(vis["results"], held)
        modes["n_status_changed"] = cmp["n_status_changed"]
    else:
        visual_reason = "no probe_predictions artifact in run_manifest.json"
    return {"run": manifest["run_name"], "session": run_dir.parent.name, "run_kind": manifest["run_kind"],
            "run_dir": run_dir.as_posix(), "report_dir": out_dir.as_posix(), "held_out_defects": held,
            "train_k_shot": (manifest["data"].get("holdout") or {}).get("train_k_shot"),
            "provenance": text["provenance"], "bank_cases": text["counts"]["bank_cases"],
            "text_only": modes["text_only"], "visual_grounded": modes.get("visual_grounded"),
            "n_status_changed": modes.get("n_status_changed"), "visual_skip_reason": visual_reason}


def run_suite(results_root, out_dir, min_score: float = 0.35, top_k: int = 3,
              required: list[str] | tuple = DEFAULT_REQUIRED) -> dict:
    """Every discovered run (skipping whole runs that are not completed or fail ``verify_manifest``), then the
    suite JSON / Markdown; raises after writing them when a required run was not evaluated."""
    out_dir = Path(out_dir)
    reports = out_dir / SUITE_DIR
    reports.mkdir(parents=True, exist_ok=False)
    found = discover_runs(results_root)
    runs, skipped = [], []
    for run_dir in found:
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        problems = verify_manifest(manifest, run_dir)
        if problems:
            skipped.append({"run_dir": run_dir.as_posix(), "run": manifest.get("run_name"),
                            "reason": f"verify_manifest: {problems[:3]}"})
            continue
        runs.append(evaluate_run(run_dir, reports / f"{run_dir.parent.name}__{run_dir.name}", min_score, top_k))
    names = [r["run"] for r in runs]
    if len(set(names)) != len(names):
        raise AssertionError(f"duplicate run names across sessions: {sorted(n for n in names if names.count(n) > 1)}")
    suite = {
        "results_root": Path(results_root).as_posix(),
        "params": {"min_score": min_score, "top_k": top_k, "bank_source": BANK_SOURCE,
                   "visual_source": VISUAL_SOURCE, "weights": dict(case_rag.DEFAULT_WEIGHTS),
                   "refused_statuses": list(REFUSAL_STATUSES),
                   "positive_class": "gated image with VLM predicted_label != GT label"},
        "suite_git": git_info(REPO_ROOT),
        "required_runs": list(required),
        "counts": {"found": len(found), "evaluated": len(runs), "skipped": len(skipped),
                   "visual_grounded": sum(r["visual_grounded"] is not None for r in runs)},
        "runs": runs, "skipped": skipped,
    }
    if suite["counts"]["found"] != suite["counts"]["evaluated"] + suite["counts"]["skipped"]:
        raise AssertionError(f"run accounting does not add up: {suite['counts']}")
    (out_dir / "case_rag_suite.json").write_text(json.dumps(suite, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "case_rag_suite.md").write_text(suite_markdown(suite), encoding="utf-8")
    missing = sorted(set(required) - set(names))
    if missing:
        raise AssertionError(f"required runs not evaluated: {missing}")
    return suite


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def _f(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def suite_markdown(suite: dict) -> str:
    """One row per run and mode, then the unseen-defect table and the skipped runs."""
    p, c = suite["params"], suite["counts"]
    lines = ["# Case-RAG多run拒答評測(Wave 9)", "",
             f"- run：找到{c['found']}個、評測{c['evaluated']}個、跳過{c['skipped']}個；"
             f"其中{c['visual_grounded']}個有`probe_predictions.jsonl`，另跑`visual_grounded`",
             f"- 歷史case：`{p['bank_source']}`(eval split自己的GT caption，查詢時排除自己)；"
             f"`min_score={p['min_score']}`、`top_k={p['top_k']}`、視覺讀法`{p['visual_source']}`",
             "- 拒答 = `INSUFFICIENT_EVIDENCE_MANUAL_REVIEW` + `REFUSED_VISUAL_TEXT_CONFLICT`；只算VLM判成瑕疵、"
             "進到閘門的圖。拒答P/R/F1的正類是「VLM標籤 != GT標籤」(判錯類型 + 正常圖誤報)，漏檢不進閘門，另列",
             "", "| run | 模式 | N圖 | 進閘門 | 漏檢 | 正確類型命中率 | 判錯類型拒答率 | 誤報拒答率 | 拒答Precision | "
             "拒答Recall | 拒答F1 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in suite["runs"]:
        for mode in ("text_only", "visual_grounded"):
            m = r[mode]
            if m is None:
                continue
            ref = m["refusal"]
            lines.append(f"| `{r['run']}` | {mode} | {m['n_images']} | {m['n_gated']} | {m['n_missed_defect']} | "
                         f"{_pct(m['n_defect_correct_match_rate'])}({m['n_defect_correct']}) | "
                         f"{_pct(m['n_defect_wrong_refusal_rate'])}({m['n_defect_wrong']}) | "
                         f"{_pct(m['false_positive_refusal_rate'])}({m['n_false_positive']}) | "
                         f"{_f(ref['precision'])} | {_f(ref['recall'])} | {_f(ref['f1'])} |")
    lines += ["", "括號內是該群組張數。", "", "## 未見瑕疵(held-out類型)", "",
              "`eval_loo`的歷史case也含同一種held-out類型的其他test圖；只有已見類型的歷史只會更少候選，"
              "最高分只降不升，所以下表的拒答率是下限。fewshot3的held-out類型各有3個group進train，"
              "VLM可以選到正確類型。", "",
              "| run | train_k_shot | 模式 | 未見瑕疵圖 | 進閘門 | 漏檢 | 類型判對 | 未見拒答率 | 檢索到已見類型case |",
              "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in suite["runs"]:
        for mode in ("text_only", "visual_grounded"):
            m = r[mode]
            if m is None or m["unseen"] is None:
                continue
            u = m["unseen"]
            lines.append(f"| `{r['run']}` | {r['train_k_shot'] or 0} | {mode} | {u['n_unseen_defect']} | "
                         f"{u['n_unseen_gated']} | {u['n_unseen_missed']} | {u['n_unseen_label_correct']} | "
                         f"{_pct(u['n_unseen_defect_refusal_rate'])} | {_pct(u['unseen_seen_sop_match_rate'])} |")
    no_visual = [r for r in suite["runs"] if r["visual_skip_reason"]]
    lines += ["", "## 只跑text_only的run", ""]
    lines += [f"- `{r['run']}`：{r['visual_skip_reason']}" for r in no_visual] or ["無"]
    lines += ["", "## 跳過的run", ""]
    lines += [f"- `{s['run_dir']}`：{s['reason']}" for s in suite["skipped"]] or ["無"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Case-RAG refusal gate (text_only and visual_grounded) on every run.")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--out-dir", default="results/all_21_runs_comparison")
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--require", nargs="*", default=list(DEFAULT_REQUIRED),
                    help="run names that must be evaluated (default: the 7 Wave 5-7 runs of the brief)")
    args = ap.parse_args(argv)
    suite = run_suite(args.results_root, args.out_dir, args.min_score, args.top_k, args.require)
    print(json.dumps({"counts": suite["counts"], "runs": {
        r["run"]: {mode: {k: r[mode][k] for k in ("n_defect_correct_match_rate", "n_defect_wrong_refusal_rate")}
                   | {"refusal_f1": r[mode]["refusal"]["f1"],
                      "n_unseen_defect_refusal_rate": (r[mode]["unseen"] or {}).get("n_unseen_defect_refusal_rate")}
                   for mode in ("text_only", "visual_grounded") if r[mode] is not None}
        for r in suite["runs"]}}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
