"""Wave 10: mean / spread over seeds of one held-out config and the formal Rule 5 multi-seed verdict (read-only).

    python scripts/aggregate_multiseed.py --runs <RUN_DIR> [<RUN_DIR> ...] --out-json multiseed.json
        [--out-md multiseed.md]

Each ``<RUN_DIR>`` is one seed of the same Wave 6 / 6.5 config and holds ``unseen_report.json`` plus the run metrics:
``metrics.json`` (the ``metrics`` dict of a run manifest: ``eval.classify.macro_f1`` / ``anomaly_accuracy``) or, when
that file is absent, the ``metrics`` field of ``run_manifest.json``. The file actually read is recorded per seed as
``metrics_source``; a folder with neither raises.

Per metric (classify Macro-F1, anomaly accuracy, unseen / seen miss rate of ``A_vlm``, ``B_probe``, ``C_knn``,
``D_cascade``, ``E_vlm_or_probe``, test ECE before / after the val-only temperature fit): n, mean, sample std
(ddof = 1; None below 2 seeds), min and max. A metric missing in some seed is reported with ``n_missing`` and no
statistics.

Rule 5 verdict:

- fewer than 2 seeds: ``status = pending_multi_seed``, ``holds = None``;
- 2 or more seeds: ``status = decided``. ``rule5`` is ``unseen_eval.aggregate`` unchanged (seed-to-seed range of the
  seen miss rate of A and C vs the A-C gap on unseen; it also checks that every report shares the held-out list,
  the ``unseen_eval`` settings and the split seed, and that the run seeds differ). ``gap_consistency``: per detector
  the sign of (unseen - seen miss rate) in every seed; consistent when all seeds share one sign. ``dominance``: among
  ``E_vlm_or_probe``, ``B_probe`` and ``A_vlm`` the detector with the lowest mean unseen miss rate; ``stable`` when
  it has the lowest (ties allowed) unseen miss rate in every seed and its mean lead over the runner-up exceeds the
  larger seed-to-seed range of the two.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine.unseen_eval import aggregate  # noqa: E402

DETECTORS = ("A_vlm", "B_probe", "C_knn", "D_cascade", "E_vlm_or_probe")
DOMINANCE_CANDIDATES = ("E_vlm_or_probe", "B_probe", "A_vlm")
MIN_SEEDS = 2


def load_seed_run(run_dir) -> dict:
    """``unseen_report.json`` and the metrics of one seed folder, with the metrics file actually read."""
    run_dir = Path(run_dir)
    report_path = run_dir / "unseen_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"{run_dir}: no unseen_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (run_dir / "metrics.json").is_file():
        source, metrics = "metrics.json", json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    elif (run_dir / "run_manifest.json").is_file():
        source = "run_manifest.json:metrics"
        metrics = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["metrics"]
    else:
        raise FileNotFoundError(f"{run_dir}: neither metrics.json nor run_manifest.json")
    return {"run_dir": run_dir.as_posix(), "metrics_source": source, "report": report, "metrics": metrics}


def seed_values(run: dict) -> dict:
    """Flat metric name -> value of one seed (None where the seed has no such number)."""
    rep, cls = run["report"], run["metrics"].get("eval", {}).get("classify") or {}
    out = {"macro_f1": cls.get("macro_f1"), "anomaly_accuracy": cls.get("anomaly_accuracy")}
    for d in DETECTORS:
        miss = rep["detectors"][d]["miss"]
        out[f"{d}.unseen_miss"] = miss["unseen"]["rate"]
        out[f"{d}.seen_miss"] = miss["seen"]["rate"]
    test_cal = (rep.get("calibration") or {}).get("test") or {}
    out["ece_before"] = (test_cal.get("before") or {}).get("ece")
    out["ece_after"] = (test_cal.get("after") or {}).get("ece")
    return out


def stats(values: list) -> dict:
    """n, mean, sample std (ddof 1), min, max; no statistics when any seed lacks the value."""
    missing = sum(v is None for v in values)
    if missing or not values:
        return {"n": len(values) - missing, "n_missing": missing, "mean": None, "std": None, "min": None,
                "max": None}
    vals = [float(v) for v in values]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"non-finite metric values {vals}")
    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else None
    return {"n": len(vals), "n_missing": 0, "mean": mean, "std": std, "min": min(vals), "max": max(vals)}


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def gap_consistency(per_seed: list[dict]) -> dict:
    """Per detector: unseen - seen miss rate in every seed and whether all seeds share its sign."""
    out = {}
    for d in DETECTORS:
        gaps = [s[f"{d}.unseen_miss"] - s[f"{d}.seen_miss"] for s in per_seed]
        out[d] = {"gaps": gaps, "signs": [_sign(g) for g in gaps], "consistent": len({_sign(g) for g in gaps}) == 1}
    return out


def dominance(per_seed: list[dict]) -> dict:
    """Lowest mean unseen miss rate among ``DOMINANCE_CANDIDATES`` and the two stability checks."""
    rates = {d: [s[f"{d}.unseen_miss"] for s in per_seed] for d in DOMINANCE_CANDIDATES}
    means = {d: sum(v) / len(v) for d, v in rates.items()}
    order = sorted(DOMINANCE_CANDIDATES, key=lambda d: (means[d], DOMINANCE_CANDIDATES.index(d)))
    best, runner = order[0], order[1]
    wins = [rates[best][i] <= min(rates[d][i] for d in DOMINANCE_CANDIDATES) for i in range(len(per_seed))]
    spread = max(max(rates[d]) - min(rates[d]) for d in (best, runner))
    lead = means[runner] - means[best]
    return {"dominant": best, "runner_up": runner, "mean_unseen_miss": means, "wins_every_seed": all(wins),
            "wins_per_seed": wins, "lead_over_runner_up": lead, "max_seed_range": spread,
            "stable": all(wins) and lead > spread}


def aggregate_runs(run_dirs) -> dict:
    """Statistics over the seed folders and the Rule 5 verdict (``pending_multi_seed`` below ``MIN_SEEDS``)."""
    if not run_dirs:
        raise ValueError("need at least one run folder")
    runs = [load_seed_run(d) for d in run_dirs]
    per_seed = [seed_values(r) for r in runs]
    names = sorted({k for s in per_seed for k in s})
    seeds = [r["report"]["run_seed"] for r in runs]
    out = {"n_seeds": len(runs), "seeds": seeds,
           "runs": [{"run_dir": r["run_dir"], "run_name": r["report"]["run_name"], "run_seed": r["report"]["run_seed"],
                     "metrics_source": r["metrics_source"], "values": v} for r, v in zip(runs, per_seed)],
           "stats": {k: stats([s[k] for s in per_seed]) for k in names}}
    if len(runs) < MIN_SEEDS:
        out["verdict"] = {"rule": 5, "status": "pending_multi_seed", "holds": None,
                          "reason": f"{len(runs)} seed(s); Rule 5 needs at least {MIN_SEEDS}"}
        return out
    rule5 = aggregate([r["report"] for r in runs])
    dom = dominance(per_seed)
    out["verdict"] = {"rule": 5, "status": "decided", "holds": rule5["holds"], "reading": rule5["reading"],
                      "rule5": rule5, "gap_consistency": gap_consistency(per_seed), "dominance": dom,
                      "summary": (f"{rule5['reading']}; {dom['dominant']} has the lowest mean unseen miss rate"
                                  f" ({'stable' if dom['stable'] else 'not stable'} across seeds)")}
    return out


def _f(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def multiseed_markdown(res: dict) -> str:
    v = res["verdict"]
    lines = ["# 多seed彙整與準則5(Wave 10)", "", f"- seed數：{res['n_seeds']}(`run.seed` = {res['seeds']})",
             f"- 準則5狀態：`{v['status']}`", ""]
    lines += [f"- `{r['run_name']}`(seed {r['run_seed']})：`{r['run_dir']}`，metrics讀自`{r['metrics_source']}`"
              for r in res["runs"]]
    lines += ["", "| 指標 | n | mean | std | min | max |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for k, s in res["stats"].items():
        lines.append(f"| `{k}` | {s['n']} | {_f(s['mean'])} | {_f(s['std'])} | {_f(s['min'])} | {_f(s['max'])} |")
    lines += ["", "## 準則5", ""]
    if v["status"] == "pending_multi_seed":
        lines.append(f"尚未裁決：{v['reason']}。")
    else:
        r5, dom = v["rule5"], v["dominance"]
        lines += [f"- 成立：{v['holds']}(`{v['reading']}`)；A與C的已見漏檢seed間差距{r5['seen_miss_range']}，"
                  f"未見漏檢A-C平均差{r5['unseen_gap_A_minus_C_mean']:.4f}",
                  f"- 未見漏檢最低：`{dom['dominant']}`(第二`{dom['runner_up']}`，領先{dom['lead_over_runner_up']:.4f}、"
                  f"seed間最大差距{dom['max_seed_range']:.4f})，每個seed都最低：{dom['wins_every_seed']}，穩定：{dom['stable']}",
                  "- 未見減已見漏檢率的正負號在各seed一致：" + "、".join(
                      f"`{d}` {g['consistent']}" for d, g in v["gap_consistency"].items())]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-seed statistics and the Rule 5 verdict of one held-out config.")
    ap.add_argument("--runs", nargs="+", required=True, help="seed run folders (unseen_report.json + metrics)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default=None, help="default: --out-json with .md")
    args = ap.parse_args(argv)
    res = aggregate_runs(args.runs)
    out_json = Path(args.out_json)
    out_md = Path(args.out_md) if args.out_md else out_json.with_suffix(".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(multiseed_markdown(res), encoding="utf-8")
    print(json.dumps({"n_seeds": res["n_seeds"], "status": res["verdict"]["status"],
                      "holds": res["verdict"]["holds"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
