"""Per-object multi-class Acc / macro-F1 / Cohen's kappa on the DS-MVTec classify task, next to VELM Table 2 (MVTec-AC).

No model, no GPU: reads the classify rows of each run's predictions.jsonl, rebuilds the shuffled options with
scripts/defect_presence_prf.classify_options (asserting the gold letter maps back to the gold label), and scores
the 14 multi-defect objects (toothbrush is left out, as in MVTec-AC).

Two protocols, both per object, then an unweighted mean over the 14 objects:
  all_class      : every test image; the class set is {good} + the object's defect types.
  defective_only : defective test images only; a `good` prediction counts as an error (it is in no gold class).
Metrics per object:
  acc            : plain accuracy (fraction of images with the exact label).
  macro_f1       : sklearn F1 averaged over the gold classes present in the protocol's test images.
  kappa          : sklearn Cohen's kappa over the same images (None when undefined, e.g. one class only and all correct).
  velm_macro_acc : VELM Eq. 1, mean over the same classes of TP / (TP + FP + FN). This is the metric VELM calls Acc.

Usage:
  python scripts/eval_mvtec_ac_metrics.py --config configs/eval/mvtec_ac_comparison.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defect_presence_prf import classify_options, label_space, sha256_file  # noqa: E402

METRICS = ("acc", "macro_f1", "kappa", "velm_macro_acc")
PROTOCOLS = ("all_class", "defective_only")


def score(y: list[str], yh: list[str]) -> dict:
    classes = sorted(set(y))
    jac = []
    for c in classes:
        tp = sum(a == c and b == c for a, b in zip(y, yh))
        fp = sum(a != c and b == c for a, b in zip(y, yh))
        fn = sum(a == c and b != c for a, b in zip(y, yh))
        jac.append(tp / (tp + fp + fn))
    k = cohen_kappa_score(y, yh)
    return {"n": len(y), "n_classes": len(classes),
            "acc": sum(a == b for a, b in zip(y, yh)) / len(y),
            "macro_f1": float(f1_score(y, yh, labels=classes, average="macro", zero_division=0)),
            "kappa": None if math.isnan(k) else float(k),
            "velm_macro_acc": sum(jac) / len(jac)}


def mean(vals) -> float | None:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def evaluate_run(run_dir: Path, mmad: dict, mmad_sha: str, objects: list[str], expected_n: int) -> dict:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    assert cfg["data"].get("annotation_sha256") in (None, mmad_sha), f"{run_dir}: mmad.json sha256 mismatch"
    space = label_space(mmad, cfg["data"]["subset"], cfg["data"]["categories"])
    preds_path = run_dir / "predictions.jsonl"
    rows = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["task"] == "classify"]
    assert len(rows) == manifest["counts"]["eval_classify"]["actual"] == expected_n, \
        f"{run_dir}: classify n={len(rows)} vs manifest/expected {expected_n}"
    pairs = defaultdict(list)
    for r in rows:
        obj, defect = r["label"].split("/")
        options = classify_options(r["sample_id"].split("::")[0], obj, space, cfg["split"]["seed"])
        assert options[r["answer"]] == defect, f"option rebuild mismatch at {r['sample_id']}"
        pairs[obj].append((defect, options[r["predicted"]]))
    skipped = sorted(set(pairs) - set(objects))
    missing = [o for o in objects if o not in pairs]
    assert not missing, f"{run_dir}: no classify rows for {missing}"
    per_obj = {}
    for obj in objects:
        p = pairs[obj]
        assert len(space[obj]) - ("good" in space[obj]) > 1, f"{obj} is not multi-defect"
        defective = [(a, b) for a, b in p if a != "good"]
        per_obj[obj] = {"all_class": score([a for a, _ in p], [b for _, b in p]),
                        "defective_only": score([a for a, _ in defective], [b for _, b in defective])}
    means = {pr: {m: mean(o[pr][m] for o in per_obj.values()) for m in METRICS} for pr in PROTOCOLS}
    for pr in PROTOCOLS:
        means[pr]["n_images"] = sum(o[pr]["n"] for o in per_obj.values())
        means[pr]["n_objects_kappa"] = sum(o[pr]["kappa"] is not None for o in per_obj.values())
    return {"run_dir": run_dir.as_posix(), "run_name": manifest["run_name"],
            "run_git_commit": (manifest.get("git") or {}).get("commit"),
            "predictions_sha256": sha256_file(preds_path), "classify_seed": cfg["split"]["seed"],
            "n_classify_total": len(rows), "excluded_objects": {o: len(pairs[o]) for o in skipped},
            "per_object": per_obj, "mean": means}


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def render_md(report: dict, cfg: dict) -> str:
    velm, runs = cfg["velm_table2"], report["runs"]
    L = ["# DS-MVTec classify vs. VELM Table 2 (MVTec-AC)", "",
         f"Script `scripts/eval_mvtec_ac_metrics.py`, config `{report['config']}`, git `{report['git_commit']}`.", "",
         "## Caveat: not a like-for-like comparison", "",
         "- **Test set.** VELM: the full MVTec-AC test set (MVTec-AD relabelled: overlapping classes merged, `combined` "
         "removed, toothbrush dropped). Ours: the DS-MVTec 302-image held-out test split (seed 0, grouped by source "
         "image), restricted to the same 14 objects; per-object n is small (see `n` columns), and DS-MVTec keeps the "
         "original MVTec-AD defect labels, including `combined`.",
         "- **System.** VELM: an unsupervised vision expert (Oracle = ground truth, DDAD, PatchCore) flags anomalies, "
         "then GPT-4o / GPT-4o-mini names the type, zero-shot. Ours: one Qwen2.5-VL-3B-based model picks one letter "
         "from {good + defect types}, and every row except `native_zero` is supervised-fine-tuned on DS-MVTec train.",
         "- **Metric.** VELM's Acc is macro accuracy (Eq. 1: mean over anomaly classes of TP/(TP+FP+FN)), and its class "
         "set excludes `good`. Our `Acc` is plain accuracy; `VELM-Acc` is Eq. 1 on our predictions. The closest match "
         "to VELM's setting is the defective-only protocol with VELM-Acc; all-class adds `good` as a class.",
         "- VELM numbers are copied from arXiv:2505.02626v1 Table 2; how VELM scores detector misses is not stated in "
         "the paper.",
         "- VELM's printed Mean row (used below) differs from the mean of its own object rows for: " +
         ("; ".join(f"{k} printed {v['printed_mean']} vs. rows {v['mean_of_rows']}"
                    for k, v in report["velm_mean_gaps"].items()) or "none") + ".", "",
         "## Summary (14-object mean, %)", "",
         "| System | Protocol | Acc | VELM-Acc | macro-F1 | Kappa | n images |", "|---|---|---|---|---|---|---|"]
    for name, t in velm.items():
        a, f, k = t["mean"]
        L.append(f"| VELM ({name}) | MVTec-AC, defect classes | — | {a} | {f} | {k} | full test |")
    for pr in PROTOCOLS:
        for key, r in runs.items():
            m = r["mean"][pr]
            L.append(f"| {key} | DS-MVTec {pr} | {pct(m['acc'])} | {pct(m['velm_macro_acc'])} | "
                     f"{pct(m['macro_f1'])} | {pct(m['kappa'])} | {m['n_images']} |")
    L += ["", "Kappa means skip objects where kappa is undefined; see `n_objects_kappa` in the JSON.", ""]
    for pr in PROTOCOLS:
        L += [f"## Per object, {pr} (%; ours: Acc / VELM-Acc / F1 / Kappa; VELM: Acc / F1 / Kappa)", ""]
        head = ["object"] + [f"{k} (n)" for k in cfg["per_object_runs"]] + [f"VELM {v}" for v in cfg["per_object_velm"]]
        L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for obj in cfg["objects"]:
            cells = [obj]
            for k in cfg["per_object_runs"]:
                o = runs[k]["per_object"][obj][pr]
                cells.append(f"{pct(o['acc'])} / {pct(o['velm_macro_acc'])} / {pct(o['macro_f1'])} / "
                             f"{pct(o['kappa'])} ({o['n']})")
            cells += [" / ".join(map(str, velm[v][obj])) for v in cfg["per_object_velm"]]
            L.append("| " + " | ".join(cells) + " |")
        cells = ["**mean**"]
        for k in cfg["per_object_runs"]:
            m = runs[k]["mean"][pr]
            cells.append(f"{pct(m['acc'])} / {pct(m['velm_macro_acc'])} / {pct(m['macro_f1'])} / {pct(m['kappa'])} "
                         f"({m['n_images']})")
        cells += [" / ".join(map(str, velm[v]["mean"])) for v in cfg["per_object_velm"]]
        L += ["| " + " | ".join(cells) + " |", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    mmad_path = Path(cfg["mmad_json"]).expanduser()
    mmad = json.loads(mmad_path.read_text(encoding="utf-8"))
    mmad_sha = sha256_file(mmad_path)
    # VELM's printed Mean vs. the mean of its 14 object rows. The transcription was re-checked against the paper;
    # gaps above rounding are the paper's own, so they are recorded and flagged, not asserted away.
    velm_gaps = {}
    for name, t in cfg["velm_table2"].items():
        for j, metric in enumerate(("acc", "f1", "kappa")):
            got = sum(t[o][j] for o in cfg["objects"]) / len(cfg["objects"])
            if abs(got - t["mean"][j]) > 0.1:
                velm_gaps[f"{name} {metric}"] = {"printed_mean": t["mean"][j], "mean_of_rows": round(got, 2)}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    report = {"script": "scripts/eval_mvtec_ac_metrics.py", "config": a.config.as_posix(), "config_contents": cfg,
              "git_commit": commit, "mmad_json_sha256": mmad_sha, "velm_mean_gaps": velm_gaps, "runs": {}}
    root = Path(cfg["results_root"])
    for run in cfg["runs"]:
        run_dir = root / run["session"] / run["run_name"]
        report["runs"][run["key"]] = evaluate_run(run_dir, mmad, mmad_sha, cfg["objects"],
                                                  cfg["expected_classify_n_all_objects"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "mvtec_ac_comparison.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = render_md(report, cfg)
    (out / "mvtec_ac_comparison.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\nwrote {out / 'mvtec_ac_comparison.json'} and .md")


if __name__ == "__main__":
    main()
