"""Defect Presence precision / recall from an existing run's predictions.jsonl (no model, no GPU, no torch).

Two readouts, positive class = defective:
  mcq    : MMAD "Anomaly Detection" MCQ (Yes/No). The predicted letter is mapped back to its option text via mmad.json.
  binary : derived from the classify answer: predicted label `good` -> normal, any other label -> defective
           (same definition as `classify.anomaly_accuracy` in src/engine/evaluator.py).

Reports per class P / R / F1, macro-F1, balanced accuracy and the confusion counts. Every run directory must hold
predictions.jsonl and run_manifest.json; categories and the classify option seed (split.seed) are read from the
manifest's recorded config, not hard-coded.

Usage:
  python scripts/defect_presence_prf.py --mmad-json PATH/mmad.json --out results/defect_presence_prf.json \
      RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

# Copy of src.data.defect_dataset.LETTERS / classify_options, kept here so the script needs no torch import.
# Drift is caught by the assert in binary_pairs: every gold letter must map back to the record's true defect.
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def classify_options(record_id: str, category: str, space: dict[str, list[str]], seed: int) -> dict[str, str]:
    names = list(space[category])
    random.Random(f"{seed}:classify:{record_id}").shuffle(names)
    return {LETTERS[i]: n for i, n in enumerate(names)}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_space(mmad: dict, subset: str, categories: list[str]) -> dict[str, list[str]]:
    space: dict[str, set[str]] = {}
    for key in mmad:
        parts = key.split("/")
        if parts[0] == subset and parts[1] in categories:
            space.setdefault(parts[1], set()).add(parts[-2])
    return {c: sorted(v) for c, v in space.items()}


def mcq_pairs(rows: list[dict], mmad: dict) -> tuple[list[bool], list[bool]]:
    y, yh = [], []
    for r in rows:
        if r["task"] != "mcq" or r["mcq_type"] != "Anomaly Detection":
            continue
        rid, i = r["sample_id"].split("::mcq")
        q = mmad[rid]["conversation"][int(i)]
        assert q["type"] == "Anomaly Detection" and q["Answer"] == r["answer"], r["sample_id"]
        text = {k: v.strip().lower().rstrip(".") for k, v in q["Options"].items()}
        assert set(text.values()) == {"yes", "no"}, (r["sample_id"], q["Options"])
        y.append(text[r["answer"]] == "yes")
        yh.append(text[r["predicted"]] == "yes")
        assert y[-1] == (r["label"].split("/")[1] != "good"), r["sample_id"]
    return y, yh


def binary_pairs(rows: list[dict], space: dict[str, list[str]], seed: int) -> tuple[list[bool], list[bool]]:
    y, yh = [], []
    for r in rows:
        if r["task"] != "classify":
            continue
        category, defect = r["label"].split("/")
        options = classify_options(r["sample_id"].split("::")[0], category, space, seed)
        assert options[r["answer"]] == defect, f"option rebuild mismatch at {r['sample_id']}"
        y.append(defect != "good")
        yh.append(options[r["predicted"]] != "good")
    return y, yh


def scores(y: list[bool], yh: list[bool]) -> dict:
    tp = sum(a and b for a, b in zip(y, yh))
    fn = sum(a and not b for a, b in zip(y, yh))
    fp = sum(b and not a for a, b in zip(y, yh))
    tn = len(y) - tp - fn - fp

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else None
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else None
        f = 2 * p * r / (p + r) if p and r else 0.0
        return {"precision": p, "recall": r, "f1": f}

    d, n = prf(tp, fp, fn), prf(tn, fn, fp)
    return {"n": len(y), "n_defective": sum(y), "n_normal": len(y) - sum(y),
            "accuracy": (tp + tn) / len(y), "defective": d, "normal": n,
            "macro_f1": (d["f1"] + n["f1"]) / 2,
            "balanced_accuracy": ((d["recall"] or 0) + (n["recall"] or 0)) / 2,
            "majority_accuracy": max(sum(y), len(y) - sum(y)) / len(y),
            "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmad-json", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    a = ap.parse_args()

    mmad = json.loads(a.mmad_json.read_text(encoding="utf-8"))
    mmad_sha = sha256_file(a.mmad_json)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    report = {"script": "scripts/defect_presence_prf.py", "git_commit": commit,
              "mmad_json_sha256": mmad_sha, "runs": {}}
    for run_dir in a.run_dirs:
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        cfg = manifest["config"]
        expected_sha = cfg["data"].get("annotation_sha256")
        assert expected_sha in (None, mmad_sha), f"{run_dir}: mmad.json sha256 differs from the run's config"
        preds_path = run_dir / "predictions.jsonl"
        rows = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        space = label_space(mmad, cfg["data"]["subset"], cfg["data"]["categories"])
        out = {"run_name": manifest["run_name"], "run_git_commit": (manifest.get("git") or {}).get("commit"),
               "predictions_sha256": sha256_file(preds_path), "classify_seed": cfg["split"]["seed"]}
        counts = manifest["counts"]
        for name, (y, yh) in {"mcq": mcq_pairs(rows, mmad),
                              "binary": binary_pairs(rows, space, cfg["split"]["seed"])}.items():
            key = "eval_mcq" if name == "mcq" else "eval_classify"
            if name == "binary":
                assert len(y) == counts[key]["actual"], f"{run_dir}: {name} n={len(y)} != manifest {counts[key]}"
            out[name] = scores(y, yh)
        report["runs"][str(run_dir.as_posix())] = out
        for name in ("mcq", "binary"):
            s = out[name]
            f3 = lambda v: "n/a" if v is None else f"{v:.3f}"  # precision is undefined when a class is never predicted
            print(f"{manifest['run_name']:28} {name:6} n={s['n']} (def {s['n_defective']} / norm {s['n_normal']}) "
                  f"acc={f3(s['accuracy'])} | defective P={f3(s['defective']['precision'])} "
                  f"R={f3(s['defective']['recall'])} | normal P={f3(s['normal']['precision'])} "
                  f"R={f3(s['normal']['recall'])} | macroF1={f3(s['macro_f1'])} balAcc={f3(s['balanced_accuracy'])} "
                  f"| {s['confusion']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
