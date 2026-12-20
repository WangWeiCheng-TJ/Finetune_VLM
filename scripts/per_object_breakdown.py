"""Per-object breakdown of an existing run's predictions.jsonl (no model, no GPU, no torch).

Two levels per object category (bottle, cable, ...):
  detection      : can it tell a defect is there?
                   MCQ = MMAD "Anomaly Detection" (Yes/No); Binary = classify answer `good` vs. any defect label.
                   Reported as defective recall, normal recall and balanced accuracy.
  identification : can it tell which defect it is?
                   type_acc = classify accuracy on defective test images only (exact defect label picked);
                   mcq_cls  = accuracy on MMAD "Defect Classification" MCQ for that object.

Per-object test counts are small (tens of images); read differences with that in mind.
Reuses the option rebuild and checks of scripts/defect_presence_prf.py.

Usage:
  python scripts/per_object_breakdown.py --mmad-json PATH/mmad.json --out results/per_object_breakdown/X.json \
      RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defect_presence_prf import classify_options, label_space, sha256_file  # noqa: E402


def ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def detection(pairs: list[tuple[bool, bool]]) -> dict:
    d = [p for y, p in pairs if y]
    n = [p for y, p in pairs if not y]
    rd, rn = ratio(sum(d), len(d)), ratio(sum(not p for p in n), len(n))
    bal = (rd + rn) / 2 if rd is not None and rn is not None else None
    return {"n_defective": len(d), "n_normal": len(n), "defective_recall": rd, "normal_recall": rn,
            "balanced_accuracy": bal}


def breakdown(rows: list[dict], mmad: dict, space: dict[str, list[str]], seed: int) -> dict:
    mcq_ad, binary = defaultdict(list), defaultdict(list)
    type_hits, mcq_cls = defaultdict(list), defaultdict(list)
    for r in rows:
        obj, defect = r["label"].split("/")
        is_def = defect != "good"
        if r["task"] == "classify":
            options = classify_options(r["sample_id"].split("::")[0], obj, space, seed)
            assert options[r["answer"]] == defect, f"option rebuild mismatch at {r['sample_id']}"
            pred = options[r["predicted"]]
            binary[obj].append((is_def, pred != "good"))
            if is_def:
                type_hits[obj].append(pred == defect)
        elif r["task"] == "mcq":
            rid, i = r["sample_id"].split("::mcq")
            q = mmad[rid]["conversation"][int(i)]
            assert q["type"] == r["mcq_type"] and q["Answer"] == r["answer"], r["sample_id"]
            if r["mcq_type"] == "Anomaly Detection":
                text = {k: v.strip().lower().rstrip(".") for k, v in q["Options"].items()}
                assert text[r["answer"]] == ("yes" if is_def else "no"), r["sample_id"]
                mcq_ad[obj].append((is_def, text[r["predicted"]] == "yes"))
            elif r["mcq_type"] == "Defect Classification":
                mcq_cls[obj].append(r["predicted"] == r["answer"])
    out = {}
    for obj in sorted(space):
        out[obj] = {
            "n_defect_types": len(space[obj]) - ("good" in space[obj]),
            "detection_mcq": detection(mcq_ad[obj]),
            "detection_binary": detection(binary[obj]),
            "identification": {"type_acc": ratio(sum(type_hits[obj]), len(type_hits[obj])),
                               "n_defective": len(type_hits[obj]),
                               "mcq_cls_acc": ratio(sum(mcq_cls[obj]), len(mcq_cls[obj])),
                               "n_mcq_cls": len(mcq_cls[obj])},
        }
    return out


def class_average(per_obj: dict) -> dict:
    """Unweighted mean over objects (each object counts once, whatever its test size). type_acc skips objects with a
    single defect type, where it only measures 'not predicted good' and carries no identification signal."""
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None
    objs = per_obj.values()
    multi = [o for o in objs if o["n_defect_types"] > 1]
    return {"det_mcq_bal": mean(o["detection_mcq"]["balanced_accuracy"] for o in objs),
            "det_binary_bal": mean(o["detection_binary"]["balanced_accuracy"] for o in objs),
            "type_acc": mean(o["identification"]["type_acc"] for o in multi),
            "mcq_cls_acc": mean(o["identification"]["mcq_cls_acc"] for o in objs),
            "n_objects": len(per_obj), "n_objects_type_acc": len(multi),
            # pooled over images (same objects as type_acc), for the image-level column next to the class average
            "type_acc_pooled": ratio(round(sum(o["identification"]["type_acc"] * o["identification"]["n_defective"]
                                               for o in multi if o["identification"]["type_acc"] is not None)),
                                     sum(o["identification"]["n_defective"] for o in multi)),
            "n_defective_type_acc_pooled": sum(o["identification"]["n_defective"] for o in multi)}


def fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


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
    report = {"script": "scripts/per_object_breakdown.py", "git_commit": commit, "mmad_json_sha256": mmad_sha,
              "runs": {}}
    for run_dir in a.run_dirs:
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        cfg = manifest["config"]
        assert cfg["data"].get("annotation_sha256") in (None, mmad_sha), f"{run_dir}: mmad.json sha256 mismatch"
        preds_path = run_dir / "predictions.jsonl"
        rows = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        space = label_space(mmad, cfg["data"]["subset"], cfg["data"]["categories"])
        per_obj = breakdown(rows, mmad, space, cfg["split"]["seed"])
        n_cls = sum(o["detection_binary"]["n_defective"] + o["detection_binary"]["n_normal"] for o in per_obj.values())
        assert n_cls == manifest["counts"]["eval_classify"]["actual"], f"{run_dir}: classify n={n_cls} != manifest"
        report["runs"][run_dir.as_posix()] = {"run_name": manifest["run_name"],
                                              "run_git_commit": (manifest.get("git") or {}).get("commit"),
                                              "predictions_sha256": sha256_file(preds_path),
                                              "classify_seed": cfg["split"]["seed"], "per_object": per_obj,
                                              "class_average": class_average(per_obj)}
        print(f"\n== {manifest['run_name']}")
        print("| object | #types | n def/norm | det MCQ bal | det Binary bal | type acc (defective only) | MCQ cls |")
        print("|---|---|---|---|---|---|---|")
        for obj, o in per_obj.items():
            dm, db, idn = o["detection_mcq"], o["detection_binary"], o["identification"]
            print(f"| {obj} | {o['n_defect_types']} | {db['n_defective']}/{db['n_normal']} | "
                  f"{fmt(dm['balanced_accuracy'])} | {fmt(db['balanced_accuracy'])} | "
                  f"{fmt(idn['type_acc'])} | {fmt(idn['mcq_cls_acc'])} |")
        ca = report["runs"][run_dir.as_posix()]["class_average"]
        print(f"| **class avg** | | | {fmt(ca['det_mcq_bal'])} | {fmt(ca['det_binary_bal'])} | "
              f"{fmt(ca['type_acc'])} ({ca['n_objects_type_acc']} obj) | {fmt(ca['mcq_cls_acc'])} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
