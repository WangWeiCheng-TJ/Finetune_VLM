"""Replay the layered open-set system of research note v2 Section 4.3 on the finished hold-out runs (no GPU, no torch).

    python scripts/simulate_layered_gate.py --config configs/eval/layered_gate.json

Per run it reads ``unseen_predictions.jsonl`` (per image: split, GT label, unseen / logical flags, the detector scores
``A_vlm`` / ``B_probe`` and the VLM's predicted label) and ``probe_predictions.jsonl`` (the in-run DINOv2 probe's
predicted label). Every test image goes through:

1. Detection. Thresholds are re-locked on the calibration-split normal images exactly as ``unseen_eval`` does: with
   ``n`` normal scores and budget ``b``, ``k = floor(b * n)`` and ``t`` = the (k+1)-th largest score; flagged iff
   ``score > t``. ``vlm`` flags on ``A_vlm``; ``vlm_or_probe`` flags when either ``A_vlm`` or ``B_probe`` is flagged.
   At ``stored_flag_budget`` the re-locked flags must equal the run's stored flags (assert).
   Not flagged -> passed automatically as normal.
2. Novelty. ``off``: a flagged image is accepted automatically. ``probe_disagreement``: a flagged image whose probe
   label differs from the VLM label goes to human review; otherwise it is accepted automatically.
   The automatic label is the VLM's label; when the VLM says ``good`` on a flagged image, the probe's label. A flagged
   image on which neither reading names a defect goes to human review in every mode (the score says abnormal, no
   label says which defect).
3. Review. Images sent to a human are assumed to be resolved correctly (so the human load is an upper bound on the
   review cost and the "leak" numbers count only what passes without a human).

Outcome per image class (normal / seen defect / unseen defect):
- ``auto_pass``: passed as normal without a human (correct for normal, an escape for a defect).
- ``human``: sent to review.
- ``auto_right`` / ``auto_wrong``: accepted automatically with the right / a wrong defect label (for a normal image
  every automatic defect label is ``auto_wrong``, i.e. an automated false alarm; an unseen defect can only be
  ``auto_wrong``, filed under a seen sibling).

Rates are reported per class, then weighted by each scenario's assumed class prevalence (the test set over-represents
unseen defects, so raw pooled counts would not describe a production line):
- human load = sum over classes of prevalence x human rate;
- leak = defects that pass without a human either as normal or under a wrong label, per 10,000 images.

Outputs ``layered_gate.json`` / ``.md`` in ``out_dir`` with the config hash, input hashes and git commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

CLASSES = ("normal", "seen_defect", "unseen_defect")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock_threshold(normal_scores: list[float], budget: float) -> float:
    s = sorted(normal_scores, reverse=True)
    k = math.floor(budget * len(s))
    assert k < len(s), "budget leaves no threshold"
    return s[k]


def image_class(r: dict) -> str:
    if not r["is_anomalous"]:
        return "normal"
    return "unseen_defect" if r["unseen"] else "seen_defect"


def load_run(run: dict) -> tuple[list[dict], dict]:
    d = Path(run["run_dir"])
    rows = [json.loads(l) for l in (d / "unseen_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    probe = {}
    for l in (d / "probe_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            p = json.loads(l)
            probe[p["sample_id"]] = p
    hashes = {f: sha256(d / f) for f in ("unseen_predictions.jsonl", "probe_predictions.jsonl")}
    return rows, {"probe": probe, "hashes": hashes}


def simulate(rows, probe, cfg, det, nov, budget):
    cal = [r for r in rows if r["split"] == cfg["calibration_split"] and not r["is_anomalous"]]
    ta = lock_threshold([r["scores"]["A_vlm"] for r in cal], budget)
    tb = lock_threshold([r["scores"]["B_probe"] for r in cal], budget)
    test = [r for r in rows if r["split"] == cfg["split"]]
    counts = {c: {"n": 0, "auto_pass": 0, "human": 0, "auto_right": 0, "auto_wrong": 0} for c in CLASSES}
    for r in test:
        c = image_class(r)
        counts[c]["n"] += 1
        fa = r["scores"]["A_vlm"] > ta
        fb = r["scores"]["B_probe"] > tb
        if abs(budget - cfg["stored_flag_budget"]) < 1e-12:
            assert fa == r["flags"]["A_vlm"] and fb == r["flags"]["B_probe"], f"re-locked flag differs: {r['sample_id']}"
        flagged = fa if det == "vlm" else (fa or fb)
        if not flagged:
            counts[c]["auto_pass"] += 1
            continue
        vlm_lab = r["vlm_predicted"]
        pr = probe[r["sample_id"]]["predicted"]
        if nov == "probe_disagreement" and pr != vlm_lab:
            counts[c]["human"] += 1
            continue
        auto_lab = vlm_lab if not vlm_lab.endswith("/good") else pr
        if auto_lab.endswith("/good"):
            counts[c]["human"] += 1              # flagged, but neither reading names a defect: a human decides
        elif c != "normal" and auto_lab == r["label"]:
            counts[c]["auto_right"] += 1
        else:
            counts[c]["auto_wrong"] += 1
    return counts, {"t_vlm": ta, "t_probe": tb}


def rates(counts):
    return {c: {k: (v / counts[c]["n"] if counts[c]["n"] else None) for k, v in counts[c].items() if k != "n"} for c in CLASSES}


def weigh(rt, sc):
    human = sum(sc[c] * rt[c]["human"] for c in CLASSES if rt[c]["human"] is not None)
    leak = sum(sc[c] * (rt[c]["auto_pass"] + rt[c]["auto_wrong"]) for c in ("seen_defect", "unseen_defect") if rt[c]["auto_pass"] is not None)
    false_alarm = sc["normal"] * rt["normal"]["auto_wrong"]
    return {"human_load": human, "leak_per_10k": leak * 1e4, "auto_false_alarm_per_10k": false_alarm * 1e4}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    for sc in cfg["scenarios"]:
        assert abs(sum(sc[c] for c in CLASSES) - 1) < 1e-9, f"scenario {sc['name']} does not sum to 1"
    out = {"config": str(a.config), "config_sha256": sha256(a.config),
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "runs": []}
    md = ["# Layered gate simulation", "", f"config `{a.config}` (sha256 `{out['config_sha256'][:12]}`), commit `{out['git_commit'][:7]}`", ""]
    for run in cfg["runs"]:
        rows, extra = load_run(run)
        test = [r for r in rows if r["split"] == cfg["split"]]
        n = {c: sum(image_class(r) == c for r in test) for c in CLASSES}
        if run["expected_test"]:
            assert n == run["expected_test"], f"{run['key']}: test counts {n} != {run['expected_test']}"
        missing = [r["sample_id"] for r in test if r["sample_id"] not in extra["probe"]]
        assert not missing, f"{run['key']}: {len(missing)} test images lack a probe prediction"
        rec = {"key": run["key"], "label": run["label"], "run_dir": run["run_dir"], "test_counts": n,
               "input_sha256": extra["hashes"], "settings": []}
        md += [f"## {run['label']}", "", f"test images: {n}", ""]
        hdr = ["budget", "detection", "novelty"] + [f"{c}: pass / human / right / wrong" for c in CLASSES] + \
              [f"{s['name']}: human load / leak per 10k / auto false alarm per 10k" for s in cfg["scenarios"]]
        md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for b in cfg["fpr_budgets"]:
            for det in cfg["detection_modes"]:
                for nov in cfg["novelty_modes"]:
                    counts, th = simulate(rows, extra["probe"], cfg, det, nov, b)
                    assert sum(counts[c]["n"] for c in CLASSES) == len(test)
                    rt = rates(counts)
                    w = {s["name"]: weigh(rt, s) for s in cfg["scenarios"]}
                    rec["settings"].append({"fpr_budget": b, "detection": det, "novelty": nov, "thresholds": th,
                                            "counts": counts, "rates": rt, "scenarios": w})
                    cells = [f"{b:.2f}", det, nov]
                    for c in CLASSES:
                        k = counts[c]
                        cells.append(f"{k['auto_pass']} / {k['human']} / {k['auto_right']} / {k['auto_wrong']} (n={k['n']})" if k["n"] else "–")
                    for s in cfg["scenarios"]:
                        v = w[s["name"]]
                        cells.append(f"{100 * v['human_load']:.2f}% / {v['leak_per_10k']:.1f} / {v['auto_false_alarm_per_10k']:.1f}")
                    md.append("| " + " | ".join(cells) + " |")
        md.append("")
        out["runs"].append(rec)
    od = Path(cfg["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    (od / "layered_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (od / "layered_gate.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
