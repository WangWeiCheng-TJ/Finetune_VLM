"""Paired exact McNemar between two finished runs on the same test images (no model, no GPU, no torch).

    python scripts/paired_mcnemar_runs.py --mmad-json PATH/mmad.json RUN_DIR_A RUN_DIR_B

Per task: binary (presence read from the classify answer, `good` vs. any defect, as in defect_presence_prf.py),
type (classify exact label on defective images, toothbrush excluded), and each MMAD MCQ type. Prints accuracy of A
and B, the discordant counts (A-only correct / B-only correct) and the two-sided exact binomial p-value. Both runs
must hold the same sample ids; option rebuilding reuses scripts/defect_presence_prf.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defect_presence_prf as P  # noqa: E402


def correctness(run_dir: Path, mmad: dict) -> dict[tuple[str, str], bool]:
    cfg = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["config"]
    rows = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    space = P.label_space(mmad, cfg["data"]["subset"], cfg["data"]["categories"])
    seed = cfg["split"]["seed"]
    out: dict[tuple[str, str], bool] = {}
    for r in rows:
        if r["task"] == "caption":
            continue
        sid = r["sample_id"]
        category, defect = r["label"].split("/")
        if r["task"] == "classify":
            options = P.classify_options(sid.split("::")[0], category, space, seed)
            assert options[r["answer"]] == defect, f"option rebuild mismatch at {sid}"
            out[("binary", sid)] = (options[r["predicted"]] != "good") == (defect != "good")
            if defect != "good" and category != "toothbrush":
                out[("type", sid)] = r["predicted"] == r["answer"]
        else:
            out[("mcq:" + r["mcq_type"], sid)] = r["predicted"] == r["answer"]
    return out


def exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmad-json", required=True, type=Path)
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    a = ap.parse_args()
    mmad = json.loads(a.mmad_json.read_text(encoding="utf-8"))
    ra, rb = correctness(a.run_a, mmad), correctness(a.run_b, mmad)
    assert ra.keys() == rb.keys(), "runs do not share the same sample ids"
    for task in sorted({k[0] for k in ra}):
        keys = [k for k in ra if k[0] == task]
        a_only = sum(ra[k] and not rb[k] for k in keys)
        b_only = sum(rb[k] and not ra[k] for k in keys)
        print(f"{task:28} n={len(keys):4}  A={sum(ra[k] for k in keys) / len(keys):.3f}  "
              f"B={sum(rb[k] for k in keys) / len(keys):.3f}  A-only={a_only:3}  B-only={b_only:3}  "
              f"p={exact_p(a_only, b_only):.3f}")


if __name__ == "__main__":
    main()
