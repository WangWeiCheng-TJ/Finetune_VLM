"""Uncertainty of the swap indicator from finished runs (no model, no GPU).

    python scripts/swap_bootstrap.py configs/eval/swap_bootstrap.json

Per run (config "runs"), reads the per-sample swap ΔNLL (config "swap_array") from the run's diagnostics_arrays.npz
and the 86-way macro-F1 from run_manifest.json (metrics.eval.classify.macro_f1). All runs must share the same
sample ids. Reports:

- per run: mean ΔNLL, per-sample sd, and a 95% CI from an image-level bootstrap (the 96 diagnostic images are
  resampled with replacement, all task samples of a drawn image kept), plus the share of draws below the gate;
- Spearman rho (ΔNLL vs. macro-F1) over all runs, its image-bootstrap CI (one shared image draw per replicate,
  so every run sees the same subset) and the leave-one-run-out range;
- the same rho and leave-one-out range for the label-free variant, over the runs that the label-free report(s) hold
  (only run means are stored there, so no image bootstrap). Config "label_free_report" is one path or a list of
  paths; their stitch runs are merged and matched to config runs by run_name (a run_name in more than one report is
  rejected), and each matched run's subset sample-id SHA256 must equal that of the run's own diagnostics_arrays.npz.

Writes swap_bootstrap.json and swap_bootstrap.md to config "out_dir" (refuses to overwrite).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def git_info(root: Path) -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def load_run(root: Path, r: dict, swap_array: str) -> dict:
    d = root / r["session"] / r["run_name"]
    # allow_pickle: the npz is written by this repo's own runs (src/engine/diagnostics.py) and holds string arrays.
    z = np.load(d / "diagnostics_arrays.npz", allow_pickle=True)
    man = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
    f1 = man["metrics"]["eval"]["classify"]["macro_f1"]
    return {"ids": np.array([str(i) for i in z["swap_sample_id"]]), "delta": np.asarray(z[swap_array], float),
            "macro_f1": float(f1)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_label_free(paths: list[Path]) -> dict:
    """run_name -> stitch-run entry, merged over all label-free reports."""
    out = {}
    for p in paths:
        for r in json.loads(p.read_text(encoding="utf-8"))["stitch_runs"]:
            assert r["run_name"] not in out, f"{r['run_name']} appears in more than one label-free report"
            out[r["run_name"]] = r
    return out


def rho(x, y) -> float:
    return float(spearmanr(x, y)[0])


def loo(vals: dict, f1: dict, keys: list[str]) -> list[float]:
    return [rho([vals[k] for k in keys if k != o], [f1[k] for k in keys if k != o]) for o in keys]


def main() -> None:
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    root = Path(cfg["results_root"])
    out = Path(cfg["out_dir"])
    assert not (out / "swap_bootstrap.json").exists(), f"{out} already holds results"
    lo, hi = cfg["ci"]
    runs = {r["key"]: load_run(root, r, cfg["swap_array"]) for r in cfg["runs"]}
    keys = list(runs)
    ids = runs[keys[0]]["ids"]
    for k in keys:
        assert (runs[k]["ids"] == ids).all(), f"{k}: sample ids differ"
    assert len(ids) == cfg["expected_n_samples"], f"expected {cfg['expected_n_samples']} samples, got {len(ids)}"
    img = np.array([i.split("::")[0] for i in ids])
    uimg = np.unique(img)
    assert len(uimg) == cfg["expected_n_images"], f"expected {cfg['expected_n_images']} images, got {len(uimg)}"
    members = [np.where(img == u)[0] for u in uimg]

    rng = np.random.default_rng(cfg["seed"])
    draws = [np.concatenate([members[j] for j in rng.integers(0, len(uimg), len(uimg))]) for _ in range(cfg["n_boot"])]

    f1 = {k: runs[k]["macro_f1"] for k in keys}
    mean = {k: float(runs[k]["delta"].mean()) for k in keys}
    per_run = {}
    for k in keys:
        d = runs[k]["delta"]
        bs = np.array([d[s].mean() for s in draws])
        per_run[k] = {"mean": mean[k], "sd_sample": float(d.std(ddof=1)), "ci": [float(np.percentile(bs, lo)),
                      float(np.percentile(bs, hi))], "share_below_gate": float((bs < cfg["gate_threshold"]).mean()),
                      "macro_f1": f1[k]}
    rb = np.array([rho([runs[k]["delta"][s].mean() for k in keys], [f1[k] for k in keys]) for s in draws])
    labelled = {"n_runs": len(keys), "rho": rho([mean[k] for k in keys], [f1[k] for k in keys]),
                "image_bootstrap_ci": [float(np.percentile(rb, lo)), float(np.percentile(rb, hi))],
                "loo_range": [min(loo(mean, f1, keys)), max(loo(mean, f1, keys))]}

    lf_paths = cfg["label_free_report"]
    lf_paths = [Path(q) for q in ([lf_paths] if isinstance(lf_paths, str) else lf_paths)]
    lf_runs = load_label_free(lf_paths)
    ids_sha = hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()
    lf = {}
    for r in cfg["runs"]:
        e = lf_runs.get(r["run_name"])
        if e is not None:
            assert e["subset"]["sample_ids_sha256"] == ids_sha, f"{r['key']}: label-free subset differs from npz ids"
            lf[r["key"]] = e["random_label_free_delta_nll"]
    k_lf = [k for k in keys if k in lf]
    label_free = {"reports": [{"path": q.as_posix(), "sha256": sha256(q)} for q in lf_paths],
                  "n_runs": len(k_lf), "runs": k_lf, "rho": rho([lf[k] for k in k_lf], [f1[k] for k in k_lf]),
                  "loo_range": [min(loo(lf, f1, k_lf)), max(loo(lf, f1, k_lf))],
                  "labelled_rho_same_runs": rho([mean[k] for k in k_lf], [f1[k] for k in k_lf]),
                  "labelled_loo_range_same_runs": [min(loo(mean, f1, k_lf)), max(loo(mean, f1, k_lf))]}

    rep = {"config": str(cfg_path), "config_values": cfg, "git": git_info(Path.cwd()),
           "counts": {"runs": len(keys), "samples": len(ids), "images": len(uimg)},
           "per_run": per_run, "labelled": labelled, "label_free": label_free}
    out.mkdir(parents=True, exist_ok=True)
    (out / "swap_bootstrap.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    L = ["| run | swap ΔNLL | sd (per sample) | 95% CI (image bootstrap) | share of draws < gate | macro-F1 |",
         "|---|---|---|---|---|---|"]
    for k in sorted(keys, key=lambda x: mean[x]):
        p = per_run[k]
        L.append(f"| {k} | {p['mean']:.3f} | {p['sd_sample']:.3f} | [{p['ci'][0]:.3f}, {p['ci'][1]:.3f}] | "
                 f"{p['share_below_gate']:.3f} | {p['macro_f1']:.3f} |")
    L += ["", f"- labelled, {labelled['n_runs']} runs: rho = {labelled['rho']:.3f}, image-bootstrap 95% CI "
          f"[{labelled['image_bootstrap_ci'][0]:.3f}, {labelled['image_bootstrap_ci'][1]:.3f}], leave-one-out "
          f"{labelled['loo_range'][0]:.3f}~{labelled['loo_range'][1]:.3f}",
          f"- labelled, same {label_free['n_runs']} runs as label-free: rho = {label_free['labelled_rho_same_runs']:.3f}, "
          f"leave-one-out {label_free['labelled_loo_range_same_runs'][0]:.3f}~"
          f"{label_free['labelled_loo_range_same_runs'][1]:.3f}",
          f"- label-free, {label_free['n_runs']} runs: rho = {label_free['rho']:.3f}, leave-one-out "
          f"{label_free['loo_range'][0]:.3f}~{label_free['loo_range'][1]:.3f}",
          f"- git {rep['git']['commit'][:7]} (dirty={rep['git']['dirty']}); {len(ids)} samples, {len(uimg)} images, "
          f"{cfg['n_boot']} draws, seed {cfg['seed']}"]
    (out / "swap_bootstrap.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
