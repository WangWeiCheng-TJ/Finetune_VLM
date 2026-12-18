"""O11 follow-up: label-free random swap of the finished VL-3B stitch runs, and native post-merger cross-image cosine.

    python scripts/stitch_label_free_and_native_cosine.py --data-dir DATA_DIR --device cuda
        [--results-root results] [--out-dir results/label_free_and_cosine] [--native-swap-dir DIR]
        [--config-json CFG.json]

Part A, stitch label-free random swap. Every run of ``DEFAULT_CONFIG["runs"]`` (the 10 core L4 / bf16 5-epoch VL-3B
stitch runs) is looked up as ``<results-root>/<session>/<run_name>/``. A run is evaluated only when

- ``run_manifest.json`` passes ``verify_manifest`` (every artifact re-hashed) and is a completed ``stitch`` run,
- ``projector.pt`` (and ``lora.pt`` for an LLM-LoRA run) hashes to the manifest's SHA256 and the checkpoint's own meta
  names the run's config hash,
- its data signature, split section, ``diagnostics.n_images`` / ``swap_seed`` and ``eval.split`` equal those of the
  reference config (``DEFAULT_CONFIG["reference_config"]``), the dataset cache is the run's dataset (``records_sha256``)
  and the rebuilt eval samples equal the manifest's ``eval_<task>`` counts.

A run that cannot be evaluated as configured is skipped as a whole and listed with the reason; the exit code is 1 when a
required run was skipped. The StitchedVLM is rebuilt from the manifest's own config, then the verified projector / LoRA
load (nothing from a previous run is reused). The 96-image subset is the one ``pipeline.run_stitch`` used
(``diagnose_sample_subset`` on the eval samples with a reference answer, ``n_images`` / ``swap_seed`` from the config)
and must equal the ``swap_sample_id`` array of the run's own ``diagnostics_arrays.npz``. ``random_label_free`` is
``scripts/native_swap_diagnostic.compute_swap_diagnostic`` unchanged: ``diagnostics.label_free_swap_report`` scores the
model's own argmax letter / greedy caption on the true and on a random partner image, no ground truth is read.

Per run it also reads, without recomputing, the ``different_label`` ΔNLL of ``run_manifest.json``
(``diagnostics.swap.different_label.delta_nll_mean``, cross-checked against ``diagnostics_arrays.npz``) and the
classify Macro-F1 (``metrics.eval.classify.macro_f1``). Spearman rank correlations (average ranks for ties, plus a
permutation p-value: exact for n <= ``spearman_exact_max_n``, otherwise a seeded Monte-Carlo estimate) are computed
between ``random_label_free`` ΔNLL, ``different_label`` ΔNLL and Macro-F1 over the evaluated stitch runs and, when
``--native-swap-dir`` holds the ``native_swap_diagnostic.py`` outputs (``DEFAULT_CONFIG["native_runs"]``), over the
stitch runs plus those native runs. A native record is used only when its run manifest verifies, matches the recorded
manifest SHA256 and its subset equals the reference subset.

Part B, native cosine. The same 96 diagnostic images (one prompt per image, as in ``run_stitch``) go through the frozen
Qwen2.5-VL ViT (``model.visual``, 448 px, 256 post-merger tokens, ``Qwen25VLVisionTower`` built from
``DEFAULT_CONFIG["native_tower_config"]``) and ``diagnostics.cosine_report`` gives the cross-image pooled cosine (raw and
mean-centred), the position-wise cosine and the same / different label means. ``cosine_report`` has no within-image
term, so the mean off-diagonal cosine among the tokens of one image is added here. The native tower emits 256 tokens;
the stitch runs project to 36 / 64 / 144 / 256 tokens, so the numbers are not a like-for-like comparison. The stitch
runs' own recorded projected / DINOv2 cosines are listed next to them.

Outputs in ``--out-dir`` (must not hold the files yet): ``label_free_and_cosine_report.json`` and ``.md``. Every
result-defining parameter lives in ``DEFAULT_CONFIG`` (or ``--config-json``, whose top-level keys replace the defaults)
or in the YAML configs it names.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import native_swap_diagnostic as nsd  # noqa: E402  (subset, label-free swap and manifest checks, unchanged)
from src.config import config_sha256, data_signature, load_config, validate_config  # noqa: E402
from src.engine.diagnostics import LABEL_FREE_MODE, cosine_report, diagnose_sample_subset  # noqa: E402
from src.utils.manifest import git_info, sha256_file, verify_manifest  # noqa: E402

CORRELATION_KEYS = {"random_label_free": "random_label_free_delta_nll", "different_label": "different_label_delta_nll",
                    "macro_f1": "macro_f1"}
CORRELATION_PAIRS = (("random_label_free", "different_label"), ("random_label_free", "macro_f1"),
                     ("different_label", "macro_f1"))
REPORT_NAME = "label_free_and_cosine_report"
TOKEN_NOTE = ("Token counts differ: the native Qwen2.5-VL ViT emits 256 post-merger tokens per 448 px image, the stitch "
              "runs project DINOv2 patches to 36 / 64 / 144 / 256 tokens, so the native cosine is not a like-for-like "
              "comparison with the stitch cosines.")
DELTA_TOL = 1e-6  # manifest vs diagnostics_arrays.npz mean of the recorded different_label ΔNLL


def _run(key, label, session, run_name, required):
    return {"key": key, "label": label, "session": session, "run_name": run_name, "required": required}


DEFAULT_CONFIG = {
    "reference_config": "configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml",  # data, split, diagnostics, eval
    "native_tower_config": "configs/baseline_qwen25_vl_linear_probe.yaml",
    "results_root": "results",
    "out_dir": "results/label_free_and_cosine",
    "expected_n_images": 96,
    "expected_swap_seed": 0,
    "expected_native_image_size": 448,
    "expected_native_tokens": 256,
    "feature_batch_size": 16,
    "spearman_exact_max_n": 8,
    "spearman_permutations": 20000,
    "spearman_seed": 0,
    "runs": [
        _run("mlp256", "MLP 256 tokens", "w14l4-vl3b-mlp-e5", "stitch_dinov2_mlp_vl3b__bf16__epochs5", True),
        _run("resampler64", "Resampler 64 tokens", "w14l4-vl3b-resampler-e5",
             "stitch_dinov2_resampler_vl3b__bf16__epochs5", True),
        _run("resampler64_lora", "Resampler 64 tokens + LoRA", "w14l4-vl3b-resampler-lora-e5",
             "stitch_dinov2_resampler_lora_vl3b__bf16__epochs5", True),
        _run("twostage_frozen", "2-stage frozen LLM", "w14l4-vl3b-2stage-frozen-e5",
             "stitch_dinov2_resampler_2stage_vl3b__bf16__epochs5", True),
        _run("twostage_lora", "2-stage + LoRA", "w13l4-vl3b-2stage-lora-e5",
             "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5", True),
        _run("hires518_lora", "2-stage + LoRA, 518 px", "w13l4-vl3b-hires518-lora-e5",
             "stitch_dinov2_resampler_hires518_2stage_lora_vl3b__bf16__epochs5", False),
        _run("s1_infonce", "Stage 1 InfoNCE-only", "w13l4-vl3b-s1-infonce-e5",
             "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_infonce_only__epochs5", False),
        _run("s1_ce", "Stage 1 CE-only", "w13l4-vl3b-s1-ce-e5",
             "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__stage1_ce_only__epochs5", False),
        _run("q36", "Resampler 36 tokens", "w14l4-vl3b-q36-e5",
             "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5__q36", True),
        _run("q144", "Resampler 144 tokens", "w14l4-vl3b-q144-e5",
             "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5__q144", False),
    ],
    # outputs of scripts/native_swap_diagnostic.py (--modes different_label random_label_free), read from --native-swap-dir
    "native_runs": [
        {"key": "native_zero", "label": "Native VL-3B zero-shot", "file": "native_swap_zero.json", "run_dir": None},
        {"key": "native_lora_e5", "label": "Native VL-3B + LoRA 5ep", "file": "native_swap_lora_e5.json",
         "run_dir": None},
    ],
}


class RunSkip(Exception):
    """The run cannot be evaluated as configured; it is skipped as a whole and the reason reported."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def no_fetch(filename: str):
    raise FileNotFoundError(f"{filename}: this script reads the cached dataset only (run the experiment once first)")


# ---------------------------------------------------------------- Spearman (pure)

def average_ranks(x) -> np.ndarray:
    """1-based ranks of ``x`` with ties given the mean of the ranks they span."""
    a = np.asarray(x, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    da, db = a - a.mean(), b - b.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    return None if denom == 0 else float((da * db).sum() / denom)


def spearman_rho(x, y) -> float | None:
    """Spearman rank correlation (Pearson on average ranks); None when one side is constant."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("spearman needs two equally long sequences with at least 2 values")
    return _pearson(average_ranks(x), average_ranks(y))


def spearman_permutation_p(x, y, exact_max_n: int, n_perm: int, seed: int) -> dict | None:
    """Two-sided permutation p-value of |rho|: every permutation of ``y`` when n <= ``exact_max_n``, otherwise
    ``n_perm`` seeded random ones (p = (1 + hits) / (1 + n_perm)). None when rho is undefined."""
    rx, ry = average_ranks(x), average_ranks(y)
    observed = _pearson(rx, ry)
    if observed is None:
        return None
    n, eps = len(rx), 1e-12
    if n <= exact_max_n:
        perms = itertools.permutations(range(n))
        total = math.factorial(n)
        hits = sum(abs(_pearson(rx, ry[list(p)])) >= abs(observed) - eps for p in perms)
        return {"p": hits / total, "method": "exact", "n_permutations": total}
    rng = random.Random(seed)
    idx = list(range(n))
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(idx)
        hits += abs(_pearson(rx, ry[idx])) >= abs(observed) - eps
    return {"p": (1 + hits) / (1 + n_perm), "method": "monte_carlo", "n_permutations": n_perm}


def correlation_table(rows: list[dict], cfg: dict) -> dict:
    """Spearman between ``random_label_free`` ΔNLL, ``different_label`` ΔNLL and Macro-F1 over ``rows``
    (dicts carrying ``CORRELATION_KEYS`` values). Fewer than 3 rows give no rho."""
    out = {"n_runs": len(rows), "runs": [r["key"] for r in rows], "pairs": {}}
    for a, b in CORRELATION_PAIRS:
        name = f"{a}_vs_{b}"
        if len(rows) < 3:
            out["pairs"][name] = {"n": len(rows), "rho": None, "permutation": None, "reason": "fewer than 3 runs"}
            continue
        xa = [r[CORRELATION_KEYS[a]] for r in rows]
        xb = [r[CORRELATION_KEYS[b]] for r in rows]
        rho = spearman_rho(xa, xb)
        out["pairs"][name] = {"n": len(rows), "rho": rho, "reason": None if rho is not None else "a column is constant",
                              "permutation": spearman_permutation_p(xa, xb, cfg["spearman_exact_max_n"],
                                                                    cfg["spearman_permutations"],
                                                                    cfg["spearman_seed"])}
    return out


# ---------------------------------------------------------------- reference subset

def first_per_image(diag: list[dict]) -> list[dict]:
    """One sample per image, in the order ``pipeline.run_stitch`` feeds ``collect_tokens``."""
    return list({s["image_relpath"]: s for s in reversed(diag)}.values())


def reference_subset(cfg: dict, data_dir, repo_root: Path = REPO_ROOT) -> dict:
    """Records, eval samples and the diagnostic subset of the reference config, built as ``pipeline.run_stitch`` does."""
    from src.data.download_mmad import dataset_dir, prepare_dataset

    path = Path(cfg["reference_config"])
    path = path if path.is_absolute() else repo_root / path
    ref = load_config(path)
    d = ref.diagnostics
    if d.n_images != cfg["expected_n_images"] or d.swap_seed != cfg["expected_swap_seed"]:
        raise ValueError(f"{path}: diagnostics n_images / swap_seed are {d.n_images} / {d.swap_seed}, the analysis "
                         f"expects {cfg['expected_n_images']} / {cfg['expected_swap_seed']}")
    records, data_manifest = prepare_dataset(ref, data_dir, no_fetch)
    samples = nsd.eval_samples_of(ref, records)
    diag = diagnose_sample_subset([s for s in samples if s["answer"] is not None], d.n_images, d.swap_seed)
    n_expected = min(d.n_images, len({s["image_relpath"] for s in samples if s["answer"] is not None}))
    _require(len({s["image_relpath"] for s in diag}) == n_expected, "reference subset has the wrong image count")
    return {"cfg": ref, "path": path.as_posix(), "config_sha256": config_sha256(ref), "records": records,
            "records_sha256": data_manifest["records_sha256"], "image_root": dataset_dir(ref, data_dir),
            "eval_samples": samples, "diag": diag, "subset": nsd.subset_fingerprint(diag),
            "data_signature": data_signature(ref), "n_images": d.n_images, "swap_seed": d.swap_seed}


# ---------------------------------------------------------------- stitch run: verify, rebuild, score

def run_dir_of(entry: dict, results_root) -> Path:
    return Path(entry["run_dir"]) if entry.get("run_dir") else Path(results_root) / entry["session"] / entry["run_name"]


def prepare_run(entry: dict, results_root, ref: dict) -> dict:
    """Verify one finished stitch run against the reference; ``RunSkip`` when it cannot be evaluated."""
    run_dir = run_dir_of(entry, results_root)
    mpath = run_dir / "run_manifest.json"
    if not mpath.is_file():
        raise RunSkip(f"no run_manifest.json in {run_dir.as_posix()}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise RunSkip(f"manifest does not verify: {problems}")
    if manifest["run_kind"] != "stitch":
        raise RunSkip(f"run kind is {manifest['run_kind']!r}, not 'stitch'")
    if manifest["config"]["run"]["name"] != entry["run_name"] or manifest["run_name"] != entry["run_name"]:
        raise RunSkip(f"manifest run_name {manifest['run_name']!r} is not {entry['run_name']!r}")
    cfg = validate_config(manifest["config"])
    if config_sha256(cfg) != manifest["config_sha256"]:
        raise RunSkip("the manifest's config does not hash to its config_sha256")
    if "holdout_defects" in cfg.split and cfg.split.holdout_defects is not None:
        raise RunSkip("held-out defect run: its eval samples differ from the plain split")
    ref_cfg = ref["cfg"]
    for what, ours, theirs in (("data signature", data_signature(cfg), ref["data_signature"]),
                               ("split section", cfg.split.to_dict(), ref_cfg.split.to_dict()),
                               ("diagnostics n_images", cfg.diagnostics.n_images, ref["n_images"]),
                               ("diagnostics swap_seed", cfg.diagnostics.swap_seed, ref["swap_seed"]),
                               ("eval.split", cfg.eval.split, ref_cfg.eval.split),
                               ("data tasks", list(cfg.data.tasks), list(ref_cfg.data.tasks))):
        if ours != theirs:
            raise RunSkip(f"{what} differs from the reference config: {ours!r} != {theirs!r}")
    if manifest["data"]["data_manifest"]["records_sha256"] != ref["records_sha256"]:
        raise RunSkip("the dataset cache is not the run's dataset (records_sha256 differs)")
    arts = manifest["artifacts"]
    shas = {}
    needed = ["projector", "diagnostics_arrays"] + (["lora"] if "lora" in cfg.llm else [])
    for name in needed:
        if name not in arts:
            raise RunSkip(f"manifest lists no {name!r} artifact")
    if "lora" in arts and "lora" not in cfg.llm:
        raise RunSkip("manifest lists a 'lora' artifact but the config has no llm.lora")
    for name in ("projector", "lora"):
        if name in needed:
            actual = sha256_file(run_dir / arts[name]["path"])
            if actual != arts[name]["sha256"]:
                raise RunSkip(f"{name} SHA256 {actual} != manifest {arts[name]['sha256']}")
            shas[name] = actual
    swap = manifest["diagnostics"].get("swap", {}).get("different_label")
    f1 = manifest["metrics"].get("eval", {}).get("classify", {}).get("macro_f1")
    if swap is None or f1 is None:
        raise RunSkip("manifest has no diagnostics.swap.different_label or metrics.eval.classify.macro_f1")
    return {"entry": entry, "run_dir": run_dir, "manifest": manifest, "cfg": cfg, "shas": shas,
            "manifest_sha256": sha256_file(mpath)}


def recorded_metrics(prep: dict, diag: list[dict]) -> dict:
    """What the run recorded itself: different_label ΔNLL (checked against the npz and the subset), Macro-F1, token
    count and the projected / DINOv2 cross-image cosines."""
    manifest, run_dir = prep["manifest"], prep["run_dir"]
    with np.load(run_dir / manifest["artifacts"]["diagnostics_arrays"]["path"]) as z:
        theirs = z["swap_sample_id"].tolist()
        npz_delta = z["swap_delta_different_label"]
    ours = [s["sample_id"] for s in diag]
    _require(set(ours) == set(theirs) and len(ours) == len(theirs),
             f"{prep['entry']['key']}: subset differs from the run's diagnostics_arrays.npz "
             f"({len(set(ours) - set(theirs))} only here, {len(set(theirs) - set(ours))} only there)")
    dl = manifest["diagnostics"]["swap"]["different_label"]
    _require(abs(float(npz_delta.mean()) - dl["delta_nll_mean"]) <= DELTA_TOL,
             f"{prep['entry']['key']}: recorded different_label ΔNLL {dl['delta_nll_mean']} != npz mean "
             f"{float(npz_delta.mean())}")
    _require(dl["n_samples"] == len(ours), f"{prep['entry']['key']}: recorded swap covers {dl['n_samples']} samples")
    cos = manifest["diagnostics"].get("cosine", {})
    return {"different_label": {k: dl.get(k) for k in ("delta_nll_mean", "delta_nll_median", "fraction_delta_positive",
                                                       "flip_rate", "n_samples")},
            "macro_f1": manifest["metrics"]["eval"]["classify"]["macro_f1"],
            "n_visual_tokens": manifest["models"]["n_visual_tokens"],
            "recorded_cosine": {k: cos[k]["pooled_cosine_mean"] for k in ("vision", "projected") if k in cos}}


def load_stitched_run(prep: dict, device: str):
    """Rebuild the StitchedVLM from the manifest's config and load the SHA256-checked projector / LoRA (eval mode).

    The built model must be the run's: loaded LLM / vision commit and visual token count equal the manifest's."""
    from src.engine.trainer import load_projector
    from src.models.lora import load_lora
    from src.models.stitched_vlm import build_stitched_vlm

    cfg, manifest, run_dir, shas = prep["cfg"], prep["manifest"], prep["run_dir"], prep["shas"]
    model, tokenizer, info = build_stitched_vlm(cfg, device)
    for part in ("vision", "llm"):
        recorded = manifest["models"][part].get("commit")
        if recorded is not None and info[part]["commit"] != recorded:
            raise RunSkip(f"{part} commit {info[part]['commit']} != the run's {recorded}")
    if model.n_visual != manifest["models"]["n_visual_tokens"]:
        raise RunSkip(f"rebuilt model has {model.n_visual} visual tokens, the run had "
                      f"{manifest['models']['n_visual_tokens']}")
    arts = manifest["artifacts"]
    metas = {"projector": load_projector(model.projector, run_dir / arts["projector"]["path"], shas["projector"])}
    if "lora" in shas:
        metas["lora"] = load_lora(model.llm, run_dir / arts["lora"]["path"], shas["lora"])
    for name, meta in metas.items():
        if meta.get("config_sha256") != manifest["config_sha256"]:
            raise RunSkip(f"{name}.pt was trained under config {meta.get('config_sha256')}, the manifest says "
                          f"{manifest['config_sha256']}")
    return model.eval(), tokenizer, info


def make_scorer(model, tokenizer, cfg, image_root):
    """``StitchedScorer`` with the dataset closure of ``pipeline.run_stitch``."""
    from src.data.defect_dataset import DefectDataset
    from src.engine.evaluator import StitchedScorer

    semantic_view = cfg.vision_semantic if "vision_semantic" in cfg else None

    def make_dataset(items, with_answer):
        return DefectDataset(items, image_root, tokenizer, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual,
                             with_answer, semantic_view)

    return StitchedScorer(model, tokenizer, make_dataset, cfg.eval, cfg.chat.answer_suffix)


def label_free_run(scorer, ref: dict) -> dict:
    """``random_label_free`` on the reference subset; counts and subset fingerprint asserted."""
    res = nsd.compute_swap_diagnostic(scorer, ref["eval_samples"], ref["records"], ref["n_images"], ref["swap_seed"],
                                      [LABEL_FREE_MODE])
    _require(res["subset"]["sample_ids_sha256"] == ref["subset"]["sample_ids_sha256"],
             "the scored subset is not the reference subset")
    rep = res["swap"][LABEL_FREE_MODE]
    _require(rep["uses_ground_truth"] is False, "the label-free report claims to use ground truth")
    _require(rep["n_samples"] == len(ref["diag"]) == len(res["deltas"][LABEL_FREE_MODE]),
             f"label-free swap scored {rep['n_samples']} samples, the subset has {len(ref['diag'])}")
    return {"report": rep, "subset": res["subset"]}


def evaluate_run(prep: dict, ref: dict, device: str) -> dict:
    """One finished run: rebuild, label-free swap on the reference subset, recorded metrics."""
    manifest = prep["manifest"]
    counts = nsd.check_eval_counts(manifest, ref["eval_samples"])
    recorded = recorded_metrics(prep, ref["diag"])
    model, tokenizer, info = load_stitched_run(prep, device)
    scorer = make_scorer(model, tokenizer, prep["cfg"], ref["image_root"])
    free = label_free_run(scorer, ref)
    rep = free["report"]
    return {"key": prep["entry"]["key"], "label": prep["entry"]["label"], "source": "stitch",
            "run_name": manifest["run_name"], "run_dir": prep["run_dir"].as_posix(),
            "manifest_sha256": prep["manifest_sha256"], "config_sha256": manifest["config_sha256"],
            "projector_sha256": prep["shas"]["projector"], "lora_sha256": prep["shas"].get("lora"),
            "run_git": manifest["git"], "models": {k: info[k] for k in ("vision", "llm")},
            "n_visual_tokens": model.n_visual, "subset": free["subset"], "eval_counts": counts,
            "random_label_free": rep, "random_label_free_delta_nll": rep["delta_nll_mean"],
            "different_label": recorded["different_label"],
            "different_label_delta_nll": recorded["different_label"]["delta_nll_mean"],
            "macro_f1": recorded["macro_f1"], "recorded_cosine": recorded["recorded_cosine"],
            "counts": {"swap_samples": {"expected": len(ref["diag"]), "actual": rep["n_samples"]},
                       "images": {"expected": ref["subset"]["n_images"], "actual": free["subset"]["n_images"]}}}


# ---------------------------------------------------------------- native runs (outputs of native_swap_diagnostic.py)

def native_row(entry: dict, native_dir, ref: dict) -> dict:
    """A native run's label-free / different_label ΔNLL from its ``native_swap_diagnostic.py`` JSON and its Macro-F1 from
    the (verified) run manifest; ``RunSkip`` when anything is absent or does not match."""
    path = Path(native_dir) / entry["file"]
    if not path.is_file():
        raise RunSkip(f"{path.as_posix()} not found")
    rec = json.loads(path.read_text(encoding="utf-8"))
    swap = rec["swap"]
    missing = [m for m in ("different_label", LABEL_FREE_MODE) if m not in swap]
    if missing:
        raise RunSkip(f"{path.name} has no swap report for {missing}")
    if rec["subset"]["sample_ids_sha256"] != ref["subset"]["sample_ids_sha256"]:
        raise RunSkip(f"{path.name}: its subset is not the reference subset")
    run_dir = Path(entry["run_dir"] or rec["run"]["dir"])
    mpath = run_dir / "run_manifest.json"
    if not mpath.is_file():
        raise RunSkip(f"no run_manifest.json in {run_dir.as_posix()}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise RunSkip(f"native manifest does not verify: {problems}")
    if sha256_file(mpath) != rec["run"]["manifest_sha256"]:
        raise RunSkip(f"{mpath.as_posix()} is not the manifest {path.name} was computed from")
    f1 = manifest["metrics"].get("eval", {}).get("classify", {}).get("macro_f1")
    if f1 is None:
        raise RunSkip("native manifest has no metrics.eval.classify.macro_f1")
    dl, rlf = swap["different_label"], swap[LABEL_FREE_MODE]
    return {"key": entry["key"], "label": entry["label"], "source": "native", "run_name": manifest["run_name"],
            "run_dir": run_dir.as_posix(), "manifest_sha256": rec["run"]["manifest_sha256"],
            "lora_sha256": rec["run"].get("lora_sha256"), "swap_json": path.as_posix(),
            "swap_json_sha256": sha256_file(path), "n_visual_tokens": None,
            "random_label_free_delta_nll": rlf["delta_nll_mean"], "different_label_delta_nll": dl["delta_nll_mean"],
            "macro_f1": f1}


# ---------------------------------------------------------------- Part B: native post-merger cosine

def within_image_token_cosine_mean(tokens: torch.Tensor) -> float:
    """Mean off-diagonal cosine among the N tokens of one image, averaged over the M images; tokens [M, N, D]."""
    if tokens.ndim != 3 or tokens.shape[1] < 2:
        raise ValueError(f"need [M, N >= 2, D] tokens, got {tuple(tokens.shape)}")
    normed = torch.nn.functional.normalize(tokens.double(), dim=-1)
    sim = torch.einsum("mnd,mkd->mnk", normed, normed)
    n = tokens.shape[1]
    off = sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)
    return float((off / (n * (n - 1))).mean())


@torch.no_grad()
def extract_native_tokens(tower, records: list[dict], image_root, vision_cfg, batch_size: int,
                          device: str) -> tuple[torch.Tensor, list[dict]]:
    """Post-merger tokens [M, N, D] (CPU float32) of ``records`` in order, and the records as the loader returned them."""
    from torch.utils.data import DataLoader

    from src.data.defect_dataset import ImageRecordDataset, collate_images

    dtype = next(tower.parameters()).dtype
    loader = DataLoader(ImageRecordDataset(records, image_root, vision_cfg), batch_size=batch_size, shuffle=False,
                        collate_fn=collate_images)
    chunks, seen = [], []
    for batch in loader:
        chunks.append(tower(batch["pixel_values"].to(device, dtype)).float().cpu())
        seen.extend(batch["samples"])
    tokens = torch.cat(chunks)
    _require([s["sample_id"] for s in seen] == [r["sample_id"] for r in records], "extracted images differ from the records")
    _require(bool(torch.isfinite(tokens).all()), "non-finite native vision tokens")
    return tokens, seen


def native_cosine(ref: dict, cfg: dict, device: str, repo_root: Path = REPO_ROOT, tower=None,
                  n_visual: int | None = None, tower_info: dict | None = None) -> dict:
    """``cosine_report`` of the native Qwen2.5-VL post-merger tokens of the reference subset's images.

    ``tower`` / ``n_visual`` / ``tower_info`` (tests) replace building the tower from ``native_tower_config``."""
    from src.models.stitched_vlm import build_vision_tower

    path = Path(cfg["native_tower_config"])
    path = path if path.is_absolute() else repo_root / path
    tcfg = load_config(path)
    if tcfg.vision.family != "qwen25_vl" or tcfg.vision.image_size != cfg["expected_native_image_size"]:
        raise ValueError(f"{path}: vision family / image_size are {tcfg.vision.family} / {tcfg.vision.image_size}, "
                         f"expected qwen25_vl / {cfg['expected_native_image_size']}")
    if tower is None:
        tower, n_visual, tower_info = build_vision_tower(tcfg, device)
    images = first_per_image(ref["diag"])
    tokens, seen = extract_native_tokens(tower, images, ref["image_root"], tcfg.vision, cfg["feature_batch_size"], device)
    _require(tokens.shape[0] == len(images) == ref["subset"]["n_images"],
             f"{tokens.shape[0]} images extracted, the subset has {ref['subset']['n_images']}")
    _require(tokens.shape[1] == n_visual == cfg["expected_native_tokens"],
             f"{tokens.shape[1]} native tokens per image (tower says {n_visual}), expected {cfg['expected_native_tokens']}")
    rep = cosine_report(tokens, [s["label"] for s in seen])
    relpaths = "\n".join(sorted(s["image_relpath"] for s in seen))
    return {"config": {"path": path.as_posix(), "sha256": config_sha256(tcfg)}, "tower": tower_info,
            "image_size": tcfg.vision.image_size, "dtype": tcfg.vision.dtype, "n_images": int(tokens.shape[0]),
            "n_tokens_per_image": int(tokens.shape[1]), "token_dim": int(tokens.shape[2]), "cosine_report": rep,
            "within_image_token_cosine_mean": within_image_token_cosine_mean(tokens),
            "image_relpaths_sha256": hashlib.sha256(relpaths.encode()).hexdigest(),
            "counts": {"images": {"expected": ref["subset"]["n_images"], "actual": int(tokens.shape[0])}},
            "note": TOKEN_NOTE}


# ---------------------------------------------------------------- report

def build_report(cfg: dict, git: dict, ref: dict, runs: list[dict], native: list[dict], skipped: list[dict],
                 skipped_native: list[dict], cosine: dict) -> dict:
    corr = {"stitch": correlation_table(runs, cfg),
            "stitch_plus_native": correlation_table(runs + native, cfg) if native else None}
    return {"config": cfg, "git": git,
            "reference": {"config": ref["path"], "config_sha256": ref["config_sha256"],
                          "n_images": ref["n_images"], "swap_seed": ref["swap_seed"],
                          "records_sha256": ref["records_sha256"], "subset": ref["subset"]},
            "stitch_runs": runs, "native_runs": native, "correlations": corr, "native_cosine": cosine,
            "skipped_runs": skipped + skipped_native,
            "counts": {"runs_configured": len(cfg["runs"]), "runs_evaluated": len(runs), "runs_skipped": len(skipped),
                       "native_configured": len(cfg["native_runs"]), "native_merged": len(native),
                       "native_skipped": len(skipped_native)}}


def _f(v, fmt: str = ".3f") -> str:
    return "-" if v is None else format(v, fmt)


def report_markdown(rep: dict) -> str:
    ref, c = rep["reference"], rep["native_cosine"]
    lines = ["# Stitch label-free random swap (O11) and native post-merger cosine", "",
             f"- Code commit: `{(rep['git'] or {}).get('commit')}` (dirty: {(rep['git'] or {}).get('dirty')}); "
             f"reference config `{ref['config']}`.",
             f"- Subset: {ref['subset']['n_images']} images / {ref['subset']['n_samples']} samples "
             f"(`n_images` {ref['n_images']}, `swap_seed` {ref['swap_seed']}), sample-id SHA256 "
             f"`{ref['subset']['sample_ids_sha256']}`. The same subset as every run's own `diagnostics_arrays.npz`.",
             "- `random_label_free`: the model's own argmax letter / greedy caption scored on the true image and on a "
             "random partner image; no ground truth reaches the scorer. `different_label`: recorded ΔNLL of the "
             "reference answer with a same-category, different-label partner. Macro-F1: classify Macro-F1 of the run.",
             "", "## Part A: ΔNLL per run", "",
             "| Run | Source | Tokens | label-free ΔNLL | flip rate | different_label ΔNLL | Macro-F1 |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["stitch_runs"] + rep["native_runs"]:
        flip = (r.get("random_label_free") or {}).get("flip_rate")
        lines.append(f"| `{r['key']}` | {r['source']} | {r['n_visual_tokens'] if r['n_visual_tokens'] else '-'} | "
                     f"{_f(r['random_label_free_delta_nll'])} | {_f(flip)} | {_f(r['different_label_delta_nll'])} | "
                     f"{_f(r['macro_f1'])} |")
    lines += ["", "## Spearman rank correlation", "",
              "Average ranks for ties. p: two-sided permutation test of |rho| (exact for small n, else seeded Monte-Carlo).",
              ""]
    for scope, title in (("stitch", "Stitch runs only"), ("stitch_plus_native", "Stitch plus native runs")):
        tab = rep["correlations"][scope]
        if tab is None:
            lines += [f"### {title}", "", "No native swap results merged (`--native-swap-dir` not given or no usable file).", ""]
            continue
        lines += [f"### {title} (n = {tab['n_runs']})", "", "| Pair | n | rho | p | p method |", "| :--- | ---: | ---: | ---: | :--- |"]
        for name, p in tab["pairs"].items():
            perm = p["permutation"]
            lines.append(f"| {name} | {p['n']} | {_f(p['rho'])} | {_f(perm['p'] if perm else None, '.4f')} | "
                         f"{perm['method'] if perm else p['reason']} |")
        lines.append("")
    lines += ["## Part B: native Qwen2.5-VL post-merger cosine", "", f"**{TOKEN_NOTE}**", "",
              f"- Tower `{c['tower']['model_id']}` (commit `{c['tower']['commit']}`), {c['image_size']} px, dtype {c['dtype']}; {c['n_images']} images x "
              f"{c['n_tokens_per_image']} tokens x {c['token_dim']} dims; config `{c['config']['path']}`.", "",
              "| Metric | Native post-merger |", "| :--- | ---: |"]
    cr = c["cosine_report"]
    for name in ("pooled_cosine_mean", "pooled_cosine_centred_mean", "positionwise_cosine_mean",
                 "same_label_cosine_mean", "different_label_cosine_mean"):
        lines.append(f"| cross-image `{name}` | {_f(cr[name], '.4f')} |")
    lines += [f"| within-image token cosine mean | {_f(c['within_image_token_cosine_mean'], '.4f')} |", "",
              "Stitch runs, recorded in their own manifests (same subset, not recomputed):", "",
              "| Run | Tokens | DINOv2 pooled cosine | projected pooled cosine |", "| :--- | ---: | ---: | ---: |"]
    for r in rep["stitch_runs"]:
        rc = r["recorded_cosine"]
        lines.append(f"| `{r['key']}` | {r['n_visual_tokens']} | {_f(rc.get('vision'), '.4f')} | "
                     f"{_f(rc.get('projected'), '.4f')} |")
    lines += ["", "## Provenance", ""]
    for r in rep["stitch_runs"]:
        lines.append(f"- `{r['key']}`: run `{r['run_name']}`, manifest SHA256 `{r['manifest_sha256']}`, projector "
                     f"`{r['projector_sha256']}`, lora `{r['lora_sha256']}`, run commit "
                     f"`{(r['run_git'] or {}).get('commit')}`, config `{r['config_sha256']}`.")
    for r in rep["native_runs"]:
        lines.append(f"- `{r['key']}`: run `{r['run_name']}`, manifest SHA256 `{r['manifest_sha256']}`, lora "
                     f"`{r['lora_sha256']}`, swap file `{r['swap_json']}` (`{r['swap_json_sha256']}`).")
    lines += ["", "## Deviations from spec", ""]
    lines += [f"- {s['kind']} `{s['key']}` ({'required' if s['required'] else 'optional'}) skipped: {s['reason']}"
              for s in rep["skipped_runs"]]
    if not rep["skipped_runs"]:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir: Path) -> None:
    paths = [out_dir / f"{REPORT_NAME}.json", out_dir / f"{REPORT_NAME}.md"]
    for p in paths:
        if p.exists():
            raise FileExistsError(f"{p} already exists")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths[0].write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    paths[1].write_text(report_markdown(rep), encoding="utf-8")


# ---------------------------------------------------------------- orchestration

def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_analysis(cfg: dict, data_dir, device: str, native_swap_dir=None, repo_root: Path = REPO_ROOT) -> dict:
    """Both parts for one configuration (needs the cached dataset, the finished run folders and the HF weights)."""
    ref = reference_subset(cfg, data_dir, repo_root)
    runs, skipped = [], []
    for entry in cfg["runs"]:
        try:
            prep = prepare_run(entry, cfg["results_root"], ref)
            runs.append(evaluate_run(prep, ref, device))
        except RunSkip as exc:
            skipped.append({"kind": "run", "key": entry["key"], "required": entry["required"], "reason": str(exc)})
        free_memory()
    native, skipped_native = [], []
    if native_swap_dir is not None:
        for entry in cfg["native_runs"]:
            try:
                native.append(native_row(entry, native_swap_dir, ref))
            except RunSkip as exc:
                skipped_native.append({"kind": "native run", "key": entry["key"], "required": False,
                                       "reason": str(exc)})
    cosine = native_cosine(ref, cfg, device, repo_root)
    return build_report(cfg, git_info(repo_root), ref, runs, native, skipped, skipped_native, cosine)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stitch label-free random swap (O11) and native post-merger cosine.")
    ap.add_argument("--data-dir", required=True, help="dataset cache root of the experiments (read-only, no download)")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--results-root")
    ap.add_argument("--out-dir")
    ap.add_argument("--native-swap-dir", help="folder with native_swap_zero.json / native_swap_lora_e5.json (optional)")
    ap.add_argument("--config-json", type=Path, help="JSON whose top-level keys replace DEFAULT_CONFIG's")
    args = ap.parse_args(argv)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config_json:
        cfg.update(json.loads(args.config_json.read_text(encoding="utf-8")))
    if args.results_root:
        cfg["results_root"] = args.results_root
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    out_dir = Path(cfg["out_dir"])
    for ext in ("json", "md"):  # fail before any GPU time is spent
        if (out_dir / f"{REPORT_NAME}.{ext}").exists():
            raise FileExistsError(f"{out_dir / f'{REPORT_NAME}.{ext}'} already exists")
    rep = run_analysis(cfg, args.data_dir, args.device, args.native_swap_dir)
    write_report(rep, out_dir)
    print(json.dumps({"counts": rep["counts"], "skipped_runs": [(s["key"], s["reason"]) for s in rep["skipped_runs"]]},
                     indent=1, ensure_ascii=False))
    print(f"wrote {out_dir.as_posix()}/{REPORT_NAME}.json and .md")
    return 1 if any(s["required"] for s in rep["skipped_runs"]) else 0


if __name__ == "__main__":
    sys.exit(main())
