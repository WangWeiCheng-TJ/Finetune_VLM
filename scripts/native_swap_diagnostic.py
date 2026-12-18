"""Open Item O11: image-swap sensitivity of a finished native Qwen2.5-VL run (zero-shot or with ``lora.pt``).

    python scripts/native_swap_diagnostic.py --run-dir results/<session>/baseline_native_vlm_lora
        --data-dir <dataset cache root> --device cuda --out results/<session>/native_swap_diagnostic.json
        [--reference-config configs/stitch_dinov2_resampler_2stage_lora.yaml]
        [--modes different_label random_label_free] [--compare-stitch-run results/<session>/<stitch run>]
        [--local-mirror DIR | --hf-cache-dir DIR]

The run folder is only read. It must hold a ``completed`` ``run_manifest.json`` that passes ``verify_manifest``
(every artifact, ``lora.pt`` included, re-hashed against its SHA256). The model is rebuilt from the manifest's own
config: the pretrained VLM (its commit must equal the manifest's), then the LoRA branches loaded from ``lora.pt``
with the manifest's SHA256 as the expected digest.

The sample subset and the partner draws are those of the stitch runs, by calling the same functions: eval samples
exactly as ``pipeline.run_native`` builds them, ``diagnostics.diagnose_sample_subset(n_images, swap_seed)`` on them
and ``diagnostics.swap_partner_map`` for the partners. ``n_images`` and ``swap_seed`` are read from the
``diagnostics`` section of ``--reference-config`` (a stitch config), not written here. ``--compare-stitch-run``
asserts that the subset equals the ``swap_sample_id`` array of that run's ``diagnostics_arrays.npz``.

Modes (``--modes``)
- ``different_label`` / ``normal`` / ``random``: ``diagnostics.image_swap_reports`` unchanged, scored against the
  reference answers (ΔNLL of the reference answer, letter flip rate, letter accuracy on the true / swapped image).
- ``random_label_free``: ``diagnostics.label_free_swap_report``. No ground truth is read: the model's own argmax
  letter (letter tasks) or greedy caption is scored on the true image and on a random partner image. ``zero`` is
  not offered because the native VLM has no visual override.

The output JSON carries the swap reports, the thresholds' reading of them (``diagnostics.verdict``), and the run's
own accounting: manifest / config / ``lora.pt`` SHA256, model commit, git commit, reference config and its hash,
the subset fingerprint, and expected vs. actual counts (a mismatch raises). The output file must not exist yet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import config_sha256, load_config, validate_config  # noqa: E402
from src.data.defect_dataset import build_task_samples, label_space  # noqa: E402
from src.engine.diagnostics import (LABEL_FREE_MODE, diagnose_sample_subset, image_swap_reports,  # noqa: E402
                                    label_free_swap_report, verdict)
from src.utils.manifest import git_info, sha256_file, verify_manifest  # noqa: E402

DEFAULT_REFERENCE_CONFIG = "configs/stitch_dinov2_resampler_2stage_lora.yaml"
LABELLED_MODES = ("different_label", "normal", "random")
MODES = LABELLED_MODES + (LABEL_FREE_MODE,)
DEFAULT_MODES = ("different_label", LABEL_FREE_MODE)


# ---------------------------------------------------------------- run folder checks

def load_verified_manifest(run_dir) -> dict:
    """The run's manifest, only when it is a completed native VLM run with no ``verify_manifest`` problem."""
    path = Path(run_dir) / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise ValueError(f"{run_dir} does not verify: {problems}")
    if manifest["run_kind"] != "native_vlm":
        raise ValueError(f"{run_dir} is a {manifest['run_kind']!r} run, this script handles native_vlm runs only")
    return manifest


def lora_checkpoint(manifest: dict, run_dir) -> tuple[Path, str] | None:
    """(``lora.pt`` path, SHA256 recorded in the manifest) for a LoRA run, None for a zero-shot run.

    A config with ``native_vlm.lora`` must list the ``lora`` artifact, and a zero-shot config must not."""
    has_cfg = "lora" in manifest["config"]["native_vlm"]
    art = manifest["artifacts"].get("lora")
    if has_cfg != (art is not None):
        raise ValueError(f"native_vlm.lora in config: {has_cfg}, 'lora' artifact in manifest: {art is not None}")
    if art is None:
        return None
    path = Path(run_dir) / art["path"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    return path, art["sha256"]


def check_lora_meta(meta: dict, manifest: dict) -> None:
    """The checkpoint's own meta must name this run's config (hash) and the native LoRA kind."""
    if meta.get("kind") != "native_vlm_lora":
        raise ValueError(f"lora.pt kind is {meta.get('kind')!r}, expected 'native_vlm_lora'")
    if meta.get("config_sha256") != manifest["config_sha256"]:
        raise ValueError(f"lora.pt was trained under config {meta.get('config_sha256')}, "
                         f"the manifest says {manifest['config_sha256']}")


def check_model_commit(info: dict, manifest: dict) -> None:
    """The loaded pretrained VLM must be the commit the run recorded (when the run recorded one)."""
    recorded = manifest["models"]["native_vlm"].get("commit")
    if recorded is not None and info["commit"] != recorded:
        raise ValueError(f"model commit {info['commit']} != the run's {recorded}")


# ---------------------------------------------------------------- samples and subset

def eval_samples_of(cfg, records: list[dict]) -> list[dict]:
    """The eval split's task samples, built as ``pipeline.run_native`` does (same split, label space, seed)."""
    from src.engine.pipeline import split_with_holdout

    splits, _ = split_with_holdout(cfg, records)
    return build_task_samples(splits[cfg.eval.split], list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt,
                              label_space(records), cfg.split.seed)


def check_eval_counts(manifest: dict, samples: list[dict]) -> dict[str, dict]:
    """Per task, the rebuilt eval sample count must equal the manifest's ``eval_<task>`` count; raises otherwise.
    Returns ``{task: {"expected", "actual"}}``."""
    actual: dict[str, int] = {}
    for s in samples:
        actual[s["task"]] = actual.get(s["task"], 0) + 1
    expected = {k[len("eval_"):]: c["actual"] for k, c in manifest["counts"].items() if k.startswith("eval_")}
    if expected != actual:
        raise AssertionError(f"rebuilt eval samples per task {actual} != the run's manifest counts {expected}")
    return {t: {"expected": expected[t], "actual": actual[t]} for t in sorted(expected)}


def reference_settings(path) -> dict:
    """``n_images`` / ``swap_seed`` / thresholds of the ``diagnostics`` section of a stitch config, with its hash."""
    cfg = load_config(path)
    d = cfg.diagnostics
    return {"path": str(path), "config_sha256": config_sha256(cfg), "n_images": d.n_images, "swap_seed": d.swap_seed,
            "thresholds": d.thresholds}


def subset_fingerprint(diag: list[dict]) -> dict:
    """Image / sample counts and the SHA256 of the sorted sample ids, to compare subsets across runs."""
    ids = sorted(s["sample_id"] for s in diag)
    return {"n_images": len({s["image_relpath"] for s in diag}), "n_samples": len(diag),
            "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()}


def assert_same_subset(diag: list[dict], stitch_run_dir) -> int:
    """The subset must have exactly the ``swap_sample_id`` set of a stitch run's ``diagnostics_arrays.npz``;
    returns its size."""
    with np.load(Path(stitch_run_dir) / "diagnostics_arrays.npz") as z:
        theirs = set(z["swap_sample_id"].tolist())
    ours = {s["sample_id"] for s in diag}
    if ours != theirs:
        raise AssertionError(f"subset differs from {stitch_run_dir}: {len(ours - theirs)} only here, "
                             f"{len(theirs - ours)} only there")
    return len(ours)


# ---------------------------------------------------------------- the diagnostic itself

def compute_swap_diagnostic(scorer, eval_samples: list[dict], pool: list[dict], n_images: int, seed: int,
                            modes: list[str], thresholds=None) -> dict:
    """Subset + swap reports for ``modes``; ``scorer`` is any object with the ``image_swap_reports`` interface
    (plus ``generate`` for ``random_label_free``). Raises when the subset size contradicts ``n_images``."""
    unknown = sorted(set(modes) - set(MODES))
    if unknown or not modes:
        raise ValueError(f"modes must be a non-empty subset of {MODES}, got {list(modes)}")
    # a held-out image's classify sample has no reference answer, as in pipeline.run_stitch
    candidates = [s for s in eval_samples if s["answer"] is not None]
    diag = diagnose_sample_subset(candidates, n_images, seed)
    n_expected = min(n_images, len({s["image_relpath"] for s in candidates}))
    n_actual = len({s["image_relpath"] for s in diag})
    if n_expected != n_actual:
        raise AssertionError(f"subset has {n_actual} images, expected {n_expected}")
    labelled = [m for m in modes if m in LABELLED_MODES]
    reports, deltas = image_swap_reports(scorer, diag, labelled, seed, pool) if labelled else ({}, {})
    if LABEL_FREE_MODE in modes:
        reports[LABEL_FREE_MODE], deltas[LABEL_FREE_MODE] = label_free_swap_report(scorer, diag, seed, pool)
    for mode, report in reports.items():
        if report["n_samples"] != len(diag) or len(deltas[mode]) != len(diag):
            raise AssertionError(f"mode {mode} scored {report['n_samples']} samples, the subset has {len(diag)}")
    out = {"subset": {**subset_fingerprint(diag), "expected_images": n_expected}, "swap": reports,
           "diag": diag, "deltas": deltas}
    if thresholds is not None and "different_label" in reports:
        out["verdict"] = verdict({"swap": {"different_label": reports["different_label"]}}, thresholds)
    return out


# ---------------------------------------------------------------- model, data, main

def load_run_model(cfg, manifest: dict, run_dir, device: str):
    """Pretrained VLM (+ the run's LoRA from ``lora.pt``, SHA256-checked) in eval mode, its processor and a record
    of what was loaded."""
    from src.engine.evaluator import load_native_vlm
    from src.engine.native_trainer import native_parts, set_lora_dropout
    from src.models.lora import inject_lora, load_lora

    model, processor, info = load_native_vlm(cfg, device)
    check_model_commit(info, manifest)
    record = {"native_vlm": info, "lora_sha256": None}
    ckpt = lora_checkpoint(manifest, run_dir)
    if ckpt is not None:
        path, sha = ckpt
        lo = cfg.native_vlm.lora
        inject_lora(native_parts(model)["llm"], list(lo.target_modules), lo.rank, lo.alpha, lo.dropout)
        meta = load_lora(model, path, sha)
        check_lora_meta(meta, manifest)
        record["lora_sha256"] = sha
    set_lora_dropout(model, False)
    return model, processor, record


def main(argv: list[str] | None = None) -> None:
    from src.data.download_mmad import dataset_dir, hf_fetcher, prepare_dataset
    from src.engine.evaluator import NativeVLMScorer
    from src.engine.pipeline import local_mirror_fetcher

    ap = argparse.ArgumentParser(description="Image-swap diagnostic of a finished native VLM run (O11).")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True, help="dataset cache root (as for the pipeline)")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--out", required=True, help="new JSON file")
    ap.add_argument("--reference-config", default=DEFAULT_REFERENCE_CONFIG,
                    help="stitch config whose diagnostics section gives n_images, swap_seed and thresholds")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(DEFAULT_MODES))
    ap.add_argument("--compare-stitch-run", default=None, help="stitch run folder whose subset must be identical")
    ap.add_argument("--hf-cache-dir", default=None)
    ap.add_argument("--local-mirror", default=None, help="folder mirroring the HF dataset files (skips download)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    arrays = out.with_suffix(".npz")
    for path in (out, arrays):
        if path.exists():
            raise FileExistsError(f"{path} already exists")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")

    run_dir = Path(args.run_dir)
    manifest = load_verified_manifest(run_dir)
    cfg = validate_config(manifest["config"])
    if config_sha256(cfg) != manifest["config_sha256"]:
        raise AssertionError("the manifest's config does not hash to its config_sha256")
    ref = reference_settings(REPO_ROOT / args.reference_config)  # an absolute path replaces REPO_ROOT in "/"

    fetch = (local_mirror_fetcher(args.local_mirror) if args.local_mirror
             else hf_fetcher(cfg.data.hf_repo_id, cfg.data.hf_revision, args.hf_cache_dir))
    records, data_manifest = prepare_dataset(cfg, args.data_dir, fetch)
    if len(records) != manifest["counts"]["records"]["actual"]:
        raise AssertionError(f"{len(records)} records, the run had {manifest['counts']['records']['actual']}")
    if data_manifest["records_sha256"] != manifest["data"]["data_manifest"]["records_sha256"]:
        raise AssertionError("the dataset cache is not the run's dataset (records_sha256 differs)")
    samples = eval_samples_of(cfg, records)
    counts = check_eval_counts(manifest, samples)

    model, processor, loaded = load_run_model(cfg, manifest, run_dir, args.device)
    scorer = NativeVLMScorer(model, processor, dataset_dir(cfg, args.data_dir), cfg.prompt.system, cfg.eval)
    result = compute_swap_diagnostic(scorer, samples, records, ref["n_images"], ref["swap_seed"], args.modes,
                                     ref["thresholds"])
    stitch_check = None
    if args.compare_stitch_run:
        stitch_check = {"run_dir": str(args.compare_stitch_run),
                        "n_identical_samples": assert_same_subset(result["diag"], args.compare_stitch_run)}

    record = {
        "run": {"name": manifest["run_name"], "dir": str(run_dir), "mode": "lora" if loaded["lora_sha256"] else "zero_shot",
                "manifest_sha256": sha256_file(run_dir / "run_manifest.json"),
                "config_sha256": manifest["config_sha256"], "lora_sha256": loaded["lora_sha256"],
                "models": loaded["native_vlm"], "records_sha256": data_manifest["records_sha256"]},
        "git": git_info(REPO_ROOT),
        "reference": {k: v for k, v in ref.items() if k != "thresholds"},
        "thresholds": ref["thresholds"].to_dict(),
        "subset": result["subset"], "eval_counts": counts, "compare_stitch_run": stitch_check,
        "swap": result["swap"], "verdict": result.get("verdict"),
        "deviations": [],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(arrays, sample_id=np.asarray([s["sample_id"] for s in result["diag"]]),
             **{f"delta_{mode}": v for mode, v in result["deltas"].items()})
    print(json.dumps({"run": manifest["run_name"], "swap": {m: {k: r.get(k) for k in ("delta_nll_mean", "flip_rate")}
                                                            for m, r in result["swap"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
