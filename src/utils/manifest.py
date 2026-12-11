"""Run self-accounting (``run_manifest.json``).

A manifest records what a run actually used and processed: the full config, model ids and
revisions, git commit, artifact SHA256s (incl. ``lora.pt`` of an LLM-LoRA run), the freeze audit of the
frozen backbones, expected vs. actual sample counts and every deviation from the original config. A Wave 6
run (``split.holdout_defects``) must also carry its held-out split record, the two unseen-defect artifacts and
``val_classify_logprobs.jsonl`` (the data of its temperature fit); a few-shot run (``train_k_shot``) must show exactly
its k-shot images of the held-out types in train and none in val. A native VLM run with ``native_vlm.lora`` (Wave 7)
must carry ``lora.pt``, ``train_steps.jsonl``, ``val_classify_logprobs.jsonl`` (when classify is a task), a passed
freeze audit over the vision tower and the base LLM, and a LoRA record showing that training moved the LoRA matrices.
Count mismatches raise immediately instead of being written down as a warning.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 1
REQUIRED_FIELDS = ("manifest_version", "run_name", "run_kind", "status", "error", "config", "config_sha256", "git",
                   "environment", "overlays", "data", "models", "counts", "artifacts", "freeze_audit", "metrics",
                   "diagnostics", "deviations", "started_at", "finished_at")


def sha256_bytes(data: bytes) -> str:
    """Hex SHA256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Hex SHA256 of a file, read in 1 MiB chunks (works for the 1.66 GB archive)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def now_iso() -> str:
    """UTC timestamp, second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_info(repo_root: str | Path) -> dict:
    """Commit hash and dirty flag of ``repo_root``; reads ``bundle_manifest.json`` in unpacked Colab bundles."""
    root_path = Path(repo_root)
    bundle = root_path / "bundle_manifest.json"
    if not (root_path / ".git").exists() and bundle.is_file():
        bm = json.loads(bundle.read_text(encoding="utf-8"))
        return {"commit": bm["git_commit"], "dirty": bool(bm["git_dirty"]), "source": "bundle_manifest"}
    root = str(repo_root)
    commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True)
    if commit.returncode != 0:
        raise RuntimeError(f"git rev-parse failed in {root}: {commit.stderr.strip()}")
    status = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True,
                            check=True)
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip()), "source": "git"}


def environment_info() -> dict:
    """Python / torch / transformers versions and the GPU name, as actually used by this run."""
    import torch

    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:  # the linear-probe-only path does not need transformers
        info["transformers"] = None
    return info


class RunManifest:
    """Accumulates run facts and writes them as JSON."""

    def __init__(self, run_name: str, run_kind: str, config: dict, config_sha256: str, git: dict):
        self.data: dict[str, Any] = {
            "manifest_version": MANIFEST_VERSION, "run_name": run_name, "run_kind": run_kind, "status": "running",
            "error": None, "config": config, "config_sha256": config_sha256, "git": git,
            "environment": environment_info(), "overlays": [], "data": {}, "models": {}, "counts": {}, "artifacts": {},
            "freeze_audit": {}, "metrics": {}, "diagnostics": {}, "deviations": [], "started_at": now_iso(),
            "finished_at": None,
        }

    def record_count(self, name: str, expected: int, actual: int) -> None:
        """Store a sample count and fail the run if the two numbers differ."""
        self.data["counts"][name] = {"expected": int(expected), "actual": int(actual)}
        if int(expected) != int(actual):
            raise AssertionError(f"sample count mismatch for '{name}': expected {expected}, got {actual}")

    def add_artifact(self, name: str, path: str | Path, run_dir: str | Path) -> str:
        """Record a file (path relative to the run folder, SHA256, size); returns the digest."""
        digest = sha256_file(path)
        rel = Path(path).resolve().relative_to(Path(run_dir).resolve()).as_posix()
        self.data["artifacts"][name] = {"path": rel, "sha256": digest, "bytes": Path(path).stat().st_size}
        return digest

    def add_deviation(self, text: str) -> None:
        self.data["deviations"].append(text)

    def set(self, key: str, value: Any) -> None:
        """Set one top-level field; unknown field names raise (no typo creates a new key)."""
        if key not in self.data:
            raise KeyError(f"unknown manifest field '{key}'")
        self.data[key] = value

    def finish(self, status: str) -> None:
        self.data["status"] = status
        self.data["finished_at"] = now_iso()

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")


def verify_manifest(manifest: dict, run_dir: str | Path) -> list[str]:
    """Re-check a finished manifest against the files next to it. Returns a list of problems."""
    problems = []
    missing = [f for f in REQUIRED_FIELDS if f not in manifest]
    if missing:
        return [f"missing fields {missing}"]
    if manifest["status"] != "completed":
        problems.append(f"status is {manifest['status']!r}")
    for name, c in manifest["counts"].items():
        if c["expected"] != c["actual"]:
            problems.append(f"count '{name}': expected {c['expected']} != actual {c['actual']}")
    for name, art in manifest["artifacts"].items():
        path = Path(run_dir) / art["path"]
        if not path.exists():
            problems.append(f"artifact '{name}' missing at {path}")
        elif sha256_file(path) != art["sha256"]:
            problems.append(f"artifact '{name}' SHA256 mismatch")
    audit = manifest["freeze_audit"]
    if manifest["run_kind"] == "stitch":
        parts = audit.get("parts", []) if audit else []
        if not audit or not audit.get("passed"):
            problems.append("freeze audit missing or failed")
        elif not {"vision", "llm"} <= set(parts):
            problems.append(f"freeze audit covers {parts}, not the vision tower and the LLM")
        else:  # every frozen part: DINOv2, the SigLIP / CLIP tower of a dual-encoder run, the LLM
            differ = [p for p in parts if audit.get(f"{p}_sha256_before") is None
                      or audit.get(f"{p}_sha256_before") != audit.get(f"{p}_sha256_after")]
            if differ:
                problems.append(f"freeze audit digests differ before/after training: {differ}")
        if "align" in manifest["config"]:  # two-stage run: the audit must span both stages
            if not audit or audit.get("scope") != "stage1_start_to_stage2_end":
                problems.append("two-stage run without a freeze audit from Stage 1 start to Stage 2 end")
            elif not (audit["stage1"].get("passed") and audit["stage2"].get("passed")):
                problems.append("two-stage run with a failed per-stage freeze audit")
            missing_art = [a for a in ("stage1_steps", "stage1_projector", "stage1_cls_head")
                           if a not in manifest["artifacts"]]
            if missing_art:
                problems.append(f"two-stage run without Stage 1 artifacts {missing_art}")
        if "lora" in manifest["config"].get("llm", {}):  # LLM-LoRA run: weights file and LoRA audit record
            if "lora" not in manifest["artifacts"]:
                problems.append("LLM-LoRA run without the 'lora' artifact (lora.pt)")
            rec = audit.get("lora") if audit else None
            if not rec or not rec.get("excluded_from_frozen_digests") or not rec.get("n_tensors"):
                problems.append("LLM-LoRA run without a freeze_audit.lora record")
            elif "align" in manifest["config"] and rec.get("stage1_unchanged") is not True:
                problems.append("two-stage LLM-LoRA run without proof that Stage 1 left LoRA unchanged")
    if manifest["run_kind"] == "native_vlm" and "lora" in manifest["config"].get("native_vlm", {}):
        problems += _native_lora_problems(manifest)
    if manifest["config"].get("split", {}).get("holdout_defects"):  # Wave 6 unseen-defect run
        missing_art = [a for a in ("unseen_report", "unseen_predictions", "val_classify_logprobs")
                       if a not in manifest["artifacts"]]
        if missing_art:
            problems.append(f"held-out defect run without the artifacts {missing_art}")
        holdout = manifest["data"].get("holdout") or {}
        counts = holdout.get("counts", {})
        if holdout.get("train_k_shot") is None:  # zero-shot: no held-out image in train or val
            leaked = [k for k in ("train_unseen", "val_unseen") if counts.get(k, {}).get("actual") != 0]
        else:  # few-shot: train holds exactly the drawn k-shot images, val none
            leaked = [k for k in ("train_unseen", "val_unseen")
                      if k not in counts or counts[k]["actual"] != counts[k]["expected"]]
            if counts.get("val_unseen", {}).get("expected") != 0:
                leaked.append("val_unseen")
        if not counts or leaked:
            problems.append(f"held-out defect images not proven absent from train/val: {leaked or 'no record'}")
    return problems


def _native_lora_problems(manifest: dict) -> list[str]:
    """Wave 7 native VLM + LoRA: artifacts, the freeze audit of every base tensor and the LoRA record."""
    problems = []
    wanted = ["lora", "train_steps", "predictions"]
    if "classify" in manifest["config"]["data"]["tasks"]:
        wanted.append("val_classify_logprobs")
    missing_art = [a for a in wanted if a not in manifest["artifacts"]]
    if missing_art:
        problems.append(f"native VLM LoRA run without the artifacts {missing_art}")
    audit = manifest["freeze_audit"] or {}
    parts = audit.get("parts", [])
    if not audit.get("passed"):
        problems.append("freeze audit missing or failed")
    elif not {"vision", "llm"} <= set(parts):
        problems.append(f"freeze audit covers {parts}, not the vision tower and the base LLM")
    else:
        differ = [p for p in parts if audit.get(f"{p}_sha256_before") is None
                  or audit.get(f"{p}_sha256_before") != audit.get(f"{p}_sha256_after")]
        if differ:
            problems.append(f"freeze audit digests differ before/after training: {differ}")
    rec = audit.get("lora") or {}
    if audit.get("trainable") != "lora_only" or not rec.get("excluded_from_frozen_digests") or not rec.get("n_tensors"):
        problems.append("native VLM LoRA run without a freeze_audit.lora record")
    elif not rec.get("n_changed_in_training"):
        problems.append("native VLM LoRA run whose LoRA matrices never changed in training")
    return problems
