"""Colab GPU runner: verify the unpacked bundle, then run each config as its own subprocess.

    python colab/colab_runner.py --code-dir /content/finetune_vlm \
        --drive-root /content/drive/MyDrive/finetune_vlm --device cuda \
        --configs configs/baseline_dinov2_linear_probe.yaml configs/stitch_dinov2_mlp_qwen.yaml ... \
        [--overlay configs/overlays/quick_subset.yaml] [--overlay configs/overlays/bf16.yaml] [--toy]

Layout on Drive::

    <drive-root>/data/                      shared dataset cache (download once, SHA256-checked on reuse)
    <drive-root>/runs/<session>/<run_name>/ run_manifest.json, projector.pt (a few MB), predictions.jsonl, ...
    <drive-root>/runs/<session>/colab_session.json, session_summary.md, logs/
    <drive-root>/runs/<session>.zip         the whole session folder in one file (for pull_from_colab.py)

One subprocess per run frees GPU memory between runs. A run that fails is recorded as ``skipped``
with the tail of its log as the reason, and the next config still runs (the unit skipped is always
a whole run). The exit code is 1 if any run was skipped.

``--toy`` is the preflight: it writes the synthetic MMAD fixture into the session folder, serves it
as the local mirror and appends ``configs/overlays/toy_tiny.yaml`` (tiny random models, CPU-sized),
so the bundle, the subprocess wiring and the manifests are checked in about a minute before any
model or dataset download. A Wave 6 config (``split.holdout_defects``) also gets
``configs/overlays/toy_unseen.yaml`` (the fixture has only 2 defect types per category), or
``configs/overlays/toy_unseen_explicit.yaml`` when it names its held-out types (``mode: explicit``, whose labels
the fixture does not have).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_TAIL_CHARS = 3000
TOY_OVERLAY = "configs/overlays/toy_tiny.yaml"
TOY_UNSEEN_OVERLAY = "configs/overlays/toy_unseen.yaml"
TOY_UNSEEN_EXPLICIT_OVERLAY = "configs/overlays/toy_unseen_explicit.yaml"
WAVE13_CONFIGS = (
    "configs/stitch_dinov2_resampler_2stage_vl3b.yaml",
    "configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml",
    "configs/stitch_dinov2_resampler_hires518_2stage_lora_vl3b.yaml",
    "configs/baseline_qwen25_vl_linear_probe.yaml",
)
WAVE14_CONFIGS = (
    "configs/stitch_dinov2_mlp_vl3b.yaml",
    "configs/stitch_dinov2_resampler_vl3b.yaml",
    "configs/stitch_dinov2_resampler_lora_vl3b.yaml",
    "configs/stitch_dinov2_pixelshuffle_2stage_lora_vl3b.yaml",
    "configs/unseen_dinov2_resampler_hires518_2stage_vl3b.yaml",
    "configs/unseen_dinov2_resampler_hires518_2stage_lora_vl3b.yaml",
    "configs/unseen_logical_dinov2_resampler_hires518_2stage_lora_vl3b.yaml",
    "configs/fewshot3_dinov2_resampler_hires518_2stage_lora_vl3b.yaml",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _append_event(session_dir: Path, event: str, **fields) -> None:
    rec = {"timestamp": _now_iso(), "event": event, **fields}
    with open(session_dir / "session_events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def overlays_for(code_dir: Path, cfg_rel: str, overlays: list[str], toy: bool) -> list[str]:
    """Overlays of one config: the session overlays, plus ``toy_unseen.yaml`` (``toy_unseen_explicit.yaml`` for
    ``mode: explicit``) for a held-out-defect config in ``--toy`` mode (other configs have no
    ``split.holdout_defects`` field for it to set)."""
    import yaml

    if not toy:
        return list(overlays)
    raw = yaml.safe_load((code_dir / cfg_rel).read_text(encoding="utf-8"))
    held_out = isinstance(raw, dict) and (raw.get("split") or {}).get("holdout_defects")
    if not held_out:
        return list(overlays)
    return list(overlays) + [TOY_UNSEEN_EXPLICIT_OVERLAY if held_out["mode"] == "explicit" else TOY_UNSEEN_OVERLAY]


def verify_bundle(code_dir: Path) -> dict:
    """Every file listed in ``bundle_manifest.json`` must exist with the recorded SHA256."""
    manifest = json.loads((code_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    bad = [rel for rel, digest in manifest["files"].items()
           if not (code_dir / rel).exists() or sha256_file(code_dir / rel) != digest]
    if bad:
        raise SystemExit(f"bundle verification failed for {len(bad)} file(s): {bad[:5]}")
    return manifest


def run_one(cmd: list[str], cwd: Path, log_path: Path) -> int:
    """Stream the subprocess output to the console and to ``log_path`` (flushed per line); return exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log, subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace") as proc:  # the context manager closes the pipe and reaps the child
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        return proc.wait()


def zip_session(session_dir: Path) -> Path:
    """``<runs>/<session>.zip`` holding the session folder (relative paths start with the session name)."""
    archive = shutil.make_archive(str(session_dir), "zip", root_dir=session_dir.parent, base_dir=session_dir.name)
    return Path(archive)


def _try_load_completed(run_dir: Path, expected_cfg_sha: str, verify_manifest_fn,
                        expected_commit: str | None = None) -> dict | None:
    """Return the verified manifest if ``run_dir`` already holds a valid completed run for the same config (and, when
    ``expected_commit`` is given, the same code commit: Wave 12 / audit P8, so one session never mixes commits)."""
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        return None
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if m.get("status") != "completed" or m.get("config_sha256") != expected_cfg_sha:
        return None
    if expected_commit is not None and (m.get("git") or {}).get("commit") != expected_commit:
        return None  # same config, different code: rerun (the old folder is archived) instead of reusing it
    if verify_manifest_fn(m, run_dir):
        return None
    return m


def _archive_incomplete(session_dir: Path, run_dir: Path) -> Path:
    """Move an incomplete or failed run folder aside so a resumed retry starts clean without losing logs."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    dst_root = session_dir / "aborted"
    dst_root.mkdir(parents=True, exist_ok=True)
    dst = dst_root / f"{run_dir.name}_{stamp}"
    n = 1
    while dst.exists():
        dst = dst_root / f"{run_dir.name}_{stamp}_{n}"
        n += 1
    shutil.move(str(run_dir), str(dst))
    return dst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run experiment configs on a Colab GPU.")
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--configs", nargs="+", required=True, help="paths relative to --code-dir")
    ap.add_argument("--overlay", action="append", default=[], help="overlay relative to --code-dir (repeatable)")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--session", default=None, help="session folder name (default: UTC timestamp)")
    ap.add_argument("--resume", action="store_true",
                    help="reuse an existing --session folder, skipping verified completed runs")
    ap.add_argument("--data-dir", default=None, help="dataset cache root (default: <drive-root>/data)")
    ap.add_argument("--hf-cache-dir", default=None)
    ap.add_argument("--local-mirror", default=None)
    ap.add_argument("--toy", action="store_true", help="offline preflight on the synthetic fixture")
    args = ap.parse_args(argv)

    code_dir, drive_root = Path(args.code_dir).resolve(), Path(args.drive_root)
    bundle = verify_bundle(code_dir)
    if args.resume and not args.session:
        raise SystemExit("--resume requires --session")
    session = args.session or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    session_dir = drive_root / "runs" / session
    session_dir.mkdir(parents=True, exist_ok=args.resume)
    sys.path.insert(0, str(code_dir))
    from src.config import ConfigError, config_sha256, load_config_with_overlays
    from src.utils.manifest import verify_manifest
    from src.utils.report import summarize

    overlays, data_dir, mirror = list(args.overlay), args.data_dir or str(drive_root / "data"), args.local_mirror
    if args.toy:
        from src.data.toy_mmad import make_toy_mmad

        mirror = str(make_toy_mmad(session_dir / "toy_mirror")["annotation"].parent)
        overlays.append(TOY_OVERLAY)
        data_dir = args.data_dir or str(session_dir / "toy_data")  # keep toy data out of the shared cache

    runs, manifests, problems = [], {}, {}

    def flush_session(finished: bool = False) -> dict:
        summary = {"session": session, "bundle_git_commit": bundle["git_commit"],
                   "bundle_git_dirty": bundle["git_dirty"], "device": args.device, "configs": args.configs,
                   "overlays": overlays, "toy": args.toy, "resumed": args.resume, "in_progress": not finished,
                   "runs": runs, "updated_at": _now_iso(),
                   "finished_at": _now_iso() if finished else None}
        _atomic_write_text(session_dir / "colab_session.json", json.dumps(summary, indent=2, ensure_ascii=False))
        _atomic_write_text(session_dir / "session_summary.md", summarize(summary, manifests, problems))
        return summary

    _append_event(session_dir, "session_start", session=session, resume=args.resume, device=args.device,
                  configs=args.configs, overlays=overlays, git_commit=bundle["git_commit"])
    flush_session(finished=False)

    for cfg_rel in args.configs:
        entry = {"config": cfg_rel, "run_name": None, "status": None, "returncode": None, "reason": None,
                 "seconds": None, "resumed": False}
        cfg_overlays = overlays_for(code_dir, cfg_rel, overlays, args.toy)
        try:
            cfg, _ = load_config_with_overlays(code_dir / cfg_rel, [code_dir / o for o in cfg_overlays])
        except (ConfigError, FileNotFoundError) as exc:  # invalid config: the whole run is skipped, reason kept
            entry.update(status="skipped", reason=f"config error: {exc}")
            runs.append(entry)
            _append_event(session_dir, "run_skipped", config=cfg_rel, reason=entry["reason"])
            flush_session(finished=False)
            print(f"[skip] {cfg_rel}: {exc}", flush=True)
            continue
        entry["run_name"] = cfg.run.name
        run_dir = session_dir / cfg.run.name
        if args.resume and run_dir.exists():
            existing = _try_load_completed(run_dir, config_sha256(cfg), verify_manifest, bundle["git_commit"])
            if existing is not None:
                manifests[cfg.run.name] = existing
                entry.update(status="completed", returncode=0, seconds=0.0, resumed=True)
                runs.append(entry)
                _append_event(session_dir, "run_resumed", config=cfg_rel, run_name=cfg.run.name)
                flush_session(finished=False)
                print(f"[resume] {cfg.run.name}: already completed and verified, skipping", flush=True)
                continue
            archived = _archive_incomplete(session_dir, run_dir)
            _append_event(session_dir, "run_archived_incomplete", run_name=cfg.run.name,
                          archived_to=archived.relative_to(session_dir).as_posix())
            print(f"[resume] {cfg.run.name}: incomplete previous attempt moved to {archived.name}", flush=True)

        cmd = [sys.executable, "-m", "src.engine.pipeline", "--config", str(code_dir / cfg_rel),
               "--data-dir", data_dir, "--out-dir", str(run_dir),
               "--device", args.device, "--bundle-manifest", str(code_dir / "bundle_manifest.json")]
        for o in cfg_overlays:
            cmd += ["--overlay", str(code_dir / o)]
        if args.hf_cache_dir:
            cmd += ["--hf-cache-dir", args.hf_cache_dir]
        if mirror:
            cmd += ["--local-mirror", mirror]
        print(f"\n=== {cfg.run.name} ({cfg_rel}) ===", flush=True)
        _append_event(session_dir, "run_start", config=cfg_rel, run_name=cfg.run.name)
        t0 = time.time()
        log_path = session_dir / "logs" / f"{cfg.run.name}.log"
        rc = run_one(cmd, code_dir, log_path)
        entry.update(returncode=rc, seconds=round(time.time() - t0, 1), status="completed" if rc == 0 else "skipped")
        if rc != 0:
            entry["reason"] = log_path.read_text(encoding="utf-8")[-LOG_TAIL_CHARS:]
            _append_event(session_dir, "run_skipped", config=cfg_rel, run_name=cfg.run.name, returncode=rc,
                          seconds=entry["seconds"])
        else:
            m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
            manifests[cfg.run.name] = m
            issues = verify_manifest(m, run_dir)
            if issues:
                problems[cfg.run.name] = issues
            _append_event(session_dir, "run_completed", config=cfg_rel, run_name=cfg.run.name,
                          seconds=entry["seconds"], problems=issues)
        runs.append(entry)
        flush_session(finished=False)

    flush_session(finished=True)
    archive = zip_session(session_dir)
    _append_event(session_dir, "session_finished", archive=archive.name,
                  archive_mb=round(archive.stat().st_size / 1e6, 2), n_problems=len(problems))
    print(json.dumps([{k: r[k] for k in ("run_name", "status", "seconds", "resumed")} for r in runs], indent=2))
    print(f"session zip: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    if problems:
        print(json.dumps(problems, indent=2, ensure_ascii=False))
    return 1 if any(r["status"] != "completed" for r in runs) or problems else 0


if __name__ == "__main__":
    sys.exit(main())
