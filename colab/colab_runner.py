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
model or dataset download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_TAIL_CHARS = 3000
TOY_OVERLAY = "configs/overlays/toy_tiny.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_bundle(code_dir: Path) -> dict:
    """Every file listed in ``bundle_manifest.json`` must exist with the recorded SHA256."""
    manifest = json.loads((code_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    bad = [rel for rel, digest in manifest["files"].items()
           if not (code_dir / rel).exists() or sha256_file(code_dir / rel) != digest]
    if bad:
        raise SystemExit(f"bundle verification failed for {len(bad)} file(s): {bad[:5]}")
    return manifest


def run_one(cmd: list[str], cwd: Path, log_path: Path) -> int:
    """Stream the subprocess output to the console and to ``log_path``; return its exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log, subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace") as proc:  # the context manager closes the pipe and reaps the child
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


def zip_session(session_dir: Path) -> Path:
    """``<runs>/<session>.zip`` holding the session folder (relative paths start with the session name)."""
    archive = shutil.make_archive(str(session_dir), "zip", root_dir=session_dir.parent, base_dir=session_dir.name)
    return Path(archive)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run experiment configs on a Colab GPU.")
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--configs", nargs="+", required=True, help="paths relative to --code-dir")
    ap.add_argument("--overlay", action="append", default=[], help="overlay relative to --code-dir (repeatable)")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--session", default=None, help="session folder name (default: UTC timestamp)")
    ap.add_argument("--data-dir", default=None, help="dataset cache root (default: <drive-root>/data)")
    ap.add_argument("--hf-cache-dir", default=None)
    ap.add_argument("--local-mirror", default=None)
    ap.add_argument("--toy", action="store_true", help="offline preflight on the synthetic fixture")
    args = ap.parse_args(argv)

    code_dir, drive_root = Path(args.code_dir).resolve(), Path(args.drive_root)
    bundle = verify_bundle(code_dir)
    session = args.session or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    session_dir = drive_root / "runs" / session
    session_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(code_dir))
    from src.config import ConfigError, load_config_with_overlays
    from src.utils.manifest import verify_manifest
    from src.utils.report import summarize

    overlays, data_dir, mirror = list(args.overlay), args.data_dir or str(drive_root / "data"), args.local_mirror
    if args.toy:
        from src.data.toy_mmad import make_toy_mmad

        mirror = str(make_toy_mmad(session_dir / "toy_mirror")["annotation"].parent)
        overlays.append(TOY_OVERLAY)
        data_dir = args.data_dir or str(session_dir / "toy_data")  # keep toy data out of the shared cache

    runs, manifests, problems = [], {}, {}
    for cfg_rel in args.configs:
        entry = {"config": cfg_rel, "run_name": None, "status": None, "returncode": None, "reason": None,
                 "seconds": None}
        try:
            cfg, _ = load_config_with_overlays(code_dir / cfg_rel, [code_dir / o for o in overlays])
        except (ConfigError, FileNotFoundError) as exc:  # invalid config: the whole run is skipped, reason kept
            entry.update(status="skipped", reason=f"config error: {exc}")
            runs.append(entry)
            print(f"[skip] {cfg_rel}: {exc}", flush=True)
            continue
        entry["run_name"] = cfg.run.name
        cmd = [sys.executable, "-m", "src.engine.pipeline", "--config", str(code_dir / cfg_rel),
               "--data-dir", data_dir, "--out-dir", str(session_dir / cfg.run.name),
               "--device", args.device, "--bundle-manifest", str(code_dir / "bundle_manifest.json")]
        for o in overlays:
            cmd += ["--overlay", str(code_dir / o)]
        if args.hf_cache_dir:
            cmd += ["--hf-cache-dir", args.hf_cache_dir]
        if mirror:
            cmd += ["--local-mirror", mirror]
        print(f"\n=== {cfg.run.name} ({cfg_rel}) ===", flush=True)
        t0 = time.time()
        log_path = session_dir / "logs" / f"{cfg.run.name}.log"
        rc = run_one(cmd, code_dir, log_path)
        entry.update(returncode=rc, seconds=round(time.time() - t0, 1), status="completed" if rc == 0 else "skipped")
        if rc != 0:
            entry["reason"] = log_path.read_text(encoding="utf-8")[-LOG_TAIL_CHARS:]
        else:
            run_dir = session_dir / cfg.run.name
            m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
            manifests[cfg.run.name] = m
            issues = verify_manifest(m, run_dir)
            if issues:
                problems[cfg.run.name] = issues
        runs.append(entry)

    summary = {"session": session, "bundle_git_commit": bundle["git_commit"], "bundle_git_dirty": bundle["git_dirty"],
               "device": args.device, "configs": args.configs, "overlays": overlays, "toy": args.toy, "runs": runs,
               "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (session_dir / "colab_session.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (session_dir / "session_summary.md").write_text(summarize(summary, manifests, problems), encoding="utf-8")
    archive = zip_session(session_dir)
    print(json.dumps([{k: r[k] for k in ("run_name", "status", "seconds")} for r in runs], indent=2))
    print(f"session zip: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    if problems:
        print(json.dumps(problems, indent=2, ensure_ascii=False))
    return 1 if any(r["status"] != "completed" for r in runs) or problems else 0


if __name__ == "__main__":
    sys.exit(main())
