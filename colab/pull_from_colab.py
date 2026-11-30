"""Pull a Colab session back, re-verify every run manifest and write ``results_summary.md``.

    D:\\Program\\envs\\pytorch\\python.exe colab/pull_from_colab.py ^
        --src "G:/My Drive/finetune_vlm/runs/20261201-0930.zip" --dest results

``--src`` is either the session folder as synced by Google Drive for Desktop or the
``<session>.zip`` that ``colab_runner.py`` writes next to it. The session is copied (or unzipped) to
``<dest>/<session>``; each completed run must pass ``verify_manifest`` (status, sample counts,
artifact SHA256, freeze audit). The summary is written even when a check fails, and the command
then exits non-zero listing the problems.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.manifest import verify_manifest  # noqa: E402
from src.utils.report import summarize  # noqa: E402


def load_session(session_dir: Path) -> tuple[dict, dict[str, dict], dict[str, list[str]]]:
    """Read ``colab_session.json`` and verify the manifest of every completed run in ``session_dir``."""
    session = json.loads((session_dir / "colab_session.json").read_text(encoding="utf-8"))
    manifests, problems = {}, {}
    for r in session["runs"]:
        if r["status"] != "completed":
            continue
        run_dir = session_dir / r["run_name"]
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        manifests[r["run_name"]] = m
        issues = verify_manifest(m, run_dir)
        if issues:
            problems[r["run_name"]] = issues
    return session, manifests, problems


def _unpack(src: Path, dest_root: Path) -> Path:
    """Copy a session folder, or extract a session zip, into ``dest_root``; never overwrites."""
    if src.is_dir():
        dest = dest_root / src.name
        shutil.copytree(src, dest)  # raises if an earlier pull exists
        return dest
    with zipfile.ZipFile(src) as zf:
        tops = {n.split("/", 1)[0] for n in zf.namelist()}
        if len(tops) != 1:
            raise ValueError(f"{src} must contain exactly one session folder, found {sorted(tops)}")
        dest = dest_root / tops.pop()
        if dest.exists():
            raise FileExistsError(f"{dest} already exists")
        for name in zf.namelist():  # reject absolute paths and '..' before extracting anything
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"unsafe path in {src}: {name}")
        zf.extractall(dest_root)
        return dest


def pull(src: Path, dest_root: Path) -> tuple[Path, dict[str, list[str]]]:
    dest = _unpack(Path(src), Path(dest_root))
    session, manifests, problems = load_session(dest)
    out = dest / "results_summary.md"
    out.write_text(summarize(session, manifests, problems), encoding="utf-8")
    return out, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pull and verify a Colab session.")
    ap.add_argument("--src", required=True, help="session folder or <session>.zip from <Drive>/finetune_vlm/runs/")
    ap.add_argument("--dest", required=True, help="local results root")
    args = ap.parse_args(argv)
    out, problems = pull(Path(args.src), Path(args.dest))
    print(f"summary: {out}")
    if problems:
        print(json.dumps(problems, indent=2, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
