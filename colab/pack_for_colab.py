"""Pack the code and configs into a zip for Colab, after checking the git work tree is clean.

    D:\\Program\\envs\\pytorch\\python.exe colab/pack_for_colab.py --out-dir dist ^
        --drive-dir "G:/My Drive/finetune_vlm/bundles"

The zip holds ``src/``, ``configs/``, ``colab/``, ``requirements.txt`` and ``bundle_manifest.json``
(git commit, dirty flag, SHA256 of every packed file). A dirty tree is refused unless
``--allow-dirty`` is given; the flag is then written into the bundle and every run made from it
lists the dirty tree under ``deviations``.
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

from src.utils.manifest import git_info, now_iso, sha256_file  # noqa: E402

INCLUDE = ("src", "configs", "colab", "requirements.txt")
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def collect_files(repo_root: Path) -> list[Path]:
    """Every file under ``INCLUDE`` except caches; a missing entry raises."""
    files = []
    for item in INCLUDE:
        path = repo_root / item
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing")
        candidates = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        files += [p for p in candidates if not (SKIP_PARTS & set(p.parts)) and p.suffix != ".pyc"]
    return files


def pack(repo_root: Path, out_dir: Path, allow_dirty: bool, git: dict | None = None) -> Path:
    """Zip ``INCLUDE`` + ``bundle_manifest.json``. ``git`` (commit, dirty) defaults to ``git_info(repo_root)``;
    tests pass it explicitly to pack a temporary tree that is not a repository."""
    git = git_info(repo_root) if git is None else git
    if git["dirty"] and not allow_dirty:
        raise SystemExit("git work tree is dirty: commit first (or pass --allow-dirty, recorded as a deviation)")
    files = collect_files(repo_root)
    manifest = {"git_commit": git["commit"], "git_dirty": git["dirty"], "created_at": now_iso(),
                "files": {p.relative_to(repo_root).as_posix(): sha256_file(p) for p in files}}
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"finetune_vlm_{git['commit'][:10]}{'_dirty' if git['dirty'] else ''}.zip"
    zip_path = out_dir / name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(repo_root).as_posix())
        zf.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
    return zip_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack code + configs for Colab.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--drive-dir", default=None, help="also copy the zip here (e.g. a Google Drive for Desktop folder)")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    zip_path = pack(REPO_ROOT, Path(args.out_dir), args.allow_dirty)
    print(f"bundle: {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB, sha256 {sha256_file(zip_path)[:16]})")
    if args.drive_dir:
        dst = Path(args.drive_dir)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zip_path, dst / zip_path.name)
        print(f"copied to {dst / zip_path.name}")


if __name__ == "__main__":
    main()
