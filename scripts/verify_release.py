"""Release check: read-only, never writes a file.

    python scripts/verify_release.py [--repo-root <DIR>]

Prints a JSON summary and exits 0 when every check passes, 1 otherwise.

1. ``configs``: every ``configs/*.yaml`` passes ``load_config``; every ``configs/overlays/*.yaml`` is a mapping that
   merges onto at least one base config into a valid config (alone or after ``toy_tiny.yaml``, the way
   ``colab_runner.py --toy`` stacks the held-out overlays).
2. ``docs``: ``README.md`` and ``docs/*.md`` keep the writing rules of ``tests/test_notebook_and_docs.py``: no space
   between Chinese and Latin letters / digits / backticks in prose (code fences skipped, headings keep their
   ``5.1 標題`` numbering), and none of ``BANNED_WORDS``.
3. ``absolute_paths``: no machine-local absolute path (any drive letter such as ``C:\\Users\\`` or ``D:/Github/``,
   ``/home/<user>/``, ``/Users/<user>/``) in any text file under ``src/`` or ``configs/``.
4. ``pack_list``: ``colab/pack_for_colab.py`` packs everything a Colab run needs: every ``INCLUDE`` entry exists,
   every ``src.*`` / ``colab.*`` import in a packed ``.py`` file resolves to a packed module, every
   ``configs/...yaml`` path named in a packed ``.py`` / ``.ipynb`` file is packed, and every ``configs/*.yaml`` is
   reachable from ``colab/colab_runner.py``, ``colab/run_colab_gpu.ipynb`` or a ``scripts/run_*_colab.sh`` wave
   launcher (those pack their own bundle and start configs the runner does not list).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.pack_for_colab import INCLUDE, collect_files  # noqa: E402
from src.config import ConfigError, apply_overlay, load_config, read_yaml, validate_config  # noqa: E402

CN = r"[\u4e00-\u9fff]"
SPACING = re.compile(rf"{CN} +[A-Za-z0-9`]|[A-Za-z0-9`] +{CN}")
BANNED_WORDS = ("delve", "leverage", "pivotal", "crucial", "seamless", "paradigm shift", "moreover", "furthermore",
                "cutting-edge", "groundbreaking", "holistic", "tapestry", "testament to", "plethora", "myriad",
                "needless to say", "it is worth noting", "值得注意的是", "至關重要", "無縫")
ABS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|/home/[^/\s]+/|/Users/[^/\s]+/")
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".txt", ".ipynb", ".cfg", ".toml"}
IMPORT = re.compile(r"^\s*(?:from\s+((?:src|colab)(?:\.\w+)*)\s+import|import\s+((?:src|colab)(?:\.\w+)*))", re.M)
CONFIG_REF = re.compile(r"configs/[\w/.-]+?\.yaml")
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def _result(n_checked: int, problems: list[str]) -> dict:
    return {"passed": not problems, "n_checked": n_checked, "problems": problems}


def check_configs(repo_root: Path) -> dict:
    """Every base config validates; every overlay yields a valid config on at least one base."""
    problems, bases = [], {}
    base_paths = sorted((repo_root / "configs").glob("*.yaml"))
    if not base_paths:
        problems.append("configs/ has no *.yaml")
    for p in base_paths:
        try:
            load_config(p)
            bases[p.name] = read_yaml(p)
        except (ConfigError, ValueError, OSError) as exc:  # reported, never skipped: the check fails
            problems.append(f"configs/{p.name}: {exc}")
    overlay_paths = sorted((repo_root / "configs" / "overlays").glob("*.yaml"))
    toy_path = repo_root / "configs" / "overlays" / "toy_tiny.yaml"
    toy = read_yaml(toy_path) if toy_path.exists() else None
    for op in overlay_paths:
        try:
            overlay = read_yaml(op)
        except (ValueError, OSError) as exc:
            problems.append(f"configs/overlays/{op.name}: {exc}")
            continue
        stacks = [[]] + ([[("toy_tiny", toy)]] if toy is not None and op != toy_path else [])
        ok = False
        for raw in bases.values():
            for stack in stacks:
                try:
                    merged = raw
                    for name, ov in [*stack, (op.stem, overlay)]:
                        merged, _ = apply_overlay(merged, ov, name)
                    validate_config(merged)
                    ok = True
                    break
                except ConfigError:
                    continue
            if ok:
                break
        if not ok:
            problems.append(f"configs/overlays/{op.name}: no base config (alone or after toy_tiny) validates with it")
    return _result(len(base_paths) + len(overlay_paths), problems)


def check_docs(repo_root: Path, docs: list[Path] | None = None) -> dict:
    """Chinese-Latin spacing in prose and the banned vocabulary, over README.md and docs/*.md."""
    docs = docs if docs is not None else [repo_root / "README.md", *sorted((repo_root / "docs").glob("*.md"))]
    problems = []
    for doc in docs:
        rel = doc.relative_to(repo_root).as_posix()
        if not doc.exists():
            problems.append(f"{rel}: missing")
            continue
        text = doc.read_text(encoding="utf-8")
        in_code = False
        for i, ln in enumerate(text.splitlines(), 1):
            if ln.startswith("```"):
                in_code = not in_code
                continue
            if in_code or ln.startswith("#"):
                continue
            if SPACING.search(ln):
                problems.append(f"{rel}:{i}: space between Chinese and Latin: {ln.strip()[:80]}")
        low = text.lower()
        problems += [f"{rel}: banned word {w!r}" for w in BANNED_WORDS if w in low]
    return _result(len(docs), problems)


def _text_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in TEXT_SUFFIXES
                  and not (SKIP_PARTS & set(p.parts)))


def check_absolute_paths(repo_root: Path) -> dict:
    """No machine-local absolute path in src/ or configs/."""
    files, problems = [], []
    for d in ("src", "configs"):
        files += _text_files(repo_root / d)
    for f in files:
        for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if ABS_PATH.search(ln):
                problems.append(f"{f.relative_to(repo_root).as_posix()}:{i}: local absolute path: {ln.strip()[:80]}")
    return _result(len(files), problems)


def check_pack_list(repo_root: Path) -> dict:
    """The Colab bundle (``pack_for_colab.INCLUDE``) holds every module, config and file a Colab run reaches."""
    try:
        packed = {p.relative_to(repo_root).as_posix() for p in collect_files(repo_root)}
    except FileNotFoundError as exc:
        return _result(0, [f"pack_for_colab.INCLUDE: {exc}"])
    problems = []
    for rel in sorted(r for r in packed if r.endswith(".py")):
        text = (repo_root / rel).read_text(encoding="utf-8")
        for m in IMPORT.finditer(text):
            mod = (m.group(1) or m.group(2)).replace(".", "/")
            if f"{mod}.py" not in packed and f"{mod}/__init__.py" not in packed and not (repo_root / mod).is_dir():
                problems.append(f"{rel}: imports {m.group(1) or m.group(2)}, which the bundle does not hold")
    reachable = set()
    for rel in sorted(r for r in packed if r.endswith((".py", ".ipynb"))):
        refs = set(CONFIG_REF.findall((repo_root / rel).read_text(encoding="utf-8")))
        problems += [f"{rel}: names {ref}, which the bundle does not hold" for ref in sorted(refs - packed)]
        if rel in ("colab/colab_runner.py", "colab/run_colab_gpu.ipynb"):
            reachable |= refs
    for sh in sorted((repo_root / "scripts").glob("run_*_colab.sh")):
        reachable |= set(CONFIG_REF.findall(sh.read_text(encoding="utf-8")))
    configs = sorted(f"configs/{p.name}" for p in (repo_root / "configs").glob("*.yaml"))
    problems += [f"{c}: not reachable from colab_runner.py, run_colab_gpu.ipynb or scripts/run_*_colab.sh" for c in configs
                 if c not in reachable]
    problems += [f"{item}: in INCLUDE but nothing of it is packed" for item in INCLUDE
                 if not any(r == item or r.startswith(f"{item}/") for r in packed)]
    return _result(len(packed), problems)


CHECKS = {"configs": check_configs, "docs": check_docs, "absolute_paths": check_absolute_paths,
          "pack_list": check_pack_list}


def verify_release(repo_root: Path) -> dict:
    """Run every check; the summary passes only when all of them do."""
    repo_root = Path(repo_root).resolve()
    checks = {name: fn(repo_root) for name, fn in CHECKS.items()}
    return {"repo_root": repo_root.as_posix(), "passed": all(c["passed"] for c in checks.values()),
            "n_problems": sum(len(c["problems"]) for c in checks.values()), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only release check (configs, docs, local paths, Colab bundle).")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    args = ap.parse_args(argv)
    summary = verify_release(Path(args.repo_root))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
