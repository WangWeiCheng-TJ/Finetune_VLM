"""Wave 8: ``scripts/verify_release.py`` passes on the repo, flags each kind of release problem and writes nothing."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from conftest import CONFIGS, REPO
from scripts import verify_release as vr


def tree_digest(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def mini_repo(tmp_path: Path) -> Path:
    """Smallest tree every check accepts: one real config + the toy overlay, a runner naming it, clean docs."""
    repo = tmp_path / "repo"
    shutil.copy2(CONFIGS / "stitch_dinov2_mlp_qwen.yaml", write(repo / "configs" / "stitch_dinov2_mlp_qwen.yaml", ""))
    shutil.copy2(CONFIGS / "overlays" / "toy_tiny.yaml", write(repo / "configs" / "overlays" / "toy_tiny.yaml", ""))
    write(repo / "src" / "__init__.py", "")
    write(repo / "src" / "engine" / "__init__.py", "")
    write(repo / "src" / "engine" / "a.py", "from src.engine import b\nimport src.engine.b\n")
    write(repo / "src" / "engine" / "b.py", "URL = 'https://example.org/x'\n")
    write(repo / "colab" / "colab_runner.py", "CFG = 'configs/stitch_dinov2_mlp_qwen.yaml'\nfrom src.engine import a\n")
    write(repo / "requirements.txt", "numpy\n")
    write(repo / "README.md", "# 標題\n\n在edge device上跑VLM，`code`與3張圖。\n\n```\n中文 code block\n```\n")
    write(repo / "docs" / "a.md", "### 5.1 標題編號可以有空格\n\n內文沒有空格。\n")
    return repo


def test_the_repo_passes_and_main_prints_a_json_summary(capsys):
    assert vr.main(["--repo-root", str(REPO)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["passed"] and summary["n_problems"] == 0
    assert set(summary["checks"]) == {"configs", "docs", "absolute_paths", "pack_list"}
    n_configs = len(list(CONFIGS.glob("*.yaml"))) + len(list((CONFIGS / "overlays").glob("*.yaml")))
    assert summary["checks"]["configs"]["n_checked"] == n_configs


def test_a_clean_mini_repo_passes(tmp_path):
    summary = vr.verify_release(mini_repo(tmp_path))
    assert summary["passed"], summary


def test_docs_check_flags_spacing_and_banned_words(tmp_path):
    repo = mini_repo(tmp_path)
    write(repo / "docs" / "b.md", "這是 VLM 的測試。\n\nWe leverage it.\n\n跑了3 張圖。\n")
    res = vr.check_docs(repo)
    assert not res["passed"]
    assert sum("docs/b.md:1:" in p for p in res["problems"]) == 1
    assert any("docs/b.md:5:" in p for p in res["problems"])
    assert any("banned word 'leverage'" in p for p in res["problems"])
    assert not any("README.md" in p or "docs/a.md" in p for p in res["problems"])  # fences and headings are exempt


def test_absolute_path_check_flags_local_paths_in_src_and_configs(tmp_path):
    repo = mini_repo(tmp_path)
    write(repo / "src" / "engine" / "c.py", "ROOT = 'C:\\\\Users\\\\me\\\\data'\nOK = 's3://bucket/x'\n")
    write(repo / "configs" / "overlays" / "local.yaml", "data:\n  cache: /home/me/mmad\n")
    write(repo / "colab" / "notes.py", "DRIVE = 'G:/My Drive'\n")  # colab/ is not in scope
    res = vr.check_absolute_paths(repo)
    assert sorted(p.split(":")[0] for p in res["problems"]) == ["configs/overlays/local.yaml", "src/engine/c.py"]
    assert any(":1:" in p for p in res["problems"] if p.startswith("src/"))


def test_pack_list_check_flags_unpacked_imports_configs_and_unreachable_configs(tmp_path):
    repo = mini_repo(tmp_path)
    write(repo / "src" / "engine" / "d.py", "from src.missing import x\n")
    write(repo / "colab" / "pull.py", "C = 'configs/ghost.yaml'\n")
    shutil.copy2(CONFIGS / "stitch_dinov2_resampler.yaml", repo / "configs" / "stitch_dinov2_resampler.yaml")
    problems = vr.check_pack_list(repo)["problems"]
    assert any("src/engine/d.py: imports src.missing" in p for p in problems)
    assert any("colab/pull.py: names configs/ghost.yaml" in p for p in problems)
    assert any("configs/stitch_dinov2_resampler.yaml: not reachable" in p for p in problems)
    assert len(problems) == 3
    write(repo / "scripts" / "run_wave_colab.sh", "train_step w configs/stitch_dinov2_resampler.yaml bf16.yaml\n")
    problems = vr.check_pack_list(repo)["problems"]  # a wave launcher in scripts/ also makes a config reachable
    assert not any("not reachable" in p for p in problems) and len(problems) == 2
    (repo / "requirements.txt").unlink()
    res = vr.check_pack_list(repo)
    assert not res["passed"] and "requirements.txt" in res["problems"][0]


def test_config_check_flags_a_broken_config_and_an_overlay_no_config_accepts(tmp_path):
    repo = mini_repo(tmp_path)
    text = (CONFIGS / "stitch_dinov2_mlp_qwen.yaml").read_text(encoding="utf-8")
    write(repo / "configs" / "broken.yaml", text + "\nnot_a_section: 1\n")
    write(repo / "configs" / "overlays" / "stray.yaml", "train:\n  no_such_field: 1\n")
    problems = vr.check_configs(repo)["problems"]
    assert any(p.startswith("configs/broken.yaml:") for p in problems)
    assert any(p.startswith("configs/overlays/stray.yaml:") for p in problems)
    assert len(problems) == 2


def test_verify_release_writes_nothing_and_exits_1_on_a_problem(tmp_path, capsys):
    repo = mini_repo(tmp_path)
    write(repo / "README.md", "這是 VLM。\n")
    before = tree_digest(repo)
    assert vr.main(["--repo-root", str(repo)]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert not summary["passed"] and not summary["checks"]["docs"]["passed"] and summary["checks"]["configs"]["passed"]
    assert tree_digest(repo) == before
