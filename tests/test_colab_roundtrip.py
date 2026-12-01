"""Pack -> (Colab) run -> pull, end to end on the toy backend in ``tmp_path``.

The runner is called exactly as the notebook calls it (``--toy``), so each config runs in its own
``python -m src.engine.pipeline`` subprocess from the unpacked bundle, never from the repo.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from colab import colab_runner, pack_for_colab, pull_from_colab
from conftest import REPO

RUN_CONFIGS = ["configs/stitch_dinov2_mlp_qwen.yaml", "configs/stitch_dinov2_linear_ablation.yaml",
               "configs/sanity_permuted_captions.yaml", "configs/baseline_native_vlm_zero.yaml"]
GIT = {"commit": "c" * 40, "dirty": False, "source": "git"}


def fake_repo(tmp_path: Path) -> Path:
    """A copy of the packable tree (the real repo may have uncommitted edits while tests run)."""
    repo = tmp_path / "repo"
    for item in pack_for_colab.INCLUDE:
        src = REPO / item
        if src.is_dir():
            shutil.copytree(src, repo / item, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            repo.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, repo / item)
    return repo


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("colab")
    zip_path = pack_for_colab.pack(fake_repo(tmp), tmp / "dist", allow_dirty=False, git=GIT)
    code_dir = tmp / "content" / "finetune_vlm"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(code_dir)
    drive = tmp / "drive" / "finetune_vlm"
    rc = colab_runner.main(["--code-dir", str(code_dir), "--drive-root", str(drive), "--device", "cpu", "--toy",
                            "--session", "toy-session", "--configs", *RUN_CONFIGS])
    return {"tmp": tmp, "zip": zip_path, "code_dir": code_dir, "drive": drive, "rc": rc,
            "session_dir": drive / "runs" / "toy-session"}


def test_bundle_lists_every_packed_file_with_its_hash(session):
    with zipfile.ZipFile(session["zip"]) as zf:
        names = set(zf.namelist())
        bm = json.loads(zf.read("bundle_manifest.json"))
    assert bm["git_commit"] == GIT["commit"] and bm["git_dirty"] is False
    assert set(bm["files"]) == names - {"bundle_manifest.json"}
    assert {"src/engine/pipeline.py", "configs/overlays/toy_tiny.yaml", "colab/colab_runner.py",
            "requirements.txt"} <= names
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    assert session["zip"].name == f"finetune_vlm_{'c' * 10}.zip"


def test_dirty_tree_is_refused_unless_allowed(tmp_path):
    repo = fake_repo(tmp_path)
    with pytest.raises(SystemExit, match="dirty"):
        pack_for_colab.pack(repo, tmp_path / "d1", allow_dirty=False, git={**GIT, "dirty": True})
    z = pack_for_colab.pack(repo, tmp_path / "d2", allow_dirty=True, git={**GIT, "dirty": True})
    assert z.name.endswith("_dirty.zip")


def test_runner_completes_the_three_stitch_runs_and_skips_the_untoyable_one(session):
    s = json.loads((session["session_dir"] / "colab_session.json").read_text(encoding="utf-8"))
    status = {r["config"]: r["status"] for r in s["runs"]}
    assert status == {"configs/stitch_dinov2_mlp_qwen.yaml": "completed",
                      "configs/stitch_dinov2_linear_ablation.yaml": "completed",
                      "configs/sanity_permuted_captions.yaml": "completed",
                      "configs/baseline_native_vlm_zero.yaml": "skipped"}
    native = next(r for r in s["runs"] if "native" in r["config"])
    assert native["reason"].startswith("config error") and "tiny_random" in native["reason"]
    assert session["rc"] == 1  # a skipped run makes the session exit non-zero
    assert s["toy"] is True and s["overlays"] == ["configs/overlays/toy_tiny.yaml"]
    for r in s["runs"][:3]:
        m = json.loads((session["session_dir"] / r["run_name"] / "run_manifest.json").read_text(encoding="utf-8"))
        assert m["status"] == "completed" and m["git"]["source"] == "bundle" and m["git"]["commit"] == GIT["commit"]
        assert (session["session_dir"] / r["run_name"] / "projector.pt").stat().st_size < 2_000_000
        assert (session["session_dir"] / "logs" / f"{r['run_name']}.log").exists()


def test_session_summary_and_zip_are_written_to_drive(session):
    summary = (session["session_dir"] / "session_summary.md").read_text(encoding="utf-8")
    assert "stitch_dinov2_linear_ablation__toy_tiny" in summary and "## 4. 卡關診斷" in summary
    archive = session["drive"] / "runs" / "toy-session.zip"
    with zipfile.ZipFile(archive) as zf:
        assert {n.split("/")[0] for n in zf.namelist()} == {"toy-session"}


def test_pull_from_zip_verifies_and_writes_the_markdown_report(session):
    dest = session["tmp"] / "results"
    rc = pull_from_colab.main(["--src", str(session["drive"] / "runs" / "toy-session.zip"), "--dest", str(dest)])
    assert rc == 0  # all completed runs verify; the skipped run is reported, not verified
    report = (dest / "toy-session" / "results_summary.md").read_text(encoding="utf-8")
    for name in ("stitch_dinov2_mlp_qwen__toy_tiny", "stitch_dinov2_linear_ablation__toy_tiny",
                 "sanity_permuted_captions__toy_tiny"):
        assert f"| {name} |" in report
    assert "## 5. 跳過的run" in report and "baseline_native_vlm_zero" in report
    assert "| OK |" in report and "FAIL" not in report
    with pytest.raises(FileExistsError):  # a second pull never overwrites the first
        pull_from_colab.main(["--src", str(session["drive"] / "runs" / "toy-session.zip"), "--dest", str(dest)])


def test_pull_detects_a_tampered_artifact(session):
    copy = session["tmp"] / "tampered" / "toy-session"
    shutil.copytree(session["session_dir"], copy)
    pt = copy / "stitch_dinov2_mlp_qwen__toy_tiny" / "projector.pt"
    pt.write_bytes(pt.read_bytes() + b"\0")
    out, problems = pull_from_colab.pull(copy, session["tmp"] / "results_tampered")
    assert problems == {"stitch_dinov2_mlp_qwen__toy_tiny": ["artifact 'projector' SHA256 mismatch"]}
    assert "FAIL: artifact 'projector' SHA256 mismatch" in out.read_text(encoding="utf-8")


def test_bundle_verification_rejects_an_edited_file(session, tmp_path):
    code = tmp_path / "code"
    shutil.copytree(session["code_dir"], code, ignore=shutil.ignore_patterns("__pycache__"))
    target = code / "src" / "engine" / "trainer.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# edited on Colab\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="src/engine/trainer.py"):
        colab_runner.verify_bundle(code)


def test_unsafe_zip_paths_are_refused(tmp_path):
    bad = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("toy-session/../../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        pull_from_colab.pull(bad, tmp_path / "dest")


def test_resume_skips_completed_runs_archives_incomplete_and_logs_events(session, tmp_path):
    # Copy the completed session into a fresh drive tree, break one run to simulate mid-run disconnect,
    # and resume with --resume: verified completed runs are skipped, broken run is archived and re-run.
    drive = tmp_path / "drive_resume" / "finetune_vlm"
    session_dir = drive / "runs" / "resume-session"
    shutil.copytree(session["session_dir"], session_dir)
    broken = session_dir / "stitch_dinov2_linear_ablation__toy_tiny"
    (broken / "run_manifest.json").unlink()  # simulate Colab disconnect before manifest was written

    rc = colab_runner.main([
        "--code-dir", str(session["code_dir"]), "--drive-root", str(drive), "--device", "cpu", "--toy",
        "--session", "resume-session", "--resume", "--configs",
        "configs/stitch_dinov2_mlp_qwen.yaml", "configs/stitch_dinov2_linear_ablation.yaml",
    ])
    assert rc == 0
    s = json.loads((session_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert s["resumed"] is True and s["in_progress"] is False
    by_cfg = {r["config"]: r for r in s["runs"]}
    assert by_cfg["configs/stitch_dinov2_mlp_qwen.yaml"]["resumed"] is True
    assert by_cfg["configs/stitch_dinov2_mlp_qwen.yaml"]["seconds"] == 0.0
    assert by_cfg["configs/stitch_dinov2_linear_ablation.yaml"]["resumed"] is False
    assert by_cfg["configs/stitch_dinov2_linear_ablation.yaml"]["status"] == "completed"
    archived = list((session_dir / "aborted").glob("stitch_dinov2_linear_ablation__toy_tiny_*"))
    assert len(archived) == 1
    events = [json.loads(line)["event"]
              for line in (session_dir / "session_events.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert {"run_resumed", "run_archived_incomplete", "run_completed", "session_finished"} <= set(events)


def test_sync_mirror_keeps_two_files_and_reuses_without_refetching(tmp_path):
    from src.config import load_config_with_overlays
    from src.data.download_mmad import mirror_fetcher, prepare_dataset, sync_mirror
    from src.data.toy_mmad import make_toy_mmad

    toy_src = make_toy_mmad(tmp_path / "hf_remote")["annotation"].parent
    cfg, _ = load_config_with_overlays(REPO / "configs/stitch_dinov2_mlp_qwen.yaml",
                                       [REPO / "configs/overlays/toy_tiny.yaml"])
    calls = []

    def counting_fetch(filename: str) -> Path:
        calls.append(filename)
        return toy_src / filename

    mirror_dir = tmp_path / "drive_mirror"
    sync_mirror(cfg, mirror_dir, counting_fetch)
    assert sorted(p.name for p in mirror_dir.iterdir()) == sorted([cfg.data.annotation_file, cfg.data.archive_file])
    assert len(calls) == 2

    # Second sync hits verified Drive mirror with zero remote fetches
    sync_mirror(cfg, mirror_dir, counting_fetch)
    assert len(calls) == 2

    # Stage from mirror to local SSD and extract into local cache
    stage_dir = tmp_path / "local_stage"
    hashes = {cfg.data.annotation_file: cfg.data.annotation_sha256, cfg.data.archive_file: cfg.data.archive_sha256}
    records, manifest = prepare_dataset(cfg, tmp_path / "local_data",
                                        mirror_fetcher(mirror_dir, stage_dir=stage_dir, expected_hashes=hashes))
    assert len(records) == manifest["n_records"] and len(records) > 0
    assert sorted(p.name for p in stage_dir.iterdir()) == sorted([cfg.data.annotation_file, cfg.data.archive_file])
