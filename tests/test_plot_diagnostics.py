"""Session charts (read-only on run folders, N on every panel, missing inputs reported) and the heatmap tool."""
from __future__ import annotations

import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from colab import plot_diagnostics as pdg
from conftest import CONFIGS, TOY_OVERLAY
from src.config import load_config_with_overlays
from src.data.toy_mmad import make_toy_mmad, toy_fetcher
from src.engine import pipeline as pipeline_mod

GIT = {"commit": "d" * 40, "dirty": False, "source": "test"}
RUNS = ("baseline_dinov2_linear_probe", "stitch_dinov2_mlp_qwen", "stitch_dinov2_linear_ablation",
        "sanity_permuted_captions")


@pytest.fixture(scope="module")
def toy_session(tmp_path_factory):
    root = tmp_path_factory.mktemp("plots")
    toy = make_toy_mmad(root / "toy")
    session_dir = root / "runs" / "s1"
    runs = []
    for name in RUNS:
        cfg, ovs = load_config_with_overlays(CONFIGS / f"{name}.yaml", [TOY_OVERLAY])
        pipeline_mod.run(cfg, root / "data", session_dir / cfg.run.name, "cpu", toy_fetcher(toy), GIT, overlays=ovs)
        runs.append({"config": f"configs/{name}.yaml", "run_name": cfg.run.name, "status": "completed",
                     "returncode": 0, "reason": None, "seconds": 1.0})
    runs.append({"config": "configs/baseline_native_vlm_zero.yaml", "run_name": None, "status": "skipped",
                 "returncode": None, "reason": "config error: tiny_random", "seconds": None})
    (session_dir / "colab_session.json").write_text(json.dumps(
        {"session": "s1", "bundle_git_commit": "d" * 40, "bundle_git_dirty": False, "device": "cpu",
         "configs": [r["config"] for r in runs], "overlays": [], "toy": True, "runs": runs}), encoding="utf-8")
    return root, toy, session_dir


def texts(fig) -> str:
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [ax.get_title(loc="left"), ax.get_title(), ax.get_xlabel(), ax.get_ylabel()]
        out += [t.get_text() for t in ax.get_yticklabels() + ax.get_xticklabels() + ax.texts]
    return "\n".join(out)


def test_session_charts_are_written(toy_session):
    _, _, session_dir = toy_session
    report = pdg.plot_session(session_dir)
    stitch = [f"{n}__toy_tiny" for n in RUNS[1:]]
    assert report["figures"] == sorted(["training_curves.png", "comparison.png"]
                                       + [f"diagnostics_{n}.png" for n in stitch])
    assert report["missing_inputs"] == {} and len(report["runs"]) == 4
    for f in report["figures"]:
        with Image.open(session_dir / "plots" / f) as im:
            assert im.size[0] > 400 and im.size[1] > 200
    assert json.loads((session_dir / "plots" / "plot_report.json").read_text(encoding="utf-8")) == report


def test_every_panel_states_its_sample_count(toy_session):
    _, _, session_dir = toy_session
    _, runs, missing = pdg.load_session_runs(session_dir)
    pdg._style()
    curves = pdg.plot_training_curves(session_dir, runs, missing)
    assert texts(curves).count("N train=") == 3
    comp = pdg.plot_comparison(runs)
    assert texts(comp).count("N=") >= 4 + 3  # 4 Macro-F1 bars (probe + 3 stitched) and 3 MCQ bars
    name = f"{RUNS[1]}__toy_tiny"
    diag = pdg.plot_run_diagnostics(session_dir, name, runs[name], missing)
    t = texts(diag)
    n_img = runs[name]["counts"]["diagnostics_images"]["actual"]
    assert f"(N={n_img})" in t and f"(N={n_img * (n_img - 1) // 2} pairs)" in t
    assert f"N={runs[name]['counts']['diagnostics_swap_samples']['actual']};" in t
    for fig in (curves, comp, diag):
        plt.close(fig)


def test_bars_show_the_manifest_values(toy_session):
    _, _, session_dir = toy_session
    _, runs, _ = pdg.load_session_runs(session_dir)
    fig = pdg.plot_comparison(runs)
    widths = [p.get_width() for p in fig.axes[0].patches]
    expected = [runs[f"{RUNS[0]}__toy_tiny"]["metrics"]["probe"]["test_macro_f1"]]
    expected += [runs[f"{n}__toy_tiny"]["metrics"]["eval"]["classify"]["macro_f1"] for n in RUNS[1:]]
    assert sorted(widths) == pytest.approx(sorted(expected))
    plt.close(fig)


def test_missing_inputs_are_reported_not_dropped(toy_session, tmp_path):
    _, _, session_dir = toy_session
    copy = tmp_path / "s1"
    shutil.copytree(session_dir, copy, ignore=shutil.ignore_patterns("plots"))
    victim = f"{RUNS[2]}__toy_tiny"
    (copy / victim / "diagnostics_arrays.npz").unlink()
    report = pdg.plot_session(copy)
    assert report["missing_inputs"] == {victim: ["diagnostics_arrays.npz"]}
    assert f"diagnostics_{victim}.png" in report["figures"]  # still drawn, with the gap written on it
    _, runs, missing = pdg.load_session_runs(copy)
    fig = pdg.plot_run_diagnostics(copy, victim, runs[victim], missing)
    assert "missing: diagnostics_arrays.npz" in texts(fig)
    plt.close(fig)


def test_auroc_and_ranks_known_answers():
    assert pdg.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])) == pytest.approx(0.75)
    assert pdg.auroc(np.ones(6), np.array([True, False] * 3)) == pytest.approx(0.5)
    assert pdg.auroc(np.arange(4.0), np.zeros(4, dtype=bool)) is None
    np.testing.assert_allclose(pdg.average_ranks(np.array([10.0, 20.0, 20.0, 30.0])), [1, 2.5, 2.5, 4])


def test_patch_mask_marks_any_masked_pixel(tmp_path):
    m = np.zeros((56, 56), dtype=np.uint8)
    m[20, 30] = 255
    Image.fromarray(m).save(tmp_path / "m.png")
    pm = pdg.patch_mask(tmp_path / "m.png", 56, 4)
    assert pm.shape == (4, 4) and pm.sum() == 1 and pm[1, 2]


def test_heatmap_images_are_round_robin_over_categories():
    recs = [{"sample_id": f"{c}/{i}", "category": c, "is_anomalous": i > 0, "mask_relpath": "m" if i > 0 else None}
            for c in ("b", "a") for i in range(4)]
    picked = pdg.pick_heatmap_images(recs, 4)
    assert [r["sample_id"] for r in picked] == ["a/1", "b/1", "a/2", "b/2"]


def test_heatmap_tool_on_the_toy_backend(toy_session):
    root, toy, session_dir = toy_session
    out = session_dir / "plots"
    pdg.main(["heatmap", "--config", str(CONFIGS / "stitch_dinov2_mlp_qwen.yaml"), "--overlay", str(TOY_OVERLAY),
              "--data-dir", str(root / "data"), "--out-dir", str(out), "--n-images", "4", "--device", "cpu",
              "--local-mirror", str(toy["annotation"].parent)])
    stats = json.loads((out / "heatmap_stitch_dinov2_mlp_qwen__toy_tiny.json").read_text(encoding="utf-8"))
    assert stats["n_images"] == 4 and len(stats["per_image"]) == 4
    for row in stats["per_image"]:
        for k in ("patch_norm", "cls_attention", "knn_to_normal"):
            assert 0.0 <= row[k]["auroc"] <= 1.0 and isinstance(row[k]["max_in_mask"], bool)
    assert set(stats["memory_bank_images"]) <= {"widget", "gadget"} and all(stats["memory_bank_images"].values())
    with Image.open(out / "heatmap_stitch_dinov2_mlp_qwen__toy_tiny.png") as im:
        assert im.size[1] > 600  # 4 image rows
    # the synthetic defects are strong pixel anomalies: the kNN-to-normal map must find them
    assert stats["summary"]["knn_to_normal"]["mean_auroc"] >= 0.9


def test_heatmap_memory_bank_ignores_the_sanity_permutation(toy_session, tmp_path):
    root, toy, _ = toy_session
    common = ["--overlay", str(TOY_OVERLAY), "--data-dir", str(root / "data"), "--n-images", "4", "--device", "cpu",
              "--local-mirror", str(toy["annotation"].parent)]
    a = pdg.main(["heatmap", "--config", str(CONFIGS / "stitch_dinov2_mlp_qwen.yaml"), "--out-dir", str(tmp_path / "a"),
                  *common])
    b = pdg.main(["heatmap", "--config", str(CONFIGS / "sanity_permuted_captions.yaml"), "--out-dir",
                  str(tmp_path / "b"), *common])
    assert a == b == 0
    ja = json.loads((tmp_path / "a" / "heatmap_stitch_dinov2_mlp_qwen__toy_tiny.json").read_text(encoding="utf-8"))
    jb = json.loads((tmp_path / "b" / "heatmap_sanity_permuted_captions__toy_tiny.json").read_text(encoding="utf-8"))
    assert ja["summary"] == jb["summary"] and ja["per_image"] == jb["per_image"]


def test_mask_contour_is_drawn_where_the_mask_is(toy_session):
    """Regression: contour() with an image extent once drew the GT outline upside down."""
    root, toy, _ = toy_session
    cfg, _ = load_config_with_overlays(CONFIGS / "stitch_dinov2_mlp_qwen.yaml", [TOY_OVERLAY])
    records, _ = pipeline_mod.prepare_dataset(cfg, root / "data", toy_fetcher(toy))
    splits = pipeline_mod.group_split(records, cfg.split.ratios.to_dict(), cfg.split.seed)
    rows, stats = pdg.heatmaps(cfg, records, splits, pipeline_mod.dataset_dir(cfg, root / "data"), "cpu", 4)
    fig = pdg.plot_heatmaps(rows, stats, cfg, "t")
    for r, axrow in zip(rows, np.array(fig.axes).reshape(len(rows), 4)):
        p = cfg.vision.image_size // r["mask"].shape[0]
        rr, cc = np.nonzero(r["mask"])
        for ax in axrow:
            segs = np.concatenate([s for s in ax.collections[-1].allsegs[0]])  # contour vertices as (x, y)
            assert segs[:, 1].min() >= rr.min() * p - 1 and segs[:, 1].max() <= (rr.max() + 1) * p
            assert segs[:, 0].min() >= cc.min() * p - 1 and segs[:, 0].max() <= (cc.max() + 1) * p
    plt.close(fig)
