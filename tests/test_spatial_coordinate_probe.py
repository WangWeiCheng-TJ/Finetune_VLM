"""scripts/spatial_coordinate_probe.py on synthetic fixtures: no HF download, no real dataset, CPU only.

The pure functions (mask -> centroid, 3 x 3 cell, ridge, kNN peak, metrics) are checked against numbers worked out by
hand in the comments; the end-to-end tests run the real orchestration on the toy MMAD fixture with the tiny random
DINOv2 and a projector saved by the production ``save_projector``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from conftest import REPO
from PIL import Image

from scripts import spatial_coordinate_probe as scp
from src.config import config_sha256, validate_config
from src.data.split_guard import group_split
from src.engine.trainer import save_projector
from src.engine.unseen_eval import mask_grid_cell
from src.models.projector import build_projector
from src.utils.manifest import REQUIRED_FIELDS, sha256_file, verify_manifest

TOL = 1e-12


# ================================================================ mask -> centroid -> cell

def test_mask_centroid_hand_computed():
    # 10 rows x 20 columns; foreground rows 0-1, columns 15-19: mean row 0.5, mean column 17
    # -> cy = (0.5 + 0.5) / 10 = 0.1, cx = (17 + 0.5) / 20 = 0.875
    m = np.zeros((10, 20), dtype=bool)
    m[0:2, 15:20] = True
    cx, cy = scp.mask_centroid(m)
    assert cx == pytest.approx(0.875, abs=TOL) and cy == pytest.approx(0.1, abs=TOL)


def test_mask_centroid_full_and_single_pixel_use_pixel_centres():
    assert scp.mask_centroid(np.ones((7, 5), dtype=np.uint8)) == pytest.approx((0.5, 0.5), abs=TOL)
    m = np.zeros((4, 8))
    m[3, 0] = 255                                   # last row, first column: ((0 + .5) / 8, (3 + .5) / 4)
    assert scp.mask_centroid(m) == pytest.approx((0.0625, 0.875), abs=TOL)


def test_mask_centroid_rejects_empty_and_non_2d():
    with pytest.raises(ValueError, match="empty"):
        scp.mask_centroid(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="2-D"):
        scp.mask_centroid(np.ones((2, 3, 3)))


def test_load_mask_centroid_reads_png_and_counts_any_nonzero_pixel(tmp_path):
    arr = np.zeros((8, 8), dtype=np.uint8)
    arr[6, 2] = 1                                   # an anti-aliased "dark" pixel still counts as foreground
    Image.fromarray(arr).save(tmp_path / "m.png")
    assert scp.load_mask_centroid(tmp_path / "m.png") == pytest.approx((2.5 / 8, 6.5 / 8), abs=TOL)
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(tmp_path / "empty.png")
    with pytest.raises(ValueError, match="empty"):
        scp.load_mask_centroid(tmp_path / "empty.png")


@pytest.mark.parametrize("cx, cy, cell", [(0.1, 0.1, (0, 0)), (0.5, 0.5, (1, 1)), (0.9, 0.2, (0, 2)),
                                           (0.34, 0.66, (1, 1)), (1.0, 1.0, (2, 2)), (0.0, 0.0, (0, 0)),
                                           (0.99, 0.01, (0, 2)), (1 / 3, 2 / 3 + 1e-9, (2, 1))])
def test_xy_cell(cx, cy, cell):
    assert scp.xy_cell(cx, cy) == cell


def test_xy_cell_is_row_from_y_and_column_from_x():
    assert scp.xy_cell(0.95, 0.05) == (0, 2)        # right of the image, top row


def test_centroid_cell_agrees_with_unseen_eval_mask_grid_cell_away_from_boundaries(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(12):
        m = np.zeros((60, 90), dtype=np.uint8)
        r, c = rng.integers(2, 58), rng.integers(2, 88)
        if abs(r % 20 - 10) > 8 or abs(c % 30 - 15) > 12:   # keep the blob centre well inside one cell
            r, c = (r // 20) * 20 + 10, (c // 30) * 30 + 15
        m[r - 1:r + 2, c - 1:c + 2] = 255
        path = tmp_path / f"m{i}.png"
        Image.fromarray(m).save(path)
        assert scp.xy_cell(*scp.load_mask_centroid(path)) == mask_grid_cell(path)


# ================================================================ metrics

def test_coordinate_metrics_hand_computed():
    gold = np.array([[0.5, 0.5], [0.1, 0.1]])
    pred = np.array([[0.5, 0.5], [0.9, 0.1]])
    # |d| = (0, 0) and (0.8, 0): mae_x 0.4, mae_y 0, mae_mean 0.2; L2 = 0 and 0.8 -> mean = median = 0.4
    # cells: gold (1,1) (0,0), pred (1,1) (0,2) -> accuracy 1/2
    # directions: gold {center} {top,left}; pred {center} {top,right}
    #   top 1.0, left 0 (missed), right 0 (false alarm), center 1.0, bottom no support and no prediction -> left out
    m = scp.coordinate_metrics(pred, gold)
    assert (m["n"], m["mae_x"], m["mae_y"], m["mae_mean"]) == (2, pytest.approx(0.4), 0.0, pytest.approx(0.2))
    assert m["l2_mean"] == pytest.approx(0.4) and m["l2_median"] == pytest.approx(0.4)
    assert m["cell_accuracy"] == 0.5
    assert m["macro_f1_5dir"] == pytest.approx(0.5)                 # (1 + 0 + 0 + 1) / 4
    assert m["macro_f1_non_center"] == pytest.approx(1 / 3)         # (1 + 0 + 0) / 3
    assert m["per_direction"]["bottom"]["f1"] is None


def test_perfect_prediction_scores_one_and_zero_error():
    xy = np.array([[0.2, 0.8], [0.7, 0.4], [0.5, 0.5], [0.9, 0.1]])
    m = scp.coordinate_metrics(xy, xy)
    assert m["mae_mean"] == 0 and m["l2_mean"] == 0 and m["cell_accuracy"] == 1
    assert m["macro_f1_5dir"] == 1 and m["macro_f1_non_center"] == 1


def test_constant_center_baseline_has_zero_non_center_f1():
    # gold cells (0,0) (2,1) (1,1): directions {top,left} {bottom} {center}; constant answer {center} for all
    # center: tp 1, fp 2, fn 0 -> F1 = 2 / (2 + 2) = 0.5; top, left, bottom have support but are never predicted -> 0;
    # right has neither -> left out. 5-dir macro = 0.5 / 4 = 0.125, non-center = exactly 0.
    gold = np.array([[0.1, 0.1], [0.5, 0.9], [0.5, 0.5]])
    m = scp.coordinate_metrics(scp.constant_prediction((0.5, 0.5), 3), gold)
    assert m["macro_f1_non_center"] == 0.0
    assert m["macro_f1_5dir"] == pytest.approx(0.125)
    assert m["cell_accuracy"] == pytest.approx(1 / 3)
    # MAE by hand: |dx| = .4, 0, 0 and |dy| = .4, .4, 0 -> (0.4 + 0 + 0 + 0.4 + 0.4 + 0) / 6
    assert m["mae_mean"] == pytest.approx(1.2 / 6)


def test_coordinate_metrics_input_validation():
    with pytest.raises(ValueError):
        scp.coordinate_metrics(np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        scp.coordinate_metrics(np.zeros((0, 2)), np.zeros((0, 2)))
    with pytest.raises(FloatingPointError):
        scp.coordinate_metrics(np.array([[np.nan, 0.5]]), np.array([[0.5, 0.5]]))


# ================================================================ ridge

def _primal(x, y, lam_rel_list, mean, scale):
    """Reference solution: W = (Xc^T Xc + lam I)^-1 Xc^T Yc with lam = lam_rel * mean(diag(Xc Xc^T))."""
    xc = (x - mean) / scale
    k_scale = np.trace(xc @ xc.T) / len(x)
    ym = y.mean(axis=0)
    out = {}
    for rel in lam_rel_list:
        w = np.linalg.solve(xc.T @ xc + rel * k_scale * np.eye(xc.shape[1]), xc.T @ (y - ym))
        out[rel] = lambda z, w=w: ((z - mean) / scale) @ w + ym
    return out


@pytest.mark.parametrize("n_train, dim", [(25, 6), (8, 40)])        # primal-shaped (D < M) and dual-shaped (D > M)
def test_dual_ridge_equals_primal_normal_equations(n_train, dim):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n_train + 5, dim)).astype(np.float32)
    y = rng.uniform(size=(n_train + 5, 2))
    xt, xe, yt = x[:n_train], x[n_train:], y[:n_train]
    mean, scale = scp.column_stats(xt, block=4, standardize=True, eps=1e-6)
    k_tt = scp.gram(xt, xt, mean, scale, block=4)
    k_et = scp.gram(xe, xt, mean, scale, block=4)
    rels = [1e-3, 0.1, 10.0]
    path = scp.ridge_dual_path(k_tt, {"eval": k_et}, yt, rels)
    ref = _primal(xt.astype(np.float64), yt, rels, mean, scale)
    for rel in rels:
        np.testing.assert_allclose(path[rel]["eval"], ref[rel](xe.astype(np.float64)), atol=1e-8)


def test_column_stats_blocks_equal_one_block_and_centering_only_has_unit_scale():
    rng = np.random.default_rng(2)
    x = rng.normal(2.0, 3.0, size=(20, 10)).astype(np.float32)
    m1, s1 = scp.column_stats(x, block=3, standardize=True, eps=1e-6)
    m2, s2 = scp.column_stats(x, block=100, standardize=True, eps=1e-6)
    np.testing.assert_allclose(m1, m2)
    np.testing.assert_allclose(s1, s2)
    np.testing.assert_allclose(m1, x.astype(np.float64).mean(axis=0))
    np.testing.assert_allclose(s1, x.astype(np.float64).std(axis=0) + 1e-6)
    _, s3 = scp.column_stats(x, block=3, standardize=False, eps=1e-6)
    assert (s3 == 1).all()


def test_ridge_recovers_a_noiseless_linear_target_with_a_small_lambda():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 5)).astype(np.float32)
    w = np.array([[0.2, -0.1], [0.1, 0.3], [0.0, 0.0], [0.05, -0.2], [0.1, 0.1]])
    y = 0.5 + x.astype(np.float64) @ w * 0.5
    sp = {"train": slice(0, 40), "val": slice(40, 50), "test": slice(50, 60)}
    fit = scp.fit_ridge_xy({s: x[i] for s, i in sp.items()}, {s: y[i] for s, i in sp.items()},
                           [1e-6, 1e-2, 1e2], "l2_mean", True, 1e-6, block=2)
    assert fit["best_lambda_rel"] == 1e-6
    np.testing.assert_allclose(fit["pred"]["test"], np.clip(y[sp["test"]], 0, 1), atol=1e-4)


def test_pick_lambda_lowest_val_error_and_ties_go_to_the_larger_lambda():
    assert scp.pick_lambda({0.1: 0.3, 1.0: 0.2, 10.0: 0.25}) == 1.0
    assert scp.pick_lambda({0.1: 0.2, 1.0: 0.2, 10.0: 0.5}) == 1.0


def _regression_data(seed=4, n=36, dim=8):
    rng = np.random.default_rng(seed)
    x = {s: rng.normal(size=(k, dim)).astype(np.float32) for s, k in (("train", n), ("val", 12), ("test", 12))}
    y = {s: rng.uniform(0.1, 0.9, size=(len(v), 2)) for s, v in x.items()}
    return x, y


def test_lambda_is_selected_on_val_only_test_labels_and_test_features_never_enter_the_fit():
    x, y = _regression_data()
    args = ([1e-3, 1e-1, 10.0, 1e3], "l2_mean", True, 1e-6, 4)
    base = scp.fit_ridge_xy(x, y, *args)
    y2 = {**y, "test": 1.0 - y["test"]}                                  # different test labels
    x2 = {**x, "test": x["test"] * 1000 + 7}                             # wildly different test features
    other = scp.fit_ridge_xy(x2, y2, *args)
    assert other["best_lambda_rel"] == base["best_lambda_rel"] and other["val_sweep"] == base["val_sweep"]
    np.testing.assert_array_equal(other["pred"]["val"], base["pred"]["val"])
    y3 = {**y, "val": 1.0 - y["val"]}                                     # val labels DO drive the sweep
    assert scp.fit_ridge_xy(x, y3, *args)["val_sweep"] != base["val_sweep"]


def test_standardisation_uses_train_statistics_only():
    x, y = _regression_data()
    args = ([1e-2], "l2_mean", True, 1e-6, 4)
    a = scp.fit_ridge_xy(x, y, *args)
    x_b = {**x, "val": x["val"] + 5.0}
    b = scp.fit_ridge_xy(x_b, y, *args)
    # the shifted val rows are scored with the unchanged train mean / std: predictions move, the train fit does not
    assert not np.allclose(a["pred"]["val"], b["pred"]["val"])
    np.testing.assert_array_equal(a["pred"]["test"], b["pred"]["test"])


def test_predictions_are_clipped_to_the_unit_square_and_bad_select_metric_raises():
    x, y = _regression_data()
    y = {s: v * 40 - 5 for s, v in y.items()}                            # targets far outside [0, 1]
    fit = scp.fit_ridge_xy(x, y, [1e-6], "mae_mean", True, 1e-6, 4)
    assert fit["pred"]["test"].min() >= 0 and fit["pred"]["test"].max() <= 1
    with pytest.raises(ValueError, match="select_metric"):
        scp.fit_ridge_xy(x, y, [1.0], "accuracy", True, 1e-6, 4)


# ================================================================ the question itself, on synthetic grids

def _blob_features(n, side, dim, rng):
    """[n, side * side, dim] patch maps with a bright blob in channel 0 at a random cell, + the GT (cx, cy)."""
    patches = rng.normal(0, 0.01, size=(n, side * side, dim)).astype(np.float32)
    cells = rng.integers(0, side, size=(n, 2))
    for k, (i, j) in enumerate(cells):
        patches[k, i * side + j, 0] += 1.0
    xy = np.stack([(cells[:, 1] + 0.5) / side, (cells[:, 0] + 0.5) / side], axis=1)
    return patches, xy


def test_spatial_grid_features_localise_but_a_global_pool_cannot():
    rng = np.random.default_rng(5)
    side = 6
    patches, xy = _blob_features(220, side, 2, rng)
    sp = {"train": slice(0, 140), "val": slice(140, 180), "test": slice(180, 220)}
    t = torch.from_numpy(patches)
    results = {}
    for size in (1, 6):
        x = scp.pooled_grid(t, (side, side), size).numpy()
        fit = scp.fit_ridge_xy({s: x[i] for s, i in sp.items()}, {s: xy[i] for s, i in sp.items()},
                               [1e-4, 1e-2, 1.0], "l2_mean", True, 1e-6, block=64)
        results[size] = scp.coordinate_metrics(fit["pred"]["test"], xy[sp["test"]])
    const = scp.coordinate_metrics(scp.constant_prediction((0.5, 0.5), 40), xy[sp["test"]])
    assert results[6]["mae_mean"] < 0.06 and results[6]["cell_accuracy"] > 0.9
    assert results[1]["mae_mean"] > 0.7 * const["mae_mean"]            # a global mean has no layout: ~ the constant
    assert results[6]["macro_f1_non_center"] > 0.85 > const["macro_f1_non_center"] + 0.8


def test_pooled_grid_is_row_major_and_size_one_is_the_mean():
    p = torch.arange(1 * 4 * 2, dtype=torch.float32).reshape(1, 4, 2)    # 2 x 2 grid, D = 2: rows (0,1)(2,3)(4,5)(6,7)
    assert torch.equal(scp.pooled_grid(p, (2, 2), 2), p.reshape(1, 8))
    assert torch.allclose(scp.pooled_grid(p, (2, 2), 1), p.mean(dim=1))
    # 4 x 4 grid pooled to 2 x 2: top-left output cell is the mean of patches (0,0) (0,1) (1,0) (1,1)
    q = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1)
    assert scp.pooled_grid(q, (4, 4), 2).tolist() == [[2.5, 4.5, 10.5, 12.5]]


# ================================================================ kNN-to-normal peak

def test_knn_peak_xy_hand_computed_and_first_on_ties():
    d = np.zeros(6)
    d[4] = 3.0                                    # grid 2 x 3: index 4 -> row 1, column 1 -> (1.5 / 3, 1.5 / 2)
    assert scp.knn_peak_xy(d, (2, 3)) == pytest.approx((0.5, 0.75), abs=TOL)
    assert scp.knn_peak_xy(np.ones(6), (2, 3)) == pytest.approx((0.5 / 3, 0.25), abs=TOL)   # tie -> index 0
    with pytest.raises(ValueError, match="shape"):
        scp.knn_peak_xy(np.zeros(5), (2, 3))
    with pytest.raises(FloatingPointError):
        scp.knn_peak_xy(np.array([0.0, np.nan, 1.0, 0.0, 0.0, 0.0]), (2, 3))


def test_knn_distance_map_matches_brute_force_for_any_chunk_size():
    rng = np.random.default_rng(6)
    patches, bank = rng.normal(size=(9, 5)), rng.normal(size=(23, 5))
    ref = np.sqrt(((patches[:, None] - bank[None]) ** 2).sum(-1)).min(axis=1)
    for chunk in (1, 7, 23, 1000):
        np.testing.assert_allclose(scp.knn_distance_map(patches, bank, chunk), ref, atol=1e-4)


def test_knn_peak_finds_a_planted_anomalous_patch():
    rng = np.random.default_rng(7)
    side, dim = 4, 6
    bank = rng.normal(0, 0.05, size=(200, dim)).astype(np.float32)
    patches = rng.normal(0, 0.05, size=(side * side, dim)).astype(np.float32)
    patches[2 * side + 0] += 3.0                                    # patch (row 2, column 0)
    cx, cy = scp.knn_peak_xy(scp.knn_distance_map(patches, bank, 64), (side, side))
    assert (cx, cy) == pytest.approx((0.5 / 4, 2.5 / 4), abs=TOL)
    assert scp.xy_cell(cx, cy) == (1, 0)  # cy = 2.5/4 = 0.625 falls in [1/3, 2/3) -> middle row 1


# ================================================================ targets from records and masks

def _record(sid, label, anomalous, mask_rel):
    cat, defect = label.split("/")
    return {"sample_id": sid, "label": label, "category": cat, "defect": defect, "is_anomalous": anomalous,
            "mask_relpath": mask_rel}


def test_build_targets_reads_defective_masks_only_in_split_order(tmp_path):
    m = np.zeros((10, 10), dtype=np.uint8)
    m[0:2, 8:10] = 255                                             # cx = 9 / 10, cy = 1 / 10
    Image.fromarray(m).save(tmp_path / "a.png")
    m2 = np.zeros((10, 10), dtype=np.uint8)
    m2[8:10, 0:2] = 255
    Image.fromarray(m2).save(tmp_path / "b.png")
    splits = {"train": [_record("t0", "c/good", False, None), _record("t1", "c/x", True, "a.png")],
              "val": [_record("v0", "c/x", True, "b.png")], "test": [_record("e0", "c/x", True, "a.png")]}
    t = scp.build_targets(splits, tmp_path)
    assert [r["sample_id"] for r in t["train"]["records"]] == ["t1"]
    np.testing.assert_allclose(t["train"]["xy"], [[0.9, 0.1]])
    np.testing.assert_allclose(t["val"]["xy"], [[0.1, 0.9]])
    assert t["test"]["xy"].shape == (1, 2)


def test_build_targets_fails_when_a_defective_image_has_no_mask(tmp_path):
    splits = {"train": [_record("t1", "c/x", True, None)], "val": [], "test": []}
    with pytest.raises(AssertionError, match="no GT mask"):
        scp.build_targets(splits, tmp_path)


def test_constant_records_report_center_and_train_mean():
    y = {"train": np.array([[0.2, 0.2], [0.4, 0.6]]), "val": np.array([[0.5, 0.5]]), "test": np.array([[0.1, 0.9]])}
    c, mean = scp.constant_records(y)
    assert c["key"] == "constant_center" and c["point"] == [0.5, 0.5]
    assert c["test"]["l2_mean"] == pytest.approx(np.hypot(0.4, 0.4))
    assert mean["point"] == pytest.approx([0.3, 0.4])
    assert c["counts"] == {"val": {"expected": 1, "actual": 1}, "test": {"expected": 1, "actual": 1}}


def test_method_record_asserts_prediction_counts():
    y = {"val": np.zeros((3, 2)), "test": np.zeros((2, 2))}
    with pytest.raises(AssertionError, match="predictions"):
        scp.method_record("k", "f", "l", None, y, {"val": np.zeros((3, 2)), "test": np.zeros((1, 2))}, {})


# ================================================================ split

def test_make_split_equals_the_plain_group_split_and_pins_the_protocol(tiny_cfg, toy_records):
    records, _ = toy_records
    splits = scp.make_split(tiny_cfg, copy.deepcopy(records), 0)
    ref = group_split(copy.deepcopy(records), tiny_cfg.split.ratios.to_dict(), tiny_cfg.split.seed)
    assert {s: [r["sample_id"] for r in splits[s]] for s in splits} == {s: [r["sample_id"] for r in ref[s]] for s in ref}
    with pytest.raises(ValueError, match="pinned to seed"):
        scp.make_split(tiny_cfg, records, 1)


def test_make_split_rejects_sanity_shuffle_and_k_shot(tiny_raw, toy_records):
    records, _ = toy_records
    raw = copy.deepcopy(tiny_raw)
    raw["run"]["sanity"] = "permuted_captions"
    with pytest.raises(ValueError, match="plain group split"):
        scp.make_split(validate_config(raw), records, 0)
    raw = copy.deepcopy(tiny_raw)
    raw["split"]["k_shot"] = 2
    with pytest.raises(ValueError, match="plain group split"):
        scp.make_split(validate_config(raw), records, 0)


# ================================================================ stitch-run verification and projector loading

def _toy_run(tmp_path, cfg_raw, split_sizes, mutate=None):
    """A finished-looking stitch run folder: a real projector.pt (production save_projector), a manifest that verifies."""
    cfg = validate_config(cfg_raw)
    torch.manual_seed(0)
    projector = build_projector(cfg, cfg.tiny.vision_hidden, cfg.tiny.llm_hidden)
    run = tmp_path / "sess" / "run_a"
    run.mkdir(parents=True)
    save_projector(projector, run / "projector.pt", {"kind": cfg.projector.kind})
    manifest = {f: None for f in REQUIRED_FIELDS}
    manifest.update({"manifest_version": 1, "run_name": "run_a", "run_kind": "stitch", "status": "completed",
                     "config": cfg.to_dict(), "config_sha256": config_sha256(cfg), "git": {"commit": "abc123"},
                     "data": {"split_sizes": split_sizes}, "counts": {}, "overlays": [], "deviations": [],
                     "freeze_audit": {"passed": True, "parts": ["vision", "llm"], "vision_sha256_before": "a",
                                      "vision_sha256_after": "a", "llm_sha256_before": "b", "llm_sha256_after": "b"},
                     "artifacts": {"projector": {"path": "projector.pt", "sha256": sha256_file(run / "projector.pt"),
                                                 "bytes": 1}}})
    if mutate:
        mutate(manifest)
    (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run, projector


def _sizes(tiny_cfg, records):
    return {s: len(v) for s, v in scp.make_split(tiny_cfg, copy.deepcopy(records), 0).items()}


def test_prepare_run_accepts_a_verified_run_and_load_projector_reproduces_its_weights(tmp_path, tiny_raw, tiny_cfg,
                                                                                     toy_records):
    sizes = _sizes(tiny_cfg, toy_records[0])
    run, projector = _toy_run(tmp_path, tiny_raw, sizes)
    entry = {"key": "a", "label": "A", "session": "sess", "run_name": "run_a", "required": True}
    prep = scp.prepare_run(entry, tmp_path, tiny_cfg, sizes)
    assert prep["projector_sha256"] == sha256_file(run / "projector.pt")
    assert verify_manifest(prep["manifest"], run) == []
    loaded, out_dim = scp.load_run_projector(prep, tiny_cfg.tiny.vision_hidden, "cpu")
    assert out_dim == tiny_cfg.tiny.llm_hidden and not loaded.training
    x = torch.randn(2, 16, tiny_cfg.tiny.vision_hidden)
    assert torch.equal(loaded(x), projector.eval()(x))


@pytest.mark.parametrize("name, mutate, reason", [
    ("fusion", lambda m: m["config"].update(fusion={"kind": "concat"}), "dual-encoder"),
    ("kind", lambda m: m.update(run_kind="linear_probe"), "manifest does not verify|not 'stitch'"),
    ("status", lambda m: m.update(status="failed"), "manifest does not verify"),
    ("sizes", lambda m: m["data"].update(split_sizes={"train": 1, "val": 1, "test": 1}), "split sizes"),
    ("split", lambda m: m["config"]["split"].update(seed=1), "split section differs"),
    ("data", lambda m: m["config"]["data"].update(selection_seed=9), "data signature differs"),
    ("no_artifact", lambda m: m["artifacts"].clear(), "no 'projector' artifact"),
    ("wrong_hash", lambda m: m["artifacts"]["projector"].update(sha256="0" * 64), "does not verify"),
])
def test_prepare_run_skips_a_run_that_cannot_be_probed_as_configured(tmp_path, tiny_raw, tiny_cfg, toy_records, name,
                                                                     mutate, reason):
    sizes = _sizes(tiny_cfg, toy_records[0])
    _toy_run(tmp_path, tiny_raw, sizes, mutate)
    entry = {"key": "a", "label": "A", "session": "sess", "run_name": "run_a", "required": True}
    with pytest.raises(scp.RunSkip, match=reason):
        scp.prepare_run(entry, tmp_path, tiny_cfg, sizes)


def test_prepare_run_skips_a_missing_run_folder(tmp_path, tiny_cfg):
    with pytest.raises(scp.RunSkip, match="no run_manifest.json"):
        scp.prepare_run({"key": "z", "session": "nope", "run_name": "nope", "required": False}, tmp_path, tiny_cfg, {})


def test_prepare_run_skips_a_tampered_projector_file(tmp_path, tiny_raw, tiny_cfg, toy_records):
    sizes = _sizes(tiny_cfg, toy_records[0])
    run, _ = _toy_run(tmp_path, tiny_raw, sizes)
    (run / "projector.pt").write_bytes(b"corrupted")
    with pytest.raises(scp.RunSkip, match="does not verify"):
        scp.prepare_run({"key": "a", "session": "sess", "run_name": "run_a", "required": True}, tmp_path, tiny_cfg, sizes)


def test_load_run_projector_skips_a_checkpoint_that_does_not_fit_the_config(tmp_path, tiny_raw, tiny_cfg, toy_records):
    sizes = _sizes(tiny_cfg, toy_records[0])
    _toy_run(tmp_path, tiny_raw, sizes)
    prep = scp.prepare_run({"key": "a", "session": "sess", "run_name": "run_a", "required": True}, tmp_path, tiny_cfg,
                           sizes)
    with pytest.raises(scp.RunSkip, match="does not fit"):
        scp.load_run_projector(prep, tiny_cfg.tiny.vision_hidden + 1, "cpu")      # wrong D_vis -> shapes differ


def test_projector_out_dim_reads_the_last_linear_of_every_kind():
    for kind, key in (("mlp2", "net.2.weight"), ("linear", "net.weight"), ("cross_attn_resampler", "net.out_proj.weight"),
                      ("pixel_shuffle_mlp", "net.2.weight")):
        assert scp.projector_out_dim(kind, {key: torch.zeros(7, 3)}) == 7


# ================================================================ end to end on the toy fixture

@pytest.fixture
def toy_setup(tmp_path, tiny_raw, tiny_cfg, toy_records):
    """(probe config dict, data_dir, expected defective counts, records) with one verified toy stitch run."""
    records, root = toy_records
    sizes = _sizes(tiny_cfg, records)
    _toy_run(tmp_path / "results", tiny_raw, sizes)
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(tiny_raw), encoding="utf-8")
    cfg = copy.deepcopy(scp.DEFAULT_CONFIG)
    cfg.update(config=str(base), results_root=str(tmp_path / "results"), out_dir=str(tmp_path / "out"),
               lambdas_rel=[1e-2, 1.0, 100.0], gram_block=16, feature_batch_size=5, knn_batch_size=5, knn_bank_chunk=20,
               runs=[{"key": "toy", "label": "toy projector", "session": "sess", "run_name": "run_a", "required": True},
                     {"key": "absent", "label": "missing run", "session": "none", "run_name": "none",
                      "required": False}])
    splits = scp.make_split(tiny_cfg, copy.deepcopy(records), 0)
    counts = {s: sum(r["is_anomalous"] for r in splits[s]) for s in splits}
    return cfg, root.parent, counts, records


def test_toy_gt_centroids_fall_in_the_quadrant_the_caption_names(toy_records, tiny_cfg):
    records, root = toy_records
    splits = scp.make_split(tiny_cfg, copy.deepcopy(records), 0)
    t = scp.build_targets(splits, root)
    seen = 0
    for split in scp.SPLITS:
        for r, (cx, cy) in zip(t[split]["records"], t[split]["xy"]):
            assert 0 < cx < 1 and 0 < cy < 1
            assert (cy < 0.5) == ("top" in r["caption"]) and (cx < 0.5) == ("left" in r["caption"]), r["caption"]
            seen += 1
    assert seen == sum(r["is_anomalous"] for r in records)


def test_run_probe_end_to_end_on_the_toy_fixture(toy_setup):
    cfg, data_dir, counts, _ = toy_setup
    rep = scp.run_probe(cfg, data_dir, "cpu", repo_root=REPO)
    keys = [m["key"] for m in rep["methods"]]
    assert keys[:2] == ["constant_center", "constant_train_mean"]
    # 56 px / patch 14 = 4 x 4 grid: sizes 1 and 3 run, 6 / 8 / 12 / 16 are skipped and listed
    assert {"raw_grid1", "raw_grid3", "proj:toy", "knn_peak"} <= set(keys)
    assert {s["key"] for s in rep["skipped_runs"]} == {"absent"} | {f"raw_grid{s}@56px" for s in (6, 8, 12, 16)}
    assert rep["data"]["n_defective"] == counts
    for m in rep["methods"]:
        assert m["test"]["n"] == counts["test"] and m["val"]["n"] == counts["val"]
        assert m["counts"]["test"] == {"expected": counts["test"], "actual": counts["test"]}
        assert m["test_minus_constant_center"]["l2_mean"] is not None
    proj = next(m for m in rep["methods"] if m["key"] == "proj:toy")
    assert proj["n_tokens"] == 16 and proj["feature_dim"] == 16 * 32               # mlp2: one token per patch
    assert proj["projector_sha256"] == sha256_file(Path(proj["run_dir"]) / "projector.pt")
    assert proj["run_git"] == {"commit": "abc123"} and proj["best_lambda_rel"] in cfg["lambdas_rel"]
    assert next(m for m in rep["methods"] if m["key"] == "raw_grid3")["n_tokens"] == 9
    assert rep["git"]["commit"]
    for m in rep["methods"]:                                                       # all metrics inside the unit square
        assert 0 <= m["test"]["l2_mean"] <= np.sqrt(2) and 0 <= m["test"]["cell_accuracy"] <= 1
    json.dumps(rep)                                                                # fully serialisable


def test_run_probe_is_deterministic(toy_setup):
    cfg, data_dir, _, _ = toy_setup
    a = scp.run_probe(copy.deepcopy(cfg), data_dir, "cpu", repo_root=REPO)
    b = scp.run_probe(copy.deepcopy(cfg), data_dir, "cpu", repo_root=REPO)
    assert [m["test"] for m in a["methods"]] == [m["test"] for m in b["methods"]]


def test_main_writes_json_and_markdown_and_exit_code_follows_required_skips(toy_setup, tmp_path, monkeypatch):
    cfg, data_dir, counts, _ = toy_setup
    cfg_json = tmp_path / "probe.json"
    cfg_json.write_text(json.dumps({k: cfg[k] for k in ("config", "lambdas_rel", "gram_block", "runs")}), encoding="utf-8")
    monkeypatch.chdir(REPO)
    out = tmp_path / "main_out"
    argv = ["--data-dir", str(data_dir), "--device", "cpu", "--config-json", str(cfg_json),
            "--results-root", cfg["results_root"], "--out-dir", str(out)]
    assert scp.main(argv) == 0                                                      # the only skipped run is optional
    rep = json.loads((out / "spatial_probe_report.json").read_text(encoding="utf-8"))
    md = (out / "spatial_probe_report.md").read_text(encoding="utf-8")
    assert rep["counts"]["runs_skipped"] == len(rep["skipped_runs"])
    assert "## Test defects" in md and "`proj:toy`" in md and "`constant_center`" in md and "knn_peak" in md
    assert "## Deviations from spec" in md and "run `absent` (optional) skipped" in md
    runs = [{**r, "required": True} for r in cfg["runs"]]
    cfg_json.write_text(json.dumps({"config": cfg["config"], "lambdas_rel": [1.0], "gram_block": 16, "runs": runs}),
                        encoding="utf-8")
    assert scp.main(argv[:-2] + ["--out-dir", str(tmp_path / "out2")]) == 1        # a required run is skipped


def test_run_probe_fails_instead_of_falling_back_when_the_dataset_cache_is_missing(toy_setup, tmp_path):
    cfg, _, _, _ = toy_setup
    with pytest.raises(FileNotFoundError, match="cached dataset only"):
        scp.run_probe(cfg, tmp_path / "empty_cache", "cpu", repo_root=REPO)


def test_default_config_is_plain_json_data():
    # it is merged with --config-json and written into the report
    assert json.loads(json.dumps(scp.DEFAULT_CONFIG)) == scp.DEFAULT_CONFIG
