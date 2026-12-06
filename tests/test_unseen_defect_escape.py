"""Wave 6: held-out defect split, classify options, the four detectors, the statistics, the GT-mask grid check,
the reading rules and one end-to-end toy run of ``configs/unseen_dinov2_resampler_hires518_2stage.yaml``."""
from __future__ import annotations

import copy
import json
import random
import re

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import CONFIGS, REPO, TOY_OVERLAY, raw_config
from src.config import Cfg, ConfigError, load_config_with_overlays, validate_config
from src.data.defect_dataset import build_task_samples, label_space
from src.data.split_guard import SPLITS, choose_holdout, holdout_defect_split
from src.engine import unseen_eval as ue
from src.utils.manifest import sha256_file, verify_manifest

WAVE6 = "unseen_dinov2_resampler_hires518_2stage.yaml"
WAVE6_LORA = "unseen_dinov2_resampler_hires518_2stage_lora.yaml"
TOY_UNSEEN = CONFIGS / "overlays" / "toy_unseen.yaml"
GIT = {"commit": "f" * 40, "dirty": False, "source": "test"}

# The 86 category/defect labels of DS-MVTec (MMAD commit 13e5c0e4), as listed by the Wave 5 run manifests.
DS_MVTEC = {
    "bottle": ["broken_large", "broken_small", "contamination"],
    "cable": ["bent_wire", "cable_swap", "combined", "cut_inner_insulation", "cut_outer_insulation", "missing_cable",
              "missing_wire", "poke_insulation"],
    "capsule": ["crack", "faulty_imprint", "poke", "scratch", "squeeze"],
    "carpet": ["color", "cut", "hole", "metal_contamination", "thread"],
    "grid": ["bent", "broken", "glue", "metal_contamination", "thread"],
    "hazelnut": ["crack", "cut", "hole", "print"],
    "leather": ["color", "cut", "fold", "glue", "poke"],
    "metal_nut": ["bent", "color", "scratch"],
    "pill": ["color", "combined", "contamination", "crack", "faulty_imprint", "scratch"],
    "screw": ["manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"],
    "tile": ["crack", "glue_strip", "gray_stroke", "oil", "rough"],
    "toothbrush": ["defective"],
    "transistor": ["bent_lead", "cut_lead", "damaged_case", "misplaced"],
    "wood": ["color", "combined", "hole", "liquid", "scratch"],
    "zipper": ["broken_teeth", "combined", "fabric_border", "fabric_interior", "rough", "split_teeth",
               "squeezed_teeth"],
}
SEED0_HELD_OUT = ["bottle/broken_small", "cable/bent_wire", "capsule/scratch", "carpet/color", "grid/thread",
                  "hazelnut/crack", "leather/fold", "metal_nut/bent", "pill/combined", "screw/thread_top", "tile/oil",
                  "transistor/bent_lead", "wood/scratch", "zipper/broken_teeth"]


def wave6_toy_cfg(name: str = WAVE6):
    return load_config_with_overlays(CONFIGS / name, [TOY_OVERLAY, TOY_UNSEEN])


def ucfg(**over) -> Cfg:
    base = {"fpr_budget": 0.1, "ci_level": 0.95, "mcnemar_alpha": 0.05, "cascade_miss_ratio": 0.5,
            "cascade_max_fpr_increase": 0.05, "explain_on": "cascade", "knn_batch_size": 4,
            "grid_words": {"top": ["top", "upper"], "bottom": ["bottom", "lower"], "left": ["left"],
                           "right": ["right"], "center": ["center", "centre", "middle"]}}
    base.update(over)
    return Cfg(base)


# ---------------------------------------------------------------- the locked held-out list

def test_seed0_held_out_list_is_locked_in_configs_and_docs():
    h = raw_config(WAVE6)["split"]["holdout_defects"]
    assert h == raw_config(WAVE6_LORA)["split"]["holdout_defects"]  # both Wave 6 configs hold out the same types
    assert choose_holdout(DS_MVTEC, h) == SEED0_HELD_OUT
    assert sum(len(v) for v in DS_MVTEC.values()) + len(DS_MVTEC) == 86
    doc = (REPO / "docs" / "wave6_unseen_protocol.md").read_text(encoding="utf-8")
    table = re.findall(r"^\| (\w+) \| `(\w+)` \| (structural|logical) \|$", doc, flags=re.M)
    assert [f"{c}/{d}" for c, d, _ in table] == SEED0_HELD_OUT
    logical = set(h["logical_labels"])
    assert [k for c, d, k in table] == ["logical" if f"{c}/{d}" in logical else "structural" for c, d, _ in table]
    assert all(lab.split("/")[1] in DS_MVTEC[lab.split("/")[0]] for lab in logical)  # no typo in the logical list
    for lab in sorted(logical):
        assert f"`{lab}`" in doc


def test_choose_holdout_modes_and_errors():
    space = {"a": ["x", "y", "z"], "b": ["p", "q"], "c": ["only"]}
    picks = choose_holdout(space, {"mode": "one_per_category", "seed": 3, "min_defects_in_category": 2,
                                   "explicit": None, "logical_labels": []})
    assert [p.split("/")[0] for p in picks] == ["a", "b"]  # c has 1 defect type: never held out
    for p in picks:  # the same per-category draw as the docs describe
        cat, defect = p.split("/")
        assert defect == random.Random(f"3:holdout:{cat}").choice(sorted(space[cat]))
    explicit = {"mode": "explicit", "seed": None, "min_defects_in_category": None, "explicit": ["b/q", "a/x"],
                "logical_labels": []}
    assert choose_holdout(space, explicit) == ["a/x", "b/q"]
    with pytest.raises(ValueError, match="not a defect label"):
        choose_holdout(space, {**explicit, "explicit": ["a/nope"]})
    with pytest.raises(ValueError, match="no seen defect"):
        choose_holdout(space, {**explicit, "explicit": ["c/only"]})
    with pytest.raises(ValueError, match="no category"):
        choose_holdout(space, {"mode": "one_per_category", "seed": 0, "min_defects_in_category": 9, "explicit": None,
                               "logical_labels": []})


# ---------------------------------------------------------------- split: zero leakage and accounting

def test_holdout_split_has_zero_leakage_and_exact_accounting(toy_records):
    records, _ = toy_records
    cfg, _ = wave6_toy_cfg()
    splits, info = holdout_defect_split(copy.deepcopy(records), cfg.split.ratios.to_dict(), cfg.split.seed,
                                        cfg.split.holdout_defects.to_dict())
    held = set(info["held_out_defects"])
    assert held == {"gadget/hole", "widget/hole"}
    assert not [r for s in ("train", "val") for r in splits[s] if r["label"] in held]
    n_held = sum(r["label"] in held for r in records)
    assert sum(r["label"] in held for r in splits["test"]) == n_held == 12
    assert sum(len(splits[s]) for s in SPLITS) == len(records)
    assert all(c["expected"] == c["actual"] for c in info["counts"].values())
    assert info["counts"]["train_unseen"] == {"expected": 0, "actual": 0}
    assert info["counts"]["test_unseen"]["actual"] == 12
    assert info["logical_held_out"] == ["widget/hole"]
    assert info["unseen_per_label"] == {"gadget/hole": 6, "widget/hole": 6}
    # every seen label still reaches train, val and test (stratified group split on the seen images)
    seen = {r["label"] for r in records} - held
    for s in SPLITS:
        assert seen <= {r["label"] for r in splits[s]}


def test_holdout_split_refuses_a_group_spanning_seen_and_unseen(toy_records):
    records = copy.deepcopy(toy_records[0])
    held = next(r for r in records if r["label"] == "widget/hole")
    seen = next(r for r in records if r["label"] == "widget/scratch")
    held["image_sha256"] = seen["image_sha256"]  # the same physical image under two labels
    cfg, _ = wave6_toy_cfg()
    with pytest.raises(ValueError, match="spans seen and held-out"):
        holdout_defect_split(records, cfg.split.ratios.to_dict(), cfg.split.seed, cfg.split.holdout_defects.to_dict())


def test_pipeline_split_without_holdout_is_unchanged(toy_records):
    from src.engine.pipeline import make_splits, split_with_holdout
    from conftest import toy_raw

    cfg = validate_config(toy_raw())
    a = make_splits(cfg, copy.deepcopy(toy_records[0]))
    b, info = split_with_holdout(cfg, copy.deepcopy(toy_records[0]))
    assert info is None and {s: [r["sample_id"] for r in a[s]] for s in SPLITS} == \
        {s: [r["sample_id"] for r in b[s]] for s in SPLITS}


# ---------------------------------------------------------------- classify options

def test_classify_options_list_only_seen_labels(toy_records):
    records, _ = toy_records
    cfg, _ = wave6_toy_cfg()
    held = {"gadget/hole", "widget/hole"}
    space = label_space(records, exclude=held)
    assert space == {"gadget": ["good", "scratch"], "widget": ["good", "scratch"]}
    samples = build_task_samples(records, ["classify"], [], cfg.prompt, space, 0, unseen_labels=held)
    for s in samples:
        assert "hole" not in s["options"].values() and "hole" not in s["question"].lower()
        assert "good" in s["options"].values()
        if s["label"] in held:
            assert s["answer"] is None  # correct behaviour: anything but 'good'
        else:
            assert s["options"][s["answer"]] == s["defect"]
    with pytest.raises(ValueError):  # without the held-out set a missing label is still an error
        build_task_samples(records, ["classify"], [], cfg.prompt, space, 0)


# ---------------------------------------------------------------- statistics (known answers)

def test_clopper_pearson_known_answers():
    lo, hi = ue.clopper_pearson(0, 219, 0.95)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 219), abs=1e-9)  # closed form for k = 0
    lo, hi = ue.clopper_pearson(219, 219, 0.95)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 219), abs=1e-9)
    lo, hi = ue.clopper_pearson(9, 219, 0.95)  # Round 2 table: 4.1% (1.9~7.7%)
    assert round(lo, 3) == 0.019 and round(hi, 3) == 0.077
    lo, hi = ue.clopper_pearson(5, 10, 0.95)  # textbook value 0.1871 ~ 0.8129
    assert lo == pytest.approx(0.18709, abs=1e-4) and hi == pytest.approx(0.81291, abs=1e-4)
    with pytest.raises(ValueError):
        ue.clopper_pearson(3, 2, 0.95)


def test_mcnemar_exact_known_answers():
    assert ue.mcnemar_exact(0, 0) == 1.0
    assert ue.mcnemar_exact(0, 6) == pytest.approx(2 * 0.5 ** 6)
    assert ue.mcnemar_exact(1, 1) == 1.0
    assert ue.mcnemar_exact(2, 10) == pytest.approx(2 * (1 + 12 + 66) / 2 ** 12)
    assert ue.mcnemar_exact(10, 2) == ue.mcnemar_exact(2, 10)


def test_lock_threshold_respects_the_budget():
    scores = [0.1 * i for i in range(1, 11)]
    t = ue.lock_threshold(scores, 0.10)
    assert t == pytest.approx(0.9) and sum(s > t for s in scores) == 1
    assert ue.lock_threshold(scores, 0.0) == pytest.approx(1.0)
    assert ue.lock_threshold(scores, 0.25) == pytest.approx(0.8)
    assert ue.lock_threshold([0.5] * 10, 0.1) == 0.5  # ties at t are not flagged: 0 false positives
    thirty = list(range(30))
    assert sum(s > ue.lock_threshold(thirty, 0.1) for s in thirty) == 3  # 0.1 * 30 floors to 3, not 2
    with pytest.raises(ValueError):
        ue.lock_threshold([], 0.1)


def test_auroc_and_p_good():
    assert ue.auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert ue.auroc([0.5, 0.5], [False, True]) == 0.5
    assert ue.auroc([1.0], [True]) is None
    p = ue.p_good({"A": np.log(0.2), "B": np.log(0.6), "C": np.log(0.2)}, {"A": "x", "B": "good", "C": "y"})
    assert p == pytest.approx(0.6)
    with pytest.raises(ValueError, match="good"):
        ue.p_good({"A": 0.0, "B": 0.0}, {"A": "x", "B": "y"})


# ---------------------------------------------------------------- detectors on synthetic rows

def _rows():
    """val: 10 normals; test: 4 normals, 4 seen defects, 6 unseen defects (2 logical)."""
    rows = []
    for i in range(10):
        s = 0.1 * (i + 1)
        rows.append({"split": "val", "is_anomalous": False, "unseen": False, "logical": False,
                     "scores": {"A_vlm": s, "B_probe": s, "C_knn": s}})
    rows.append({"split": "val", "is_anomalous": True, "unseen": False, "logical": False,  # val defects never
                 "scores": {"A_vlm": 99.0, "B_probe": 99.0, "C_knn": 99.0}})          # enter a threshold
    for a in (0.2, 0.5, 0.95, 0.3):  # one test normal over the A threshold
        rows.append({"split": "test", "is_anomalous": False, "unseen": False, "logical": False,
                     "scores": {"A_vlm": a, "B_probe": 0.1, "C_knn": 0.1}})
    for a, c in ((2.0, 0.1), (2.0, 2.0), (0.1, 0.1), (2.0, 0.1)):
        rows.append({"split": "test", "is_anomalous": True, "unseen": False, "logical": False,
                     "scores": {"A_vlm": a, "B_probe": 2.0, "C_knn": c}})
    for a, c, lg in ((0.1, 2.0, False), (0.1, 2.0, False), (0.1, 2.0, True), (0.1, 0.1, True), (2.0, 0.1, False),
                     (0.1, 2.0, False)):
        rows.append({"split": "test", "is_anomalous": True, "unseen": True, "logical": lg,
                     "scores": {"A_vlm": a, "B_probe": 0.1, "C_knn": c}})
    return rows


def test_thresholds_come_from_val_normals_only():
    rows = _rows()
    det = ue.evaluate_detectors(rows, ucfg())
    assert det["thresholds"] == {k: pytest.approx(0.9) for k in ue.SCORED} and det["n_val_normal"] == 10
    shuffled = _rows()
    for r in shuffled:
        if r["split"] == "test":
            r["scores"] = {k: v * 100 for k, v in r["scores"].items()}
    assert ue.evaluate_detectors(shuffled, ucfg())["thresholds"] == det["thresholds"]
    d = det["detectors"]
    assert d["A_vlm"]["val_fpr"]["count"] == 1 and d["A_vlm"]["val_fpr"]["rate"] == pytest.approx(0.1)
    assert d["A_vlm"]["test_fpr"]["count"] == 1 and d["C_knn"]["test_fpr"]["count"] == 0
    assert d["D_cascade"]["test_fpr"]["count"] == 1


def test_miss_rates_subsets_cascade_and_mcnemar():
    rows = _rows()
    det = ue.evaluate_detectors(rows, ucfg())
    m = {k: det["detectors"][k]["miss"] for k in ue.DETECTORS}
    assert (m["A_vlm"]["unseen"]["count"], m["A_vlm"]["unseen"]["n"]) == (5, 6)
    assert m["C_knn"]["unseen"]["count"] == 2
    assert m["D_cascade"]["unseen"]["count"] == 1  # only the (0.1, 0.1) image escapes both
    assert m["A_vlm"]["seen"]["count"] == 1 and m["D_cascade"]["seen"]["count"] == 1
    assert m["C_knn"]["unseen_logical"]["n"] == 2 and m["C_knn"]["unseen_logical"]["count"] == 1
    assert m["C_knn"]["unseen_structural"]["n"] == 4 and m["C_knn"]["unseen_structural"]["count"] == 1
    assert m["A_vlm"]["seen_logical"]["n"] == 0 and m["A_vlm"]["seen_logical"]["rate"] is None
    assert m["A_vlm"]["all"]["n"] == 10
    lo, hi = m["A_vlm"]["unseen"]["ci"]
    assert lo < 5 / 6 < hi
    for r in rows:
        assert r["flags"]["D_cascade"] == (r["flags"]["A_vlm"] or r["flags"]["C_knn"])
    mc = det["mcnemar_A_vs_C_unseen"]
    assert (mc["only_A_catches"], mc["only_C_catches"]) == (1, 4)
    assert mc["p_value"] == pytest.approx(ue.mcnemar_exact(1, 4))
    assert det["detectors"]["D_cascade"]["auroc"] is None
    assert det["detectors"]["B_probe"]["auroc"]["seen"] == 1.0


def test_verdicts_follow_the_written_rules():
    rows = _rows()
    det = ue.evaluate_detectors(rows, ucfg())
    expl = {"n_images": 3, "morphology": {"vlm": {"recall": 0.2}, "knn_captions": {"recall": 0.4}}}
    v = {r["rule"]: r for r in ue.verdicts(det, expl, ucfg())}
    assert v[1]["holds"] is False and v[1]["status"] == "decided"  # C 2 vs A 5 misses, but p = 0.375
    assert v[2]["holds"] is False
    # best single = C (2 misses, test FPR 0); D misses 1 <= 0.5 * 2, D FPR 0.25 - 0 > 0.05 -> fails on FPR
    assert v[3]["evidence"]["best_single"] == "C_knn" and v[3]["holds"] is False
    assert ue.verdicts(det, expl, ucfg(cascade_max_fpr_increase=0.3))[2]["holds"] is True
    assert v[4]["holds"] is True
    assert v[5]["status"] == "pending_multi_seed" and v[5]["holds"] is None
    none = {"n_images": 0, "morphology": {"vlm": {"recall": None}, "knn_captions": {"recall": None}}}
    assert ue.verdicts(det, none, ucfg())[3]["status"] == "insufficient_data"


def test_rule5_aggregate_over_seeds():
    def report(seed, a_seen, c_seen, a_unseen, c_unseen):
        det = {k: {"miss": {"seen": {"rate": s}, "unseen": {"rate": u}}}
               for k, s, u in (("A_vlm", a_seen, a_unseen), ("C_knn", c_seen, c_unseen))}
        return {"run_name": f"r{seed}", "run_seed": seed, "split_seed": 0, "held_out_defects": ["a/x"],
                "unseen_eval": {"fpr_budget": 0.1}, "detectors": det}

    close = ue.aggregate([report(0, 0.05, 0.10, 0.30, 0.10), report(1, 0.06, 0.10, 0.32, 0.10),
                          report(2, 0.04, 0.10, 0.31, 0.10)])
    assert close["holds"] is False and close["reading"] == "ranking stands"
    assert close["seen_miss_range"]["A_vlm"] == pytest.approx(0.02)
    noisy = ue.aggregate([report(0, 0.05, 0.10, 0.20, 0.18), report(1, 0.15, 0.10, 0.22, 0.18)])
    assert noisy["holds"] is True and noisy["unseen_gap_A_minus_C_mean"] == pytest.approx(0.03)
    with pytest.raises(ValueError, match="at least 2"):
        ue.aggregate([report(0, 0.1, 0.1, 0.1, 0.1)])
    with pytest.raises(ValueError, match="duplicate"):
        ue.aggregate([report(0, 0.1, 0.1, 0.1, 0.1), report(0, 0.1, 0.1, 0.1, 0.1)])
    other = report(1, 0.1, 0.1, 0.1, 0.1)
    other["held_out_defects"] = ["a/y"]
    with pytest.raises(ValueError, match="held_out_defects"):
        ue.aggregate([report(0, 0.1, 0.1, 0.1, 0.1), other])


# ---------------------------------------------------------------- GT mask 3x3 grid

@pytest.mark.parametrize("box,cell", [((0, 0, 10, 10), (0, 0)), ((80, 80, 90, 90), (2, 2)), ((45, 45, 55, 55), (1, 1)),
                                      ((5, 80, 15, 95), (0, 2)), ((70, 40, 95, 60), (2, 1))])
def test_mask_grid_cell(tmp_path, box, cell):
    m = np.zeros((99, 99), dtype=np.uint8)
    r0, c0, r1, c1 = box
    m[r0:r1, c0:c1] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(np.stack([m, m, m], axis=-1)).save(path)  # rbg_mask files are RGB
    assert ue.mask_grid_cell(path) == cell


def test_mask_grid_cell_rejects_an_empty_mask(tmp_path):
    path = tmp_path / "empty.png"
    Image.fromarray(np.zeros((9, 9), dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match="empty"):
        ue.mask_grid_cell(path)


@pytest.mark.parametrize("caption,claim", [
    ("A crack at the upper left of the bottle.", ([0], [0])),
    ("The scratch is in the center.", ([1], [1])),
    ("A hole near the upper center region.", ([0], [1])),
    ("Middle left edge has a cut.", ([1], [0])),
    ("Damage along the left side.", (None, [0])),
    ("Spots on the top and bottom rims.", ([0, 2], None)),
    ("No defect is visible on the object.", None),
])
def test_caption_grid_claim(caption, claim):
    assert ue.caption_grid_claim(caption, ucfg().grid_words) == claim


def test_location_hits_and_blind_floor():
    assert ue.claim_hits(([0], [0]), (0, 0)) and not ue.claim_hits(([0], [0]), (0, 1))
    assert ue.claim_hits((None, [0]), (2, 0)) and not ue.claim_hits(None, (1, 1))
    cells = [(0, 0), (1, 0), (2, 0), (1, 1)]
    floor = ue.constant_claim_floor(cells)
    assert floor["hit_rate"] == 0.75 and floor["claim"] == [None, [0]]  # "left" covers 3 of 4
    rep = ue.location_report(["upper left", "nothing", "lower right", "center"], cells, ucfg().grid_words)
    assert rep["n_hits"] == 2 and rep["n_with_location"] == 3 and rep["hit_rate_all"] == 0.5
    assert rep["hit_rate_with_location"] == pytest.approx(2 / 3) and rep["n_both_axes"] == 3


def test_knn_to_normal_map_is_the_nearest_patch_distance():
    bank = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    patches = torch.tensor([[1.0, 0.0], [10.0, 2.0], [5.0, 0.0]])
    assert ue.knn_to_normal_map(patches, bank).tolist() == pytest.approx([1.0, 2.0, 5.0])


def test_probe_margin_separates_good_from_defects():
    rng = np.random.default_rng(0)
    labels = ["w/good"] * 20 + ["w/scratch"] * 20
    x = np.concatenate([rng.normal(0, 1, (20, 6)), rng.normal(3, 1, (20, 6))]).astype(np.float32)
    probe = Cfg({"kind": "ridge", "standardize": True, "std_eps": 1e-6, "logistic_max_iter": 100})
    ev = np.concatenate([rng.normal(0, 1, (5, 6)), rng.normal(3, 1, (5, 6))]).astype(np.float32)
    m = ue.probe_margin_scores(x, labels, ev, ["w"] * 10, probe, 1.0, 0)
    assert m.shape == (10,) and m[5:].min() > m[:5].max()
    with pytest.raises(ValueError, match="seen defect"):
        ue.probe_margin_scores(x, ["w/good"] * 40, ev, ["w"] * 10, probe, 1.0, 0)


# ---------------------------------------------------------------- config schema

def test_holdout_is_optional_and_null_keeps_the_old_behaviour():
    raw = raw_config()
    assert "holdout_defects" not in raw["split"] and validate_config(raw)  # the 16 earlier configs: absent
    raw["split"]["holdout_defects"] = None
    assert validate_config(raw).split.holdout_defects is None


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.pop("unseen_eval"), "requires the unseen_eval section"),
    (lambda r: r["split"].update(holdout_defects=None), "unseen_eval needs split.holdout_defects"),
    (lambda r: r["split"]["holdout_defects"].update(explicit=["bottle/broken_large"]), "explicit must be null"),
    (lambda r: r["split"]["holdout_defects"].update(mode="explicit"), "needs explicit"),
    (lambda r: r["split"]["holdout_defects"].update(min_defects_in_category=1), ">= 2"),
    (lambda r: r["split"]["holdout_defects"].update(logical_labels=["bottle"]), "category/defect"),
    (lambda r: r["split"]["holdout_defects"].update(logical_labels=["bottle/good"]), "category/defect"),
    (lambda r: r["run"].update(sanity="permuted_captions"), "sanity=none"),
    (lambda r: r["eval"].update(split="val"), "eval.split=test"),
    (lambda r: r["data"].update(tasks=["mcq", "classify"]), "caption and classify"),
    (lambda r: r["unseen_eval"].update(fpr_budget=1.0), "fpr_budget"),
    (lambda r: r["unseen_eval"].update(cascade_miss_ratio=0.0), "cascade_miss_ratio"),
    (lambda r: r["unseen_eval"]["grid_words"].update(left=["left", "upper"]), "more than one direction"),
    (lambda r: r["unseen_eval"]["grid_words"].update(left=["Left side"]), "single lower-case"),
])
def test_wave6_cross_field_checks(mutate, match):
    raw = raw_config(WAVE6)
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


def test_explicit_mode_validates():
    raw = raw_config(WAVE6)
    raw["split"]["holdout_defects"].update(mode="explicit", seed=None, min_defects_in_category=None,
                                           explicit=list(SEED0_HELD_OUT))
    assert validate_config(raw).split.holdout_defects.explicit == SEED0_HELD_OUT


def test_wave6_configs_differ_from_their_wave4_5_twins_only_in_the_wave6_blocks():
    for wave6, twin in ((WAVE6, "stitch_dinov2_resampler_hires518_2stage.yaml"),
                        (WAVE6_LORA, "stitch_dinov2_resampler_hires518_2stage_lora.yaml")):
        a, b = raw_config(wave6), raw_config(twin)
        assert a.pop("unseen_eval") and a["split"].pop("holdout_defects")
        a["run"].pop("name"), b["run"].pop("name")
        assert a == b, wave6


# ---------------------------------------------------------------- end to end on the tiny random backend

@pytest.fixture(scope="module")
def wave6_run(tmp_path_factory):
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher
    from src.engine import pipeline as pipeline_mod

    root = tmp_path_factory.mktemp("wave6")
    toy = make_toy_mmad(root / "toy")
    cfg, overlays = wave6_toy_cfg()
    manifest = pipeline_mod.run(cfg, root / "data", root / "out", "cpu", toy_fetcher(toy), GIT, overlays=overlays)
    return cfg, root / "out", manifest


def test_wave6_toy_run_completes_and_verifies(wave6_run):
    cfg, out, m = wave6_run
    assert m["status"] == "completed" and m["run_name"] == "unseen_dinov2_resampler_hires518_2stage__toy_tiny__toy_unseen"
    assert verify_manifest(json.loads((out / "run_manifest.json").read_text(encoding="utf-8")), out) == []
    for name, art in m["artifacts"].items():  # every artifact, incl. the two Wave 6 files, re-hashed
        assert sha256_file(out / art["path"]) == art["sha256"], name
    assert {"unseen_report", "unseen_predictions"} <= set(m["artifacts"])
    audit = m["freeze_audit"]  # frozen DINOv2 and LLM: SHA256 identical from Stage 1 start to Stage 2 end
    assert audit["passed"] and audit["scope"] == "stage1_start_to_stage2_end"
    assert audit["vision_sha256_before"] == audit["vision_sha256_after"]
    assert audit["llm_sha256_before"] == audit["llm_sha256_after"]


def test_wave6_manifest_accounts_for_the_held_out_split(wave6_run):
    _, _, m = wave6_run
    h = m["data"]["holdout"]
    assert h["held_out_defects"] == ["gadget/hole", "widget/hole"]
    for name in ("train_unseen", "val_unseen", "test_unseen", "test_seen", "seen_records", "records"):
        c = m["counts"][f"holdout_{name}"]
        assert c == h["counts"][name] and c["expected"] == c["actual"]
    assert m["counts"]["holdout_train_unseen"]["actual"] == 0 and m["counts"]["holdout_val_unseen"]["actual"] == 0
    assert not {"gadget/hole", "widget/hole"} & (set(m["data"]["split_labels"]["train"])
                                                 | set(m["data"]["split_labels"]["val"]))
    assert m["metrics"]["stage1"]["n_classes"] == 4  # the Stage 1 head never had a held-out class


def test_wave6_classify_predictions_never_offer_a_held_out_label(wave6_run):
    _, out, _ = wave6_run
    preds = [json.loads(x) for x in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    cls = [p for p in preds if p["task"] == "classify"]
    unseen = [p for p in cls if p["label"].endswith("/hole")]
    assert len(unseen) == 12 and all(p["answer"] is None for p in unseen)
    assert all(len(p["letter_logprobs"]) == 2 for p in cls)  # options: good + the one seen defect


def test_wave6_report_thresholds_metrics_and_verdicts(wave6_run):
    cfg, out, m = wave6_run
    rep = json.loads((out / "unseen_report.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (out / "unseen_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rep["n_images"]["test_unseen_defect"] == 12 and rep["n_images"]["test"] == m["data"]["split_sizes"]["test"]
    assert len(rows) == m["data"]["split_sizes"]["val"] + m["data"]["split_sizes"]["test"]
    val_normal = [r for r in rows if r["split"] == "val" and not r["is_anomalous"]]
    for d in ue.SCORED:  # thresholds re-derived from the val normal rows alone
        assert rep["thresholds"][d] == pytest.approx(ue.lock_threshold([r["scores"][d] for r in val_normal],
                                                                       cfg.unseen_eval.fpr_budget))
        assert rep["detectors"][d]["val_fpr"]["rate"] <= cfg.unseen_eval.fpr_budget + 1e-12
    for r in rows:
        assert r["flags"]["D_cascade"] == (r["flags"]["A_vlm"] or r["flags"]["C_knn"])
        assert 0.0 <= r["scores"]["A_vlm"] <= 1.0 and r["scores"]["C_knn"] >= 0.0
    test_unseen = [r for r in rows if r["split"] == "test" and r["unseen"]]
    assert all(tuple(r["gt_cell"]) in {(a, b) for a in range(3) for b in range(3)} for r in test_unseen)
    assert {r["logical"] for r in test_unseen} == {True, False}  # toy_unseen marks widget/hole as logical
    assert rep["detectors"]["A_vlm"]["miss"]["unseen_logical"]["n"] == 6
    assert [v["rule"] for v in rep["verdicts"]] == [1, 2, 3, 4, 5]
    assert set(rep["explanation"]["vlm_misclassification"]) == {"gadget/hole", "widget/hole"}
    assert sum(rep["explanation"]["vlm_misclassification"]["widget/hole"].values()) == 6
    assert m["metrics"]["unseen"]["verdicts"]["rule5"]["status"] == "pending_multi_seed"


def test_verify_manifest_flags_a_missing_unseen_report(wave6_run):
    _, out, m = wave6_run
    broken = copy.deepcopy(m)
    del broken["artifacts"]["unseen_report"]
    assert any("unseen_report" in p for p in verify_manifest(broken, out))
    broken = copy.deepcopy(m)
    broken["data"]["holdout"]["counts"]["val_unseen"]["actual"] = 1
    assert any("held-out" in p for p in verify_manifest(broken, out))


def test_compare_sessions_reads_a_wave6_run(wave6_run):
    from colab.compare_sessions import parse_classify

    _, out, m = wave6_run
    rows = [json.loads(x) for x in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    parsed = parse_classify(m, rows)  # raises if the rebuilt seen-only options or the Macro-F1 disagree
    unseen = [v for v in parsed.values() if v["label"].endswith("/hole")]
    assert len(unseen) == 12 and all(not v["correct"] and v["p_true"] is None for v in unseen)


def test_aggregate_cli_combines_seed_reports(wave6_run, tmp_path):
    _, out, _ = wave6_run
    rep = json.loads((out / "unseen_report.json").read_text(encoding="utf-8"))
    paths = []
    for seed in (0, 1, 2):
        p = tmp_path / f"seed{seed}.json"
        p.write_text(json.dumps({**rep, "run_seed": seed, "run_name": f"x__seed{seed}"}), encoding="utf-8")
        paths.append(str(p))
    assert ue.main(["aggregate", "--reports", *paths, "--out", str(tmp_path / "rule5.json")]) == 0
    res = json.loads((tmp_path / "rule5.json").read_text(encoding="utf-8"))
    assert res["n_seeds"] == 3 and res["holds"] is False  # identical seeds: range 0 is never above the gap
