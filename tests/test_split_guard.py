"""Leak-proof group split, k-shot sampling and the sanity-run image permutation."""
from __future__ import annotations

import copy
import hashlib

import pytest

from conftest import toy_raw
from src.config import validate_config
from src.data.download_mmad import canonical_source_id
from src.data.split_guard import SPLITS, assert_no_leakage, group_split, k_shot, merge_groups, permute_images
from src.engine.pipeline import make_splits

RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}


def make_records(n_labels: int = 3, per_label: int = 10, shared_hash_pairs: int = 0) -> list[dict]:
    """Synthetic image records; ``shared_hash_pairs`` gives that many pairs of records identical image bytes."""
    recs = []
    for li in range(n_labels):
        for i in range(per_label):
            sid = f"S/cat/image/d{li}/{i:03d}.png"
            recs.append({"sample_id": sid, "label": f"cat/d{li}", "group_id": f"src/cat/d{li}/{i:03d}",
                         "image_sha256": hashlib.sha256(sid.encode()).hexdigest(), "image_relpath": f"images/{sid}",
                         "caption": f"caption {li} {i}", "category": "cat", "defect": f"d{li}"})
    for p in range(shared_hash_pairs):  # same pixels under two different source ids (re-annotated copy)
        a, b = recs[p * 2], recs[p * 2 + 1]
        b["image_sha256"] = a["image_sha256"]
    return recs


def test_no_group_crosses_splits_and_every_label_is_everywhere():
    splits = group_split(make_records(), RATIOS, seed=0)
    assert sum(len(splits[s]) for s in SPLITS) == 30
    for field in ("merged_group", "sample_id", "image_sha256"):
        sets = [{r[field] for r in splits[s]} for s in SPLITS]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), field
    for s in SPLITS:
        assert {r["label"] for r in splits[s]} == {"cat/d0", "cat/d1", "cat/d2"}
    assert [len(splits[s]) for s in SPLITS] == [18, 6, 6]  # 10 groups/label -> 6/2/2


def test_split_is_deterministic_and_seed_dependent():
    a = group_split(make_records(), RATIOS, seed=0)
    b = group_split(make_records(), RATIOS, seed=0)
    c = group_split(make_records(), RATIOS, seed=1)
    ids = lambda sp: {s: [r["sample_id"] for r in sp[s]] for s in SPLITS}  # noqa: E731
    assert ids(a) == ids(b)
    assert ids(a) != ids(c)


def test_identical_pixels_are_merged_into_one_group():
    recs = make_records(shared_hash_pairs=4)
    gid = merge_groups(recs)
    for p in range(4):
        assert gid[recs[p * 2]["sample_id"]] == gid[recs[p * 2 + 1]["sample_id"]]
    splits = group_split(recs, RATIOS, seed=3)
    where = {r["sample_id"]: s for s in SPLITS for r in splits[s]}
    for p in range(4):
        assert where[recs[p * 2]["sample_id"]] == where[recs[p * 2 + 1]["sample_id"]]


def test_same_physical_image_from_two_mmad_subsets_is_one_group():
    assert canonical_source_id("DS-MVTec/bottle/image/broken_large/000.png") == \
        canonical_source_id("MVTec-AD/bottle/test/broken_large/000.png") == "mvtec/bottle/broken_large/000"
    assert canonical_source_id("VisA/candle/test/bad/000.JPG") == "visa/candle/bad/000"


def test_group_with_two_labels_and_too_few_groups_raise():
    recs = make_records(shared_hash_pairs=0)
    recs[1]["image_sha256"] = recs[15]["image_sha256"]  # d0 and d1 records share pixels -> one group, two labels
    with pytest.raises(ValueError, match="mixes labels"):
        group_split(recs, RATIOS, seed=0)
    with pytest.raises(ValueError, match="needs >= 3"):
        group_split(make_records(per_label=2), RATIOS, seed=0)


def test_assert_no_leakage_catches_a_duplicate():
    splits = group_split(make_records(), RATIOS, seed=0)
    splits["test"].append(copy.deepcopy(splits["train"][0]))
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_leakage(splits)


def test_k_shot_keeps_k_training_groups_per_label():
    splits = group_split(make_records(), RATIOS, seed=0)
    kept = k_shot(splits["train"], 2, seed=0)
    assert len(kept) == 6 and {r["label"] for r in kept} == {"cat/d0", "cat/d1", "cat/d2"}
    assert {r["sample_id"] for r in kept} <= {r["sample_id"] for r in splits["train"]}
    assert [r["sample_id"] for r in kept] == [r["sample_id"] for r in k_shot(splits["train"], 2, seed=0)]
    with pytest.raises(ValueError, match="< k_shot"):
        k_shot(splits["train"], 7, seed=0)


def test_permutation_is_a_reproducible_derangement_of_images_only():
    train = group_split(make_records(), RATIOS, seed=0)["train"]
    perm = permute_images(train, seed=0)
    assert all(p["image_relpath"] != r["image_relpath"] for p, r in zip(perm, train))  # no fixed point
    assert sorted(p["image_relpath"] for p in perm) == sorted(r["image_relpath"] for r in train)  # same multiset
    text_only = lambda d: {k: v for k, v in d.items()  # noqa: E731
                           if k not in ("image_relpath", "image_sha256", "image_from")}
    for p, r in zip(perm, train):
        assert text_only(p) == text_only(r)  # caption, label, group: unchanged
        assert p["image_from"] != p["sample_id"]
    assert perm == permute_images(train, seed=0)
    assert perm != permute_images(train, seed=1)
    with pytest.raises(ValueError, match="at least 2"):
        permute_images(train[:1], seed=0)


def test_sanity_config_permutes_train_only_and_keeps_eval_splits(toy_records):
    records, _ = toy_records
    main = make_splits(validate_config(toy_raw()), copy.deepcopy(records))
    sanity = make_splits(validate_config(toy_raw("sanity_permuted_captions.yaml")), copy.deepcopy(records))
    for s in ("val", "test"):
        assert sanity[s] == main[s]
    assert [r["sample_id"] for r in sanity["train"]] == [r["sample_id"] for r in main["train"]]
    assert [r["caption"] for r in sanity["train"]] == [r["caption"] for r in main["train"]]
    assert all(a["image_relpath"] != b["image_relpath"] for a, b in zip(sanity["train"], main["train"]))
    again = make_splits(validate_config(toy_raw("sanity_permuted_captions.yaml")), copy.deepcopy(records))
    assert again == sanity
