"""Leak-proof splitting, k-shot sampling and the image/text permutation used by the sanity run.

The split unit is a *group*: records sharing a canonical source image id or an identical image
SHA256 are merged with union-find, so the same physical image (and all of its QA items) can never
land in two splits. Groups are allocated per label so every label appears in train, val and test.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

SPLITS = ("train", "val", "test")


def merge_groups(records: list[dict]) -> dict[str, str]:
    """Union-find over ``group_id`` and ``image_sha256``. Returns sample_id -> merged group id."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for r in records:
        union("g:" + r["group_id"], "h:" + r["image_sha256"])
    return {r["sample_id"]: find("g:" + r["group_id"]) for r in records}


def group_split(records: list[dict], ratios: dict, seed: int) -> dict[str, list[dict]]:
    """Stratified group split. Each label needs >= 3 groups; groups must not mix labels."""
    gid = merge_groups(records)
    group_label: dict[str, str] = {}
    members: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        g = gid[r["sample_id"]]
        if group_label.setdefault(g, r["label"]) != r["label"]:
            raise ValueError(f"group {g} mixes labels {group_label[g]!r} and {r['label']!r}")
        members[g].append(r)
    by_label: dict[str, list[str]] = defaultdict(list)
    for g, lab in group_label.items():
        by_label[lab].append(g)
    assignment: dict[str, str] = {}
    for lab in sorted(by_label):
        groups = sorted(by_label[lab])
        n = len(groups)
        if n < 3:
            raise ValueError(f"label {lab!r} has {n} group(s); a stratified train/val/test split needs >= 3")
        random.Random(f"{seed}:{lab}").shuffle(groups)  # per-label seed: adding a label never reshuffles others
        # floor() keeps val/test at or below their ratio; max(1, .) guarantees every label is evaluated
        n_val = max(1, math.floor(n * ratios["val"]))
        n_test = max(1, math.floor(n * ratios["test"]))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(f"label {lab!r}: {n} groups leave no training group")
        for i, g in enumerate(groups):
            assignment[g] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    out = {s: [] for s in SPLITS}
    for g, split in assignment.items():
        out[split].extend(members[g])
    for s in SPLITS:
        out[s].sort(key=lambda r: r["sample_id"])
        for r in out[s]:
            r["merged_group"] = gid[r["sample_id"]]
    assert_no_leakage(out)
    return out


def assert_no_leakage(splits: dict[str, list[dict]]) -> None:
    """Raise if a merged group, a sample id or an image hash appears in more than one split."""
    for field in ("merged_group", "sample_id", "image_sha256"):
        seen: dict[str, str] = {}
        for s in SPLITS:
            for r in splits[s]:
                prev = seen.setdefault(r[field], s)
                if prev != s:
                    raise AssertionError(f"leakage: {field}={r[field]!r} is in both {prev} and {s}")


def k_shot(train: list[dict], k: int, seed: int) -> list[dict]:
    """Keep ``k`` merged groups per label from the training split."""
    by_label: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in train:
        by_label[r["label"]][r["merged_group"]].append(r)
    kept = []
    for lab in sorted(by_label):
        groups = sorted(by_label[lab])
        if len(groups) < k:
            raise ValueError(f"label {lab!r} has {len(groups)} training group(s) < k_shot={k}")
        rng = random.Random(f"{seed}:kshot:{lab}")
        for g in sorted(rng.sample(groups, k)):
            kept.extend(by_label[lab][g])
    return sorted(kept, key=lambda r: r["sample_id"])


IMAGE_FIELDS = ("image_relpath", "image_sha256")


def permute_images(train: list[dict], seed: int) -> list[dict]:
    """Sanity run: give every training record another record's image (Sattolo's derangement).

    Text targets (caption, MCQ answers, label) stay with the record; only the image moves, so the
    image-text correspondence is broken while the answer distribution is unchanged.
    """
    n = len(train)
    if n < 2:
        raise ValueError("need at least 2 training records to permute")
    perm = list(range(n))
    rng = random.Random(f"{seed}:permute")
    for i in range(n - 1, 0, -1):  # Sattolo: a single n-cycle, hence no fixed point
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    out = []
    for i, r in enumerate(train):
        new = dict(r)
        donor = train[perm[i]]
        for f in IMAGE_FIELDS:
            new[f] = donor[f]
        new["image_from"] = donor["sample_id"]
        out.append(new)
    return out
