"""Leak-proof splitting, k-shot sampling and the image/text permutation used by the sanity run.

The split unit is a *group*: records sharing a canonical source image id or an identical image
SHA256 are merged with union-find, so the same physical image (and all of its QA items) can never
land in two splits. Groups are allocated per label so every label appears in train, val and test.

``holdout_defect_split`` (Wave 6) first removes held-out defect types: every image of such a type goes to test
only, the remaining (seen) images go through the same stratified group split. With ``train_k_shot = k`` (Wave 6.5
few-shot onboarding) k merged groups of each held-out type go to train instead, none to val, the rest to test.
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


def choose_holdout(space: dict[str, list[str]], holdout: dict) -> list[str]:
    """Held-out ``category/defect`` labels, sorted. ``space``: category -> defect names (``good`` excluded).

    ``one_per_category``: each category with >= ``min_defects_in_category`` defect types gives one type,
    ``random.Random(f"{seed}:holdout:{category}").choice(sorted(types))`` (a per-category seed, so adding a category
    never changes another's pick). ``explicit``: the listed labels. Every category must keep a seen defect type.
    """
    if holdout["mode"] == "one_per_category":
        seed = holdout["seed"]
        picks = [f"{cat}/{random.Random(f'{seed}:holdout:{cat}').choice(sorted(space[cat]))}"
                 for cat in sorted(space) if len(space[cat]) >= holdout["min_defects_in_category"]]
        if not picks:
            raise ValueError(f"no category has >= {holdout['min_defects_in_category']} defect types to hold one out")
    else:
        picks = sorted(holdout["explicit"])
        for lab in picks:
            cat, _, defect = lab.partition("/")
            if defect not in space.get(cat, []):
                raise ValueError(f"split.holdout_defects.explicit: {lab!r} is not a defect label of the data")
    for cat in sorted({lab.split("/")[0] for lab in picks}):
        if not set(space[cat]) - {lab.split("/")[1] for lab in picks if lab.split("/")[0] == cat}:
            raise ValueError(f"category {cat} would keep no seen defect type")
    return sorted(picks)


def fewshot_groups(unseen: list[dict], gid: dict[str, str], k: int, seed: int) -> dict[str, list[str]]:
    """held-out label -> the k merged groups it sends to train, ``random.Random(f"{seed}:fewshot:{label}")``.

    Each label needs at least k + 1 groups, so it keeps at least one group in test.
    """
    by_label: dict[str, set[str]] = defaultdict(set)
    for r in unseen:
        by_label[r["label"]].add(gid[r["sample_id"]])
    picks = {}
    for lab in sorted(by_label):
        groups = sorted(by_label[lab])
        if len(groups) < k + 1:
            raise ValueError(f"held-out label {lab!r} has {len(groups)} group(s); train_k_shot={k} needs >= {k + 1} "
                             "(k for train, at least one for test)")
        picks[lab] = sorted(random.Random(f"{seed}:fewshot:{lab}").sample(groups, k))
    return picks


def holdout_defect_split(records: list[dict], ratios: dict, seed: int,
                         holdout: dict) -> tuple[dict[str, list[dict]], dict]:
    """Held-out defect types only in test; the seen images get the stratified ``group_split``.

    Returns the splits and the accounting record for ``run_manifest.json``: the held-out list, the logical labels
    and, per count, ``{expected, actual}``. Raises if a merged group (same source image id or same image hash)
    spans a seen and a held-out record, if a held-out image reaches train or val, or if any count disagrees.
    ``holdout["train_k_shot"] = k`` (optional, Wave 6.5): ``fewshot_groups`` sends k groups of every held-out type to
    train; val still gets none, and the train count must equal the images of exactly those groups.
    """
    space: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r["defect"] != "good":
            space[r["category"]].add(r["defect"])
    held = set(choose_holdout({c: sorted(v) for c, v in space.items()}, holdout))
    gid = merge_groups(records)
    side: dict[str, bool] = {}
    for r in records:
        if side.setdefault(gid[r["sample_id"]], r["label"] in held) != (r["label"] in held):
            raise ValueError(f"merged group {gid[r['sample_id']]} spans seen and held-out records")
    seen = [r for r in records if r["label"] not in held]
    unseen = [r for r in records if r["label"] in held]
    k = holdout.get("train_k_shot")
    shots = fewshot_groups(unseen, gid, k, seed) if k is not None else {}
    shot_groups = {g for gs in shots.values() for g in gs}
    splits = group_split(seen, ratios, seed)
    for r in unseen:
        r["merged_group"] = gid[r["sample_id"]]
    to_train = [r for r in unseen if r["merged_group"] in shot_groups]
    splits["train"] = sorted(splits["train"] + to_train, key=lambda r: r["sample_id"])
    splits["test"] = sorted(splits["test"] + [r for r in unseen if r["merged_group"] not in shot_groups],
                            key=lambda r: r["sample_id"])
    # second, independent check after the split (the first one is the seen/unseen partition above)
    leaked = [r["sample_id"] for r in splits["val"] if r["label"] in held]
    leaked += [r["sample_id"] for r in splits["train"] if r["label"] in held and r["merged_group"] not in shot_groups]
    if leaked:
        raise AssertionError(f"held-out defect images in train/val: {leaked[:5]}")
    for lab, gs in shots.items():  # exactly k groups of each held-out type in train
        got = sorted({r["merged_group"] for r in splits["train"] if r["label"] == lab})
        if got != gs:
            raise AssertionError(f"{lab}: train holds groups {got}, few-shot draw was {gs}")
    assert_no_leakage(splits)

    def n_unseen(split):
        return sum(r["label"] in held for r in splits[split])

    test_seen = len(splits["test"]) - n_unseen("test")
    train_seen = len(splits["train"]) - n_unseen("train")
    counts = {
        "records": {"expected": len(records), "actual": sum(len(splits[s]) for s in SPLITS)},
        "seen_records": {"expected": len(seen), "actual": train_seen + len(splits["val"]) + test_seen},
        "train_unseen": {"expected": len(to_train), "actual": n_unseen("train")},
        "val_unseen": {"expected": 0, "actual": n_unseen("val")},
        "test_unseen": {"expected": len(unseen) - len(to_train), "actual": n_unseen("test")},
        "test_seen": {"expected": len(seen) - train_seen - len(splits["val"]), "actual": test_seen},
    }
    bad = {k: c for k, c in counts.items() if c["expected"] != c["actual"]}
    if bad:
        raise AssertionError(f"held-out split accounting mismatch: {bad}")
    labels = {r["label"] for r in records}
    logical = sorted(holdout["logical_labels"])
    info = {"mode": holdout["mode"], "seed": holdout["seed"],
            "min_defects_in_category": holdout["min_defects_in_category"], "held_out_defects": sorted(held),
            "logical_labels": logical, "logical_held_out": sorted(held & set(logical)),
            "logical_labels_absent_from_data": [lab for lab in logical if lab not in labels],
            "unseen_per_label": {lab: sum(r["label"] == lab for r in unseen) for lab in sorted(held)},
            "train_k_shot": k, "fewshot_train_groups": shots,
            "train_unseen_per_label": {lab: sum(r["label"] == lab for r in to_train) for lab in sorted(held)},
            "counts": counts}
    return splits, info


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
