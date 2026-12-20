"""scripts/eval_promptable_oneshot.py: episodes, prompts, thresholds, metrics and the four arms' scorer protocol.

The pure core (settings, episode building, prompt formatting, thresholding, metric aggregation) runs on synthetic
records and stub scorers: no weights, no GPU. Expected numbers in the metric tests are worked out by hand in the
comments, not recomputed with the code under test. The adapters (``PromptedLetterScorer``,
``MultiImageNativeScorer``, ``build_dino_scorer``) are checked against fake HF pieces and the repo's tiny random
stitched model, so the real ``StitchedScorer`` / ``NativeVLMScorer`` letter-scoring code runs on CPU.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from conftest import CONFIGS, REPO, TOY_OVERLAY, toy_raw
from scripts import eval_promptable_oneshot as eo
from src.config import load_config_with_overlays, validate_config
from src.data.split_guard import holdout_defect_split
from src.engine.unseen_eval import lock_threshold

SETTINGS_PATH = REPO / "configs" / "eval" / "eval_promptable_oneshot.yaml"
WRAPPER = "{question}\n{options}\nAnswer with the option letter only."
OPTION_FORMAT = "{letter}. {text}"


def settings(**episodes) -> dict:
    s = copy.deepcopy(eo.load_settings(SETTINGS_PATH))
    s["episodes"].update(episodes)
    return s


PROMPTS = settings()["prompts"]


# ---------------------------------------------------------------- synthetic records

def rec(sid, category, defect, group=None):
    return {"sample_id": sid, "image_relpath": f"{category}/{sid}.png", "image_sha256": f"sha-{sid}",
            "merged_group": group or f"g-{sid}", "category": category, "defect": defect,
            "label": f"{category}/{defect}", "is_anomalous": defect != "good"}


def synthetic_splits() -> dict[str, list[dict]]:
    """metal_nut: held-out bent (8 test images in 7 groups) and flip (5), seen scratch / color; pill: held-out combined
    (5), seen crack; wood: held-out scratch with only 2 positive groups (cannot give 3 references)."""
    s = {"train": [], "val": [], "test": []}
    s["test"] += [rec(f"mn_bent_{i}", "metal_nut", "bent") for i in range(7)]
    s["test"].append(rec("mn_bent_7", "metal_nut", "bent", group="g-mn_bent_0"))  # 2nd image of group 0
    s["test"] += [rec(f"mn_flip_{i}", "metal_nut", "flip") for i in range(5)]
    s["test"] += [rec(f"mn_good_t{i}", "metal_nut", "good") for i in range(4)]
    s["test"] += [rec(f"mn_scratch_t{i}", "metal_nut", "scratch") for i in range(3)]
    s["test"] += [rec(f"mn_color_t{i}", "metal_nut", "color") for i in range(2)]
    s["val"] += [rec(f"mn_good_v{i}", "metal_nut", "good") for i in range(3)]
    s["train"] += [rec(f"mn_good_r{i}", "metal_nut", "good") for i in range(5)]
    s["train"] += [rec(f"mn_scratch_r{i}", "metal_nut", "scratch") for i in range(2)]
    s["test"] += [rec(f"pl_comb_{i}", "pill", "combined") for i in range(5)]
    s["test"] += [rec(f"pl_good_t{i}", "pill", "good") for i in range(2)]
    s["test"] += [rec(f"pl_crack_t{i}", "pill", "crack") for i in range(2)]
    s["val"] += [rec(f"pl_good_v{i}", "pill", "good") for i in range(2)]
    s["train"] += [rec(f"pl_good_r{i}", "pill", "good") for i in range(4)]
    s["test"] += [rec(f"wd_scr_{i}", "wood", "scratch") for i in range(2)]
    s["test"] += [rec("wd_good_t0", "wood", "good"), rec("wd_hole_t0", "wood", "hole")]
    return s


HELD = ["metal_nut/bent", "metal_nut/flip", "pill/combined", "wood/scratch"]


@pytest.fixture
def built():
    eps, skipped = eo.build_episodes(synthetic_splits(), HELD, settings()["episodes"], seed=0)
    return eps, skipped


def jitter(r) -> float:
    return int(hashlib.sha256(r.request_id.encode()).hexdigest()[:6], 16) / 0xFFFFFF * 0.2 - 0.1


def oracle(r) -> float:
    """Answers Yes only for the true condition on a positive image; follows the prompt."""
    return (3.0 if r.role == "pos" and r.kind == "verify" else -3.0) + jitter(r)


def blind(r) -> float:
    """Decides by the image alone: ignores which prompt was asked."""
    return (3.0 if r.role == "pos" else -3.0) + jitter(r)


class StubScorer:
    def __init__(self, fn, uses_references=True, supports_prompt_swap=True, name="stub"):
        self.fn, self.name = fn, name
        self.uses_references, self.supports_prompt_swap = uses_references, supports_prompt_swap
        self.calls: list[list] = []

    def score(self, requests):
        self.calls.append(list(requests))
        return [self.fn(r) for r in requests]


def all_requests(eps):
    return [r for ep in eps for r in eo.episode_requests(ep)]


# ---------------------------------------------------------------- 1. settings

def test_shipped_settings_validate_and_hash_is_stable():
    s = eo.load_settings(SETTINGS_PATH)
    assert s["expected"]["n_held_out_types"] == 14 and s["metrics"]["fpr_budgets"] == [0.05, 0.1]
    assert eo.settings_sha256(s) == eo.settings_sha256(copy.deepcopy(s))
    changed = copy.deepcopy(s)
    changed["run"]["seed"] += 1
    assert eo.settings_sha256(changed) != eo.settings_sha256(s)


@pytest.mark.parametrize("edit, match", [
    (lambda s: s.update(extra=1), "unknown keys"),
    (lambda s: s["metrics"].pop("fpr_budgets"), "missing keys"),
    (lambda s: s["episodes"].update(n_ref_draws=True), "n_ref_draws"),          # bool is not an int here
    (lambda s: s["episodes"].update(n_ref_draws=0), "must be >= 1"),
    (lambda s: s["episodes"].update(query_split="dev"), "one of"),
    (lambda s: s["episodes"].update(calibration_split="test"), "differ from"),
    (lambda s: s["episodes"].update(normal_ref_split="test"), "normal_ref_split"),
    (lambda s: s["episodes"].update(normal_ref_split="val"), "normal_ref_split"),
    (lambda s: s["metrics"].update(fpr_budgets=[0.05, 1.0]), "fpr_budgets"),
    (lambda s: s["metrics"].update(fpr_budgets=[0.1, 0.1]), "fpr_budgets"),
    (lambda s: s["metrics"].update(fpr_budgets=[]), "fpr_budgets"),
    (lambda s: s["metrics"].update(headline_scope="global"), "one of"),
    (lambda s: s["prompts"].update(no_text="Yes."), "must differ"),
    (lambda s: s["prompts"].update(condition_question="Does it show {condition}?"), "exactly the fields"),
    (lambda s: s["prompts"].update(ref_normal_text="{object} {condition}"), "exactly the fields"),
    (lambda s: s["dinov2"].update(pooling=["cls", "median"]), "pooling"),
    (lambda s: s["dinov2"].update(score="euclid"), "one of"),
])
def test_invalid_settings_raise(edit, match):
    raw = copy.deepcopy(eo.load_settings(SETTINGS_PATH))
    edit(raw)
    with pytest.raises(ValueError, match=match):
        eo.validate_settings(raw)


# ---------------------------------------------------------------- 2. episodes

def test_types_with_enough_material_get_one_episode_per_draw_and_the_rest_are_skipped(built):
    eps, skipped = built
    assert sorted({e.label for e in eps}) == ["metal_nut/bent", "metal_nut/flip", "pill/combined"]
    assert [e.draw for e in eps if e.label == "pill/combined"] == [0, 1, 2]
    assert [s["label"] for s in skipped] == ["wood/scratch"]
    assert "2 positive group(s)" in skipped[0]["reason"] and "3 distinct references" in skipped[0]["reason"]
    acct = eo.accounting(HELD, eps, skipped, settings() | {"expected": {"n_held_out_types": 4}})
    assert acct["n_types_evaluated"] == 3 and acct["n_types_skipped"] == 1 and acct["n_episodes"] == 9


def test_accounting_asserts_the_expected_type_count_and_full_coverage(built):
    eps, skipped = built
    with pytest.raises(AssertionError, match="n_held_out_types"):
        eo.accounting(HELD, eps, skipped, settings())                       # shipped settings expect 14 types
    with pytest.raises(AssertionError, match="either in an episode or in skipped_types"):
        eo.accounting(HELD, eps, [], settings() | {"expected": {"n_held_out_types": 4}})


def test_roles_come_from_the_right_splits_and_categories(built):
    eps, _ = built
    splits = synthetic_splits()
    where = {r["image_relpath"]: s for s, rows in splits.items() for r in rows}
    for ep in eps:
        assert all(r["label"] == ep.label and where[r["image_relpath"]] == "test" for r in ep.positives)
        assert all(r["label"].startswith(ep.category + "/good") and where[r["image_relpath"]] == "test"
                   for r in ep.easy_negatives)
        assert all(where[r["image_relpath"]] == "val" and r["label"] == f"{ep.category}/good" for r in ep.val_normals)
        assert where[ep.normal_ref] == "train" and ep.normal_ref.startswith(ep.category + "/")
        assert where[ep.pos_ref] == "test" and ep.pos_ref in {r["image_relpath"] for r in splits["test"] if r["label"] == ep.label}


def test_hard_negatives_are_seen_defects_of_the_same_object_only(built):
    eps, _ = built
    bent = next(e for e in eps if e.label == "metal_nut/bent")
    labels = {r["label"] for r in bent.hard_negatives}
    assert labels == {"metal_nut/scratch", "metal_nut/color"}               # not good, not bent, not the held-out flip
    assert len(bent.hard_negatives) == 5 and len(bent.easy_negatives) == 4 and len(bent.val_normals) == 3
    pill = next(e for e in eps if e.label == "pill/combined")
    assert {r["label"] for r in pill.hard_negatives} == {"pill/crack"}


def test_reference_group_is_removed_from_the_queries_and_refs_differ_between_draws(built):
    eps, _ = built
    bent = [e for e in eps if e.label == "metal_nut/bent"]
    splits = synthetic_splits()
    by_path = {r["image_relpath"]: r for rows in splits.values() for r in rows}
    for e in bent:
        ref = by_path[e.pos_ref]
        assert all(by_path[r["image_relpath"]]["merged_group"] != ref["merged_group"] for r in e.positives)
        assert len(e.positives) == (6 if ref["merged_group"] == "g-mn_bent_0" else 7)   # 8 images, the ref's group out
    assert len({e.pos_ref for e in bent}) == 3 and len({e.normal_ref for e in bent}) == 3
    assert len({by_path[e.pos_ref]["merged_group"] for e in bent}) == 3


def test_episodes_are_deterministic_in_the_seed(built):
    eps, _ = built
    again, _ = eo.build_episodes(synthetic_splits(), HELD, settings()["episodes"], seed=0)
    assert [(e.episode_id, e.pos_ref, e.normal_ref, e.wrong_conditions) for e in eps] == \
        [(e.episode_id, e.pos_ref, e.normal_ref, e.wrong_conditions) for e in again]
    other, _ = eo.build_episodes(synthetic_splits(), HELD, settings()["episodes"], seed=1)
    assert [e.pos_ref for e in eps] != [e.pos_ref for e in other]
    reordered = {k: v[::-1] for k, v in synthetic_splits().items()}          # row order must not matter
    shuffled, _ = eo.build_episodes(reordered, HELD[::-1], settings()["episodes"], seed=0)
    assert [(e.episode_id, e.pos_ref, e.normal_ref) for e in eps] == [(e.episode_id, e.pos_ref, e.normal_ref) for e in shuffled]


@pytest.mark.parametrize("drop, reason", [
    ("hard", "hard negative image(s), 1 needed"),
    ("easy", "easy negative image(s), 1 needed"),
    ("val", "val normal image(s), 1 needed"),
    ("train", "normal image(s) in train, 3 references needed"),
])
def test_a_type_missing_a_role_is_skipped_with_its_reason(drop, reason):
    s = synthetic_splits()
    keep = {"hard": lambda r: not (r["category"] == "pill" and r["defect"] == "crack"),
            "easy": lambda r: not (r["category"] == "pill" and r["defect"] == "good"),
            "val": lambda r: True, "train": lambda r: True}[drop]
    s["test"] = [r for r in s["test"] if keep(r)]
    if drop == "val":
        s["val"] = [r for r in s["val"] if r["category"] != "pill"]
    if drop == "train":
        s["train"] = [r for r in s["train"] if r["category"] != "pill"]
    _, skipped = eo.build_episodes(s, ["pill/combined"], settings()["episodes"], seed=0)
    assert len(skipped) == 1 and skipped[0]["label"] == "pill/combined" and reason in skipped[0]["reason"]


def test_min_positives_counts_what_is_left_after_the_reference():
    _, skipped = eo.build_episodes(synthetic_splits(), ["pill/combined"], settings(min_positives=5)["episodes"], 0)
    assert skipped and "positive(s) left after the reference, 5 needed" in skipped[0]["reason"]
    eps, skipped = eo.build_episodes(synthetic_splits(), ["pill/combined"], settings(min_positives=4)["episodes"], 0)
    assert not skipped and all(len(e.positives) == 4 for e in eps)


def test_leakage_guard_catches_a_reference_that_is_also_a_query(built):
    eps, _ = built
    ep = eps[0]
    eo.assert_episode_clean(ep)
    with pytest.raises(AssertionError, match="reference image is also a query"):
        eo.assert_episode_clean(dataclasses.replace(ep, pos_ref=ep.positives[0]["image_relpath"]))
    with pytest.raises(AssertionError, match="reference image is also a query or calibration"):
        eo.assert_episode_clean(dataclasses.replace(ep, normal_ref=ep.val_normals[0]["image_relpath"]))
    with pytest.raises(AssertionError, match="calibration image is also a query"):
        eo.assert_episode_clean(dataclasses.replace(ep, val_normals=ep.val_normals + ep.easy_negatives[:1]))
    with pytest.raises(AssertionError, match="queried in two roles"):
        eo.assert_episode_clean(dataclasses.replace(ep, hard_negatives=ep.hard_negatives + ep.easy_negatives[:1]))
    with pytest.raises(AssertionError, match="same image"):
        eo.assert_episode_clean(dataclasses.replace(ep, normal_ref=ep.pos_ref))


def test_requests_cover_every_role_once_and_swaps_only_for_positives(built):
    eps, _ = built
    ep = next(e for e in eps if e.label == "metal_nut/bent")
    reqs = eo.episode_requests(ep)
    n_pos, n_easy, n_hard, n_val = (len(ep.positives), len(ep.easy_negatives), len(ep.hard_negatives),
                                    len(ep.val_normals))
    assert len(reqs) == n_pos + n_easy + n_hard + n_val + 2 * n_pos == eo.expected_request_count([ep], True)
    assert eo.expected_request_count([ep], False) == n_pos + n_easy + n_hard + n_val
    assert len({r.request_id for r in reqs}) == len(reqs)
    verify = [r for r in reqs if r.kind == "verify"]
    assert {r.role for r in verify} == {"pos", "easy_neg", "hard_neg", "val_normal"}
    assert all(r.role == "pos" for r in reqs if r.kind != "verify")
    assert all(r.pos_refs == (ep.pos_ref,) and r.normal_refs == (ep.normal_ref,) and r.ref_condition == ep.label
               for r in reqs)
    for r in reqs:
        if r.kind == "wrong_condition":
            assert r.condition != ep.label and r.condition in {"metal_nut/scratch", "metal_nut/color"}
            assert not r.negated
        elif r.kind == "negated":
            assert r.condition == ep.label and r.negated
        else:
            assert r.condition == ep.label and not r.negated


# ---------------------------------------------------------------- 3. prompts

def test_condition_and_object_text():
    assert eo.condition_text("bottle/broken_small") == "broken small" and eo.condition_text("hole") == "hole"
    assert eo.object_text("metal_nut") == "metal nut"
    assert eo.fpr_key(0.05) == "fpr_0.05" and eo.fpr_key(0.1) == "fpr_0.1"


def test_option_order_is_deterministic_complete_and_not_always_the_same(built):
    eps, _ = built
    reqs = all_requests(eps)
    for r in reqs[:5]:
        assert eo.option_order(r.request_id, PROMPTS) == eo.option_order(r.request_id, PROMPTS)
    orders = [eo.option_order(r.request_id, PROMPTS) for r in reqs]
    assert all(sorted(o.values()) == ["No.", "Yes."] and list(o) == ["A", "B"] for o in orders)
    assert {o["A"] for o in orders} == {"Yes.", "No."}                        # the letter does not encode the answer
    other = dict(PROMPTS, option_seed=1)
    assert [eo.option_order(r.request_id, other) for r in reqs] != orders


def test_prompt_text_names_the_condition_object_and_options_in_the_wrapper(built):
    eps, _ = built
    ep = next(e for e in eps if e.label == "metal_nut/bent")
    reqs = {(r.kind, r.sample_id): r for r in eo.episode_requests(ep)}
    sid = ep.positives[0]["sample_id"]
    q, options, yes = eo.format_request_prompt(reqs[("verify", sid)], PROMPTS, WRAPPER, OPTION_FORMAT)
    assert 'This is an image of a metal nut. Does it show the defect "bent"?' in q
    assert q.endswith("Answer with the option letter only.") and options[yes] == "Yes."
    assert "\n".join(f"{k}. {v}" for k, v in options.items()) in q
    qn, _, _ = eo.format_request_prompt(reqs[("negated", sid)], PROMPTS, WRAPPER, OPTION_FORMAT)
    assert 'Is it free of the defect "bent"?' in qn and "Does it show" not in qn
    qw, _, _ = eo.format_request_prompt(reqs[("wrong_condition", sid)], PROMPTS, WRAPPER, OPTION_FORMAT)
    wrong = reqs[("wrong_condition", sid)].condition.split("/")[1]
    assert f'Does it show the defect "{wrong}"?' in qw and '"bent"' not in qw


def test_content_plan_zero_shot_is_query_then_question_and_one_shot_adds_both_references(built):
    eps, _ = built
    ep = next(e for e in eps if e.label == "metal_nut/bent")
    reqs = {(r.kind, r.sample_id): r for r in eo.episode_requests(ep)}
    sid = ep.positives[0]["sample_id"]
    r = reqs[("verify", sid)]
    zero = eo.request_to_sample(r, PROMPTS, WRAPPER, OPTION_FORMAT, include_refs=False)
    assert zero["content_plan"] == [("image", r.query), ("text", zero["question"])]
    one = eo.request_to_sample(r, PROMPTS, WRAPPER, OPTION_FORMAT, include_refs=True)
    plan = one["content_plan"]
    assert [k for k, _ in plan] == ["text", "image", "text", "image", "text", "image", "text"]
    assert [v for k, v in plan if k == "image"] == [ep.pos_ref, ep.normal_ref, r.query]   # positive, normal, query
    assert plan[0][1] == 'Reference 1 (a metal nut that shows the defect "bent"):'
    assert plan[2][1] == "Reference 2 (a normal metal nut without any defect):" and plan[4][1] == "Query image:"
    assert plan[-1] == ("text", one["question"]) and zero["question"] == one["question"]
    # a wrong-condition swap changes the question only: the reference still says what it really shows
    w = eo.request_to_sample(reqs[("wrong_condition", sid)], PROMPTS, WRAPPER, OPTION_FORMAT, include_refs=True)
    assert 'defect "bent"' in w["content_plan"][0][1] and w["question"] != one["question"]
    assert one["sample_id"] == r.request_id and one["answer"] is None and one["image_relpath"] == r.query
    with pytest.raises(ValueError, match="exactly one positive and one normal"):
        eo.content_plan(dataclasses.replace(r, normal_refs=()), PROMPTS, "q", include_refs=True)


def test_plan_to_messages_orders_placeholders_like_the_images():
    plan = [("text", "ref"), ("image", "a.png"), ("image", "b.png"), ("text", "ask")]
    messages, images = eo.plan_to_messages("SYS", plan)
    assert images == ["a.png", "b.png"]
    assert messages[0] == {"role": "system", "content": [{"type": "text", "text": "SYS"}]}
    assert [c["type"] for c in messages[1]["content"]] == ["text", "image", "image", "text"]
    with pytest.raises(ValueError, match="unknown content part"):
        eo.plan_to_messages("S", [("audio", "x")])
    with pytest.raises(ValueError, match="at least one image"):
        eo.plan_to_messages("S", [("text", "x")])


def test_yes_margin_is_independent_of_the_letter_order():
    assert eo.yes_margin({"A": -0.5, "B": -2.5}, "A") == pytest.approx(2.0)
    assert eo.yes_margin({"A": -0.5, "B": -2.5}, "B") == pytest.approx(-2.0)
    with pytest.raises(ValueError, match="exactly two"):
        eo.yes_margin({"A": -1.0, "B": -1.0, "C": -1.0}, "A")
    with pytest.raises(ValueError, match="exactly two"):
        eo.yes_margin({"A": -1.0, "B": -1.0}, "C")
    with pytest.raises(FloatingPointError):
        eo.yes_margin({"A": float("-inf"), "B": -1.0}, "A")


# ---------------------------------------------------------------- 4. DINOv2 prototype

def test_prototype_score_known_answers():
    e1, e2, e3 = np.eye(3)
    assert eo.prototype_score(e1, [e1], [e2], "diff") == pytest.approx(1.0)       # cos 1 - cos 0
    assert eo.prototype_score(e2, [e1], [e2], "diff") == pytest.approx(-1.0)
    assert eo.prototype_score(e3, [e1], [e2], "diff") == pytest.approx(0.0)
    assert eo.prototype_score(e2, [e1], [e2], "pos_cos") == pytest.approx(0.0)
    q = np.array([1.0, 1.0, 0.0])
    assert eo.prototype_score(q, [e1], [e2], "diff") == pytest.approx(0.0)         # equally far from both
    assert eo.prototype_score(q, [e1], [e2], "pos_cos") == pytest.approx(1 / math.sqrt(2))
    assert eo.prototype_score(7.5 * q, [3.0 * e1], [0.1 * e2], "diff") == pytest.approx(0.0)  # scale invariant
    # a prototype is the normalised mean of the unit reference vectors
    assert eo.prototype_score(q, [e1, e2], [e3], "pos_cos") == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least one positive and one normal"):
        eo.prototype_score(q, [], [e2], "diff")
    with pytest.raises(FloatingPointError):
        eo.prototype_score(np.zeros(3), [e1], [e2], "diff")
    with pytest.raises(ValueError, match="unknown prototype score mode"):
        eo.prototype_score(q, [e1], [e2], "l2")


def test_dino_scorer_uses_features_of_query_and_refs_and_refuses_counterfactuals(built):
    eps, _ = built
    ep = next(e for e in eps if e.label == "pill/combined")
    seen = []

    def feature_fn(relpaths):
        seen.append(list(relpaths))
        vec = {ep.pos_ref: [1.0, 0.0], ep.normal_ref: [0.0, 1.0]}
        return {p: np.array(vec.get(p, [1.0, 0.1 * i])) for i, p in enumerate(relpaths)}

    scorer = eo.DinoPrototypeScorer("dinov2_oneshot", feature_fn, "diff")
    verify = [r for r in eo.episode_requests(ep) if r.kind == "verify"]
    out = scorer.score(verify)
    assert len(out) == len(verify) and all(math.isfinite(v) for v in out)
    assert len(seen) == 1 and seen[0] == sorted(set(seen[0]))                 # one feature call, deduplicated
    assert {r.query for r in verify} | {ep.pos_ref, ep.normal_ref} == set(seen[0])
    assert not scorer.supports_prompt_swap and scorer.uses_references
    with pytest.raises(ValueError, match="no prompt to swap"):
        scorer.score(eo.episode_requests(ep))


# ---------------------------------------------------------------- 5. thresholds and metrics, known answers

def test_locked_thresholds_follow_lock_threshold_on_val_normals_only():
    val = [0.82, 0.45, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05, 0.0, 0.0]            # n = 10
    t = eo.locked_thresholds(val, [0.05, 0.1])
    assert t == {"fpr_0.05": 0.82, "fpr_0.1": 0.45}                          # k = 0 -> max, k = 1 -> 2nd largest
    assert t["fpr_0.1"] == lock_threshold(val, 0.1)
    flagged = sum(v > t["fpr_0.1"] for v in val)
    assert flagged <= 1                                                      # the val FPR never exceeds the budget


def test_threshold_stats_and_contrast_known_answers():
    pos, neg = np.array([0.9, 0.8, 0.4]), np.array([0.5, 0.3, 0.2, 0.1])
    st = eo.threshold_stats(pos, neg, 0.45)                                  # pos above: .9 .8; neg above: .5
    assert st == {"recall": pytest.approx(2 / 3), "fpr": pytest.approx(1 / 4), "bal_acc": pytest.approx((2 / 3 + 3 / 4) / 2)}
    assert eo.threshold_stats(pos, neg, 0.5)["fpr"] == 0.0                   # strictly greater: a tie is not flagged
    assert eo.threshold_stats(pos, neg, -1.0) == {"recall": 1.0, "fpr": 1.0, "bal_acc": 0.5}


def hand_episode():
    """One episode with every score chosen by hand (see the numbers in the comments of the tests)."""
    def rows(prefix, n):
        return tuple({"sample_id": f"{prefix}{i}", "image_relpath": f"x/{prefix}{i}.png", "label": "x/y"}
                     for i in range(n))

    pos = rows("p", 3)
    ep = eo.Episode("x/y#d0", "x/y", "x", 0, "x/ref_pos.png", "x/ref_normal.png", pos, rows("e", 4), rows("h", 2),
                    rows("v", 10), {r["sample_id"]: "x/z" for r in pos})
    values = {("verify", "pos"): [0.9, 0.8, 0.4], ("verify", "easy_neg"): [0.5, 0.3, 0.2, 0.1],
              ("verify", "hard_neg"): [0.85, 0.35],
              ("verify", "val_normal"): [0.82, 0.45, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05, 0.0, 0.0],
              ("wrong_condition", "pos"): [0.2, 0.9, -1.0], ("negated", "pos"): [0.4, 0.4, 0.4]}
    rows_by_role = {"pos": ep.positives, "easy_neg": ep.easy_negatives, "hard_neg": ep.hard_negatives,
                    "val_normal": ep.val_normals}
    scores = {}
    for (kind, role), vals in values.items():
        for rec_, v in zip(rows_by_role[role], vals, strict=True):
            scores[eo.make_request_id(ep.episode_id, kind, role, rec_["sample_id"])] = v
    return ep, scores


def hand_settings():
    s = settings()
    s["metrics"]["natural_threshold"] = 0.5
    return s


def test_evaluate_arm_matches_hand_computed_metrics():
    ep, scores = hand_episode()
    out = eo.evaluate_arm([ep], scores, hand_settings(), supports_swap=True)
    assert out["n_scored_requests"] == 25 and out["n_types"] == 1 and out["n_ref_draws"] == 1
    m = out["macro_over_types_and_draws"]
    # Pos vs Normal: pairs 12, positives beat 4 + 4 + 3 negatives -> 11/12
    pn = m["pos_vs_normal"]
    assert pn["auroc"] == pytest.approx(11 / 12) and pn["n_pos"] == 3 and pn["n_neg"] == 4
    # natural threshold 0.5: positives above .9 .8; normals above: none (0.5 is not > 0.5)
    assert pn["natural"] == {"recall": pytest.approx(2 / 3), "fpr": 0.0, "bal_acc": pytest.approx(5 / 6)}
    # val normals: fpr 0.05 (k=0) -> t = 0.82, fpr 0.1 (k=1) -> t = 0.45
    c = pn["calibrated"]["pooled"]
    assert c["fpr_0.05"] == {"recall": pytest.approx(1 / 3), "fpr": 0.0, "bal_acc": pytest.approx(2 / 3)}
    assert c["fpr_0.1"] == {"recall": pytest.approx(2 / 3), "fpr": pytest.approx(1 / 4),
                            "bal_acc": pytest.approx((2 / 3 + 3 / 4) / 2)}
    assert pn["calibrated"]["per_episode"] == c                              # one episode: both scopes coincide
    # Pos vs Hard: (.9>.85 y, .9>.35 y, .8>.85 n, .8>.35 y, .4>.85 n, .4>.35 y) -> 4/6
    ph = m["pos_vs_hard_neg"]
    assert ph["auroc"] == pytest.approx(4 / 6) and ph["n_neg"] == 2
    assert ph["calibrated"]["pooled"]["fpr_0.1"] == {"recall": pytest.approx(2 / 3), "fpr": pytest.approx(1 / 2),
                                                      "bal_acc": pytest.approx(7 / 12)}
    assert ph["calibrated"]["pooled"]["fpr_0.05"]["fpr"] == pytest.approx(1 / 2)   # .85 > .82
    assert out["thresholds"]["pooled_by_draw"]["0"] == {"fpr_0.05": 0.82, "fpr_0.1": 0.45}
    assert out["headline"]["pos_vs_normal"]["recall_at_fpr_0.1"] == pytest.approx(2 / 3)
    assert out["headline"]["pos_vs_hard_neg"]["bal_acc_at_fpr_0.1"] == pytest.approx(7 / 12)
    assert out["std_over_draws"]["pos_vs_normal"]["auroc"] is None            # one draw has no spread
    assert json.loads(json.dumps(out)) == out                                 # plain JSON types only


def test_prompt_swap_known_answers():
    orig, cf = np.array([0.9, 0.8, 0.4]), np.array([0.2, 0.9, -1.0])
    out = eo.prompt_swap_metrics(orig, cf, natural=0.5)
    lsig = lambda x: -math.log(1 + math.exp(-x))                            # noqa: E731 log sigmoid
    delta = [lsig(a) - lsig(b) for a, b in zip(orig, cf)]
    assert out["delta_nll_mean"] == pytest.approx(sum(delta) / 3) and out["delta_nll_median"] == pytest.approx(delta[0])
    assert out["fraction_delta_positive"] == pytest.approx(2 / 3)             # the middle image became more "Yes"
    # decisions orig > .5: T T F; cf > .5: F T F -> only image 0 flips
    assert out["flip_rate"] == pytest.approx(1 / 3) and out["n_orig_yes"] == 2
    assert out["flip_rate_given_orig_yes"] == pytest.approx(1 / 2)
    none_yes = eo.prompt_swap_metrics(np.array([-1.0, -2.0]), np.array([1.0, 1.0]), natural=0.0)
    assert none_yes["flip_rate_given_orig_yes"] is None and none_yes["flip_rate"] == 1.0
    with pytest.raises(ValueError, match="equally long"):
        eo.prompt_swap_metrics(orig, cf[:2], 0.0)
    ep, scores = hand_episode()
    m = eo.evaluate_arm([ep], scores, hand_settings(), True)["macro_over_types_and_draws"]["prompt_swap"]
    assert m["wrong_condition"]["flip_rate"] == pytest.approx(1 / 3)
    negated_delta = [lsig(a) - lsig(0.4) for a in orig]
    assert m["negated"]["delta_nll_mean"] == pytest.approx(sum(negated_delta) / 3)
    assert m["negated"]["flip_rate"] == pytest.approx(2 / 3)                  # .9 and .8 go Yes -> No, .4 stays No


def test_thresholds_see_val_normal_scores_only():
    ep, scores = hand_episode()
    base = eo.evaluate_arm([ep], scores, hand_settings(), True)
    changed = dict(scores)
    for rid in changed:                                                       # scramble every non-val-normal score
        if "|val_normal|" not in rid:
            changed[rid] = -changed[rid] * 7 + 3
    scrambled = eo.evaluate_arm([ep], changed, hand_settings(), True)
    assert scrambled["thresholds"] == base["thresholds"]
    assert scrambled["macro_over_types_and_draws"] != base["macro_over_types_and_draws"]
    moved = dict(scores)
    moved[eo.make_request_id(ep.episode_id, "verify", "val_normal", "v0")] = 5.0   # the val max moves the threshold
    assert eo.evaluate_arm([ep], moved, hand_settings(), True)["thresholds"]["pooled_by_draw"]["0"]["fpr_0.05"] == 5.0


def test_pooled_threshold_spans_all_types_of_a_draw_and_per_episode_does_not(built):
    eps, _ = built
    scores = {r.request_id: oracle(r) for r in all_requests(eps)}
    out = eo.evaluate_arm(eps, scores, settings(), True)
    for d in range(3):
        val = [scores[eo.make_request_id(e.episode_id, "verify", "val_normal", r["sample_id"])]
               for e in eps if e.draw == d for r in e.val_normals]
        assert len(val) == 3 + 3 + 2
        assert out["thresholds"]["pooled_by_draw"][str(d)] == eo.locked_thresholds(val, [0.05, 0.1])
    for e in eps:
        own = [scores[eo.make_request_id(e.episode_id, "verify", "val_normal", r["sample_id"])] for r in e.val_normals]
        assert out["thresholds"]["per_episode"][e.episode_id] == eo.locked_thresholds(own, [0.05, 0.1])


def test_evaluate_arm_asserts_the_score_count(built):
    eps, _ = built
    scores = {r.request_id: oracle(r) for r in all_requests(eps)}
    scores.popitem()
    with pytest.raises(AssertionError, match="scores, the episodes need"):
        eo.evaluate_arm(eps, scores, settings(), True)


def test_reduce_std_and_unflatten():
    rows = [{"a/n_pos": 3, "a/x": 1.0, "a/y": None}, {"a/n_pos": 5, "a/x": 3.0, "a/y": None},
            {"a/n_pos": 1, "a/x": None, "a/y": 2.0}]
    r = eo.reduce_flat(rows)
    assert r == {"a/n_pos": 9, "a/x": 2.0, "a/y": 2.0}
    s = eo.std_flat(rows)
    assert "a/n_pos" not in s and s["a/x"] == pytest.approx(math.sqrt(2.0)) and s["a/y"] is None
    assert eo.unflatten({"a/b/c": 1, "a/b/d": 2, "e": 3}) == {"a": {"b": {"c": 1, "d": 2}}, "e": 3}
    with pytest.raises(ValueError, match="different keys"):
        eo.reduce_flat([{"a": 1}, {"b": 2}])


# ---------------------------------------------------------------- 6. arms end to end on stub scorers

def test_prompt_following_oracle_scores_perfectly_and_flips_on_both_counterfactuals(built):
    eps, _ = built
    arm = eo.evaluate_arm(eps, eo.score_requests(StubScorer(oracle), all_requests(eps)), settings(), True)
    h = arm["headline"]
    for contrast in ("pos_vs_normal", "pos_vs_hard_neg"):
        assert h[contrast]["auroc"] == 1.0 and h[contrast]["bal_acc_natural"] == 1.0
        assert h[contrast]["recall_at_fpr_0.05"] == 1.0 and h[contrast]["recall_at_fpr_0.1"] == 1.0
    for kind in eo.SWAP_KINDS:
        assert h["prompt_swap"][kind]["flip_rate"] == 1.0 and h["prompt_swap"][kind]["flip_rate_given_orig_yes"] == 1.0
        assert h["prompt_swap"][kind]["delta_nll_mean"] == pytest.approx(3.0, abs=0.3)   # log s(3) - log s(-3)
    assert arm["n_types"] == 3 and arm["n_ref_draws"] == 3 and arm["n_episodes"] == 9
    assert set(arm["per_type"]) == {"metal_nut/bent", "metal_nut/flip", "pill/combined"}
    assert arm["std_over_draws"]["pos_vs_normal"]["auroc"] == 0.0           # perfect in every draw


def test_prompt_blind_scorer_has_no_swap_effect(built):
    eps, _ = built
    arm = eo.evaluate_arm(eps, eo.score_requests(StubScorer(blind), all_requests(eps)), settings(), True)
    assert arm["headline"]["pos_vs_normal"]["auroc"] == 1.0                   # it still sees the defect...
    for kind in eo.SWAP_KINDS:                                                # ...but the prompt changes nothing
        sw = arm["headline"]["prompt_swap"][kind]
        assert abs(sw["delta_nll_mean"]) < 0.1 and sw["flip_rate"] == 0.0 and sw["flip_rate_given_orig_yes"] == 0.0


def test_constant_scorer_is_at_chance(built):
    eps, _ = built
    arm = eo.evaluate_arm(eps, eo.score_requests(StubScorer(lambda r: 0.25), all_requests(eps)), settings(), True)
    for contrast in ("pos_vs_normal", "pos_vs_hard_neg"):
        assert arm["headline"][contrast]["auroc"] == 0.5
        assert arm["headline"][contrast]["bal_acc_at_fpr_0.1"] == 0.5        # nothing is strictly above the threshold


def test_arm_without_prompt_swap_sees_only_verify_requests_and_reports_no_swap(built):
    eps, _ = built
    stub = StubScorer(oracle, supports_prompt_swap=False, name="dino")
    scores = eo.score_requests(stub, all_requests(eps))
    assert all(r.kind == "verify" for call in stub.calls for r in call) and len(scores) == eo.expected_request_count(eps, False)
    arm = eo.evaluate_arm(eps, scores, settings(), False)
    assert arm["prompt_swap"] is None and "no prompt" in arm["prompt_swap_note"]
    assert "prompt_swap" not in arm["headline"] and "prompt_swap" not in arm["macro_over_types_and_draws"]


def test_reference_free_arm_scores_each_image_and_prompt_once_across_draws(built):
    eps, _ = built
    reqs = all_requests(eps)
    stub = StubScorer(lambda r: (3.0 if r.role == "pos" and r.kind == "verify" else -3.0) + 0.001 * len(r.query),
                      uses_references=False, name="zeroshot")
    scores = eo.score_requests(stub, reqs)
    n_unique = len({r.cache_key() for r in reqs})
    assert len(stub.calls) == 1 and len(stub.calls[0]) == n_unique < len(reqs)   # 3 draws share the zero-shot scores
    assert len(scores) == len(reqs)
    for r in reqs:                                                               # the shared score is the same number
        twins = [s for s in reqs if s.cache_key() == r.cache_key()]
        assert len({scores[t.request_id] for t in twins}) == 1
    ref_stub = StubScorer(oracle, uses_references=True)
    eo.score_requests(ref_stub, reqs)
    assert len(ref_stub.calls[0]) == len(reqs)                                   # a 1-shot arm scores every draw


def test_score_requests_rejects_a_wrong_count_and_non_finite_scores(built):
    eps, _ = built
    reqs = all_requests(eps)

    class Short(StubScorer):
        def score(self, requests):
            return super().score(requests)[:-1]

    with pytest.raises(AssertionError, match="scores for"):
        eo.score_requests(Short(oracle), reqs)
    with pytest.raises(FloatingPointError, match="non-finite"):
        eo.score_requests(StubScorer(lambda r: float("nan")), reqs)


def test_run_arms_scores_all_arms_over_the_same_episodes_and_records_provenance(built):
    eps, _ = built
    log = []
    arms = {"native_zeroshot": StubScorer(oracle, uses_references=False), "dinov2_oneshot": StubScorer(
        oracle, supports_prompt_swap=False)}
    out = eo.run_arms(list(arms), eps, settings(), lambda a: (arms[a], {"arm": a}), log=log.append)
    assert list(out) == ["native_zeroshot", "dinov2_oneshot"] and out["native_zeroshot"]["provenance"] == {"arm": "native_zeroshot"}
    assert out["dinov2_oneshot"]["prompt_swap"] is None and "prompt_swap" in out["native_zeroshot"]["headline"]
    assert len(log) == 2 and out["native_zeroshot"]["n_episodes"] == out["dinov2_oneshot"]["n_episodes"] == 9
    json.dumps(out)


# ---------------------------------------------------------------- 7. LM adapter

class FixedMarginBackend:
    """letter_scores backend whose Yes-minus-No margin is chosen per sample; records every sample it is given."""

    def __init__(self, margin_fn):
        self.margin_fn, self.samples = margin_fn, []

    def letter_scores(self, samples):
        self.samples += samples
        out = {}
        for s in samples:
            no = next(k for k in s["options"] if k != s["yes_letter"])
            m = self.margin_fn(s)
            out[s["sample_id"]] = {s["yes_letter"]: -1.0 + m / 2, no: -1.0 - m / 2}
        return out


def test_prompted_scorer_recovers_the_margin_whatever_the_letter_order(built):
    eps, _ = built
    reqs = all_requests(eps)
    backend = FixedMarginBackend(lambda s: 1.5 if s["sample_id"].split("|")[2] == "pos" else -2.0)
    scorer = eo.PromptedLetterScorer("native_zeroshot", backend, PROMPTS, WRAPPER, OPTION_FORMAT, include_refs=False)
    out = scorer.score(reqs)
    assert [round(v, 9) for v in out] == [1.5 if r.role == "pos" else -2.0 for r in reqs]
    assert {s["yes_letter"] for s in backend.samples} == {"A", "B"}          # both letter orders occurred
    assert not scorer.uses_references and scorer.supports_prompt_swap and scorer.name == "native_zeroshot"
    assert all([k for k, _ in s["content_plan"]] == ["image", "text"] for s in backend.samples)


def test_one_shot_prompted_scorer_sends_three_images_in_order(built):
    eps, _ = built
    ep = eps[0]
    backend = FixedMarginBackend(lambda s: 0.0)
    scorer = eo.PromptedLetterScorer("native_oneshot", backend, PROMPTS, WRAPPER, OPTION_FORMAT, include_refs=True)
    reqs = eo.episode_requests(ep)[:6]
    scorer.score(reqs)
    assert scorer.uses_references
    for s, r in zip(backend.samples, reqs, strict=True):
        assert [v for k, v in s["content_plan"] if k == "image"] == [ep.pos_ref, ep.normal_ref, r.query]


def test_prompted_scorer_detects_a_backend_that_dropped_requests(built):
    eps, _ = built

    class Dropping(FixedMarginBackend):
        def letter_scores(self, samples):
            out = super().letter_scores(samples)
            out.pop(samples[0]["sample_id"])
            return out

    scorer = eo.PromptedLetterScorer("x", Dropping(lambda s: 0.0), PROMPTS, WRAPPER, OPTION_FORMAT, False)
    with pytest.raises(AssertionError, match="scored"):
        scorer.score(eo.episode_requests(eps[0])[:4])


# ---------------------------------------------------------------- 8. the native multi-image scorer with fake HF pieces

class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(text)] if len(text) == 1 else [ord(c) for c in text]


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def __init__(self, feats):
        self.feats, self.templates, self.calls = feats, [], []

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize
        self.templates.append(messages)
        return "RENDERED"

    def __call__(self, text, images, return_tensors):
        self.calls.append((text, images))
        return FakeBatch(feats=self.feats)


class FakeNativeModel(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lm_head = nn.Linear(4, 128, bias=False)

    @property
    def device(self):
        return torch.device("cpu")

    def forward(self, feats):
        return self.lm_head(feats)


def test_multi_image_native_scorer_builds_one_prompt_with_all_images_and_reads_the_letters(tmp_path, built):
    eps, _ = built
    ep = eps[0]
    for rel in {ep.pos_ref, ep.normal_ref, ep.positives[0]["image_relpath"]}:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (10, 20, 30)).save(tmp_path / rel)
    feats = torch.randn(1, 5, 4)
    model, proc = FakeNativeModel(), FakeProcessor(feats)
    backend = eo.MultiImageNativeScorer(model, proc, tmp_path, "SYSTEM", None)   # eval cfg is only read by generate()
    scorer = eo.PromptedLetterScorer("native_oneshot", backend, PROMPTS, WRAPPER, OPTION_FORMAT, include_refs=True)
    req = next(r for r in eo.episode_requests(ep) if r.kind == "verify" and r.role == "pos")
    margin = scorer.score([req])[0]
    (text, images), messages = proc.calls[0], proc.templates[0]
    assert text == ["RENDERED"] and len(images) == 3 and all(im.mode == "RGB" for im in images)
    assert [m["role"] for m in messages] == ["system", "user"] and messages[0]["content"][0]["text"] == "SYSTEM"
    assert [c["type"] for c in messages[1]["content"]] == ["text", "image", "text", "image", "text", "image", "text"]
    logp = torch.log_softmax(model.lm_head(feats[0, -1]).float(), dim=-1)  # the last position of the prompt
    sample = eo.request_to_sample(req, PROMPTS, WRAPPER, OPTION_FORMAT, True)
    yes, no = sample["yes_letter"], next(k for k in sample["options"] if k != sample["yes_letter"])
    assert margin == pytest.approx(float(logp[ord(yes)] - logp[ord(no)]), abs=1e-5)


def test_zero_shot_native_prompt_has_the_single_image_layout_of_native_messages(tmp_path, built):
    from src.engine.evaluator import native_messages

    eps, _ = built
    ep = eps[0]
    req = next(r for r in eo.episode_requests(ep) if r.kind == "verify" and r.role == "pos")
    Image.new("RGB", (8, 8)).save(tmp_path / "q.png")
    sample = eo.request_to_sample(dataclasses.replace(req, query="q.png"), PROMPTS, WRAPPER, OPTION_FORMAT, False)
    messages, images = eo.plan_to_messages("SYSTEM", sample["content_plan"])
    assert images == ["q.png"] and messages == native_messages("SYSTEM", sample["question"])


# ---------------------------------------------------------------- 9. real tiny models and the real split

TOY_CFG = validate_config(toy_raw())


def toy_request(query, pos_ref, normal_ref, **kw):
    base = dict(request_id=f"toy|{query}", episode_id="toy", role="pos", kind="verify", sample_id=query, query=query,
                category="widget", condition="widget/hole", ref_condition="widget/hole", negated=False,
                pos_refs=(pos_ref,), normal_refs=(normal_ref,))
    return eo.VerifyRequest(**(base | kw))


def test_stitched_scorer_adapter_runs_the_real_letter_scoring_on_the_tiny_model(toy_records):
    from src.data.defect_dataset import DefectDataset
    from src.engine.evaluator import StitchedScorer
    from src.models.stitched_vlm import build_stitched_vlm

    records, root = toy_records
    cfg = TOY_CFG
    model, tok, _ = build_stitched_vlm(cfg, "cpu")
    model.eval()

    def make_dataset(items, with_answer):
        return DefectDataset(items, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, with_answer, None)

    backend = StitchedScorer(model, tok, make_dataset, cfg.eval, cfg.chat.answer_suffix)
    scorer = eo.PromptedLetterScorer("stitch_zeroshot", backend, PROMPTS, cfg.prompt.mcq_question,
                                     cfg.prompt.option_format, include_refs=False)
    rels = [r["image_relpath"] for r in records[:5]]
    reqs = [toy_request(q, rels[0], rels[1]) for q in rels]
    out = scorer.score(reqs)
    assert len(out) == 5 and all(math.isfinite(v) for v in out)
    reversed_out = scorer.score(reqs[::-1])[::-1]
    assert out == pytest.approx(reversed_out, abs=1e-4)                       # batch composition does not matter
    samples = [eo.request_to_sample(r, PROMPTS, cfg.prompt.mcq_question, cfg.prompt.option_format, False) for r in reqs]
    direct = backend.letter_scores(samples)
    assert out == pytest.approx([eo.yes_margin(direct[s["sample_id"]], s["yes_letter"]) for s in samples])
    assert scorer.score([dataclasses.replace(reqs[0], negated=True)])[0] != pytest.approx(out[0], abs=1e-6)  # the prompt matters


def test_dino_scorer_on_the_tiny_tower_ranks_the_positive_reference_above_the_normal_one(toy_records):
    records, root = toy_records
    scratch = next(r["image_relpath"] for r in records if r["label"] == "widget/scratch")
    good = next(r["image_relpath"] for r in records if r["label"] == "widget/good")
    scorer, info = eo.build_dino_scorer(TOY_CFG, root, "cpu", {"pooling": ["cls"], "score": "diff"})
    assert scorer.name == "dinov2_oneshot" and info["pooling"] == ["cls"]
    s_pos = scorer.score([toy_request(scratch, scratch, good)])[0]            # the query is the positive reference
    s_neg = scorer.score([toy_request(good, scratch, good)])[0]               # the query is the normal reference
    assert s_pos > 0 > s_neg
    assert s_pos == pytest.approx(-s_neg, abs=1e-5)                            # cos(a,a) - cos(a,b) vs cos(b,a) - cos(b,b)
    mean_pool, _ = eo.build_dino_scorer(TOY_CFG, root, "cpu", {"pooling": ["cls", "mean"], "score": "pos_cos"})
    assert math.isfinite(mean_pool.score([toy_request(good, scratch, good)])[0])


def test_episodes_from_the_real_holdout_split_of_the_toy_data(toy_records):
    records, _ = toy_records
    cfg, _ = load_config_with_overlays(CONFIGS / "unseen_dinov2_resampler_hires518_2stage.yaml",
                                       [TOY_OVERLAY, CONFIGS / "overlays" / "toy_unseen.yaml"])
    splits, info = holdout_defect_split(copy.deepcopy(records), cfg.split.ratios.to_dict(), cfg.split.seed,
                                        cfg.split.holdout_defects.to_dict())
    s = settings(n_ref_draws=2, min_positives=3)
    s["expected"]["n_held_out_types"] = 2
    eps, skipped = eo.build_episodes(splits, info["held_out_defects"], s["episodes"], s["run"]["seed"])
    acct = eo.accounting(info["held_out_defects"], eps, skipped, s)
    assert not skipped and acct["n_episodes"] == 4 and acct["n_types_evaluated"] == 2
    for ep in eps:
        assert ep.label in {"widget/hole", "gadget/hole"} and len(ep.positives) == 5   # 6 images, the ref's group out
        assert {r["label"] for r in ep.hard_negatives} == {f"{ep.category}/scratch"}
    arm = eo.evaluate_arm(eps, eo.score_requests(StubScorer(oracle), all_requests(eps)), s, True)
    assert arm["headline"]["pos_vs_normal"]["auroc"] == 1.0 and arm["n_ref_draws"] == 2
    json.dumps(arm)
