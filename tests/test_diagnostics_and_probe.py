"""The three bottleneck diagnostics (norm / cosine collapse, image swap, linear-probe upper bound)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from conftest import toy_raw
from src.config import validate_config
from src.engine.diagnostics import (collect_tokens, cosine_report, diagnose_sample_subset, image_swap_report,
                                    image_swap_reports, norm_report, pooled_cosine_matrix, swap_partner_map, verdict)
from src.models.dinov2_probe import Standardizer, fit_ridge, knn_captions, pick_lambda, run_probe

CFG = validate_config(toy_raw())
TH = CFG.diagnostics.thresholds


# ---------------------------------------------------------------- 1. norm ratio

def test_norm_ratio_known_answer():
    projected = torch.zeros(3, 5, 8)
    projected[..., 0] = 3.0  # every visual token has L2 norm 3
    rep = norm_report(projected, {"text_in_context": 1.5, "text_vocab": 0.3}, TH)
    assert rep["visual_token_norm_mean"] == pytest.approx(3.0)
    assert rep["ratio_visual_to_text"] == pytest.approx(2.0) and rep["ratio_visual_to_vocab"] == pytest.approx(10.0)
    assert rep["flag_norm_mismatch"] is False
    loud = norm_report(projected * 20, {"text_in_context": 1.5, "text_vocab": 0.3}, TH)  # ratio 40 > 10
    quiet = norm_report(projected / 100, {"text_in_context": 1.5, "text_vocab": 0.3}, TH)  # ratio 0.02 < 0.1
    assert loud["flag_norm_mismatch"] and quiet["flag_norm_mismatch"]
    assert verdict({"norm": loud}, TH)[0].startswith("norm mismatch")


def test_collect_tokens_text_norm_matches_manual_embedding_norms(toy_records):
    from src.data.defect_dataset import DefectDataset, build_task_samples, collate, label_space
    from src.models.stitched_vlm import build_stitched_vlm

    records, root = toy_records
    model, tok, _ = build_stitched_vlm(CFG, "cpu")
    samples = build_task_samples(records[:3], ["caption"], [], CFG.prompt, label_space(records), 0)
    ds = DefectDataset(samples, root, tok, CFG.prompt.system, CFG.chat, CFG.vision, model.n_visual, False)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=lambda b: collate(b, tok.pad_token_id, "right"))
    raw, proj, got, norms = collect_tokens(model, loader)
    assert set(raw) == {"vision"}  # one entry per frozen vision tower; dual-encoder models add vision_semantic
    assert raw["vision"].shape == (3, model.n_visual, 32) and proj.shape == (3, model.n_visual, model.llm_hidden)
    emb = model.llm.get_input_embeddings().weight
    manual = []
    for i in range(3):
        ids = [t for t in ds[i]["input_ids"] if t >= 0]
        manual.append(emb[ids].norm(dim=-1))
    assert norms["text_in_context"] == pytest.approx(float(torch.cat(manual).mean()), rel=1e-5)
    assert norms["text_per_prompt"] == pytest.approx([float(m.mean()) for m in manual], rel=1e-5)
    assert norms["text_vocab"] == pytest.approx(float(emb.norm(dim=-1).mean()), rel=1e-5)


# ---------------------------------------------------------------- 2. cross-image cosine / collapse

def test_constant_projector_output_is_flagged_as_collapse():
    torch.manual_seed(0)
    template = torch.randn(1, 6, 16)
    collapsed = template.repeat(8, 1, 1) + 1e-4 * torch.randn(8, 6, 16)
    distinct = torch.randn(8, 6, 16)
    c, d = cosine_report(collapsed, ["a"] * 4 + ["b"] * 4), cosine_report(distinct, ["a"] * 4 + ["b"] * 4)
    assert c["pooled_cosine_mean"] > 0.999 and c["positionwise_cosine_mean"] > 0.999
    assert abs(d["pooled_cosine_mean"]) < 0.3
    v = verdict({"cosine": {"vision": d, "projected": c}}, TH)
    assert v[0].startswith("projector collapse")
    # high cosine that DINOv2 already had is not blamed on the projector
    assert verdict({"cosine": {"vision": c, "projected": c}}, TH) == ["no failure mode triggered"]


def test_cosine_known_answers_and_label_split():
    tokens = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]])  # M=3 images, N=1 token, D=2
    rep = cosine_report(tokens, ["x", "x", "y"])
    s = 1 / math.sqrt(2)
    assert rep["pooled_cosine_mean"] == pytest.approx((0 + s + s) / 3)
    assert rep["same_label_cosine_mean"] == pytest.approx(0.0)  # images 0 and 1
    assert rep["different_label_cosine_mean"] == pytest.approx(s)
    np.testing.assert_allclose(pooled_cosine_matrix(tokens), [[1, 0, s], [0, 1, s], [s, s, 1]], atol=1e-12)


def test_centred_cosine_sees_through_a_shared_offset():
    offset = torch.zeros(1, 1, 64)
    offset[..., 0] = 100.0
    spread = torch.eye(64)[:4].reshape(4, 1, 64)  # 4 orthogonal unit vectors
    rep = cosine_report(offset + spread, list("abcd"))
    assert rep["pooled_cosine_mean"] > 0.999  # raw cosine looks collapsed ...
    assert rep["pooled_cosine_centred_mean"] == pytest.approx(-1 / 3, abs=1e-6)  # ... centred: 4 symmetric points


def test_cosine_needs_two_images():
    with pytest.raises(ValueError, match="at least 2"):
        cosine_report(torch.randn(1, 4, 8), ["a"])


# ---------------------------------------------------------------- 3. image swap

def swap_pool():
    pool = []
    for cat in ("widget", "gadget"):
        for defect in ("good", "scratch", "hole"):
            for i in range(2):
                pool.append({"image_relpath": f"{cat}/{defect}/{i}.png", "category": cat, "defect": defect,
                             "label": f"{cat}/{defect}"})
    return pool


def swap_samples(pool):
    out = []
    for r in pool:
        out.append({"sample_id": r["image_relpath"] + "::classify", "image_relpath": r["image_relpath"],
                    "category": r["category"], "label": r["label"], "defect": r["defect"],
                    "options": {"A": "good", "B": "hole", "C": "scratch"},
                    "answer": "ABC"[["good", "hole", "scratch"].index(r["defect"])]})
    return out


class FakeScorer:
    """Scores from the image path alone: ``seeing`` reads the defect off the image, otherwise it is blind."""

    def __init__(self, seeing: bool):
        self.seeing, self.overrides = seeing, []

    def _defect(self, s, override):
        if override == "zero":
            return None
        return s["image_relpath"].split("/")[1] if self.seeing else "scratch"

    def answer_nll(self, samples, visual_override=None):
        self.overrides.append(visual_override)
        return {s["sample_id"]: 0.1 if self._defect(s, visual_override) == s["defect"] else 2.0 for s in samples}

    def letter_scores(self, samples, visual_override=None):
        out = {}
        for s in samples:
            seen = self._defect(s, visual_override)
            out[s["sample_id"]] = {k: (0.0 if v == seen else -5.0) for k, v in s["options"].items()}
        return out


def test_blind_llm_has_zero_swap_effect_and_is_flagged():
    pool = swap_pool()
    reports, deltas = image_swap_reports(FakeScorer(seeing=False), swap_samples(pool),
                                         ["normal", "different_label", "random"], 0, pool)
    for mode, rep in reports.items():
        assert rep["delta_nll_mean"] == 0 and rep["flip_rate"] == 0, mode
        assert np.all(deltas[mode] == 0)
    assert any(v.startswith("blind LLM") for v in verdict({"swap": reports}, TH))


def test_seeing_llm_reacts_to_a_different_label_image():
    pool = swap_pool()
    scorer = FakeScorer(seeing=True)
    reports, deltas = image_swap_reports(scorer, swap_samples(pool), ["different_label", "zero"], 0, pool)
    dl = reports["different_label"]
    assert dl["delta_nll_mean"] == pytest.approx(1.9)  # every sample goes from 0.1 to 2.0
    assert dl["flip_rate"] == 1.0 and dl["letter_accuracy_true_image"] == 1.0
    assert dl["letter_accuracy_swapped_image"] == 0.0
    assert reports["zero"]["fraction_delta_positive"] == 1.0
    assert "zero" in scorer.overrides  # zero mode blanks the visual tokens instead of swapping a file
    assert deltas["different_label"].shape == (12,)
    assert not any(v.startswith("blind LLM") for v in verdict({"swap": reports}, TH))
    single = image_swap_report(FakeScorer(seeing=True), swap_samples(pool), "different_label", 0, pool)
    assert single == dl


def test_swap_partners_follow_their_mode_and_seed():
    pool = swap_pool()
    samples = swap_samples(pool)
    by_path = {r["image_relpath"]: r for r in pool}
    normal = swap_partner_map(samples, "normal", 0, pool)
    diff = swap_partner_map(samples, "different_label", 0, pool)
    rand = swap_partner_map(samples, "random", 0, pool)
    for s in samples:
        n, d, r = by_path[normal[s["sample_id"]]], by_path[diff[s["sample_id"]]], by_path[rand[s["sample_id"]]]
        assert n["defect"] == "good" and n["category"] == s["category"] and n["image_relpath"] != s["image_relpath"]
        assert d["label"] != s["label"] and d["category"] == s["category"]
        assert r["image_relpath"] != s["image_relpath"]
    assert diff == swap_partner_map(samples, "different_label", 0, pool)
    lonely = [p for p in pool if p["label"] == "widget/good"]
    with pytest.raises(ValueError, match="no 'different_label' swap partner"):
        swap_partner_map(swap_samples(lonely), "different_label", 0, lonely)
    with pytest.raises(ValueError, match="unknown swap mode"):
        swap_partner_map(samples, "mirror", 0, pool)


def test_diagnosis_subset_is_deterministic_and_keeps_all_tasks_of_an_image():
    samples = [{"image_relpath": f"img{i}", "task": t} for i in range(10) for t in ("caption", "classify")]
    a, b = diagnose_sample_subset(samples, 4, 0), diagnose_sample_subset(samples, 4, 0)
    assert a == b and len(a) == 8 and len({s["image_relpath"] for s in a}) == 4
    assert len(diagnose_sample_subset(samples, 100, 0)) == 20
    with pytest.raises(ValueError, match="at least 2 distinct"):
        diagnose_sample_subset(samples[:2], 4, 0)


# ---------------------------------------------------------------- 4. linear probe upper bound

def blobs(rng, centres, n_per_class):
    """Gaussian clusters around fixed class centres (unit noise)."""
    x = np.concatenate([c + rng.normal(size=(n_per_class, centres.shape[1])) for c in centres])
    y = [f"c{k}" for k in range(len(centres)) for _ in range(n_per_class)]
    return x.astype(np.float32), y


def test_ridge_probe_separates_separable_features():
    centres = np.random.default_rng(0).normal(size=(4, 32)) * 4.0
    train, val, test = (blobs(np.random.default_rng(s), centres, n) for s, n in ((1, 40), (2, 10), (3, 50)))
    rep = run_probe(train, val, test, CFG.probe, seed=0)
    assert rep["test_accuracy"] >= 0.95 and rep["test_macro_f1"] >= 0.95
    assert rep["labels"] == ["c0", "c1", "c2", "c3"] and len(rep["test_predictions"]) == 200
    assert rep["majority_class_accuracy"] == pytest.approx(0.25)


def test_ridge_probe_falls_to_chance_on_noise():
    rng = np.random.default_rng(1)

    def noise(n):
        return rng.normal(size=(n, 64)).astype(np.float32), [f"c{i % 4}" for i in rng.permutation(n)]

    rep = run_probe(noise(160), noise(80), noise(800), CFG.probe, seed=0)
    assert 0.15 <= rep["test_accuracy"] <= 0.35  # chance = 0.25; std at n=800 is about 0.015


def test_ridge_closed_form_primal_equals_dual_and_intercept_is_unpenalised():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(12, 30)), rng.integers(0, 3, size=12)  # D > M: dual branch
    w, b = fit_ridge(x, y, 3, lam=0.7)
    xc, yo = x - x.mean(0), np.eye(3)[y]
    w_primal = np.linalg.solve(xc.T @ xc + 0.7 * np.eye(30), xc.T @ (yo - yo.mean(0)))
    np.testing.assert_allclose(w, w_primal, atol=1e-10)
    w2, b2 = fit_ridge(x + 50.0, y, 3, lam=0.7)  # translating X changes only the intercept
    np.testing.assert_allclose(w2, w, atol=1e-8)
    np.testing.assert_allclose((x + 50.0) @ w2 + b2, x @ w + b, atol=1e-8)


def test_lambda_ties_go_to_stronger_regularisation():
    assert pick_lambda({"0.1": 0.8, "1.0": 0.8, "10.0": 0.5}, [0.1, 1.0, 10.0]) == 1.0
    assert pick_lambda({"0.1": 0.9, "1.0": 0.8}, [0.1, 1.0]) == 0.1


def test_standardiser_uses_training_statistics_only():
    st = Standardizer(1e-6).fit(np.array([[0.0], [2.0]]))
    assert st.transform(np.array([[1.0], [3.0]])).ravel() == pytest.approx([0.0, 2.0], rel=1e-5)


def test_probe_refuses_labels_missing_from_train():
    x = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="not in train"):
        run_probe((x, ["a", "b"]), (x, ["a", "c"]), (x, ["a", "b"]), CFG.probe, seed=0)


def test_knn_caption_baseline_copies_the_nearest_training_caption():
    train = np.eye(3, dtype=np.float32) * 5
    eval_x = np.array([[0.1, 4.0, 0.2], [3.0, 0.0, 0.1]], dtype=np.float32)
    assert knn_captions(train, ["a", "b", "c"], eval_x, CFG.probe) == ["b", "a"]
    with pytest.raises(ValueError, match="differ in length"):
        knn_captions(train, ["a"], eval_x, CFG.probe)


def test_vision_bottleneck_and_alignment_bottleneck_rules():
    assert verdict({"probe_macro_f1": 0.3, "llm_macro_f1": 0.2}, TH)[0].startswith("vision bottleneck")
    assert verdict({"probe_macro_f1": 0.9, "llm_macro_f1": 0.4}, TH)[0].startswith("alignment bottleneck")
    assert verdict({"probe_macro_f1": 0.9, "llm_macro_f1": 0.85}, TH) == ["no failure mode triggered"]
