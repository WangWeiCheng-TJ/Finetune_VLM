"""Alignment and failure-mode diagnostics for the stitched VLM.

1. Norm ratio: mean L2 norm of projected visual tokens vs. the LLM's text token embeddings (both the
   in-context text positions of the probed prompts and the whole vocabulary). A ratio far from 1
   either drowns the text or makes the image invisible to attention.
2. Cross-image cosine: pairwise cosine of mean-pooled tokens over different images (raw and
   mean-centred) plus position-wise token cosine, before (DINOv2, and the SigLIP / CLIP tower of a
   dual-encoder run) and after the projector. A high projected cosine on top of lower cosines in every
   frozen tower means the projector collapsed distinct images.
3. Image swap: teacher-forced answer NLL with the true image vs. a swapped image (another normal
   image, an image with a different label, a random image) or zeroed visual tokens, and the
   prediction flip rate on letter tasks. A near-zero delta means the LLM answers from the prompt.

   ``label_free_swap_report`` is the label-free variant (random partner, the model's own greedy / argmax answer
   instead of the reference), used by ``scripts/native_swap_diagnostic.py`` (Open Item O11).

Summary numbers go into ``run_manifest.json``; the per-image / per-sample arrays behind them are
returned separately so the pipeline can store them (``diagnostics_arrays.npz``) for plotting.
"""
from __future__ import annotations

import random
from statistics import median

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.engine.evaluator import pick_letter


def _pairwise_offdiag_mean(x: torch.Tensor) -> float:
    """Mean off-diagonal cosine of rows of x [M, D]."""
    x = torch.nn.functional.normalize(x.double(), dim=-1)
    sim = x @ x.T
    m = sim.shape[0]
    return float((sim.sum() - sim.diagonal().sum()) / (m * (m - 1)))


def pooled_cosine_matrix(tokens: torch.Tensor) -> np.ndarray:
    """Cosine between mean-pooled image vectors: tokens [M, N, D] -> [M, M] float64."""
    p = torch.nn.functional.normalize(tokens.double().mean(dim=1), dim=-1)
    return (p @ p.T).numpy()


def cosine_report(tokens: torch.Tensor, labels: list[str]) -> dict:
    """tokens [M, N, D] for M images (M >= 2). Same-label / different-label means use pooled vectors.

    ``pooled_cosine_mean`` ~ 1 for every pair means all images map to (nearly) the same direction,
    i.e. collapse; ``pooled_cosine_centred_mean`` removes the shared mean vector first, so a
    constant offset (DINOv2 tokens share a large common component) does not hide real variation.
    """
    m = tokens.shape[0]
    if m < 2:
        raise ValueError("cosine_report needs at least 2 images")
    pooled = tokens.double().mean(dim=1)                       # [M, D]
    centred = pooled - pooled.mean(dim=0, keepdim=True)        # [M, D]
    normed = torch.nn.functional.normalize(tokens.double(), dim=-1)  # [M, N, D]
    pos_sim = torch.einsum("and,bnd->nab", normed, normed)     # [N, M, M] cosine per token position
    pos_mean = float((pos_sim.sum(dim=(1, 2)) - pos_sim.diagonal(dim1=1, dim2=2).sum(dim=1)).mean() / (m * (m - 1)))
    sim = pooled_cosine_matrix(tokens)
    same, diff = [], []
    for i in range(m):
        for j in range(i + 1, m):
            (same if labels[i] == labels[j] else diff).append(float(sim[i, j]))
    return {"n_images": m, "pooled_cosine_mean": _pairwise_offdiag_mean(pooled),
            "pooled_cosine_centred_mean": _pairwise_offdiag_mean(centred) if m > 2 else None,
            "positionwise_cosine_mean": pos_mean,
            "same_label_cosine_mean": sum(same) / len(same) if same else None,
            "different_label_cosine_mean": sum(diff) / len(diff) if diff else None}


@torch.no_grad()
def collect_tokens(model, loader: DataLoader) -> tuple[dict[str, torch.Tensor], torch.Tensor, list[dict], dict]:
    """Frozen tokens per vision tower and projected tokens [M, N', D_llm] (CPU float32), the samples, and
    text-embedding norms: in-context mean, vocabulary mean and the per-prompt means [M].

    The first value maps tower name -> tokens: ``{"vision": [M, N, D_vis]}``, plus
    ``"vision_semantic": [M, N_a, D_a]`` for a dual-encoder model.
    """
    raw: dict[str, list] = {}
    proj, samples, per_prompt = [], [], []
    text_norm_sum, text_count = 0.0, 0
    emb = model.llm.get_input_embeddings()
    for batch in loader:
        vis = model.encode_images(batch["pixel_values"], batch.get("pixel_values_semantic"))
        towers = {"vision_semantic": vis[0], "vision": vis[1]} if isinstance(vis, tuple) else {"vision": vis}
        for name, tokens in towers.items():
            raw.setdefault(name, []).append(tokens.cpu())
        proj.append(model.projector(vis).float().cpu())
        ids = batch["input_ids"].to(model.device)
        text_pos = (ids >= 0) & (batch["attention_mask"].to(model.device) == 1)  # real text, no image/pad
        norms = emb(ids.clamp(min=0)).float().norm(dim=-1)                       # [B, L]
        text_norm_sum += float(norms[text_pos].sum())
        text_count += int(text_pos.sum())
        per_prompt += ((norms * text_pos).sum(dim=1) / text_pos.sum(dim=1)).cpu().tolist()
        samples.extend(batch["samples"])
    vocab_norm = float(emb.weight.float().norm(dim=-1).mean())
    raw_tokens = {name: torch.cat(raw[name]) for name in sorted(raw)}  # "vision" before "vision_semantic"
    return raw_tokens, torch.cat(proj), samples, {"text_in_context": text_norm_sum / text_count,
                                                  "text_vocab": vocab_norm, "text_per_prompt": per_prompt}


def norm_report(projected: torch.Tensor, text_norms: dict, thresholds) -> dict:
    """Mean L2 norm of projected visual tokens over the mean L2 norm of text token embeddings."""
    vis = float(projected.float().norm(dim=-1).mean())
    ratio = vis / text_norms["text_in_context"]
    return {"visual_token_norm_mean": vis, "text_token_norm_in_context_mean": text_norms["text_in_context"],
            "text_token_norm_vocab_mean": text_norms["text_vocab"], "ratio_visual_to_text": ratio,
            "ratio_visual_to_vocab": vis / text_norms["text_vocab"],
            "flag_norm_mismatch": not (thresholds.norm_ratio_low <= ratio <= thresholds.norm_ratio_high)}


def swap_partner_map(samples: list[dict], mode: str, seed: int, pool: list[dict]) -> dict[str, str]:
    """sample_id -> image_relpath of the replacement image, drawn from ``pool`` (image records of all splits;
    a partner is only a distractor input, its own answer is never scored).

    ``normal``: a normal image of the same category (another one if the sample itself is normal);
    ``different_label``: same category, different label; ``random``: any other image.
    Raises when a sample has no valid partner instead of silently keeping its own image.
    """
    rng = random.Random(f"{seed}:{mode}")
    images = sorted({(r["image_relpath"], r["category"], r["label"], r["defect"]) for r in pool})
    out = {}
    for s in samples:
        if mode == "normal":
            cands = [i for i in images if i[1] == s["category"] and i[3] == "good" and i[0] != s["image_relpath"]]
        elif mode == "different_label":
            cands = [i for i in images if i[1] == s["category"] and i[2] != s["label"]]
        elif mode == "random":
            cands = [i for i in images if i[0] != s["image_relpath"]]
        else:
            raise ValueError(f"unknown swap mode {mode!r}")
        if not cands:
            raise ValueError(f"no '{mode}' swap partner for {s['sample_id']}")
        out[s["sample_id"]] = rng.choice(cands)[0]
    return out


def image_swap_reports(scorer, samples: list[dict], modes: list[str], seed: int,
                       pool: list[dict]) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Per mode: ΔNLL = NLL(answer | swapped image) - NLL(answer | true image) and the letter flip rate.

    The true-image NLL and letter scores are computed once and shared by all modes. Returns the
    summary per mode and the per-sample ΔNLL arrays (``samples`` order) per mode.
    """
    base = scorer.answer_nll(samples)
    letter = [s for s in samples if s["options"] is not None]
    base_letters = scorer.letter_scores(letter) if letter else {}
    reports, deltas_by_mode = {}, {}
    for mode in modes:
        if mode == "zero":
            swapped, override = samples, "zero"
        else:
            partner = swap_partner_map(samples, mode, seed, pool)
            swapped = [{**s, "image_relpath": partner[s["sample_id"]]} for s in samples]
            override = None
        alt = scorer.answer_nll(swapped, visual_override=override)
        deltas = [alt[s["sample_id"]] - base[s["sample_id"]] for s in samples]
        report = {"mode": mode, "n_samples": len(samples), "delta_nll_mean": sum(deltas) / len(deltas),
                  "delta_nll_median": median(deltas),
                  "fraction_delta_positive": sum(d > 0 for d in deltas) / len(deltas)}
        if letter:
            idx = {s["sample_id"]: i for i, s in enumerate(samples)}
            la = scorer.letter_scores([swapped[idx[s["sample_id"]]] for s in letter], visual_override=override)
            pb = {s["sample_id"]: pick_letter(base_letters[s["sample_id"]]) for s in letter}
            pa = {s["sample_id"]: pick_letter(la[s["sample_id"]]) for s in letter}
            report.update({"n_letter_samples": len(letter),
                           "flip_rate": sum(pb[k] != pa[k] for k in pb) / len(letter),
                           "letter_accuracy_true_image": sum(pb[s["sample_id"]] == s["answer"] for s in letter)
                           / len(letter),
                           "letter_accuracy_swapped_image": sum(pa[s["sample_id"]] == s["answer"] for s in letter)
                           / len(letter)})
        reports[mode] = report
        deltas_by_mode[mode] = np.asarray(deltas, dtype=np.float64)
    return reports, deltas_by_mode


def image_swap_report(scorer, samples: list[dict], mode: str, seed: int, pool: list[dict]) -> dict:
    """Single-mode convenience wrapper around ``image_swap_reports``."""
    return image_swap_reports(scorer, samples, [mode], seed, pool)[0][mode]


LABEL_FREE_MODE = "random_label_free"


def own_answers(scorer, samples: list[dict]) -> dict[str, str]:
    """sample_id -> the model's own answer on the true image: the argmax option letter for a letter sample
    (``options`` is not None, ``pick_letter`` as in evaluation), the greedy generation otherwise.

    Reads neither ``answer`` nor ``label``. An empty generation raises: it has no tokens to score."""
    letter = [s for s in samples if s["options"] is not None]
    free = [s for s in samples if s["options"] is None]
    out = {sid: pick_letter(sc) for sid, sc in scorer.letter_scores(letter).items()} if letter else {}
    if free:
        out.update(scorer.generate(free))
    empty = sorted(s["sample_id"] for s in samples if not out[s["sample_id"]].strip())
    if empty:
        raise ValueError(f"empty own answer for {empty[:3]} ({len(empty)} in total): nothing to score")
    return out


def label_free_swap_report(scorer, samples: list[dict], seed: int, pool: list[dict]) -> tuple[dict, np.ndarray]:
    """Label-free swap test: the model's own answer scored on the true image vs. a random partner image.

    No ground truth is read (no ``answer``, no ``label``): per sample the answer is the model's own
    (``own_answers``), ΔNLL = NLL(own answer | partner) - NLL(own answer | true image) and, for letter samples,
    a flip means the argmax letter on the partner image differs from the own letter. Partners are those of the
    ``random`` mode of ``swap_partner_map`` (same seed, same ``pool``), so a labelled run and a label-free run
    see the same partner images. ``scorer`` needs ``letter_scores`` / ``generate`` / ``answer_nll``.

    Returns the summary (overall and ``by_task`` with ``letter`` / ``free_text`` groups) and the per-sample ΔNLL
    array in ``samples`` order.
    """
    own = own_answers(scorer, samples)
    partner = swap_partner_map(samples, "random", seed, pool)
    own_samples = [{**s, "answer": own[s["sample_id"]]} for s in samples]
    swapped = [{**s, "image_relpath": partner[s["sample_id"]]} for s in own_samples]
    base, alt = scorer.answer_nll(own_samples), scorer.answer_nll(swapped)
    deltas = [alt[s["sample_id"]] - base[s["sample_id"]] for s in samples]
    letter = [s for s in swapped if s["options"] is not None]
    flipped: dict[str, bool] = {}
    if letter:
        after = scorer.letter_scores(letter)
        flipped = {s["sample_id"]: pick_letter(after[s["sample_id"]]) != own[s["sample_id"]] for s in letter}
    groups: dict[str, list[int]] = {"letter": [], "free_text": []}
    for i, s in enumerate(samples):
        groups["letter" if s["options"] is not None else "free_text"].append(i)
    by_task = {}
    for name, idx in groups.items():
        if idx:
            by_task[name] = {"n_samples": len(idx), "delta_nll_mean": sum(deltas[i] for i in idx) / len(idx),
                             "fraction_delta_positive": sum(deltas[i] > 0 for i in idx) / len(idx)}
    if letter:
        by_task["letter"]["flip_rate"] = sum(flipped.values()) / len(letter)
    report = {"mode": LABEL_FREE_MODE, "uses_ground_truth": False, "n_samples": len(samples),
              "delta_nll_mean": sum(deltas) / len(deltas), "delta_nll_median": median(deltas),
              "fraction_delta_positive": sum(d > 0 for d in deltas) / len(deltas),
              "n_letter_samples": len(letter), "by_task": by_task}
    if letter:
        report["flip_rate"] = by_task["letter"]["flip_rate"]
    return report, np.asarray(deltas, dtype=np.float64)


def diagnose_sample_subset(samples: list[dict], n_images: int, seed: int) -> list[dict]:
    """Deterministic subset: every sample of ``n_images`` images drawn uniformly at random (seeded)."""
    images = sorted({s["image_relpath"] for s in samples})
    if len(images) < 2:
        raise ValueError("diagnostics need at least 2 distinct images")
    chosen = set(random.Random(f"{seed}:diag").sample(images, min(n_images, len(images))))
    return [s for s in samples if s["image_relpath"] in chosen]


def verdict(report: dict, thresholds) -> list[str]:
    """Pre-registered reading rules of the design brief, applied to one stitched run's report."""
    out = []
    norm = report.get("norm")
    if norm and norm["flag_norm_mismatch"]:
        out.append(f"norm mismatch: visual/text ratio {norm['ratio_visual_to_text']:.3g}")
    cos = report.get("cosine")
    if cos:
        # compare with the most collapsed frozen tower: a cosine the input already had is not the projector's
        frozen = {name: c["pooled_cosine_mean"] for name, c in cos.items() if name != "projected"}
        top = max(frozen, key=frozen.get)
        projected = cos["projected"]["pooled_cosine_mean"]
        if projected >= thresholds.collapse_cosine and projected > frozen[top]:
            label = "DINOv2" if top == "vision" else top
            out.append(f"projector collapse: projected cross-image cosine {projected:.3f} > {label} {frozen[top]:.3f}")
    swap = report.get("swap", {}).get("different_label")
    if swap:
        flip = swap.get("flip_rate")  # absent when the run has no letter tasks; then ΔNLL decides alone
        flip_low = flip is None or flip < thresholds.flip_rate_min
        if swap["delta_nll_mean"] < thresholds.swap_delta_nll_min and flip_low:
            flip_txt = "n/a" if flip is None else f"{flip:.3f}"
            out.append(f"blind LLM: swap ΔNLL {swap['delta_nll_mean']:.3f}, flip rate {flip_txt}")
    probe, llm_f1 = report.get("probe_macro_f1"), report.get("llm_macro_f1")
    if probe is not None and llm_f1 is not None:
        if probe < thresholds.probe_good_macro_f1:
            out.append(f"vision bottleneck: probe Macro-F1 {probe:.3f} < {thresholds.probe_good_macro_f1}")
        elif probe - llm_f1 >= thresholds.projector_gap_macro_f1:
            out.append(f"alignment bottleneck: probe {probe:.3f} vs LLM {llm_f1:.3f}")
    return out or ["no failure mode triggered"]
