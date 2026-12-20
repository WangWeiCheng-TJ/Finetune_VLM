"""Wave 6: unseen-defect escape test (``split.holdout_defects`` + ``unseen_eval``).

One defect type per category is removed from train/val (``src/data/split_guard.holdout_defect_split``) and only
appears in test. Four anomaly scores are compared on the eval images, higher = more anomalous:

- ``A_vlm``    1 - p(good) of the classify question; p is the softmax of the option-letter log-probs restricted
               to the sample's own options (which only list the seen labels of its category, incl. ``good``).
- ``B_probe``  ridge (or logistic) probe on the frozen pooled DINOv2 features, refitted with the lambda the probe
               picked on val: max over the category's seen defect labels of score(d) - score(<category>/good).
- ``C_knn``    max over the image's patches of the distance to the nearest patch of the *training* normal images
               of the same category (PatchCore-style memory bank, type-agnostic; the same distance as the
               ``knn_to_normal`` heatmap of ``colab/plot_diagnostics.py``).
- ``D_cascade`` A OR C: flagged when either single detector is over its own threshold (fixed before any test
               number was seen).
- ``E_vlm_or_probe`` A OR B (Wave 6.5): the same rule with the probe, the pair Round 2 found most complementary on
               the closed-set test (VLM 9 and probe 12 misses of 219, 2 shared).

Every threshold is locked on the val *normal* images only, at the ``unseen_eval.fpr_budget`` false-positive
budget: ``t`` is the (k+1)-th largest val normal score with k = floor(budget * n), and an image is flagged when
``score > t``, so at most k val normal images are flagged. Test scores never enter a threshold.

Reported on test: miss (escape) rate with a Clopper-Pearson interval per subset (seen / unseen x structural /
logical), test FPR, AUROC (normal vs defect), the exact McNemar test of A vs C on the unseen defects, and on the
unseen defects caught by ``unseen_eval.explain_on``: morphology-keyword recall of the VLM caption against the
nearest-neighbour training caption (``knn_captions``), whether the caption's location words name the 3x3 grid
cell of the GT mask centroid (against the best constant claim), and which seen label the VLM / the probe put
each unseen defect under. The five pre-registered reading rules (``docs/wave6_unseen_protocol.md``) are applied
to these numbers; rule 5 needs the reports of several ``run.seed`` values and is decided by ``aggregate``.

Wave 6.5 adds, outside the five pre-registered rules: the exact McNemar test of D vs E (unseen and seen defects);
the temperature calibration of the classify answer (``calibrate_temperature``: one scalar T fitted on the val
log-probs only, then frozen and applied to test as ``A_cal``; ECE, high-confidence counts, anomaly AUROC and the
val-locked miss rate before and after); and, for a ``train_k_shot`` run, the classification of the new defect types
by the VLM and by the probe (``new_defect_classification``).

    python -m src.engine.unseen_eval aggregate --reports RUN_A/unseen_report.json RUN_B/... --out rule5.json
    python -m src.engine.unseen_eval calibrate --run-dir RUN_DIR [--out calibration.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.defect_dataset import ImageRecordDataset, classify_options, collate_images
from src.engine.evaluator import keyword_hits, macro_f1, words
from src.models.dinov2_probe import Standardizer, fit_ridge, knn_captions

DETECTORS = ("A_vlm", "B_probe", "C_knn", "D_cascade", "E_vlm_or_probe")
SCORED = ("A_vlm", "B_probe", "C_knn")  # D and E have no score of their own, only the OR of two flags
CASCADES = {"D_cascade": ("A_vlm", "C_knn"), "E_vlm_or_probe": ("A_vlm", "B_probe")}
SUBSETS = ("all", "seen", "unseen", "seen_structural", "seen_logical", "unseen_structural", "unseen_logical")
GRID_NAMES = (("upper left", "upper center", "upper right"), ("middle left", "center", "middle right"),
              ("lower left", "lower center", "lower right"))


# ---------------------------------------------------------------- statistics

def _log_binom_pmf(i: int, n: int, p: float) -> float:
    """log C(n, i) p^i (1-p)^(n-i) in log space (no overflow for n in the thousands); p strictly in (0, 1)."""
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p)
            + (n - i) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return min(1.0, sum(math.exp(_log_binom_pmf(i, n, p)) for i in range(k + 1)))


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    """Root of a monotone f on [lo, hi] with f(lo) and f(hi) of opposite sign."""
    f_lo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (f(mid) > 0) == (f_lo > 0):
            lo, f_lo = mid, f(mid)
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, level: float) -> tuple[float, float]:
    """Exact two-sided binomial interval for k successes in n trials.

    lower: P(X >= k | p) = alpha/2 (0 when k = 0); upper: P(X <= k | p) = alpha/2 (1 when k = n),
    alpha = 1 - level. Solved by bisection on the binomial CDF, so no scipy is needed.
    """
    if n < 1 or not 0 <= k <= n:
        raise ValueError(f"clopper_pearson needs 0 <= k <= n and n >= 1, got k={k}, n={n}")
    alpha = 1.0 - level
    lower = 0.0 if k == 0 else _bisect(lambda p: (1.0 - binom_cdf(k - 1, n, p)) - alpha / 2, 0.0, 1.0)
    upper = 1.0 if k == n else _bisect(lambda p: binom_cdf(k, n, p) - alpha / 2, 0.0, 1.0)
    return lower, upper


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pairs: 2 * P(X <= min(b, c)), X ~ Bin(b + c, 1/2).

    The binomial tail is summed in log space (``binom_cdf``, Wave 12 / audit P5): the old ``sum(comb) / 2.0 ** n``
    raised ``OverflowError`` once b + c >= 1024. Small-n values agree with the integer form to < 1e-12 relative."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be >= 0")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * binom_cdf(min(b, c), n, 0.5))


def average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties averaged."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=ranks) / counts)[inv]


def auroc(scores, positive) -> float | None:
    """Mann-Whitney AUROC of ``scores`` for the boolean ``positive``; None if one class is empty."""
    scores, positive = np.asarray(scores, dtype=np.float64), np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    r = average_ranks(scores)
    return float((r[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def lock_threshold(normal_scores, fpr_budget: float) -> float:
    """Threshold from val normal scores: the (k+1)-th largest with k = floor(budget * n); flag = score > t.

    At most k normal images score strictly above the (k+1)-th largest value (ties at t are not flagged), so
    the val false-positive rate never exceeds the budget.
    """
    s = np.sort(np.asarray(normal_scores, dtype=np.float64))[::-1]
    if s.size == 0:
        raise ValueError("no val normal image to lock a threshold on")
    if not np.isfinite(s).all():
        raise FloatingPointError("non-finite val normal score")
    if not 0.0 <= fpr_budget < 1.0:
        raise ValueError(f"fpr_budget must be in [0, 1), got {fpr_budget}")
    k = math.floor(fpr_budget * s.size + 1e-9)  # 1e-9: 0.1 * 30 is 3.0000000000000004 in floating point
    return float(s[k])


def rate_with_ci(k: int, n: int, level: float) -> dict:
    """{n, count, rate, ci} with a Clopper-Pearson interval; rate and ci are None when n = 0."""
    if n == 0:
        return {"n": 0, "count": 0, "rate": None, "ci": None}
    lo, hi = clopper_pearson(k, n, level)
    return {"n": n, "count": k, "rate": k / n, "ci": [lo, hi]}


# ---------------------------------------------------------------- the three scores

def good_letter(options: dict[str, str]) -> str:
    """The option letter of ``good`` (it must appear exactly once)."""
    good = [k for k, v in options.items() if v == "good"]
    if len(good) != 1:
        raise ValueError(f"classify options must contain 'good' exactly once, got {options}")
    return good[0]


def p_good_letter(letter_logprobs: dict[str, float], good: str, temperature: float = 1.0) -> float:
    """softmax(log-prob / T) over the sample's own option letters, read at the letter ``good``."""
    scaled = {k: v / temperature for k, v in letter_logprobs.items()}
    top = max(scaled.values())
    z = sum(math.exp(v - top) for v in scaled.values())
    return math.exp(scaled[good] - top) / z


def p_good(letter_logprobs: dict[str, float], options: dict[str, str], temperature: float = 1.0) -> float:
    """p(good) of one classify sample at temperature T (T = 1: the model as trained)."""
    if set(letter_logprobs) != set(options):
        raise ValueError("letter log-probs and options cover different letters")
    return p_good_letter(letter_logprobs, good_letter(options), temperature)


def probe_margin_scores(train_x: np.ndarray, train_labels: list[str], eval_x: np.ndarray,
                        eval_categories: list[str], probe, lam: float, seed: int) -> np.ndarray:
    """Per eval row: max over the category's seen defect labels of score(d) - score(<category>/good).

    Same features, train-only standardisation and fit as ``dinov2_probe.run_probe`` at its selected lambda:
    ridge scores are X W + b [M, L]; a logistic probe uses its decision function. Returns float64 [M].
    """
    labels = sorted(set(train_labels))
    index = {lab: i for i, lab in enumerate(labels)}
    y = np.array([index[v] for v in train_labels])
    xtr, xev = train_x, eval_x
    if probe.standardize:
        st = Standardizer(probe.std_eps).fit(xtr)
        xtr, xev = st.transform(xtr), st.transform(xev)
    if probe.kind == "ridge":
        w, b = fit_ridge(xtr, y, len(labels), lam)
        scores = xev.astype(np.float64) @ w + b                                       # [M, L]
    else:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=1.0 / lam, max_iter=probe.logistic_max_iter, random_state=seed).fit(xtr, y)
        scores = np.asarray(clf.decision_function(xev), dtype=np.float64)             # [M, L]
    out = np.empty(len(eval_categories), dtype=np.float64)
    for i, cat in enumerate(eval_categories):
        good = index.get(f"{cat}/good")
        defects = [index[lab] for lab in labels if lab.startswith(cat + "/") and lab != f"{cat}/good"]
        if good is None or not defects:
            raise ValueError(f"category {cat}: the probe needs a 'good' label and at least one seen defect label")
        out[i] = scores[i, defects].max() - scores[i, good]
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite probe margin")
    return out


def knn_to_normal_map(patches: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """patches [P, D], bank [K, D] -> [P]: Euclidean distance of each patch to its nearest memory-bank patch."""
    return torch.cdist(patches.float(), bank.float()).min(dim=1).values


@torch.no_grad()
def knn_max_patch_scores(tower, vision_cfg, train_records: list[dict], eval_records: list[dict], image_root,
                         batch_size: int, device: str) -> dict[str, float]:
    """sample_id -> max patch distance to the training normal images of the image's category.

    One memory bank per category (all patch tokens of its training normal images, [n_normal * P, D]), built
    and freed category by category so a 518 px bank (37 x 37 patches per image) never coexists with another.
    """
    dtype = next(tower.parameters()).dtype

    def patch_batches(records):
        loader = DataLoader(ImageRecordDataset(records, image_root, vision_cfg), batch_size=batch_size,
                            shuffle=False, collate_fn=collate_images)
        for batch in loader:
            _, _, patches, _ = tower.forward_all(batch["pixel_values"].to(device, dtype))  # [B, P, D]
            yield patches.float(), batch["samples"]

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in eval_records:
        by_cat[r["category"]].append(r)
    out: dict[str, float] = {}
    for cat in sorted(by_cat):
        normals = [r for r in train_records if r["category"] == cat and not r["is_anomalous"]]
        if not normals:
            raise ValueError(f"no normal training image for category {cat}: the memory bank would be empty")
        bank = torch.cat([p.reshape(-1, p.shape[-1]) for p, _ in patch_batches(normals)])  # [n_normal * P, D]
        for patches, samples in patch_batches(by_cat[cat]):
            for p, s in zip(patches, samples, strict=True):
                out[s["sample_id"]] = float(knn_to_normal_map(p, bank).max())
        del bank
    if len(out) != len(eval_records):
        raise AssertionError(f"kNN scored {len(out)} of {len(eval_records)} images")
    if not all(math.isfinite(v) for v in out.values()):
        raise FloatingPointError("non-finite kNN-to-normal score")
    return out


# ---------------------------------------------------------------- GT mask 3x3 grid

def mask_grid_cell(mask_path) -> tuple[int, int]:
    """(row, col) in {0, 1, 2}^2 of the GT mask centroid on a 3 x 3 grid over the image."""
    from PIL import Image

    with Image.open(mask_path) as im:
        m = np.asarray(im.convert("L")) > 0                                           # [H, W]
    if not m.any():
        raise ValueError(f"GT mask {mask_path} is empty")
    ys, xs = np.nonzero(m)
    h, w = m.shape
    return min(2, int(3 * ys.mean() / h)), min(2, int(3 * xs.mean() / w))


def caption_grid_claim(caption: str, grid_words) -> tuple[list[int] | None, list[int] | None] | None:
    """Rows / columns of the 3 x 3 grid a caption's location words name; None when it names no location.

    ``top``/``bottom`` words give rows 0/2, ``left``/``right`` words columns 0/2. A ``center`` word fills the
    axis no explicit word set (both axes when none did): "upper center" -> row 0, column 1; "center" -> cell
    (1, 1). An axis left open is returned as None (the claim covers the whole row or column).
    """
    toks = set(words(caption))
    rows, cols = set(), set()
    if toks & set(grid_words.top):
        rows.add(0)
    if toks & set(grid_words.bottom):
        rows.add(2)
    if toks & set(grid_words.left):
        cols.add(0)
    if toks & set(grid_words.right):
        cols.add(2)
    if toks & set(grid_words.center):
        if not rows:
            rows.add(1)
        if not cols:
            cols.add(1)
    if not rows and not cols:
        return None
    return (sorted(rows) or None, sorted(cols) or None)


def claim_hits(claim, cell: tuple[int, int]) -> bool:
    """A claim hits when every axis it names contains the GT cell's index on that axis (no claim never hits)."""
    if claim is None:
        return False
    rows, cols = claim
    return (rows is None or cell[0] in rows) and (cols is None or cell[1] in cols)


def constant_claim_floor(cells: list[tuple[int, int]]) -> dict:
    """Best hit rate of one constant claim on these GT cells: each of the 9 cells, 3 row-only and 3 column-only
    claims (picked on the same images, so an upper bound on any blind constant answer)."""
    if not cells:
        return {"hit_rate": None, "claim": None}
    claims = ([([r], [c]) for r in range(3) for c in range(3)] + [([r], None) for r in range(3)]
              + [(None, [c]) for c in range(3)])
    best = max(claims, key=lambda cl: sum(claim_hits(cl, x) for x in cells))
    return {"hit_rate": sum(claim_hits(best, x) for x in cells) / len(cells), "claim": list(best)}


def location_report(captions: list[str], cells: list[tuple[int, int]], grid_words) -> dict:
    """Hit rate of the captions' grid claims over all images (no claim = miss) and over the images with a claim."""
    claims = [caption_grid_claim(c, grid_words) for c in captions]
    hits = [claim_hits(cl, cell) for cl, cell in zip(claims, cells, strict=True)]
    n_claim = sum(cl is not None for cl in claims)
    return {"n_images": len(cells), "n_with_location": n_claim, "n_hits": sum(hits),
            "hit_rate_all": sum(hits) / len(cells) if cells else None,
            "hit_rate_with_location": sum(hits) / n_claim if n_claim else None,
            "n_both_axes": sum(cl is not None and cl[0] is not None and cl[1] is not None for cl in claims)}


# ---------------------------------------------------------------- detector evaluation (pure, on rows)

def paired_catches(rows: list[dict], x: str, y: str) -> tuple[int, int]:
    """Discordant catches of detectors x and y on the same defect rows: (only x flags, only y flags)."""
    return (sum(r["flags"][x] and not r["flags"][y] for r in rows),
            sum(r["flags"][y] and not r["flags"][x] for r in rows))


def subset_mask(rows: list[dict], name: str) -> list[bool]:
    """Which test defect rows belong to subset ``name`` (normal rows never do)."""
    def keep(r):
        if not r["is_anomalous"]:
            return False
        part = {"all": True, "seen": not r["unseen"], "unseen": r["unseen"]}
        if name in part:
            return part[name]
        side, kind = name.split("_")
        return (r["unseen"] == (side == "unseen")) and (r["logical"] == (kind == "logical"))
    return [keep(r) for r in rows]


def evaluate_detectors(rows: list[dict], ucfg) -> dict:
    """Lock thresholds on val normal rows, then score the test rows. Pure function of the rows and the config.

    Each row: ``split`` (val/test), ``is_anomalous``, ``unseen``, ``logical`` and ``scores`` {A_vlm, B_probe,
    C_knn}. Adds ``flags`` {A, B, C, D, E} to every row in place and returns thresholds, val / test FPR, AUROC and
    per-subset miss rates for each detector, the McNemar test of A vs C on the unseen defects and the McNemar test
    of D vs E on the unseen and on the seen defects.
    """
    val_normal = [r for r in rows if r["split"] == "val" and not r["is_anomalous"]]
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        raise ValueError("no test row to evaluate")
    thresholds = {d: lock_threshold([r["scores"][d] for r in val_normal], ucfg.fpr_budget) for d in SCORED}
    for r in rows:
        f = {d: r["scores"][d] > thresholds[d] for d in SCORED}
        for name, (x, y) in CASCADES.items():
            f[name] = f[x] or f[y]
        r["flags"] = f
    level = ucfg.ci_level
    out = {"thresholds": thresholds, "n_val_normal": len(val_normal), "detectors": {}}
    test_normal = [r for r in test if not r["is_anomalous"]]
    for d in DETECTORS:
        rec = {"val_fpr": rate_with_ci(sum(r["flags"][d] for r in val_normal), len(val_normal), level),
               "test_fpr": rate_with_ci(sum(r["flags"][d] for r in test_normal), len(test_normal), level),
               "miss": {}, "auroc": {}}
        for name in SUBSETS:
            sub = [r for r, k in zip(test, subset_mask(test, name)) if k]
            rec["miss"][name] = rate_with_ci(sum(not r["flags"][d] for r in sub), len(sub), level)
            if d in SCORED:  # normal test images against this subset's defects
                pair = test_normal + sub
                rec["auroc"][name] = auroc([r["scores"][d] for r in pair], [r["is_anomalous"] for r in pair])
        if d not in SCORED:
            rec["auroc"] = None  # a rule on two flags has no ranking score
        out["detectors"][d] = rec
    unseen = [r for r in test if r["is_anomalous"] and r["unseen"]]
    b, c = paired_catches(unseen, "A_vlm", "C_knn")  # only A catches, only C catches
    out["mcnemar_A_vs_C_unseen"] = {"n_unseen": len(unseen), "only_A_catches": b, "only_C_catches": c,
                                    "p_value": mcnemar_exact(b, c)}
    out["mcnemar_D_vs_E"] = {}
    for side in ("unseen", "seen"):
        sub = [r for r in test if r["is_anomalous"] and r["unseen"] == (side == "unseen")]
        b, c = paired_catches(sub, "D_cascade", "E_vlm_or_probe")
        out["mcnemar_D_vs_E"][side] = {"n": len(sub), "only_D_catches": b, "only_E_catches": c,
                                       "p_value": mcnemar_exact(b, c)}
    return out


def misclassification(rows: list[dict], key: str) -> dict[str, dict[str, int]]:
    """held-out label -> {predicted label: count} over the unseen test defects (``key``: the prediction field)."""
    out: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r["split"] == "test" and r["unseen"]:
            out[r["label"]][r[key]] += 1
    return {lab: dict(c.most_common()) for lab, c in sorted(out.items())}


def explanation_report(rows: list[dict], ucfg, morphology: list[str]) -> dict:
    """Caption faithfulness on the unseen test defects caught by ``ucfg.explain_on``.

    Morphology-keyword recall / precision of the VLM caption and of the nearest training caption against the
    reference caption, and the 3 x 3 location hit rate of both against the GT mask cell (with the best constant
    claim as the blind floor).
    """
    det = {"vlm": "A_vlm", "knn": "C_knn", "cascade": "D_cascade"}[ucfg.explain_on]
    caught = [r for r in rows if r["split"] == "test" and r["unseen"] and r["flags"][det]]
    refs = [r["reference"] for r in caught]
    cells = [tuple(r["gt_cell"]) for r in caught]
    rep = {"caught_by": det, "n_images": len(caught),
           "morphology": {"vlm": keyword_hits([r["caption"] for r in caught], refs, morphology),
                          "knn_captions": keyword_hits([r["knn_caption"] for r in caught], refs, morphology)},
           "location": {"vlm": location_report([r["caption"] for r in caught], cells, ucfg.grid_words),
                        "knn_captions": location_report([r["knn_caption"] for r in caught], cells, ucfg.grid_words),
                        "constant_floor": constant_claim_floor(cells), "uniform_cell_floor": 1 / 9,
                        "gt_cells": {GRID_NAMES[r][c]: n for (r, c), n in sorted(Counter(cells).items())}}}
    return rep


# ---------------------------------------------------------------- Wave 6.5: temperature calibration of A

def option_matrix(letter_logprobs: list[dict[str, float]], answers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """[N, K] option log-probs (letters sorted per sample, padded with -inf to the widest sample's K) and the [N]
    column of each answer letter."""
    if len(letter_logprobs) != len(answers) or not answers:
        raise ValueError("option_matrix needs equally long, non-empty log-prob and answer lists")
    width = max(len(lp) for lp in letter_logprobs)
    lp = np.full((len(answers), width), -np.inf)
    idx = np.empty(len(answers), dtype=np.int64)
    for i, (d, a) in enumerate(zip(letter_logprobs, answers, strict=True)):
        letters = sorted(d)
        lp[i, :len(letters)] = [d[k] for k in letters]
        idx[i] = letters.index(a)  # raises if the answer is not one of the sample's letters
        if not all(math.isfinite(d[k]) for k in letters):
            raise FloatingPointError(f"non-finite option log-prob in row {i}")
    return lp, idx


def scaled_log_softmax(lp: np.ndarray, temperature: float) -> np.ndarray:
    """[N, K] log softmax of lp / T over each row's options (padding stays -inf)."""
    from scipy.special import logsumexp

    z = lp / temperature
    return z - logsumexp(z, axis=1, keepdims=True)


def mean_nll(lp: np.ndarray, idx: np.ndarray, temperature: float) -> float:
    """Mean negative log-likelihood of the answer letters under softmax(lp / T)."""
    return float(-scaled_log_softmax(lp, temperature)[np.arange(len(idx)), idx].mean())


def calibrate_temperature(letter_logprobs: list[dict[str, float]], answers: list[str], t_min: float,
                          t_max: float) -> float:
    """The single T in [t_min, t_max] minimising the mean NLL of softmax(log-probs / T) at the answer letters.

    Takes the val log-probs only (the caller never passes test rows). With beta = 1 / T the NLL is
    logsumexp(beta * lp) - beta * lp[answer], convex in beta, so a bounded scalar search over beta in
    [1 / t_max, 1 / t_min] finds the global minimum. Dividing log-probs by T equals dividing the logits by T: the
    log-normaliser is a per-sample constant that cancels in the softmax over the options.
    """
    from scipy.optimize import minimize_scalar

    lp, idx = option_matrix(letter_logprobs, answers)
    res = minimize_scalar(lambda beta: mean_nll(lp, idx, 1.0 / beta), bounds=(1.0 / t_max, 1.0 / t_min),
                          method="bounded", options={"xatol": 1e-10})
    if not res.success:
        raise RuntimeError(f"temperature search did not converge: {res.message}")
    t = float(1.0 / res.x)
    if mean_nll(lp, idx, t) > mean_nll(lp, idx, 1.0) + 1e-9:  # T = 1 is inside the range, so never worse
        raise AssertionError(f"fitted T={t} has a higher val NLL than T=1")
    return t


def expected_calibration_error(conf, correct, n_bins: int) -> float:
    """sum over equal-width confidence bins (lo, hi] of |bin| / n * |accuracy(bin) - mean confidence(bin)|."""
    conf, correct = np.asarray(conf, dtype=np.float64), np.asarray(correct, dtype=np.float64)
    if conf.size == 0:
        raise ValueError("no prediction to compute the ECE on")
    b = np.clip(np.ceil(conf * n_bins - 1e-9).astype(np.int64) - 1, 0, n_bins - 1)  # 1e-9: 0.9 * 10 > 9.0
    ece = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            ece += m.sum() / conf.size * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def calibration_metrics(items: list[dict], temperature: float, cal) -> dict:
    """NLL, accuracy, ECE and high-confidence count / accuracy of the classify answer at temperature T.

    ``items``: rows with ``letter_logprobs`` and ``answer`` (a letter; rows whose answer is None, the held-out types
    of a zero-shot run, have no correct option and are left out). Confidence = the largest option probability;
    T rescales the confidence only, the argmax (so the accuracy) does not move.
    """
    answered = [it for it in items if it["answer"] is not None]
    lp, idx = option_matrix([it["letter_logprobs"] for it in answered], [it["answer"] for it in answered])
    logp = scaled_log_softmax(lp, temperature)
    prob = np.exp(logp)
    conf, correct = prob.max(axis=1), prob.argmax(axis=1) == idx
    hi = conf >= cal.confident_p
    return {"n": len(answered), "nll": float(-logp[np.arange(len(idx)), idx].mean()),
            "accuracy": float(correct.mean()), "ece": expected_calibration_error(conf, correct, cal.ece_bins),
            "confident": {"min_p": cal.confident_p, "n": int(hi.sum()), "n_correct": int((hi & correct).sum()),
                          "accuracy": float(correct[hi].mean()) if hi.any() else None}}


def anomaly_record(val_items: list[dict] | None, test_items: list[dict], temperature: float, ucfg) -> dict:
    """1 - p(good) at temperature T as the anomaly score: test AUROC (normal vs all / seen / unseen defects) and,
    when val items exist, the val-normal threshold at ``fpr_budget`` with the val / test FPR and test miss rates."""
    def score(it):
        return 1.0 - p_good_letter(it["letter_logprobs"], it["good_letter"], temperature)

    normal = [it for it in test_items if not it["is_anomalous"]]
    groups = {"all": [it for it in test_items if it["is_anomalous"]]}
    groups["seen"] = [it for it in groups["all"] if not it["unseen"]]
    groups["unseen"] = [it for it in groups["all"] if it["unseen"]]
    rec = {"auroc": {}}
    for name, defects in groups.items():
        pair = normal + defects
        rec["auroc"][name] = auroc([score(it) for it in pair], [it["is_anomalous"] for it in pair])
    if val_items is None:
        return rec
    val_normal = [score(it) for it in val_items if not it["is_anomalous"]]
    t = lock_threshold(val_normal, ucfg.fpr_budget)
    rec["threshold"] = t
    rec["val_fpr"] = rate_with_ci(sum(v > t for v in val_normal), len(val_normal), ucfg.ci_level)
    rec["test_fpr"] = rate_with_ci(sum(score(it) > t for it in normal), len(normal), ucfg.ci_level)
    rec["miss"] = {name: rate_with_ci(sum(score(it) <= t for it in defects), len(defects), ucfg.ci_level)
                   for name, defects in groups.items()}
    return rec


def calibration_report(val_items: list[dict] | None, test_items: list[dict], ucfg) -> dict:
    """``A_cal``: T fitted on the val items alone, frozen, then applied to test; every number before (T = 1) and after.

    Items: ``letter_logprobs``, ``good_letter``, ``answer`` (letter or None), ``is_anomalous``, ``unseen``.
    ``val_items`` None (a run that never stored val log-probs): no T is fitted and only the test numbers at T = 1
    are reported (``status: no_val_logprobs``). ``ucfg`` needs ``fpr_budget``, ``ci_level`` and ``calibration``.
    """
    cal = ucfg.calibration
    out = {"settings": cal.to_dict(), "fpr_budget": ucfg.fpr_budget}
    if val_items is None:
        out.update(status="no_val_logprobs", temperature=None, n_val_fit=0)
        temps = {"before": 1.0}
    else:
        answered = [it for it in val_items if it["answer"] is not None]
        t = calibrate_temperature([it["letter_logprobs"] for it in answered], [it["answer"] for it in answered],
                                  cal.t_min, cal.t_max)
        out.update(status="fitted_on_val", temperature=t, n_val_fit=len(answered))
        temps = {"before": 1.0, "after": t}
    for split, items in (("val", val_items), ("test", test_items)):
        if items is not None:
            out[split] = {name: calibration_metrics(items, t, cal) for name, t in temps.items()}
    out["anomaly"] = {name: anomaly_record(val_items, test_items, t, ucfg) for name, t in temps.items()}
    return out


# ---------------------------------------------------------------- Wave 6.5: few-shot onboarding

def new_defect_classification(rows: list[dict], new_labels: list[str]) -> dict:
    """VLM and probe on the new defect types of a ``train_k_shot`` run (test rows only).

    Macro-F1 over the new labels on all test rows (predicting a new label for any other image counts against its
    precision), recall on the new-type images, per-label recall and the exact McNemar test of the two on the
    new-type images (paired: right / wrong per image). The VLM chooses among its own category's options (category
    given); the probe chooses among all labels.
    """
    test = [r for r in rows if r["split"] == "test"]
    y = [r["label"] for r in test]
    new = sorted(new_labels)
    out = {"new_labels": new, "n_test_new": sum(t in new for t in y)}
    if out["n_test_new"] == 0:
        raise ValueError("no test image of a new defect type")
    for who, key in (("vlm", "vlm_predicted"), ("probe", "probe_predicted")):
        pred = [r[key] for r in test]
        pairs = [(t, p) for t, p in zip(y, pred, strict=True) if t in new]
        per_label = {}
        for lab in new:
            preds = [p for t, p in pairs if t == lab]
            if preds:
                per_label[lab] = sum(p == lab for p in preds) / len(preds)
        out[who] = {"macro_f1_new": macro_f1(y, pred, new), "recall_new": sum(t == p for t, p in pairs) / len(pairs),
                    "per_label_recall": per_label}
    hits = [(r["vlm_predicted"] == r["label"], r["probe_predicted"] == r["label"]) for r in test if r["label"] in new]
    b, c = sum(v and not q for v, q in hits), sum(q and not v for v, q in hits)
    out["mcnemar_vlm_vs_probe_new"] = {"n": len(hits), "only_vlm_correct": b, "only_probe_correct": c,
                                       "p_value": mcnemar_exact(b, c)}
    return out


# ---------------------------------------------------------------- pre-registered reading rules

RULES = {
    1: "C misses significantly fewer unseen defects than A (exact McNemar p < alpha): detection goes to a "
       "type-agnostic frozen-feature gate, decoupled from VLM training",
    2: "A does not miss more unseen defects than C: the VLM can keep the detection decision",
    3: "D (A OR C) misses at most cascade_miss_ratio x the unseen misses of the better of A and C, with a test "
       "FPR increase <= cascade_max_fpr_increase: the cascade is the architecture answer",
    4: "VLM morphology recall on the caught unseen defects is not above knn_captions: the VLM retrieves sentence "
       "patterns; downgrade it to a controlled-vocabulary attribute extractor",
    5: "the seed-to-seed range of the seen-defect miss rate exceeds the A-C gap on unseen defects: report "
       "'not distinguishable' instead of a ranking",
}


def _rule(number: int, holds, status: str, evidence: dict) -> dict:
    return {"rule": number, "text": RULES[number], "holds": holds, "status": status, "evidence": evidence}


def verdicts(det: dict, expl: dict, ucfg) -> list[dict]:
    """Apply the five rules of ``docs/wave6_unseen_protocol.md`` to one run (rule 5 waits for ``aggregate``)."""
    d = det["detectors"]
    miss = {k: d[k]["miss"]["unseen"] for k in DETECTORS}
    mc = det["mcnemar_A_vs_C_unseen"]
    out = []
    if miss["A_vlm"]["n"] == 0:
        for i in (1, 2, 3):
            out.append(_rule(i, None, "insufficient_data", {"reason": "no unseen defect in test"}))
    else:
        ka, kc, kd = miss["A_vlm"]["count"], miss["C_knn"]["count"], miss["D_cascade"]["count"]
        out.append(_rule(1, kc < ka and mc["p_value"] < ucfg.mcnemar_alpha, "decided",
                         {"A_misses": ka, "C_misses": kc, "p_value": mc["p_value"], "alpha": ucfg.mcnemar_alpha}))
        out.append(_rule(2, ka <= kc, "decided", {"A_misses": ka, "C_misses": kc}))
        fpr = {k: d[k]["test_fpr"]["rate"] for k in DETECTORS}
        # the better single detector: fewer unseen misses, then lower test FPR (A on a full tie)
        best = min(("A_vlm", "C_knn"), key=lambda k: (miss[k]["count"], fpr[k] if fpr[k] is not None else 0.0))
        kb = miss[best]["count"]
        ev = {"best_single": best, "best_single_misses": kb, "D_misses": kd,
              "miss_ratio_limit": ucfg.cascade_miss_ratio, "D_test_fpr": fpr["D_cascade"],
              "best_single_test_fpr": fpr[best], "fpr_increase_limit": ucfg.cascade_max_fpr_increase}
        if kb == 0 or fpr["D_cascade"] is None or fpr[best] is None:
            ev["reason"] = "the better single detector already misses none" if kb == 0 else "no normal test image"
            out.append(_rule(3, None, "insufficient_data", ev))
        else:
            ok = (kd <= ucfg.cascade_miss_ratio * kb
                  and fpr["D_cascade"] - fpr[best] <= ucfg.cascade_max_fpr_increase + 1e-12)
            out.append(_rule(3, ok, "decided", ev))
    rv, rk = expl["morphology"]["vlm"]["recall"], expl["morphology"]["knn_captions"]["recall"]
    ev4 = {"vlm_recall": rv, "knn_recall": rk, "n_images": expl["n_images"]}
    if rv is None or rk is None:
        out.append(_rule(4, None, "insufficient_data", ev4))
    else:
        out.append(_rule(4, rv <= rk, "decided", ev4))
    out.append(_rule(5, None, "pending_multi_seed",
                     {"seen_miss_rate": {k: d[k]["miss"]["seen"]["rate"] for k in ("A_vlm", "C_knn")},
                      "unseen_miss_rate": {k: miss[k]["rate"] for k in ("A_vlm", "C_knn")}}))
    return out


def aggregate(reports: list[dict]) -> dict:
    """Rule 5 over the unseen reports of one config run with different ``run.seed`` values.

    range_X = max - min over seeds of detector X's seen-defect miss rate (X in A, C); gap = |mean over seeds of
    A's unseen miss rate - the same for C|. Rule 5 holds (``not distinguishable``) when max(range_A, range_C) >
    gap. All reports must share the held-out list, the unseen_eval settings and the split seed.
    """
    if len(reports) < 2:
        raise ValueError("rule 5 needs the reports of at least 2 seeds")
    for key in ("held_out_defects", "unseen_eval", "split_seed"):
        if any(r[key] != reports[0][key] for r in reports):
            raise ValueError(f"reports differ in {key}: they are not repeats of one protocol")
    seeds = [r["run_seed"] for r in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate run.seed among the reports: {seeds}")

    def rates(det, subset):
        vals = [r["detectors"][det]["miss"][subset]["rate"] for r in reports]
        if any(v is None for v in vals):
            raise ValueError(f"{det} has no {subset} defect in some report")
        return vals

    seen = {d: rates(d, "seen") for d in ("A_vlm", "C_knn")}
    unseen = {d: rates(d, "unseen") for d in ("A_vlm", "C_knn")}
    ranges = {d: max(v) - min(v) for d, v in seen.items()}
    gap = abs(float(np.mean(unseen["A_vlm"])) - float(np.mean(unseen["C_knn"])))
    holds = max(ranges.values()) > gap
    return {"rule": 5, "text": RULES[5], "holds": holds, "status": "decided", "n_seeds": len(reports), "seeds": seeds,
            "run_names": [r["run_name"] for r in reports], "seen_miss_rate": seen, "seen_miss_range": ranges,
            "unseen_miss_rate": unseen, "unseen_gap_A_minus_C_mean": gap,
            "reading": "not distinguishable" if holds else "ranking stands"}


# ---------------------------------------------------------------- orchestration inside a stitch run

def build_rows(cfg, holdout: dict, splits: dict, image_root, val_letters: dict, preds: list[dict],
               samples: dict, probe: dict, knn: dict[str, float], probe_margin: dict[str, np.ndarray],
               knn_caption_by_id: dict[str, str]) -> list[dict]:
    """One row per val and test image with its three scores, the classify option log-probs (``letter_logprobs``,
    ``good_letter``, ``answer``; Wave 6.5 calibration) and (test only) caption, nearest training caption, probe
    prediction and GT mask cell."""
    held, logical = set(holdout["held_out_defects"]), set(holdout["logical_labels"])
    cls = {s["record_id"]: s for split in ("val", "test") for s in samples[split] if s["task"] == "classify"}
    test_letters = {p["sample_id"]: p["letter_logprobs"] for p in preds if p["task"] == "classify"}
    captions = {p["sample_id"].rsplit("::", 1)[0]: p["generated"] for p in preds if p["task"] == "caption"}
    probe_pred = dict(zip([r["sample_id"] for r in probe["features"]["test"][1]], probe["test_predictions"],
                          strict=True))
    rows = []
    for split, letters in (("val", val_letters), ("test", test_letters)):
        margins = dict(zip([r["sample_id"] for r in probe["features"][split][1]], probe_margin[split], strict=True))
        for r in splits[split]:
            s = cls[r["sample_id"]]
            lp = letters[s["sample_id"]]
            pred_letter = max(sorted(lp), key=lambda k: lp[k])
            row = {"sample_id": r["sample_id"], "split": split, "label": r["label"], "category": r["category"],
                   "is_anomalous": r["is_anomalous"], "unseen": r["label"] in held, "logical": r["label"] in logical,
                   "scores": {"A_vlm": 1.0 - p_good(lp, s["options"]), "B_probe": float(margins[r["sample_id"]]),
                              "C_knn": knn[r["sample_id"]]},
                   "vlm_predicted": f"{r['category']}/{s['options'][pred_letter]}",
                   "letter_logprobs": lp, "good_letter": good_letter(s["options"]), "answer": s["answer"]}
            if split == "test":
                row.update(probe_predicted=probe_pred[r["sample_id"]], caption=captions[r["sample_id"]],
                           knn_caption=knn_caption_by_id[r["sample_id"]], reference=r["caption"], gt_cell=None)
                if r["is_anomalous"] and row["unseen"]:
                    if not r.get("mask_relpath"):
                        raise ValueError(f"unseen defect {r['sample_id']} has no GT mask")
                    row["gt_cell"] = list(mask_grid_cell(Path(image_root) / r["mask_relpath"]))
            rows.append(row)
    return rows


def run_unseen_eval(cfg, model, samples: dict, preds: list[dict], val_letters: dict[str, dict], probe: dict,
                    splits: dict, holdout: dict, image_root, device: str) -> tuple[dict, list[dict]]:
    """All five detectors, the explanation checks, the rules, the temperature calibration and (``train_k_shot``)
    the new-type classification for one trained stitch run.

    ``samples``: task samples per split; ``preds``: the test predictions (classify letter log-probs, captions);
    ``val_letters``: classify sample id -> option log-probs on val (the only input of the temperature fit);
    ``probe``: the result of ``pipeline.probe_features`` (with ``features`` and ``best_lambda``). Returns the
    report and the per-image rows (val and test) for ``unseen_predictions.jsonl``.
    """
    u = cfg.unseen_eval
    feats = probe["features"]
    xtr, rtr = feats["train"]
    margins = {split: probe_margin_scores(xtr, [r["label"] for r in rtr], feats[split][0],
                                          [r["category"] for r in feats[split][1]], cfg.probe, probe["best_lambda"],
                                          cfg.run.seed) for split in ("val", "test")}
    knn = knn_max_patch_scores(model.vision, cfg.vision, splits["train"], splits["val"] + splits["test"], image_root,
                               u.knn_batch_size, device)
    retrieved = knn_captions(xtr, [r["caption"] for r in rtr], feats["test"][0], cfg.probe)
    knn_caption_by_id = dict(zip([r["sample_id"] for r in feats["test"][1]], retrieved, strict=True))
    rows = build_rows(cfg, holdout, splits, image_root, val_letters, preds, samples, probe, knn, margins,
                      knn_caption_by_id)
    det = evaluate_detectors(rows, u)
    expl = explanation_report(rows, u, list(cfg.eval.keywords.morphology))
    expl["vlm_misclassification"] = misclassification(rows, "vlm_predicted")
    expl["probe_misclassification"] = misclassification(rows, "probe_predicted")
    test = [r for r in rows if r["split"] == "test"]
    calibration = calibration_report([r for r in rows if r["split"] == "val"], test, u)
    for r in rows:  # A_cal: the val-fitted T applied to every row (recorded, not one of the five detectors)
        r["scores"]["A_cal"] = 1.0 - p_good_letter(r["letter_logprobs"], r["good_letter"], calibration["temperature"])
    k = holdout.get("train_k_shot")
    report = {"run_name": cfg.run.name, "run_seed": cfg.run.seed, "split_seed": cfg.split.seed,
              "held_out_defects": holdout["held_out_defects"], "logical_labels": holdout["logical_labels"],
              "train_k_shot": k, "unseen_eval": u.to_dict(),
              "n_images": {"val": sum(r["split"] == "val" for r in rows), "test": len(test),
                           "test_normal": sum(not r["is_anomalous"] for r in test),
                           "test_seen_defect": sum(r["is_anomalous"] and not r["unseen"] for r in test),
                           "test_unseen_defect": sum(r["unseen"] for r in test)},
              **det, "explanation": expl, "calibration": calibration,
              "fewshot": None if k is None else {"train_k_shot": k, **new_defect_classification(
                  rows, holdout["held_out_defects"])}}
    report["verdicts"] = verdicts(det, expl, u)
    return report, rows


def summary(report: dict) -> dict:
    """Compact record for ``run_manifest.json`` metrics: unseen / seen miss rates, test FPR, rule outcomes, the
    D vs E test, the calibration (T, ECE, unseen miss before / after) and the few-shot scores."""
    d = report["detectors"]
    cal = report["calibration"]
    fs = report["fewshot"]
    return {"n_images": report["n_images"], "thresholds": report["thresholds"],
            "miss_unseen": {k: d[k]["miss"]["unseen"]["rate"] for k in DETECTORS},
            "miss_seen": {k: d[k]["miss"]["seen"]["rate"] for k in DETECTORS},
            "test_fpr": {k: d[k]["test_fpr"]["rate"] for k in DETECTORS},
            "mcnemar_p_A_vs_C_unseen": report["mcnemar_A_vs_C_unseen"]["p_value"],
            "mcnemar_p_D_vs_E_unseen": report["mcnemar_D_vs_E"]["unseen"]["p_value"],
            "calibration": {"temperature": cal["temperature"],
                            "val_ece": {k: v["ece"] for k, v in cal["val"].items()},
                            "test_ece": {k: v["ece"] for k, v in cal["test"].items()},
                            "test_confident_n": {k: v["confident"]["n"] for k, v in cal["test"].items()},
                            "miss_unseen": {k: v["miss"]["unseen"]["rate"] for k, v in cal["anomaly"].items()}},
            "fewshot": None if fs is None else {who: {"macro_f1_new": fs[who]["macro_f1_new"],
                                                      "recall_new": fs[who]["recall_new"]} for who in ("vlm", "probe")},
            "verdicts": {f"rule{v['rule']}": {"holds": v["holds"], "status": v["status"]}
                         for v in report["verdicts"]}}


# ---------------------------------------------------------------- calibrate CLI on a finished run folder

VAL_LOGPROBS = "val_classify_logprobs"  # artifact name of val_classify_logprobs.jsonl (stitch runs from Wave 6.5 on)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_items(run_dir: Path, manifest: dict) -> tuple[list[dict] | None, list[dict]]:
    """(val items or None, test items) of a verified stitch run, as ``calibration_report`` reads them.

    Test: the classify rows of ``predictions.jsonl``. The file stores only letters, so each option list is rebuilt
    with ``classify_options`` from the manifest's split seed and label lists (held-out types of a zero-shot run are
    left out, as in the run); every row's letters and GT letter must match. Val: ``val_classify_logprobs.jsonl``
    (it stores its options), or None when the run never wrote it (runs before Wave 6.5).
    """
    seed = manifest["config"]["split"]["seed"]
    holdout = manifest["data"].get("holdout") or {}
    held = set(holdout.get("held_out_defects", []))
    excluded = held if holdout.get("train_k_shot") is None else set()
    space: dict[str, set[str]] = defaultdict(set)
    for labels in manifest["data"]["split_labels"].values():
        for lab in labels:
            if lab not in excluded:
                cat, defect = lab.split("/", 1)
                space[cat].add(defect)
    space = {c: sorted(v) for c, v in space.items()}
    test = []
    for r in _read_jsonl(run_dir / manifest["artifacts"]["predictions"]["path"]):
        if r["task"] != "classify":
            continue
        rid = r["sample_id"].rsplit("::", 1)[0]
        cat, defect = r["label"].split("/", 1)
        options = classify_options(rid, cat, space, seed)
        if set(options) != set(r["letter_logprobs"]):
            raise ValueError(f"{rid}: rebuilt options {sorted(options)} != stored letters {sorted(r['letter_logprobs'])}")
        if r["answer"] is not None and options[r["answer"]] != defect:
            raise ValueError(f"{rid}: rebuilt options put {defect!r} under another letter than {r['answer']!r}")
        test.append({"sample_id": rid, "letter_logprobs": r["letter_logprobs"], "good_letter": good_letter(options),
                     "answer": r["answer"], "is_anomalous": defect != "good", "unseen": r["label"] in held})
    expected = manifest["counts"]["eval_classify"]["actual"]
    if len(test) != expected:
        raise AssertionError(f"{len(test)} classify rows in predictions.jsonl, manifest counts {expected}")
    if VAL_LOGPROBS not in manifest["artifacts"]:
        return None, test
    val = [{"sample_id": r["sample_id"], "letter_logprobs": r["letter_logprobs"],
            "good_letter": good_letter(r["options"]), "answer": r["answer"], "is_anomalous": r["is_anomalous"],
            "unseen": r["label"] in held}
           for r in _read_jsonl(run_dir / manifest["artifacts"][VAL_LOGPROBS]["path"])]
    return val, test


def calibrate_run(run_dir, settings_config) -> dict:
    """``calibration_report`` of one finished stitch run folder (read-only; its manifest must verify).

    The settings (``fpr_budget``, ``ci_level``, ``calibration``) are the run's own ``unseen_eval`` section when it
    has one, otherwise the ``unseen_eval`` section of ``settings_config`` (a committed config file).
    """
    from src.config import Cfg, load_config
    from src.utils.manifest import verify_manifest

    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise ValueError(f"{run_dir}: manifest does not verify: {problems}")
    if manifest["run_kind"] != "stitch":
        raise ValueError(f"{run_dir}: calibrate needs a stitch run, got {manifest['run_kind']}")
    if "unseen_eval" in manifest["config"]:
        ucfg, source = Cfg(manifest["config"]["unseen_eval"]), "run config"
    else:
        path = Path(settings_config).resolve()
        ucfg = load_config(path).unseen_eval
        source = (path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path).as_posix()
    val, test = run_items(run_dir, manifest)
    rep = calibration_report(val, test, ucfg)
    return {"run_name": manifest["run_name"], "run_dir": run_dir.as_posix(), "git": manifest["git"],
            "config_sha256": manifest["config_sha256"], "settings_source": source,
            "n_items": {"val": None if val is None else len(val), "test": len(test)}, **rep}


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = REPO_ROOT / "configs" / "unseen_dinov2_resampler_hires518_2stage.yaml"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 6 rule 5 over seeds; Wave 6.5 temperature calibration of a run.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--reports", nargs="+", required=True, help="unseen_report.json of each seed")
    a.add_argument("--out", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--run-dir", required=True, help="a finished stitch run folder (read-only)")
    c.add_argument("--out", default=None, help="write the full report here (JSON)")
    c.add_argument("--settings-config", default=str(DEFAULT_SETTINGS),
                   help="config whose unseen_eval section is used when the run itself has none")
    args = ap.parse_args(argv)
    if args.cmd == "calibrate":
        result = calibrate_run(args.run_dir, args.settings_config)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        brief = {"run": result["run_name"], "status": result["status"], "temperature": result["temperature"],
                 "test_ece": {k: v["ece"] for k, v in result["test"].items()},
                 "test_confident": {k: [v["confident"]["n"], v["confident"]["accuracy"]] for k, v in result["test"].items()},
                 "test_auroc_all": {k: v["auroc"]["all"] for k, v in result["anomaly"].items()}}
        print(json.dumps(brief, ensure_ascii=False))
        return 0
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
    result = {**aggregate(reports), "reports": [Path(p).as_posix() for p in args.reports]}
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("holds", "reading", "n_seeds")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
