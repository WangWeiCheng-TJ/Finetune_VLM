"""Linear-probe upper bound and retrieval baseline on the same frozen DINOv2 features the projector sees.

If the probe separates the defect labels but the stitched LLM does not, the signal is lost in the
projector / modality alignment; if the probe also fails, the loss happens before the LLM (input
resolution, pooling or domain gap of DINOv2). Features are pooled patch tokens (``mean``/``max``)
and/or the CLS token, concatenated in ``probe.pooling`` order. Standardisation statistics and the
ridge / logistic weights use the training split only; lambda is picked on val, test is scored once.

For a dual-encoder run the features of the second tower (SigLIP / CLIP; its ``cls`` is the model's own
pooled image embedding) are appended to the DINOv2 ones, so the probe bounds what the fusion head sees.

``knn_captions`` is the cheapest caption baseline: copy the caption of the most similar training
image (cosine on the standardised probe features). Caption scores of the stitched LLM only mean
something if they beat this.
"""
from __future__ import annotations

import numpy as np
import torch

from src.config import Cfg
from src.engine.evaluator import accuracy, macro_f1


def pool_features(cls: torch.Tensor, patches: torch.Tensor, pooling: list[str]) -> torch.Tensor:
    """cls [B,D], patches [B,N,D] -> [B, D * len(pooling)]."""
    parts = {"cls": lambda: cls, "mean": lambda: patches.mean(dim=1), "max": lambda: patches.amax(dim=1)}
    return torch.cat([parts[p]() for p in pooling], dim=-1)


@torch.no_grad()
def extract_features(tower, loader, pooling: list[str], device: str, semantic=None) -> tuple[np.ndarray, list[dict]]:
    """Run the frozen tower over a loader of {pixel_values, samples}; returns float32 features + samples.

    ``semantic``: the second tower of a dual-encoder model; its pooled features (from
    ``pixel_values_semantic``) are appended after the DINOv2 ones: [M, D * P] -> [M, (D + D_a) * P].
    """
    feats, samples = [], []
    dtype = next(tower.parameters()).dtype
    for batch in loader:
        cls, _, patches, _ = tower.forward_all(batch["pixel_values"].to(device, dtype))
        f = pool_features(cls.float(), patches.float(), pooling)
        if semantic is not None:
            s_dtype = next(semantic.parameters()).dtype
            s_cls, _, s_patches, _ = semantic.forward_all(batch["pixel_values_semantic"].to(device, s_dtype))
            f = torch.cat([f, pool_features(s_cls.float(), s_patches.float(), pooling)], dim=-1)
        feats.append(f.cpu())
        samples.extend(batch["samples"])
    x = torch.cat(feats).numpy().astype(np.float32)
    if not np.isfinite(x).all():
        raise FloatingPointError("non-finite DINOv2 features")
    return x, samples


class Standardizer:
    """Per-feature z-score with statistics from the rows passed to ``fit`` (the training split)."""

    def __init__(self, eps: float):
        self.eps = eps

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + self.eps
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def fit_ridge(x: np.ndarray, y: np.ndarray, n_classes: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form multi-output ridge on one-hot targets with an unpenalised intercept (float64).

    Centre X and Y on the training rows, then W = (Xc^T Xc + lam I)^-1 Xc^T Yc (primal, D <= M) or
    W = Xc^T (Xc Xc^T + lam I)^-1 Yc (dual, D > M); both are the same minimiser. b = mean(Y) - mean(X) W.
    """
    x = x.astype(np.float64)
    yo = np.eye(n_classes)[y]
    xm, ym = x.mean(axis=0), yo.mean(axis=0)
    xc, yc = x - xm, yo - ym
    m, d = xc.shape
    if d <= m:
        w = np.linalg.solve(xc.T @ xc + lam * np.eye(d), xc.T @ yc)
    else:
        w = xc.T @ np.linalg.solve(xc @ xc.T + lam * np.eye(m), yc)
    return w, ym - xm @ w


def pick_lambda(sweep: dict[str, float], lambdas: list[float]) -> float:
    """Highest val Macro-F1; ties go to the larger lambda (stronger regularisation)."""
    return max(lambdas, key=lambda lam: (sweep[str(lam)], lam))


def run_probe(train: tuple[np.ndarray, list[str]], val: tuple[np.ndarray, list[str]],
              test: tuple[np.ndarray, list[str]], probe: Cfg, seed: int, allow_unseen_test: bool = False) -> dict:
    """Select lambda on val Macro-F1, then report test Macro-F1/Accuracy with train-only fitting.

    ``allow_unseen_test`` (Wave 6): test may hold labels absent from train (the held-out defect types). They can
    never be predicted, count as errors in accuracy, and stay out of the Macro-F1 label list (which is the train
    labels, as for the stitched model's classify task)."""
    labels = sorted(set(train[1]))
    unseen = sorted((set(val[1]) | (set() if allow_unseen_test else set(test[1]))) - set(labels))
    if unseen:
        raise ValueError(f"labels {unseen} appear in val/test but not in train")
    index = {lab: i for i, lab in enumerate(labels)}
    ytr = np.array([index[v] for v in train[1]])
    xtr, xva, xte = train[0], val[0], test[0]
    if probe.standardize:
        st = Standardizer(probe.std_eps).fit(xtr)
        xtr, xva, xte = st.transform(xtr), st.transform(xva), st.transform(xte)

    def fit_predict(lam: float, x_eval: np.ndarray) -> list[str]:
        if probe.kind == "ridge":
            w, b = fit_ridge(xtr, ytr, len(labels), lam)
            pred = (x_eval.astype(np.float64) @ w + b).argmax(axis=1)
        else:
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(C=1.0 / lam, max_iter=probe.logistic_max_iter, random_state=seed)
            clf.fit(xtr, ytr)
            pred = clf.predict(x_eval)
        return [labels[i] for i in pred]

    sweep = {}
    for lam in probe.lambdas:
        sweep[str(lam)] = macro_f1(val[1], fit_predict(lam, xva), labels)
    best = pick_lambda(sweep, list(probe.lambdas))
    test_pred = fit_predict(best, xte)
    return {
        "kind": probe.kind, "pooling": list(probe.pooling), "feature_dim": int(xtr.shape[1]),
        "n_train": len(train[1]), "n_val": len(val[1]), "n_test": len(test[1]), "labels": labels,
        "val_macro_f1_by_lambda": sweep, "best_lambda": best,
        "test_macro_f1": macro_f1(test[1], test_pred, labels), "test_accuracy": accuracy(test[1], test_pred),
        "majority_class_accuracy": max(test[1].count(lab) for lab in set(test[1])) / len(test[1]),
        "test_predictions": test_pred,
    }


def knn_captions(train_x: np.ndarray, train_captions: list[str], eval_x: np.ndarray, probe: Cfg) -> list[str]:
    """For each eval row, the caption of the most cosine-similar training row (ties -> lowest index).

    Uses the probe's train-only standardisation, so the baseline sees exactly the probe features.
    """
    if len(train_captions) != train_x.shape[0]:
        raise ValueError("train_x and train_captions differ in length")
    if probe.standardize:
        st = Standardizer(probe.std_eps).fit(train_x)
        train_x, eval_x = st.transform(train_x), st.transform(eval_x)
    a = train_x / np.linalg.norm(train_x, axis=1, keepdims=True).clip(min=1e-12)
    b = eval_x / np.linalg.norm(eval_x, axis=1, keepdims=True).clip(min=1e-12)
    nearest = (b.astype(np.float64) @ a.astype(np.float64).T).argmax(axis=1)  # [M_eval]
    return [train_captions[i] for i in nearest]
