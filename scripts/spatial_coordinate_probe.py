"""Does compressing DINOv2 patches into 36 / 64 / 144 / 256 projector tokens destroy where the defect is?

    python scripts/spatial_coordinate_probe.py --data-dir DATA_DIR --device cuda [--config-json CFG.json]
        [--results-root results] [--out-dir results/spatial_probe]

Target: the normalised centroid (cx, cy) in [0, 1]^2 of the GT binary mask of every defective image (x = column,
y = row, pixel-centre convention), its 3 x 3 grid cell and its direction set (top / bottom / left / right / center, the
five-direction sets of ``scripts/unseen_failure_summary.py``). The images are the defective ones of the exact
``source_image`` group split the stitch runs used (``split.seed`` 0, no held-out types, no k-shot); the split is rebuilt
from the base config and every stitch run must carry the same data signature and split section.

Heads, all on the same frozen DINOv2 and the same train / val / test images:

- ``raw_grid{s}``: the frozen patch grid average-pooled to s x s tokens (s = 6, 8, 12, 16 match 36 / 64 / 144 / 256
  tokens; s = 1, 3 are controls) -> flattened -> ridge. No learned compression.
- ``proj:{key}``: a finished stitch run's ``projector.pt`` (its SHA256 must equal ``run_manifest.json``, which must
  itself verify) applied to the frozen DINOv2 tokens -> [N_vis, D_llm] flattened -> ridge. The LM is never loaded.
- ``knn_peak``: no training. Per category a memory bank of the *training normal* patches; the image's patch
  distance-to-nearest-normal map is computed and its arg-max patch centre is the predicted (cx, cy) (the external
  vision head of ``unseen_eval``'s C_knn, read for location instead of a score).

Ridge: closed-form dual form, features z-scored with train statistics only (``probe.standardize`` / ``probe.std_eps`` of
the base config), targets centred on the train mean, one lambda per head chosen on val only (grid ``lambdas_rel``,
relative to the mean squared feature norm; ties go to the larger lambda), test scored once with the train-only fit.
Predictions are clipped to [0, 1].

Reported on the test defects: centroid MAE (mean of |dx| and |dy|, plus each axis), Euclidean L2 error, 3 x 3 cell
accuracy, 5-direction and non-center macro F1 (a prediction's direction set comes from the cell its (cx, cy) falls
in), next to the blind constant (0.5, 0.5) -> cell (1, 1) -> ``center`` and, for reference, the train-mean constant.

Outputs in ``--out-dir``: ``spatial_probe_report.json`` and ``spatial_probe_report.md``. Every result-defining
parameter lives in ``DEFAULT_CONFIG`` (or ``--config-json``, whose top-level keys replace the defaults) or in the base
YAML config it names. A run that cannot be evaluated as configured is skipped as a whole and listed with the reason;
the exit code is 1 when a required run was skipped. The pure functions (mask -> centroid, ridge, kNN peak, metrics)
need no torch model and no download; ``tests/test_spatial_coordinate_probe.py`` pins them on synthetic fixtures.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import unseen_failure_summary as ufs  # noqa: E402  (torch-free five-direction metric)
from src.utils.manifest import git_info, sha256_file, verify_manifest  # noqa: E402

RunSkip = ufs.RunSkip
SPLITS = ("train", "val", "test")
SELECT_METRICS = ("l2_mean", "mae_mean")

DEFAULT_CONFIG = {
    "config": "configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml",  # data, split, vision, probe of the base heads
    "results_root": "results",
    "out_dir": "results/spatial_probe",
    "expected_split_seed": 0,
    "raw_grid_sizes": [1, 3, 6, 8, 12, 16],
    "lambdas_rel": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0],
    "select_metric": "l2_mean",
    "feature_batch_size": 16,
    "gram_block": 8192,
    "knn_batch_size": 16,
    "knn_bank_chunk": 65536,
    "runs": [
        {"key": "q36", "label": "Resampler 36 tokens (2-stage + LoRA, VL-3B)", "session": "w14l4-vl3b-q36-e5",
         "run_name": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5__q36", "required": True},
        {"key": "q64", "label": "Resampler 64 tokens (2-stage + LoRA, VL-3B)", "session": "w13l4-vl3b-2stage-lora-e5",
         "run_name": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5", "required": True},
        {"key": "q64_hires518", "label": "Resampler 64 tokens, 518 px (2-stage + LoRA, VL-3B)",
         "session": "w13l4-vl3b-hires518-lora-e5",
         "run_name": "stitch_dinov2_resampler_hires518_2stage_lora_vl3b__bf16__epochs5", "required": False},
        {"key": "q144", "label": "Resampler 144 tokens (2-stage + LoRA, VL-3B)", "session": "w14l4-vl3b-q144-e5",
         "run_name": "stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5__q144", "required": False},
        {"key": "mlp256", "label": "MLP 256 tokens (VL-3B)", "session": "w14l4-vl3b-mlp-e5",
         "run_name": "stitch_dinov2_mlp_vl3b__bf16__epochs5", "required": False},
    ],
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- mask -> centroid -> cell (pure)

def mask_centroid(mask: np.ndarray) -> tuple[float, float]:
    """Normalised centroid (cx, cy) of a binary mask [H, W] (any non-zero pixel is foreground).

    Pixel-centre convention: a pixel (row i, column j) sits at ((j + 0.5) / W, (i + 0.5) / H), so a mask covering
    the whole image has centroid (0.5, 0.5) and every centroid lies strictly inside (0, 1).
    """
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        raise ValueError("GT mask is empty")
    h, w = m.shape
    return float((xs.mean() + 0.5) / w), float((ys.mean() + 0.5) / h)


def load_mask_centroid(mask_path: str | Path) -> tuple[float, float]:
    """``mask_centroid`` of a mask image file (converted to grey, > 0 is foreground)."""
    from PIL import Image

    with Image.open(mask_path) as im:
        return mask_centroid(np.asarray(im.convert("L")) > 0)


def xy_cell(cx: float, cy: float) -> tuple[int, int]:
    """(row, col) in {0, 1, 2}^2 of the 3 x 3 grid cell holding the point (cx, cy) in [0, 1]^2 (1.0 -> last cell)."""
    return min(2, max(0, int(3 * cy))), min(2, max(0, int(3 * cx)))


def xy_cells(xy: np.ndarray) -> list[tuple[int, int]]:
    return [xy_cell(float(x), float(y)) for x, y in xy]


# ---------------------------------------------------------------- metrics (pure)

def coordinate_metrics(pred: np.ndarray, gold: np.ndarray) -> dict:
    """Centroid error and 3 x 3 / direction scores of predicted (cx, cy) rows against the GT centroids.

    ``mae_mean`` is the mean over images of the mean of |dx| and |dy|; ``l2_*`` the Euclidean distance in the unit
    square. A direction set comes from the cell the point falls in (``ufs.cell_directions``).
    """
    pred, gold = np.asarray(pred, dtype=np.float64), np.asarray(gold, dtype=np.float64)
    if pred.shape != gold.shape or pred.ndim != 2 or pred.shape[1] != 2 or not len(pred):
        raise ValueError(f"need equally shaped non-empty [N, 2] arrays, got {pred.shape} and {gold.shape}")
    if not (np.isfinite(pred).all() and np.isfinite(gold).all()):
        raise FloatingPointError("non-finite coordinate")
    diff = np.abs(pred - gold)
    l2 = np.sqrt(((pred - gold) ** 2).sum(axis=1))
    pc, gc = xy_cells(pred), xy_cells(gold)
    scores = ufs.direction_scores([ufs.cell_directions(c) for c in pc], [ufs.cell_directions(c) for c in gc])
    return {"n": int(len(pred)), "mae_x": float(diff[:, 0].mean()), "mae_y": float(diff[:, 1].mean()),
            "mae_mean": float(diff.mean()), "l2_mean": float(l2.mean()), "l2_median": float(np.median(l2)),
            "cell_accuracy": sum(a == b for a, b in zip(pc, gc)) / len(pc),
            "macro_f1_5dir": scores["macro_f1_5dir"], "macro_f1_non_center": scores["macro_f1_non_center"],
            "per_direction": scores["per_direction"]}


def constant_prediction(point: tuple[float, float], n: int) -> np.ndarray:
    """[n, 2] copies of one blind (cx, cy)."""
    return np.tile(np.asarray(point, dtype=np.float64), (n, 1))


# ---------------------------------------------------------------- closed-form ridge in the dual (pure)

def column_stats(x: np.ndarray, block: int, standardize: bool, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature (mean, scale) of the rows of ``x`` (the training split), float64, computed in column blocks.

    scale = std + eps when ``standardize`` else 1 (centring only)."""
    d = x.shape[1]
    mean, scale = np.empty(d), np.ones(d)
    for lo in range(0, d, block):
        blk = x[:, lo:lo + block].astype(np.float64)
        mean[lo:lo + block] = blk.mean(axis=0)
        if standardize:
            scale[lo:lo + block] = blk.std(axis=0) + eps
    return mean, scale


def gram(a: np.ndarray, b: np.ndarray, mean: np.ndarray, scale: np.ndarray, block: int) -> np.ndarray:
    """K = Z(a) Z(b)^T [n_a, n_b] float64 with Z(x) = (x - mean) / scale, accumulated over column blocks."""
    k = np.zeros((a.shape[0], b.shape[0]))
    for lo in range(0, a.shape[1], block):
        sl = slice(lo, lo + block)
        za = (a[:, sl].astype(np.float64) - mean[sl]) / scale[sl]
        zb = za if b is a else (b[:, sl].astype(np.float64) - mean[sl]) / scale[sl]
        k += za @ zb.T
    return k


def ridge_dual_path(k_train: np.ndarray, k_eval: dict[str, np.ndarray], y_train: np.ndarray,
                    lambdas_rel: list[float]) -> dict[float, dict[str, np.ndarray]]:
    """Ridge predictions of every eval set for every lambda from one eigendecomposition of the train Gram matrix.

    ``k_train`` [M, M] is the Gram matrix of the (train-centred) training rows, ``k_eval[name]`` [n, M] the cross
    Gram matrix of the eval rows against them, ``y_train`` [M, T]. With Xc the centred rows and Yc = Y - mean(Y):
    pred = K_eval (K + lam I)^-1 Yc + mean(Y), which equals the primal Xc W + b with the unpenalised intercept
    b = mean(Y) (Xc has zero column means). ``lam = lam_rel * mean(diag K)``, so lambdas are scale-free.
    """
    m = k_train.shape[0]
    if y_train.shape[0] != m:
        raise ValueError("k_train and y_train differ in length")
    y_mean = y_train.mean(axis=0)
    s, u = np.linalg.eigh((k_train + k_train.T) / 2)
    s = np.clip(s, 0.0, None)
    proj = u.T @ (y_train - y_mean)                                     # [M, T]
    scale = float(np.trace(k_train)) / m
    if not scale > 0:
        raise FloatingPointError("every training feature is constant: the Gram matrix is zero")
    out = {}
    for rel in lambdas_rel:
        alpha = u @ (proj / (s + rel * scale)[:, None])                 # [M, T]
        out[rel] = {name: k @ alpha + y_mean for name, k in k_eval.items()}
    return out


def pick_lambda(val_error: dict[float, float]) -> float:
    """Lowest val error; ties go to the larger lambda (stronger regularisation)."""
    return min(val_error, key=lambda lam: (val_error[lam], -lam))


def fit_ridge_xy(x: dict[str, np.ndarray], y: dict[str, np.ndarray], lambdas_rel: list[float], select_metric: str,
                 standardize: bool, std_eps: float, block: int) -> dict:
    """Ridge from flat features to (cx, cy): fit on train, lambda on val, predictions on val and test (clipped to
    [0, 1]). ``x`` / ``y`` hold the splits ``train`` / ``val`` / ``test``."""
    if select_metric not in SELECT_METRICS:
        raise ValueError(f"select_metric must be one of {SELECT_METRICS}, got {select_metric!r}")
    mean, scale = column_stats(x["train"], block, standardize, std_eps)
    k_tt = gram(x["train"], x["train"], mean, scale, block)
    k_ev = {s: gram(x[s], x["train"], mean, scale, block) for s in ("val", "test")}
    path = ridge_dual_path(k_tt, k_ev, y["train"], lambdas_rel)
    sweep = {lam: coordinate_metrics(np.clip(p["val"], 0, 1), y["val"])[select_metric] for lam, p in path.items()}
    best = pick_lambda(sweep)
    return {"best_lambda_rel": best, "val_sweep": {str(k): v for k, v in sweep.items()}, "feature_dim": int(x["train"].shape[1]),
            "pred": {s: np.clip(path[best][s], 0.0, 1.0) for s in ("val", "test")}}


# ---------------------------------------------------------------- kNN-to-normal peak (pure given arrays)

def knn_distance_map(patches, bank, chunk: int):
    """patches [P, D], bank [K, D] -> [P] float64 numpy: Euclidean distance of every patch to its nearest bank patch
    (the bank is scanned in chunks of ``chunk`` rows so a large memory bank never needs a [P, K] matrix)."""
    import torch

    p = torch.as_tensor(patches).float()
    b = torch.as_tensor(bank).to(p.device).float()
    best = torch.full((p.shape[0],), float("inf"), device=p.device)
    for lo in range(0, b.shape[0], chunk):
        best = torch.minimum(best, torch.cdist(p, b[lo:lo + chunk]).min(dim=1).values)
    return best.double().cpu().numpy()


def knn_peak_xy(dist: np.ndarray, grid: tuple[int, int]) -> tuple[float, float]:
    """(cx, cy) of the centre of the arg-max patch of a row-major distance vector [gh * gw] (first one on ties)."""
    gh, gw = grid
    if dist.shape != (gh * gw,):
        raise ValueError(f"distance map has shape {dist.shape}, expected ({gh * gw},)")
    if not np.isfinite(dist).all():
        raise FloatingPointError("non-finite kNN distance")
    i, j = divmod(int(np.argmax(dist)), gw)
    return (j + 0.5) / gw, (i + 0.5) / gh


# ---------------------------------------------------------------- data: records, split, targets

def no_fetch(filename: str):
    raise FileNotFoundError(f"{filename}: the probe reads the cached dataset only (run the experiment once first)")


def make_split(cfg, records: list[dict], expected_seed: int) -> dict[str, list[dict]]:
    """The plain ``source_image`` group split of the stitch runs (no held-out types, no k-shot, no sanity shuffle)."""
    from src.data.split_guard import group_split

    s = cfg.split
    if s.group_key != "source_image":
        raise ValueError(f"split.group_key is {s.group_key!r}, expected 'source_image'")
    if s.seed != expected_seed:
        raise ValueError(f"split.seed is {s.seed}, the probe is pinned to seed {expected_seed}")
    if s.k_shot is not None or ("holdout_defects" in s and s.holdout_defects is not None) or cfg.run.sanity != "none":
        raise ValueError("the probe covers the plain group split only (no k-shot, held-out types or sanity shuffle)")
    return group_split(records, s.ratios.to_dict(), s.seed)


def build_targets(splits: dict[str, list[dict]], image_root: Path) -> dict[str, dict]:
    """Per split: the defective records (sample_id order of the split) and their GT centroids [n, 2].

    Every defective record must carry a mask; a missing mask raises (the unit of skipping is a run, not an image)."""
    out = {}
    for split in SPLITS:
        recs = [r for r in splits[split] if r["is_anomalous"]]
        no_mask = [r["sample_id"] for r in recs if not r.get("mask_relpath")]
        if no_mask:
            raise AssertionError(f"{len(no_mask)} defective {split} images have no GT mask: {no_mask[:3]}")
        xy = np.array([load_mask_centroid(Path(image_root) / r["mask_relpath"]) for r in recs], dtype=np.float64)
        out[split] = {"records": recs, "xy": xy.reshape(-1, 2)}
    return out


# ---------------------------------------------------------------- stitch runs: verify, load projector

def run_dir_of(entry: dict, results_root: Path) -> Path:
    return Path(entry["run_dir"]) if entry.get("run_dir") else results_root / entry["session"] / entry["run_name"]


def prepare_run(entry: dict, results_root: Path, base_cfg, split_sizes: dict[str, int]) -> dict:
    """Verify one finished stitch run and return what the extraction needs; ``RunSkip`` when it cannot be probed.

    Checks: the folder and manifest exist and ``verify_manifest`` finds nothing; it is a single-tower DINOv2 stitch
    run; its data signature and split section equal the base config's; its split sizes equal the rebuilt split; the
    ``projector.pt`` file hashes to the manifest's SHA256.
    """
    from src.config import Cfg, data_signature

    run_dir = run_dir_of(entry, results_root)
    mpath = run_dir / "run_manifest.json"
    if not mpath.is_file():
        raise RunSkip(f"no run_manifest.json in {run_dir.as_posix()}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise RunSkip(f"manifest does not verify: {problems}")
    if manifest["run_kind"] != "stitch":
        raise RunSkip(f"run kind is {manifest['run_kind']!r}, not 'stitch'")
    raw = manifest["config"]
    if "fusion" in raw:
        raise RunSkip("dual-encoder fusion run: the probe covers single-tower DINOv2 projectors")
    if raw["vision"]["family"] != "dinov2":
        raise RunSkip(f"vision family {raw['vision']['family']!r} is not dinov2")
    cfg = Cfg(raw)
    if data_signature(cfg) != data_signature(base_cfg):
        raise RunSkip("data signature differs from the base config")
    if cfg.split.to_dict() != base_cfg.split.to_dict():
        raise RunSkip("split section differs from the base config")
    sizes = manifest["data"]["split_sizes"]
    if sizes != split_sizes:
        raise RunSkip(f"manifest split sizes {sizes} != rebuilt split {split_sizes}")
    art = manifest["artifacts"].get("projector")
    if art is None:
        raise RunSkip("manifest lists no 'projector' artifact")
    path = run_dir / art["path"]
    actual = sha256_file(path)
    if actual != art["sha256"]:
        raise RunSkip(f"projector.pt SHA256 {actual} != manifest {art['sha256']}")
    return {"entry": entry, "run_dir": run_dir, "manifest": manifest, "cfg": cfg, "projector_path": path,
            "projector_sha256": actual}


def vision_signature(cfg) -> str:
    """Runs with the same signature share one frozen tower and one set of extracted patches."""
    from src.config import config_sha256

    return config_sha256({"vision": cfg.vision.to_dict(), "backend": cfg.run.backend,
                          "tiny": cfg.tiny.to_dict() if "tiny" in cfg else None})


def projector_out_dim(kind: str, state: dict) -> int:
    """D_llm of a saved projector, read off its last linear layer (no LM needed)."""
    key = {"cross_attn_resampler": "net.out_proj.weight", "mlp2": "net.2.weight", "pixel_shuffle_mlp": "net.2.weight",
           "linear": "net.weight"}[kind]
    return int(state[key].shape[0])


def load_run_projector(prep: dict, in_dim: int, device: str):
    """Rebuild the projector from the run's config, check keys / shapes, load the SHA256-verified weights.

    Returns ``(projector in eval mode on device, D_llm)``."""
    import torch

    from src.engine.trainer import load_projector
    from src.models.projector import build_projector

    blob = torch.load(prep["projector_path"], map_location="cpu", weights_only=True)
    cfg = prep["cfg"]
    out_dim = projector_out_dim(cfg.projector.kind, blob["state_dict"])
    projector = build_projector(cfg, in_dim, out_dim)
    have = {k: tuple(v.shape) for k, v in projector.state_dict().items()}
    saved = {k: tuple(v.shape) for k, v in blob["state_dict"].items()}
    if have != saved:
        raise RunSkip(f"projector.pt does not fit the run's config: {sorted(set(have.items()) ^ set(saved.items()))[:4]}")
    load_projector(projector, prep["projector_path"], prep["projector_sha256"])
    return projector.to(device=device, dtype=torch.float32).eval(), out_dim


# ---------------------------------------------------------------- frozen DINOv2 passes (torch)

def _loader(records: list[dict], image_root: Path, vision_cfg, batch_size: int):
    from torch.utils.data import DataLoader

    from src.data.defect_dataset import ImageRecordDataset, collate_images

    return DataLoader(ImageRecordDataset(records, image_root, vision_cfg), batch_size=batch_size, shuffle=False,
                      collate_fn=collate_images)


def pooled_grid(patches, grid: tuple[int, int], size: int):
    """[B, gh * gw, D] -> [B, size * size * D]: adaptive average pool of the patch grid to size x size cells, row-major."""
    import torch.nn.functional as F

    b, _, d = patches.shape
    x = patches.transpose(1, 2).reshape(b, d, *grid)
    return F.adaptive_avg_pool2d(x, size).flatten(2).transpose(1, 2).reshape(b, -1)


def extract_features(tower, targets: dict[str, dict], image_root: Path, vision_cfg, raw_sizes: list[int],
                     projectors: dict, batch_size: int, device: str) -> tuple[dict, tuple[int, int]]:
    """One pass over the defective images of every split: name -> split -> float32 [n, F] for every ``raw_grid{s}`` and
    ``proj:{key}`` head, plus the tower's patch grid. Row counts and sample ids are asserted against ``targets``."""
    import torch

    dtype = next(tower.parameters()).dtype
    feats: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    grid = None
    with torch.no_grad():
        for split in SPLITS:
            seen = []
            for batch in _loader(targets[split]["records"], image_root, vision_cfg, batch_size):
                cls, regs, patches, grid = tower.forward_all(batch["pixel_values"].to(device, dtype))
                patches = patches.float()
                for s in raw_sizes:
                    feats[f"raw_grid{s}"][split].append(pooled_grid(patches, grid, s).cpu().numpy())
                if projectors:
                    tokens = tower.select(cls, regs, patches.to(dtype), grid).float()
                    for key, proj in projectors.items():
                        feats[f"proj:{key}"][split].append(proj(tokens).flatten(1).cpu().numpy())
                seen.extend(s["sample_id"] for s in batch["samples"])
            _require(seen == [r["sample_id"] for r in targets[split]["records"]],
                     f"{split}: extracted images differ from the target records")
    out = {}
    for name, by_split in feats.items():
        out[name] = {s: np.concatenate(by_split[s]).astype(np.float32) for s in SPLITS}
        for s in SPLITS:
            _require(len(out[name][s]) == len(targets[s]["records"]), f"{name}/{s}: wrong row count")
            _require(np.isfinite(out[name][s]).all(), f"{name}/{s}: non-finite features")
    return out, grid


def knn_peak_predictions(tower, vision_cfg, train_records: list[dict], eval_records: list[dict], image_root: Path,
                         batch_size: int, chunk: int, device: str) -> dict[str, tuple[float, float]]:
    """sample_id -> (cx, cy) of the arg-max patch of the distance-to-training-normals map, one memory bank per
    category (all patch tokens of its training normal images), built and freed category by category."""
    import torch

    dtype = next(tower.parameters()).dtype

    def patch_batches(records):
        for batch in _loader(records, image_root, vision_cfg, batch_size):
            with torch.no_grad():
                _, _, patches, grid = tower.forward_all(batch["pixel_values"].to(device, dtype))
            yield patches.float(), grid, batch["samples"]

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in eval_records:
        by_cat[r["category"]].append(r)
    out = {}
    for cat in sorted(by_cat):
        normals = [r for r in train_records if r["category"] == cat and not r["is_anomalous"]]
        if not normals:
            raise ValueError(f"no training normal image for category {cat}: the memory bank would be empty")
        bank = torch.cat([p.reshape(-1, p.shape[-1]) for p, _, _ in patch_batches(normals)])
        for patches, grid, samples in patch_batches(by_cat[cat]):
            for p, s in zip(patches, samples, strict=True):
                out[s["sample_id"]] = knn_peak_xy(knn_distance_map(p, bank, chunk), grid)
        del bank
    _require(len(out) == len(eval_records), f"kNN peak covered {len(out)} of {len(eval_records)} images")
    return out


# ---------------------------------------------------------------- report

def method_record(key: str, family: str, label: str, n_tokens: int | None, y: dict[str, np.ndarray], pred: dict,
                  extra: dict) -> dict:
    """One head's val and test metrics (counts asserted) plus its provenance fields."""
    for s in ("val", "test"):
        _require(pred[s].shape == y[s].shape, f"{key}/{s}: {len(pred[s])} predictions for {len(y[s])} images")
    return {"key": key, "family": family, "label": label, "n_tokens": n_tokens,
            "val": coordinate_metrics(pred["val"], y["val"]), "test": coordinate_metrics(pred["test"], y["test"]),
            "counts": {s: {"expected": int(len(y[s])), "actual": int(len(pred[s]))} for s in ("val", "test")}, **extra}


def constant_records(y: dict[str, np.ndarray]) -> list[dict]:
    """The blind constants: (0.5, 0.5) as specified, and the train-mean centroid (fitted on train only)."""
    out = []
    for key, label, point in (("constant_center", "constant (0.5, 0.5)", (0.5, 0.5)),
                              ("constant_train_mean", "constant train-mean centroid",
                               tuple(float(v) for v in y["train"].mean(axis=0)))):
        pred = {s: constant_prediction(point, len(y[s])) for s in ("val", "test")}
        out.append(method_record(key, "constant", label, None, y, pred, {"point": list(point)}))
    return out


def build_report(cfg: dict, base_cfg_path: str, base_cfg_sha: str, git: dict, data_info: dict, y: dict,
                 methods: list[dict], skipped: list[dict]) -> dict:
    center = next(m for m in methods if m["key"] == "constant_center")["test"]
    for m in methods:
        t = m["test"]
        m["test_minus_constant_center"] = {k: (None if t[k] is None or center[k] is None else t[k] - center[k])
                                           for k in ("mae_mean", "l2_mean", "cell_accuracy", "macro_f1_5dir",
                                                     "macro_f1_non_center")}
    return {"config": cfg, "base_config": {"path": base_cfg_path, "sha256": base_cfg_sha}, "git": git,
            "data": data_info,
            "gt_test_direction_counts": {d: int(sum(d in ufs.cell_directions(c) for c in xy_cells(y["test"])))
                                         for d in ufs.DIRECTIONS},
            "methods": methods, "skipped_runs": skipped,
            "counts": {"methods": len(methods), "runs_configured": len(cfg["runs"]), "runs_skipped": len(skipped)}}


def _f(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def report_markdown(rep: dict) -> str:
    d = rep["data"]
    lines = ["# Spatial coordinate probe: is the defect location still in the compressed tokens?", "",
             f"- Code commit: `{(rep['git'] or {}).get('commit')}`; base config `{rep['base_config']['path']}`.",
             f"- Defective images with a GT mask (train / val / test): {d['n_defective']['train']} / "
             f"{d['n_defective']['val']} / {d['n_defective']['test']}; split `source_image`, seed {d['split_seed']}.",
             "- Target: normalised GT mask centroid (cx, cy); ridge lambda chosen on val only, test scored once. "
             "MAE = mean of |dx| and |dy|; L2 = Euclidean error in the unit square; cell = 3 x 3 accuracy; F1 = "
             "macro F1 over the direction sets (`non-center` leaves `center` out, so a constant `center` scores 0).",
             "- `raw_grid{s}`: frozen patch grid pooled to s x s, no learned compression; `proj:*`: finished stitch "
             "run's `projector.pt` (SHA256 checked); `knn_peak`: no training, arg-max of the distance-to-normal map.",
             "", "## Test defects", "",
             "| Head | Tokens | Feat dim | lambda_rel | MAE | L2 | Cell acc | 5-dir F1 | non-center F1 |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m in rep["methods"]:
        t = m["test"]
        lines.append(f"| `{m['key']}` | {m['n_tokens'] if m['n_tokens'] is not None else '-'} | "
                     f"{m.get('feature_dim', '-')} | {m.get('best_lambda_rel', '-')} | {_f(t['mae_mean'])} | "
                     f"{_f(t['l2_mean'])} | {_f(t['cell_accuracy'])} | {_f(t['macro_f1_5dir'])} | "
                     f"{_f(t['macro_f1_non_center'])} |")
    lines += ["", "## Validation (lambda selection split)", "",
              "| Head | MAE | L2 | Cell acc |", "| :--- | ---: | ---: | ---: |"]
    for m in rep["methods"]:
        v = m["val"]
        lines.append(f"| `{m['key']}` | {_f(v['mae_mean'])} | {_f(v['l2_mean'])} | {_f(v['cell_accuracy'])} |")
    lines += ["", "## Provenance", ""]
    for m in rep["methods"]:
        if m.get("run_name"):
            lines.append(f"- `{m['key']}`: run `{m['run_name']}`, projector SHA256 `{m['projector_sha256']}`, "
                         f"run commit `{(m['run_git'] or {}).get('commit')}`, config SHA256 `{m['config_sha256']}`.")
    lines += ["", "## Deviations from spec", ""]
    lines += [f"- run `{s['key']}` ({'required' if s['required'] else 'optional'}) skipped: {s['reason']}"
              for s in rep["skipped_runs"]]
    if not rep["skipped_runs"]:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spatial_probe_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "spatial_probe_report.md").write_text(report_markdown(rep), encoding="utf-8")


# ---------------------------------------------------------------- orchestration

def run_probe(cfg: dict, data_dir: str | Path, device: str, repo_root: Path = REPO_ROOT) -> dict:
    """Everything above for one configuration (needs the cached dataset and the frozen DINOv2)."""
    from src.config import config_sha256, load_config
    from src.data.download_mmad import dataset_dir, prepare_dataset
    from src.models.stitched_vlm import build_vision_tower

    base_path = Path(cfg["config"])
    base_path = base_path if base_path.is_absolute() else repo_root / base_path
    base = load_config(base_path)
    records, _ = prepare_dataset(base, data_dir, no_fetch)
    splits = make_split(base, records, cfg["expected_split_seed"])
    image_root = dataset_dir(base, data_dir)
    targets = build_targets(splits, image_root)
    y = {s: targets[s]["xy"] for s in SPLITS}
    split_sizes = {s: len(splits[s]) for s in SPLITS}
    standardize, std_eps = base.probe.standardize, base.probe.std_eps

    skipped, groups = [], defaultdict(list)
    for entry in cfg["runs"]:
        try:
            prep = prepare_run(entry, Path(cfg["results_root"]), base, split_sizes)
        except RunSkip as exc:
            skipped.append({"key": entry["key"], "required": entry["required"], "reason": str(exc)})
            continue
        groups[vision_signature(prep["cfg"])].append(prep)
    base_sig = vision_signature(base)
    groups.setdefault(base_sig, [])

    methods = constant_records(y)
    sig_cfg = {base_sig: base, **{sig: preps[0]["cfg"] for sig, preps in groups.items() if preps}}
    for sig in sorted(groups, key=lambda s: s != base_sig):
        vcfg, preps = sig_cfg[sig], groups[sig]
        tower, _, vinfo = build_vision_tower(vcfg, device)
        hidden = tower.model.config.hidden_size
        px = vcfg.vision.image_size
        projectors, out_dim = {}, {}
        for prep in preps:
            try:
                projector, out_dim[prep["entry"]["key"]] = load_run_projector(prep, hidden, device)
            except RunSkip as exc:
                skipped.append({"key": prep["entry"]["key"], "required": prep["entry"]["required"], "reason": str(exc)})
            else:
                projectors[prep["entry"]["key"]] = projector
        side = px // tower.patch_size
        raw_sizes = [s for s in cfg["raw_grid_sizes"] if s <= side]
        skipped += [{"key": f"raw_grid{s}@{px}px", "required": False,
                     "reason": f"pooled grid {s} x {s} is larger than the {side} x {side} patch grid"}
                    for s in cfg["raw_grid_sizes"] if s > side]
        feats, grid = extract_features(tower, targets, image_root, vcfg.vision, raw_sizes, projectors,
                                       cfg["feature_batch_size"], device)
        for name, by_split in feats.items():
            if name.startswith("raw_grid"):
                size = int(name[len("raw_grid"):])
                key = name if sig == base_sig else f"{name}@{px}px"
                label, n_tokens, family = f"raw DINOv2 patches pooled to {size}x{size} ({px} px)", size * size, "raw_grid"
                extra = {"vision_image_size": px, "patch_grid": list(grid)}
            else:
                run_key = name[len("proj:"):]
                prep = next(p for p in preps if p["entry"]["key"] == run_key)
                key, label, family = name, prep["entry"]["label"], "stitch_projector"
                n_tokens = by_split["train"].shape[1] // out_dim[run_key]
                extra = {"run_name": prep["manifest"]["run_name"], "run_dir": prep["run_dir"].as_posix(),
                         "projector_sha256": prep["projector_sha256"], "run_git": prep["manifest"]["git"],
                         "config_sha256": prep["manifest"]["config_sha256"], "vision_image_size": px}
            fit = fit_ridge_xy(by_split, y, list(cfg["lambdas_rel"]), cfg["select_metric"], standardize, std_eps,
                               cfg["gram_block"])
            methods.append(method_record(key, family, label, n_tokens, y, fit["pred"],
                                         {**extra, "feature_dim": fit["feature_dim"],
                                          "best_lambda_rel": fit["best_lambda_rel"], "val_sweep": fit["val_sweep"]}))
        if sig == base_sig:
            peaks = knn_peak_predictions(tower, vcfg.vision, splits["train"],
                                         targets["val"]["records"] + targets["test"]["records"], image_root,
                                         cfg["knn_batch_size"], cfg["knn_bank_chunk"], device)
            pred = {s: np.array([peaks[r["sample_id"]] for r in targets[s]["records"]]).reshape(-1, 2)
                    for s in ("val", "test")}
            methods.append(method_record("knn_peak", "knn_peak", "kNN-to-normal distance peak (no training)", None, y,
                                         pred, {"vision_image_size": px, "patch_grid": list(grid), "tower": vinfo}))
        del tower, projectors
    n_def = {s: int(len(y[s])) for s in SPLITS}
    data_info = {"dataset_dir": image_root.as_posix(), "n_records": len(records), "split_sizes": split_sizes,
                 "n_defective": n_def, "split_seed": base.split.seed}
    return build_report(cfg, base_path.as_posix(), config_sha256(base), git_info(repo_root), data_info, y, methods,
                        skipped)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Spatial coordinate probe of DINOv2 patches vs projector tokens.")
    ap.add_argument("--data-dir", required=True, help="dataset cache root of the experiments (read-only, no download)")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--results-root")
    ap.add_argument("--out-dir")
    ap.add_argument("--config-json", type=Path, help="JSON whose top-level keys replace DEFAULT_CONFIG's")
    args = ap.parse_args(argv)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config_json:
        cfg.update(json.loads(args.config_json.read_text(encoding="utf-8")))
    if args.results_root:
        cfg["results_root"] = args.results_root
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    rep = run_probe(cfg, args.data_dir, args.device)
    write_report(rep, Path(cfg["out_dir"]))
    print(json.dumps({"counts": rep["counts"], "skipped_runs": [(s["key"], s["reason"]) for s in rep["skipped_runs"]]},
                     indent=1, ensure_ascii=False))
    print(f"wrote {Path(cfg['out_dir']).as_posix()}/spatial_probe_report.json and spatial_probe_report.md")
    return 1 if any(s["required"] for s in rep["skipped_runs"]) else 0


if __name__ == "__main__":
    sys.exit(main())
