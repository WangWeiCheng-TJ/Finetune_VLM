"""Strict YAML config loader.

Every field an experiment depends on must be written in the YAML file: this module never fills in
defaults. Missing fields, unknown fields, wrong types and out-of-range enum values all raise
``ConfigError`` so that two runs can only differ through their config files.

Overlays (``configs/overlays/*.yaml``) are partial configs merged onto a full one for planned
variants (quick subset, bf16 on Ampere GPUs, the offline toy backend). An overlay may only change
fields that already exist; the merged config is validated like any other, the run name gets the
overlay name as suffix, and ``apply_overlay`` returns a record of what changed for the manifest.

A stitch config may add the pair ``vision_semantic`` (a second frozen tower, SigLIP or CLIP) and
``fusion`` (how its tokens are combined with the DINOv2 tokens of ``vision``); both or neither.

A stitch config may also add ``align`` (two-stage training, ``src/engine/stage1_align.py``): Stage 1 trains
the projector against frozen caption embeddings and the category/defect labels without running the LLM
decoder; Stage 2 is the usual ``train`` section plus the optional anti-collapse terms of ``align.stage2``.

``llm.lora`` is an optional *field* (a whole sub-section, ``src/models/lora.py``): absent means the LLM
stays fully frozen, present means every sub-field is required. With ``align``, LoRA only trains in Stage 2.

``split.holdout_defects`` is the other optional field (Wave 6, ``docs/wave6_unseen_protocol.md``): absent or null
keeps the plain group split; a block removes one defect type per category from train/val
(``split_guard.holdout_defect_split``) and then requires the ``unseen_eval`` section, which configures the
detectors and the temperature calibration of ``src/engine/unseen_eval.py``. Its optional ``train_k_shot`` (Wave 6.5)
moves k source-image groups of every held-out type into train for the few-shot onboarding run.

``native_vlm.lora`` (Wave 7) is optional in the same way as ``llm.lora`` and has the same sub-fields: present, the
native VLM run fine-tunes LoRA on the q_proj / v_proj layers of its language model (``src/engine/native_trainer.py``)
and then needs a ``train`` section; absent (``baseline_native_vlm_zero.yaml``), the run stays zero-shot and must not
carry ``train``.

Wave 12 adds two optional fields from the fp16 / engineering audit, both absent from every existing YAML so their
``config_sha256`` values stay the same: ``train.fp16_scaler`` (GradScaler ``init_scale`` / ``growth_interval``; absent
under fp16 means ``FP16_SCALER_DEFAULT``) and ``run.deterministic`` (absent = false).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a config file violates the schema."""


@dataclass(frozen=True)
class F:
    """Field spec: ``kind`` in {int, float, str, bool, list, section}."""

    kind: str
    nullable: bool = False
    choices: tuple | None = None  # allowed values (for str) or allowed items (for list)
    item: str | None = None  # item kind for lists
    schema: dict | None = None  # nested schema for sections
    min_len: int = 0  # minimum list length
    unique: bool = True  # list items must be distinct (off for numeric vectors such as image_std)
    optional: bool = False  # the key may be absent (no default is filled in); if present it is checked as usual


DTYPES = ("float32", "float16", "bfloat16")
TASKS = ("caption", "classify", "mcq")
MCQ_TYPES = (
    "Anomaly Detection", "Defect Classification", "Defect Localization", "Defect Description",
    "Defect Analysis", "Object Classification", "Object Structure", "Object Details", "Object Analysis",
)

RUN = {
    "name": F("str"),
    "kind": F("str", choices=("stitch", "linear_probe", "native_vlm")),
    "backend": F("str", choices=("hf", "tiny_random")),
    "seed": F("int"),
    "sanity": F("str", choices=("none", "permuted_captions")),
    "deviated_from": F("str", nullable=True),
    # Wave 12 (audit P4): absent = false; true turns on torch.use_deterministic_algorithms for the whole run, and an
    # op without a deterministic kernel then raises (switch the config, e.g. llm.attn_implementation: eager)
    "deterministic": F("bool", optional=True),
}
DATA = {
    "source": F("str", choices=("mmad",)),
    "hf_repo_id": F("str"),
    "hf_revision": F("str"),
    "annotation_file": F("str"),
    "annotation_sha256": F("str"),
    "subset": F("str", choices=("DS-MVTec", "MVTec-AD", "VisA", "MVTec-LOCO", "GoodsAD")),
    "archive_file": F("str"),
    "archive_sha256": F("str", nullable=True),
    "categories": F("list", item="str", min_len=1),
    "max_images_per_label": F("int", nullable=True),
    "selection_seed": F("int"),
    "caption_source": F("str", choices=("ds_captions_xlsx", "mmad_txt")),
    "caption_file": F("str", nullable=True),
    "normal_caption": F("str"),
    "tasks": F("list", item="str", choices=TASKS, min_len=1),
    "mcq_types": F("list", item="str", choices=MCQ_TYPES),
}
HOLDOUT = {  # Wave 6: defect types seen only in test
    "mode": F("str", choices=("one_per_category", "explicit")),
    "seed": F("int", nullable=True),                     # one_per_category only
    "min_defects_in_category": F("int", nullable=True),  # one_per_category only (the protocol uses 3)
    "explicit": F("list", item="str", nullable=True, min_len=1),  # explicit only: "category/defect" labels
    "logical_labels": F("list", item="str"),             # logical anomalies (structural = every other defect)
    # Wave 6.5 few-shot onboarding: k source-image groups of each held-out type go to train (none to val), the rest
    # stays in test; absent or null = the Wave 6 zero-shot split
    "train_k_shot": F("int", nullable=True, optional=True),
}
SPLIT = {
    "group_key": F("str", choices=("source_image",)),
    "ratios": F("section", schema={"train": F("float"), "val": F("float"), "test": F("float")}),
    "seed": F("int"),
    "k_shot": F("int", nullable=True),
    "holdout_defects": F("section", nullable=True, optional=True, schema=HOLDOUT),
}
VISION = {
    "family": F("str", choices=("dinov2", "qwen25_vl")),
    "model_id": F("str"),
    "revision": F("str"),
    "image_size": F("int"),
    "image_mean": F("list", item="float", min_len=3, unique=False),
    "image_std": F("list", item="float", min_len=3, unique=False),
    "resample": F("str", choices=("bicubic", "bilinear")),
    "keep_cls": F("bool"),
    "keep_registers": F("bool"),
    "patch_pool": F("int"),
    "dtype": F("str", choices=DTYPES),
}
PROJECTOR = {
    "kind": F("str", choices=("mlp2", "linear", "pixel_shuffle_mlp", "cross_attn_resampler")),
    "hidden_dim": F("int", nullable=True),  # MLP hidden width; FFN width for cross_attn_resampler
    "activation": F("str", nullable=True, choices=("gelu",)),
    "merge_factor": F("int", nullable=True),
    "pre_norm": F("bool"),
    "output_norm": F("str", choices=("none", "match_text_rms", "rmsnorm_gate", "layernorm_gate")),
    "resampler": F("section", nullable=True, schema={  # null unless kind=cross_attn_resampler
        "num_queries": F("int"),
        "num_layers": F("int"),
        "num_heads": F("int"),
        "width": F("int"),
        "pos_embed": F("str", choices=("sincos_2d", "none")),
    }),
}
VISION_SEMANTIC = {  # Branch A of a dual-encoder config; ``vision`` (DINOv2) is Branch B
    "family": F("str", choices=("siglip", "clip")),
    "model_id": F("str"),
    "revision": F("str"),
    "image_size": F("int"),
    "image_mean": F("list", item="float", min_len=3, unique=False),
    "image_std": F("list", item="float", min_len=3, unique=False),
    "resample": F("str", choices=("bicubic", "bilinear")),
    "feature_layer": F("int"),  # index into hidden_states, counted from the end (-1 = last block, -2 = penultimate)
    "dtype": F("str", choices=DTYPES),
}
FUSION = {
    "kind": F("str", choices=("channel_concat_mlp", "sequence_concat_mlp", "channel_concat_resampler")),
    "align_grid_to": F("str", nullable=True, choices=("vision", "vision_semantic")),  # channel concat only
    "interpolation": F("str", nullable=True, choices=("bilinear",)),                  # channel concat only
}
CHANNEL_CONCAT = ("channel_concat_mlp", "channel_concat_resampler")  # fusion kinds that resize onto one grid
ALIGN_STAGE1 = {  # vision-side alignment: no LLM decoder forward, the projector + a temporary class head train
    "epochs": F("int"),
    "batch_size": F("int"),             # images per step; the batch is also the InfoNCE negative set
    "lr": F("float"),
    "weight_decay": F("float"),
    "warmup_ratio": F("float"),
    "scheduler": F("str", choices=("cosine", "constant")),
    "grad_clip": F("float"),
    "contrastive_weight": F("float"),   # symmetric image-caption InfoNCE against frozen embedding-table means
    "cls_weight": F("float"),           # cross-entropy of the temporary category/defect head
    "temperature": F("float"),          # fixed InfoNCE temperature (cosine similarity / temperature)
    "select_by": F("str", choices=("val_loss", "last")),
    "log_every": F("int"),
}
ALIGN_STAGE2 = {  # extra per-micro-batch terms added to the LM loss of ``train``; 0 switches a term off
    "aux_contrastive_weight": F("float"),  # the Stage 1 InfoNCE on the distinct images of the micro-batch
    "aux_cosine_weight": F("float"),       # mean cross-image cosine of the pooled projected tokens
    "aux_cls_weight": F("float"),          # cross-entropy of the frozen Stage 1 class head (anchor)
}
ALIGN = {
    "stage1": F("section", schema=ALIGN_STAGE1),
    "stage2": F("section", schema=ALIGN_STAGE2),
}
LORA = {  # low-rank adapters on named nn.Linear layers of the frozen LLM; base weights stay frozen and audited
    "rank": F("int"),
    "alpha": F("float"),               # update scaled by alpha / rank
    "dropout": F("float"),             # dropout on the LoRA branch input only (train mode)
    "target_modules": F("list", item="str", min_len=1),  # attribute names, e.g. [q_proj, v_proj]
    "lr": F("float"),                  # LoRA parameter group; the projector keeps train.lr
}
LLM = {
    "model_id": F("str"),
    "revision": F("str"),
    "load_mode": F("str", choices=("causal_lm", "vlm_submodule", "qwen25_vl_text")),
    "submodule": F("str", nullable=True),
    "trust_remote_code": F("bool"),
    "dtype": F("str", choices=DTYPES),
    "load_in_4bit": F("bool"),
    "attn_implementation": F("str", choices=("sdpa", "eager")),
    "lora": F("section", optional=True, schema=LORA),
}
PROMPT = {
    "system": F("str"),
    "caption_question": F("str"),
    "classify_question": F("str"),
    "mcq_question": F("str"),
    "option_format": F("str"),
}
CHAT = {
    "template": F("str"),
    "image_placeholder": F("str"),
    "answer_suffix": F("str"),
    "max_length": F("int"),
}
TRAIN = {
    "epochs": F("int"),
    "batch_size": F("int"),
    "grad_accum": F("int"),
    "lr": F("float"),
    "weight_decay": F("float"),
    "warmup_ratio": F("float"),
    "scheduler": F("str", choices=("cosine", "constant")),
    "grad_clip": F("float"),
    "precision": F("str", choices=("fp32", "bf16", "fp16")),
    "max_overflow_skips": F("int"),
    # Wave 12 (audit P1): GradScaler settings under precision=fp16; absent = FP16_SCALER_DEFAULT, inert under bf16/fp32
    "fp16_scaler": F("section", optional=True, schema={
        "init_scale": F("float"),
        "growth_interval": F("int"),
    }),
    "select_by": F("str", choices=("val_loss", "last")),
    "log_every": F("int"),
}
# Audit F1: torch's default init_scale 2**16 is 8-32x too high for the stitched fp16 decoder backward (21 early
# skips on six T4 runs, all at steps 2-54). 4096 = 2**12 is where three of the five stitched runs settled; growth
# 2000 is torch's default. The resolved values are written to every run's metrics (``train.grad_scaler``).
FP16_SCALER_DEFAULT = {"init_scale": 4096.0, "growth_interval": 2000}
EVAL = {
    "split": F("str", choices=("test", "val")),
    "batch_size": F("int"),
    "gen_batch_size": F("int"),
    "caption_max_new_tokens": F("int"),
    "keywords": F("section", schema={
        "location": F("list", item="str", min_len=1),
        "morphology": F("list", item="str", min_len=1),
    }),
}
DIAGNOSTICS = {
    "n_images": F("int"),
    "swap_modes": F("list", item="str", choices=("normal", "different_label", "random", "zero"), min_len=1),
    "swap_seed": F("int"),
    "thresholds": F("section", schema={
        "norm_ratio_low": F("float"),
        "norm_ratio_high": F("float"),
        "collapse_cosine": F("float"),
        "swap_delta_nll_min": F("float"),
        "flip_rate_min": F("float"),
        "probe_good_macro_f1": F("float"),
        "projector_gap_macro_f1": F("float"),
    }),
}
PROBE = {
    "kind": F("str", choices=("ridge", "logistic")),
    "pooling": F("list", item="str", choices=("cls", "mean", "max"), min_len=1),
    "lambdas": F("list", item="float", min_len=1),
    "standardize": F("bool"),
    "std_eps": F("float"),
    "logistic_max_iter": F("int"),
    "feature_batch_size": F("int"),
}
GRID_DIRECTIONS = ("top", "bottom", "left", "right", "center")
UNSEEN_EVAL = {  # Wave 6 detectors, statistics and explanation checks (src/engine/unseen_eval.py)
    "fpr_budget": F("float"),                # val normal false-positive budget every threshold is locked at
    "ci_level": F("float"),                  # Clopper-Pearson coverage
    "mcnemar_alpha": F("float"),             # rule 1
    "cascade_miss_ratio": F("float"),        # rule 3: D misses <= ratio x the better single detector
    "cascade_max_fpr_increase": F("float"),  # rule 3: allowed test FPR increase of D
    "explain_on": F("str", choices=("vlm", "knn", "cascade")),  # whose catches the caption checks look at
    "grid_words": F("section", schema={d: F("list", item="str", min_len=1) for d in GRID_DIRECTIONS}),
    "knn_batch_size": F("int"),
    "calibration": F("section", schema={     # Wave 6.5: one temperature fitted on val classify log-probs
        "t_min": F("float"),                 # search range of T (> 0)
        "t_max": F("float"),
        "ece_bins": F("int"),                # equal-width confidence bins of the expected calibration error
        "confident_p": F("float"),           # "high-confidence" prediction: max option probability >= confident_p
    }),
}
NATIVE_VLM = {
    "model_id": F("str"),
    "revision": F("str"),
    "dtype": F("str", choices=DTYPES),
    "min_pixels": F("int"),
    "max_pixels": F("int"),
    "attn_implementation": F("str", choices=("sdpa", "eager")),
    "lora": F("section", optional=True, schema=LORA),  # Wave 7: LoRA on the language model; absent = zero-shot
}
TINY = {
    "vision_hidden": F("int"),
    "vision_layers": F("int"),
    "vision_heads": F("int"),
    "patch_size": F("int"),
    "num_register_tokens": F("int"),
    "llm_hidden": F("int"),
    "llm_layers": F("int"),
    "llm_heads": F("int"),
    "llm_kv_heads": F("int"),
    "llm_intermediate": F("int"),
    "semantic_hidden": F("int"),  # tiny SigLIP / CLIP stub for vision_semantic
    "semantic_layers": F("int"),
    "semantic_heads": F("int"),
    "semantic_patch_size": F("int"),
}

SECTIONS = {
    "run": RUN, "data": DATA, "split": SPLIT, "vision": VISION, "projector": PROJECTOR, "llm": LLM,
    "prompt": PROMPT, "chat": CHAT, "train": TRAIN, "eval": EVAL, "diagnostics": DIAGNOSTICS,
    "probe": PROBE, "native_vlm": NATIVE_VLM, "tiny": TINY, "vision_semantic": VISION_SEMANTIC, "fusion": FUSION,
    "align": ALIGN, "unseen_eval": UNSEEN_EVAL,
}
REQUIRED_BY_KIND = {
    "stitch": ("run", "data", "split", "vision", "projector", "llm", "prompt", "chat", "train", "eval",
               "diagnostics", "probe"),
    "linear_probe": ("run", "data", "split", "vision", "probe"),
    "native_vlm": ("run", "data", "split", "native_vlm", "prompt", "eval"),
}
# the dual-encoder pair (validated together) and the two-stage alignment block
OPTIONAL_BY_KIND = {"stitch": ("vision_semantic", "fusion", "align", "unseen_eval"),
                    "native_vlm": ("train",)}  # train only together with native_vlm.lora (Wave 7)


class Cfg:
    """Read-only attribute view over a validated nested dict. Missing keys raise AttributeError."""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, key: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if key not in data:
            raise AttributeError(f"config has no field '{key}'")
        value = data[key]
        return Cfg(value) if isinstance(value, dict) else value

    def __setattr__(self, key, value):
        raise AttributeError("Cfg is read-only")

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_data")

    def to_dict(self) -> dict:
        return copy.deepcopy(object.__getattribute__(self, "_data"))


def _type_ok(value: Any, kind: str) -> bool:
    """Scalar type check; bool is rejected where int/float is expected (YAML ``yes`` must not pass as 1)."""
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":  # YAML ints are accepted where floats are expected
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "str":
        return isinstance(value, str)
    if kind == "bool":
        return isinstance(value, bool)
    raise ConfigError(f"unknown field kind {kind}")


def _check_section(data: Any, schema: dict, path: str) -> dict:
    """Exact key set (no unknown, no missing field), then every value checked against its ``F`` spec."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - set(schema))
    if unknown:
        raise ConfigError(f"{path}: unknown field(s) {unknown}")
    missing = sorted(k for k in set(schema) - set(data) if not schema[k].optional)
    if missing:
        raise ConfigError(f"{path}: missing required field(s) {missing}")
    out = {}
    for key, spec in schema.items():
        if key in data:  # an absent optional field stays absent (config hashes of older configs do not change)
            out[key] = _check_value(data[key], spec, f"{path}.{key}")
    return out


def _check_value(value: Any, spec: F, path: str) -> Any:
    """One field: null only if ``nullable``; lists item by item; floats normalised to ``float``."""
    if value is None:
        if spec.nullable:
            return None
        raise ConfigError(f"{path}: null is not allowed")
    if spec.kind == "section":
        return _check_section(value, spec.schema, path)
    if spec.kind == "list":
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        if len(value) < spec.min_len:
            raise ConfigError(f"{path}: needs at least {spec.min_len} item(s)")
        for i, item in enumerate(value):
            if not _type_ok(item, spec.item):
                raise ConfigError(f"{path}[{i}]: expected {spec.item}, got {item!r}")
            if spec.choices is not None and item not in spec.choices:
                raise ConfigError(f"{path}[{i}]: {item!r} not in {list(spec.choices)}")
        if spec.unique and len(set(map(str, value))) != len(value):
            raise ConfigError(f"{path}: duplicate items")
        return [float(v) if spec.item == "float" else v for v in value]
    if not _type_ok(value, spec.kind):
        raise ConfigError(f"{path}: expected {spec.kind}, got {value!r}")
    if spec.choices is not None and value not in spec.choices:
        raise ConfigError(f"{path}: {value!r} not in {list(spec.choices)}")
    return float(value) if spec.kind == "float" else value


def _cross_checks(c: dict) -> None:
    """Rules that span fields, e.g. ``train.precision`` must match ``llm.dtype``; any violation raises."""
    run = c["run"]
    kind = run["kind"]
    if run["sanity"] == "permuted_captions" and kind != "stitch":
        raise ConfigError("run.sanity=permuted_captions requires run.kind=stitch")
    if (run["backend"] == "tiny_random") != ("tiny" in c):
        raise ConfigError("section 'tiny' must be present exactly when run.backend=tiny_random")
    if run["backend"] == "tiny_random" and kind == "native_vlm":
        raise ConfigError("run.backend=tiny_random is not available for native_vlm")
    if run["deviated_from"] is not None and "deviated" not in run["name"]:
        raise ConfigError("a run with run.deviated_from set must have 'deviated' in run.name")

    data = c["data"]
    if data["caption_source"] == "ds_captions_xlsx" and data["caption_file"] is None:
        raise ConfigError("data.caption_file is required for caption_source=ds_captions_xlsx")
    if data["caption_source"] == "mmad_txt" and data["caption_file"] is not None:
        raise ConfigError("data.caption_file must be null for caption_source=mmad_txt")
    if "mcq" in data["tasks"] and not data["mcq_types"]:
        raise ConfigError("data.mcq_types must be non-empty when 'mcq' is in data.tasks")
    if data["max_images_per_label"] is not None and data["max_images_per_label"] < 3:
        raise ConfigError("data.max_images_per_label must be >= 3 (one group each for train/val/test) or null")

    ratios = c["split"]["ratios"]
    if any(r <= 0 for r in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ConfigError(f"split.ratios must be positive and sum to 1, got {ratios}")
    if c["split"]["k_shot"] is not None and c["split"]["k_shot"] < 1:
        raise ConfigError("split.k_shot must be >= 1 or null")
    _holdout_checks(c)

    if "vision" in c:
        v = c["vision"]
        if len(v["image_mean"]) != 3 or len(v["image_std"]) != 3:
            raise ConfigError("vision.image_mean/image_std need exactly 3 values")
        if v["patch_pool"] < 1:
            raise ConfigError("vision.patch_pool must be >= 1")
        if v["family"] == "qwen25_vl":
            if kind != "linear_probe":
                raise ConfigError("vision.family=qwen25_vl is only supported for run.kind=linear_probe")
            if v["keep_cls"] or v["keep_registers"] or v["patch_pool"] != 1:
                raise ConfigError("vision.family=qwen25_vl requires keep_cls=false, keep_registers=false, patch_pool=1")
            if v["image_size"] % 28 != 0:
                raise ConfigError("vision.family=qwen25_vl requires image_size divisible by 28 (14px patch x 2x2 merge)")
            if "probe" in c and "cls" in c["probe"]["pooling"]:
                raise ConfigError("vision.family=qwen25_vl has no CLS token: remove 'cls' from probe.pooling")

    if "projector" in c:
        p = c["projector"]
        if p["kind"] != "linear" and (p["hidden_dim"] is None or p["activation"] is None):
            raise ConfigError(f"projector.kind={p['kind']} needs hidden_dim and activation")
        if p["kind"] == "linear" and (p["hidden_dim"] is not None or p["activation"] is not None):
            raise ConfigError("projector.kind=linear needs hidden_dim=null and activation=null")
        if p["kind"] == "pixel_shuffle_mlp":
            if p["merge_factor"] is None or p["merge_factor"] < 2:
                raise ConfigError("projector.kind=pixel_shuffle_mlp needs merge_factor >= 2")
            v = c["vision"]
            if v["keep_cls"] or v["keep_registers"] or v["patch_pool"] != 1:
                raise ConfigError("pixel_shuffle_mlp folds the patch grid only: needs keep_cls=false, "
                                  "keep_registers=false and patch_pool=1")
        elif p["merge_factor"] is not None:
            raise ConfigError("projector.merge_factor must be null unless kind=pixel_shuffle_mlp")
        if (p["kind"] == "cross_attn_resampler") != (p["resampler"] is not None):
            raise ConfigError("projector.resampler must be set exactly when projector.kind=cross_attn_resampler")
        if p["resampler"] is not None:
            r = p["resampler"]
            for key in ("num_queries", "num_layers", "num_heads", "width"):
                if r[key] < 1:
                    raise ConfigError(f"projector.resampler.{key} must be >= 1")
            if r["width"] % r["num_heads"]:
                raise ConfigError("projector.resampler.width must be divisible by num_heads")
            if r["pos_embed"] == "sincos_2d":
                side = math.isqrt(r["num_queries"])
                if side * side != r["num_queries"]:
                    raise ConfigError("projector.resampler.num_queries must be a perfect square (an s x s grid of "
                                      "query anchors) for pos_embed=sincos_2d")
                if r["width"] % 4:
                    raise ConfigError("projector.resampler.width must be divisible by 4 for pos_embed=sincos_2d")
                if c["vision"]["keep_cls"] or c["vision"]["keep_registers"]:
                    raise ConfigError("cross_attn_resampler with pos_embed=sincos_2d reads a pure patch grid: needs "
                                      "vision.keep_cls=false and keep_registers=false")

    if ("vision_semantic" in c) != ("fusion" in c):
        raise ConfigError("sections vision_semantic and fusion must appear together (dual-encoder stitch)")
    if "fusion" in c:
        fu, vs = c["fusion"], c["vision_semantic"]
        if fu["kind"] in CHANNEL_CONCAT and (fu["align_grid_to"] is None or fu["interpolation"] is None):
            raise ConfigError(f"fusion.kind={fu['kind']} needs align_grid_to and interpolation")
        if fu["kind"] == "sequence_concat_mlp" and (fu["align_grid_to"] is not None or fu["interpolation"] is not None):
            raise ConfigError("fusion.kind=sequence_concat_mlp appends both grids unchanged: align_grid_to and "
                              "interpolation must be null")
        if fu["kind"] == "channel_concat_resampler":
            if c["projector"]["kind"] != "cross_attn_resampler":
                raise ConfigError("fusion.kind=channel_concat_resampler needs projector.kind=cross_attn_resampler")
        elif c["projector"]["kind"] not in ("mlp2", "linear"):
            raise ConfigError("dual-encoder fusion heads take projector.kind mlp2 or linear")
        if c["vision"]["keep_cls"] or c["vision"]["keep_registers"]:
            raise ConfigError("dual vision encoders need a pure patch grid: vision.keep_cls=false and "
                              "keep_registers=false")
        if vs["feature_layer"] >= 0:
            raise ConfigError("vision_semantic.feature_layer counts blocks from the end and must be negative")
        if len(vs["image_mean"]) != 3 or len(vs["image_std"]) != 3:
            raise ConfigError("vision_semantic.image_mean/image_std need exactly 3 values")

    if "align" in c:
        s1, s2 = c["align"]["stage1"], c["align"]["stage2"]
        for key in ("epochs", "batch_size", "log_every"):
            if s1[key] < 1:
                raise ConfigError(f"align.stage1.{key} must be >= 1")
        if s1["batch_size"] < 2:
            raise ConfigError("align.stage1.batch_size must be >= 2 (InfoNCE needs in-batch negatives)")
        if s1["lr"] <= 0 or s1["temperature"] <= 0:
            raise ConfigError("align.stage1.lr and align.stage1.temperature must be positive")
        weights = {f"stage1.{k}": s1[k] for k in ("contrastive_weight", "cls_weight")}
        weights.update({f"stage2.{k}": v for k, v in s2.items()})
        negative = [k for k, v in weights.items() if v < 0]
        if negative:
            raise ConfigError(f"align weights must be >= 0: {negative}")
        if s1["contrastive_weight"] + s1["cls_weight"] == 0:
            raise ConfigError("align.stage1 needs contrastive_weight > 0 or cls_weight > 0")
        if s2["aux_cls_weight"] > 0 and s1["cls_weight"] == 0:
            raise ConfigError("align.stage2.aux_cls_weight > 0 anchors to the Stage 1 class head, which only "
                              "trains when align.stage1.cls_weight > 0")

    if "native_vlm" in c:
        _native_lora_checks(c)

    if "train" in c and "fp16_scaler" in c["train"]:
        sc = c["train"]["fp16_scaler"]
        if not (math.isfinite(sc["init_scale"]) and sc["init_scale"] > 0) or sc["growth_interval"] < 1:
            raise ConfigError("train.fp16_scaler needs a finite init_scale > 0 and growth_interval >= 1")

    if "llm" in c:
        llm = c["llm"]
        if (llm["load_mode"] == "vlm_submodule") != (llm["submodule"] is not None):
            raise ConfigError("llm.submodule must be set exactly when llm.load_mode=vlm_submodule")
        if "train" in c and PRECISION_DTYPE[c["train"]["precision"]] != llm["dtype"]:
            raise ConfigError(
                f"train.precision={c['train']['precision']} does not match llm.dtype={llm['dtype']}")
        if llm["load_in_4bit"] and run["backend"] != "hf":
            raise ConfigError("llm.load_in_4bit is only available with run.backend=hf")
        if llm["load_in_4bit"] and llm["load_mode"] == "qwen25_vl_text":
            raise ConfigError("llm.load_in_4bit is not supported for llm.load_mode=qwen25_vl_text")
        if "lora" in llm:
            _lora_checks(llm["lora"], "llm.lora")

    if "chat" in c:
        ch = c["chat"]
        if ch["template"].count(ch["image_placeholder"]) != 1:
            raise ConfigError("chat.template must contain chat.image_placeholder exactly once")
        for token in ("{system}", "{question}"):
            if token not in ch["template"]:
                raise ConfigError(f"chat.template must contain {token}")

    if "prompt" in c:
        pr = c["prompt"]
        if "{options}" not in pr["classify_question"]:
            raise ConfigError("prompt.classify_question must contain {options}")
        if "{question}" not in pr["mcq_question"] or "{options}" not in pr["mcq_question"]:
            raise ConfigError("prompt.mcq_question must contain {question} and {options}")
        if "{letter}" not in pr["option_format"] or "{text}" not in pr["option_format"]:
            raise ConfigError("prompt.option_format must contain {letter} and {text}")

    if "probe" in c:
        if any(lam <= 0 for lam in c["probe"]["lambdas"]):
            raise ConfigError("probe.lambdas must be positive")
    if "diagnostics" in c:
        t = c["diagnostics"]["thresholds"]
        if not 0 < t["norm_ratio_low"] < t["norm_ratio_high"]:
            raise ConfigError("diagnostics.thresholds needs 0 < norm_ratio_low < norm_ratio_high")


PRECISION_DTYPE = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def _lora_checks(lo: dict, path: str) -> None:
    """Value ranges shared by ``llm.lora`` and ``native_vlm.lora``."""
    if lo["rank"] < 1:
        raise ConfigError(f"{path}.rank must be >= 1")
    if lo["alpha"] <= 0 or lo["lr"] <= 0:
        raise ConfigError(f"{path}.alpha and {path}.lr must be positive")
    if not 0 <= lo["dropout"] < 1:
        raise ConfigError(f"{path}.dropout must be in [0, 1)")


def _native_lora_checks(c: dict) -> None:
    """Wave 7: ``native_vlm.lora`` and ``train`` come together. LoRA is the only parameter group of the run, so
    ``train.lr`` must equal ``native_vlm.lora.lr`` (one learning rate, written once in the manifest), and the training
    precision must match the dtype the native VLM is loaded in."""
    n = c["native_vlm"]
    if "lora" not in n:
        if "train" in c:
            raise ConfigError("section train needs native_vlm.lora (a native VLM without LoRA is zero-shot)")
        return
    if "train" not in c:
        raise ConfigError("native_vlm.lora requires the train section")
    _lora_checks(n["lora"], "native_vlm.lora")
    t = c["train"]
    if PRECISION_DTYPE[t["precision"]] != n["dtype"]:
        raise ConfigError(f"train.precision={t['precision']} does not match native_vlm.dtype={n['dtype']}")
    if t["lr"] != n["lora"]["lr"]:
        raise ConfigError("native_vlm.lora trains the LoRA matrices only: train.lr must equal native_vlm.lora.lr")
    if t["epochs"] < 1 or t["batch_size"] < 1 or t["grad_accum"] < 1 or t["log_every"] < 1:
        raise ConfigError("train.epochs, batch_size, grad_accum and log_every must be >= 1")


_LABEL = re.compile(r"[^/\s]+/[^/\s]+")
_WORD = re.compile(r"[a-z0-9]+")


def _holdout_checks(c: dict) -> None:
    """Wave 6: ``split.holdout_defects`` and ``unseen_eval`` come together, on a stitch run that evaluates test with
    caption + classify and no sanity permutation (the kNN memory bank needs the true training normal images)."""
    h = c["split"].get("holdout_defects")
    if h is None:
        if "unseen_eval" in c:
            raise ConfigError("section unseen_eval needs split.holdout_defects")
        return
    if c["run"]["kind"] != "stitch" or "unseen_eval" not in c:
        raise ConfigError("split.holdout_defects requires run.kind=stitch and requires the unseen_eval section")
    if c["run"]["sanity"] != "none":
        raise ConfigError("split.holdout_defects requires run.sanity=none (the kNN memory bank reads training normals)")
    if c["eval"]["split"] != "test":
        raise ConfigError("split.holdout_defects requires eval.split=test (held-out types only exist in test)")
    if not {"caption", "classify"} <= set(c["data"]["tasks"]):
        raise ConfigError("split.holdout_defects needs the caption and classify tasks in data.tasks")
    if h["mode"] == "one_per_category":
        if h["explicit"] is not None:
            raise ConfigError("split.holdout_defects.explicit must be null for mode=one_per_category")
        if h["seed"] is None or h["min_defects_in_category"] is None:
            raise ConfigError("mode=one_per_category needs split.holdout_defects.seed and min_defects_in_category")
        if h["min_defects_in_category"] < 2:
            raise ConfigError("split.holdout_defects.min_defects_in_category must be >= 2 (a category keeps a seen "
                              "defect type)")
    else:
        if h["explicit"] is None:
            raise ConfigError("mode=explicit needs explicit: a list of category/defect labels")
        if h["seed"] is not None or h["min_defects_in_category"] is not None:
            raise ConfigError("mode=explicit needs split.holdout_defects.seed and min_defects_in_category null")
    k = h.get("train_k_shot")
    if k is not None:
        if k < 1:
            raise ConfigError("split.holdout_defects.train_k_shot must be >= 1 or null (null = zero-shot)")
        if c["split"]["k_shot"] is not None:
            raise ConfigError("split.holdout_defects.train_k_shot and split.k_shot cannot both be set")
    for lab in (h["explicit"] or []) + h["logical_labels"]:
        if not _LABEL.fullmatch(lab) or lab.endswith("/good"):
            raise ConfigError(f"split.holdout_defects: {lab!r} is not a category/defect label of a defect type")
    u = c["unseen_eval"]
    if not 0 <= u["fpr_budget"] < 1:
        raise ConfigError("unseen_eval.fpr_budget must be in [0, 1)")
    if not 0 < u["ci_level"] < 1 or not 0 < u["mcnemar_alpha"] < 1:
        raise ConfigError("unseen_eval.ci_level and unseen_eval.mcnemar_alpha must be in (0, 1)")
    if not 0 < u["cascade_miss_ratio"] <= 1:
        raise ConfigError("unseen_eval.cascade_miss_ratio must be in (0, 1]")
    if u["cascade_max_fpr_increase"] < 0 or u["knn_batch_size"] < 1:
        raise ConfigError("unseen_eval.cascade_max_fpr_increase must be >= 0 and knn_batch_size >= 1")
    cal = u["calibration"]
    if not 0 < cal["t_min"] < 1 < cal["t_max"]:
        raise ConfigError("unseen_eval.calibration needs 0 < t_min < 1 < t_max (T = 1 is the uncalibrated model)")
    if cal["ece_bins"] < 1 or not 0 < cal["confident_p"] < 1:
        raise ConfigError("unseen_eval.calibration needs ece_bins >= 1 and confident_p in (0, 1)")
    owner: dict[str, str] = {}
    for direction, wordlist in u["grid_words"].items():
        for w in wordlist:
            if not _WORD.fullmatch(w):
                raise ConfigError(f"unseen_eval.grid_words.{direction}: {w!r} must be a single lower-case word")
            if owner.setdefault(w, direction) != direction:
                raise ConfigError(f"unseen_eval.grid_words: {w!r} is listed under more than one direction")


def validate_config(raw: dict) -> Cfg:
    """Validate a raw dict against the schema and return a read-only ``Cfg``."""
    if not isinstance(raw, dict) or "run" not in raw:
        raise ConfigError("config must be a mapping with a 'run' section")
    kind = raw["run"].get("kind") if isinstance(raw["run"], dict) else None
    if kind not in REQUIRED_BY_KIND:
        raise ConfigError(f"run.kind must be one of {list(REQUIRED_BY_KIND)}, got {kind!r}")
    required = set(REQUIRED_BY_KIND[kind])
    is_tiny = isinstance(raw["run"], dict) and raw["run"].get("backend") == "tiny_random"
    allowed = required | set(OPTIONAL_BY_KIND.get(kind, ())) | ({"tiny"} if is_tiny else set())
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"sections {unknown} are not allowed for run.kind={kind}")
    missing = sorted(required - set(raw))
    if missing:
        raise ConfigError(f"missing section(s) {missing} for run.kind={kind}")
    checked = {name: _check_section(raw[name], SECTIONS[name], name) for name in raw}
    _cross_checks(checked)
    return Cfg(checked)


def read_yaml(path: str | Path) -> dict:
    """``yaml.safe_load`` of a file that must contain a mapping."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a YAML mapping")
    return raw


def load_config(path: str | Path) -> Cfg:
    """Read and validate one full config file (no overlays)."""
    return validate_config(read_yaml(path))


def _merge(base: dict, patch: dict, path: str) -> None:
    """Recursive in-place merge; every patched key must already exist in ``base``."""
    for key, value in patch.items():
        if key not in base:
            raise ConfigError(f"overlay sets unknown field {path}{key}")
        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value, f"{path}{key}.")
        else:
            base[key] = copy.deepcopy(value)


def apply_overlay(base_raw: dict, overlay_raw: dict, name: str) -> tuple[dict, dict]:
    """Merge a partial config onto a full one. Returns ``(merged_raw, record)``.

    Sections the base config does not have are skipped (a linear-probe config has no ``llm``),
    except ``tiny``, which an overlay switching to ``run.backend=tiny_random`` must add. Skipped
    sections are listed in the record, so nothing is dropped silently. ``run.name`` cannot be
    overlaid: the merged run is named ``<base name>__<overlay name>``.
    """
    if not isinstance(overlay_raw, dict):
        raise ConfigError(f"overlay {name}: expected a mapping of sections")
    if "name" in overlay_raw.get("run", {}):
        raise ConfigError(f"overlay {name}: run.name cannot be overlaid")
    merged = copy.deepcopy(base_raw)
    applied, skipped = {}, []
    for section, patch in overlay_raw.items():
        if section in merged:
            if not isinstance(patch, dict):
                raise ConfigError(f"overlay {name}: section {section} must be a mapping")
            _merge(merged[section], patch, f"{section}.")
            applied[section] = copy.deepcopy(patch)
        elif section == "tiny":
            merged[section] = copy.deepcopy(patch)
            applied[section] = copy.deepcopy(patch)
        else:
            skipped.append(section)
    merged["run"]["name"] = f"{base_raw['run']['name']}__{name}"
    return merged, {"name": name, "applied": applied, "skipped_sections": skipped}


def load_config_with_overlays(path: str | Path, overlay_paths=()) -> tuple[Cfg, list[dict]]:
    """Base config + overlays applied in order. Returns the validated config and one record per
    overlay (path, file SHA256 and the fields it set) for ``run_manifest.json``."""
    raw = read_yaml(path)
    records = []
    for op in overlay_paths:
        op = Path(op)
        raw, record = apply_overlay(raw, read_yaml(op), op.stem)
        record.update(path=op.as_posix(), sha256=hashlib.sha256(op.read_bytes()).hexdigest())
        records.append(record)
    return validate_config(raw), records


def config_sha256(cfg: Cfg | dict) -> str:
    """SHA256 of the canonical JSON form; identical configs hash identically regardless of key order."""
    data = cfg.to_dict() if isinstance(cfg, Cfg) else cfg
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def data_signature(cfg: Cfg) -> str:
    """Hash of the fields that decide which files are downloaded (used as the data cache key)."""
    d = cfg.data.to_dict()
    keys = ("source", "hf_repo_id", "hf_revision", "annotation_file", "annotation_sha256", "subset",
            "archive_file", "archive_sha256", "categories", "max_images_per_label", "selection_seed", "caption_source",
            "caption_file", "normal_caption")
    return config_sha256({k: d[k] for k in keys})[:16]
