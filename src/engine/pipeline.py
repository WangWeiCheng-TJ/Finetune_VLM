"""One experiment run, end to end: data -> split -> (train) -> evaluate -> diagnose -> manifest.

    python -m src.engine.pipeline --config configs/stitch_dinov2_mlp_qwen.yaml \
        [--overlay configs/overlays/quick_subset.yaml] \
        --data-dir /content/drive/MyDrive/finetune_vlm/data --out-dir RUN_DIR --device cuda

The output directory must not exist yet (runs are never overwritten). A failing run still writes
``run_manifest.json`` with ``status=failed`` and the error, then re-raises so the caller sees a
non-zero exit code; ``colab_runner.py`` records it as a skipped run and moves on.

Artifacts of a stitch run (all listed with SHA256 in the manifest): ``projector.pt`` (the only
trained weights), ``predictions.jsonl``, ``train_steps.jsonl`` (per optimizer step),
``diagnostics_arrays.npz`` (per-image norms / cosines and per-sample swap ΔNLL), ``batch_summary``.
A two-stage run (``align`` section) adds ``stage1_steps.jsonl``, ``stage1_projector.pt`` and
``stage1_cls_head.pt``; its ``freeze_audit`` spans Stage 1 start to Stage 2 end.
An LLM-LoRA run (``llm.lora``) adds ``lora.pt`` (only the ``lora_A`` / ``lora_B`` tensors) and
``freeze_audit.lora``: the LoRA matrices are left out of the frozen-part digests, Stage 1 of a two-stage run
must leave them bit-identical (they are frozen there), and the record counts the tensors training changed.
Every run with a frozen-feature probe (stitch and linear_probe) writes ``probe_predictions.jsonl``: one row
per eval image with the probe's predicted label, for ``colab/compare_sessions.py``.
A Wave 6 run (``split.holdout_defects``) records the held-out split under ``data.holdout`` (counts asserted) and adds
``unseen_report.json`` and ``unseen_predictions.jsonl`` from ``src/engine/unseen_eval.py``.
Every stitch run with the classify task also writes ``val_classify_logprobs.jsonl`` (Wave 6.5): the option log-probs,
options and answer of each val classify question, the only input of the temperature calibration
(``unseen_eval.calibrate_temperature``; a Wave 6 run fits it in-run, any run can be calibrated later with
``python -m src.engine.unseen_eval calibrate --run-dir``). With ``split.holdout_defects.train_k_shot`` (few-shot
onboarding) the held-out types have k training groups, so they are ordinary classify options and Stage 1 classes.
A native VLM run with ``native_vlm.lora`` (Wave 7, ``src/engine/native_trainer.py``) first fine-tunes LoRA on the
language model with the stitch runs' split, samples and training budget, then evaluates like the zero-shot baseline; it
adds ``lora.pt``, ``train_steps.jsonl``, ``val_classify_logprobs.jsonl`` and a freeze audit over every base tensor.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import Cfg, config_sha256, load_config, load_config_with_overlays
from src.data.defect_dataset import (DefectDataset, ImageRecordDataset, build_task_samples, collate_images,
                                     label_space)
from src.data.download_mmad import Fetch, dataset_dir, hf_fetcher, prepare_dataset
from src.data.split_guard import SPLITS, group_split, holdout_defect_split, k_shot, permute_images
from src.engine.batch_summarizer import summarize_batch, summary_markdown
from src.engine.diagnostics import (collect_tokens, cosine_report, diagnose_sample_subset, image_swap_reports,
                                    norm_report, pooled_cosine_matrix, verdict)
from src.engine.evaluator import (NativeVLMScorer, StitchedScorer, caption_metrics, evaluate_samples,
                                  load_native_vlm)
from src.engine.native_trainer import train_native_vlm_lora
from src.engine.stage1_align import Stage2Aux, build_targets, train_stage1
from src.engine.trainer import save_projector, train_projector
from src.engine.unseen_eval import run_unseen_eval
from src.engine.unseen_eval import summary as unseen_summary
from src.models.dinov2_probe import extract_features, knn_captions, run_probe
from src.models.freeze_guard import (assert_trainable_exact, changed_tensors, freeze_audit, frozen_digests,
                                     tensor_fingerprints)
from src.models.lora import is_lora_param, save_lora
from src.models.stitched_vlm import build_stitched_vlm, build_vision_tower
from src.utils.manifest import RunManifest, git_info, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_TOP_K = 3  # rows shown per category in batch_summary.md (presentation only)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and torch (CPU and every GPU) with ``run.seed``.

    ``deterministic`` (``run.deterministic``, Wave 12 / audit P4) also turns on ``torch.use_deterministic_algorithms``
    for the rest of the process: an op without a deterministic kernel then raises, and the fix is a config change
    (e.g. ``llm.attn_implementation: eager``), never a caught exception."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required by cuBLAS before the first matmul
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def flat(d: dict, prefix: str = "") -> dict:
    """{"a": {"b": 1}} -> {"a.b": 1}."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out.update(flat(v, key + ".") if isinstance(v, dict) else {key: v})
    return out


def config_diff(original: dict, current: dict) -> dict:
    """Dotted field -> {original, current} for every field that differs (written for deviated runs)."""
    a, b = flat(original), flat(current)
    return {k: {"original": a.get(k), "current": b.get(k)} for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def local_mirror_fetcher(mirror: str | Path) -> Fetch:
    """Serve repo files from a local folder that mirrors the HF dataset layout (e.g. a Drive copy)."""
    root = Path(mirror)

    def fetch(filename: str) -> Path:
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(f"{filename} not found in local mirror {root}")
        return path

    return fetch


def holdout_config(cfg: Cfg) -> Cfg | None:
    """The ``split.holdout_defects`` block, or None when the field is absent or null."""
    return cfg.split.holdout_defects if "holdout_defects" in cfg.split else None


def split_with_holdout(cfg: Cfg, records: list[dict]) -> tuple[dict[str, list[dict]], dict | None]:
    """(Held-out) group split -> optional k-shot on train -> optional image permutation on train (sanity run).

    Returns the splits and, for a Wave 6 config, the held-out accounting of ``holdout_defect_split`` (else None).
    """
    h = holdout_config(cfg)
    if h is None:
        splits, info = group_split(records, cfg.split.ratios.to_dict(), cfg.split.seed), None
    else:
        splits, info = holdout_defect_split(records, cfg.split.ratios.to_dict(), cfg.split.seed, h.to_dict())
    if cfg.split.k_shot is not None:
        splits["train"] = k_shot(splits["train"], cfg.split.k_shot, cfg.split.seed)
    if cfg.run.sanity == "permuted_captions":
        splits["train"] = permute_images(splits["train"], cfg.split.seed)
    return splits, info


def make_splits(cfg: Cfg, records: list[dict]) -> dict[str, list[dict]]:
    """The splits of ``split_with_holdout`` without the accounting record."""
    return split_with_holdout(cfg, records)[0]


def probe_features(tower, cfg: Cfg, splits: dict, image_root: Path, device: str, manifest: RunManifest,
                   semantic=None, out_dir: Path | None = None) -> dict:
    """Frozen-feature linear probe + kNN caption retrieval on train/val/eval records (counts asserted).

    ``semantic`` (dual-encoder runs): the SigLIP / CLIP tower, whose pooled features are appended.
    ``out_dir``: also write ``probe_predictions.jsonl`` (record ``sample_id``, true and predicted label per eval
    image) and list it as an artifact. The result keeps the features (``features``: split -> (x, records)) for the
    Wave 6 detectors; callers drop it, like ``test_predictions``, before writing metrics."""
    eval_split = cfg.eval.split if "eval" in cfg else "test"
    semantic_view = cfg.vision_semantic if semantic is not None else None
    feats = {}
    for split in dict.fromkeys(("train", "val", eval_split)):
        loader = DataLoader(ImageRecordDataset(splits[split], image_root, cfg.vision, semantic_view),
                            batch_size=cfg.probe.feature_batch_size, shuffle=False, collate_fn=collate_images)
        x, samples = extract_features(tower, loader, list(cfg.probe.pooling), device, semantic)
        manifest.record_count(f"probe_features_{split}", len(splits[split]), len(samples))
        feats[split] = (x, samples)
    labels = {s: [r["label"] for r in feats[s][1]] for s in feats}
    probe = run_probe((feats["train"][0], labels["train"]), (feats["val"][0], labels["val"]),
                      (feats[eval_split][0], labels[eval_split]), cfg.probe, cfg.run.seed,
                      allow_unseen_test=holdout_config(cfg) is not None)
    retrieved = knn_captions(feats["train"][0], [r["caption"] for r in feats["train"][1]], feats[eval_split][0],
                             cfg.probe)
    refs = [r["caption"] for r in feats[eval_split][1]]
    probe["knn_caption_baseline"] = {"n_samples": len(refs), "split": eval_split,
                                     **caption_metrics(retrieved, refs, cfg.eval.keywords if "eval" in cfg else None)}
    probe["towers"] = ["vision"] + (["vision_semantic"] if semantic is not None else [])
    if out_dir is not None:
        rows = [{"sample_id": r["sample_id"], "label": r["label"], "predicted": pred}
                for r, pred in zip(feats[eval_split][1], probe["test_predictions"], strict=True)]
        _write_jsonl(out_dir / "probe_predictions.jsonl", rows)
        manifest.add_artifact("probe_predictions", out_dir / "probe_predictions.jsonl", out_dir)
    probe["features"] = feats
    return probe


PROBE_NOT_IN_METRICS = ("test_predictions", "features")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def write_val_classify_logprobs(scorer, val_samples: list[dict], out_dir: Path, manifest: RunManifest) -> dict:
    """Option log-probs of every val classify question -> ``val_classify_logprobs.jsonl`` (the only data a temperature
    may be fitted on); returns sample_id -> {letter: log-prob}."""
    val_cls = [s for s in val_samples if s["task"] == "classify"]
    val_letters = scorer.letter_scores(val_cls)
    manifest.record_count("val_classify_logprobs", len(val_cls), len(val_letters))
    _write_jsonl(out_dir / "val_classify_logprobs.jsonl",
                 [{"sample_id": s["record_id"], "label": s["label"], "is_anomalous": s["is_anomalous"],
                   "options": s["options"], "answer": s["answer"], "letter_logprobs": val_letters[s["sample_id"]]}
                  for s in val_cls])
    manifest.add_artifact("val_classify_logprobs", out_dir / "val_classify_logprobs.jsonl", out_dir)
    return val_letters


def lora_digests(model) -> dict[str, str]:
    """Per-tensor SHA256 of the LLM's LoRA matrices (empty for a model without LoRA)."""
    return {n: d for n, d in tensor_fingerprints(model.llm).items() if is_lora_param(n)}


def run_stage1(cfg: Cfg, model, tokenizer, splits, records, image_root: Path, out_dir: Path, manifest: RunManifest,
               log) -> dict:
    """Stage 1 of a two-stage run on the train / val images (one item per image, test never enters).

    Takes the frozen-part digests before anything trains (compared again after Stage 2), builds the caption
    targets and the temporary class head, trains, saves both checkpoints and returns the digests, the Stage 2
    auxiliary loss (None when every ``align.stage2`` weight is 0) and the record for ``metrics.stage1``.
    """
    digests_start = frozen_digests(model.frozen_parts())
    lora_start = lora_digests(model)
    if model.has_lora:  # Stage 1 trains the projector only: LoRA stays frozen and out of the optimizer
        model.set_lora_trainable(False)
    s1 = cfg.align.stage1
    stage1_records = splits["train"] + splits["val"]
    targets = build_targets(model.llm, tokenizer, stage1_records, records)
    manifest.record_count("stage1_caption_targets", len(stage1_records), len(targets.group))
    torch.manual_seed(cfg.run.seed)  # head init depends on run.seed only
    head = nn.Linear(model.llm_hidden, len(targets.classes)).to(model.device)
    semantic_view = cfg.vision_semantic if "vision_semantic" in cfg else None
    train_ds = ImageRecordDataset(splits["train"], image_root, cfg.vision, semantic_view)
    val_ds = ImageRecordDataset(splits["val"], image_root, cfg.vision, semantic_view)
    steps_path = out_dir / "stage1_steps.jsonl"
    result = train_stage1(model, head, train_ds, val_ds, targets, s1, cfg.run.seed, log, steps_path)
    if model.has_lora:
        moved = changed_tensors(lora_start, lora_digests(model))
        if moved:
            raise AssertionError(f"Stage 1 changed {len(moved)} LoRA tensor(s): {moved[:5]}")
        model.set_lora_trainable(True)
    for epoch, seen in enumerate(result["samples_per_epoch"]):
        manifest.record_count(f"stage1_train_epoch{epoch}_samples", len(train_ds), seen)
    for epoch, seen in enumerate(result["val_samples_per_epoch"]):
        manifest.record_count(f"stage1_val_epoch{epoch}_samples", len(val_ds), seen)
    manifest.add_artifact("stage1_steps", steps_path, out_dir)
    meta = {"kind": cfg.projector.kind, "stage": 1, "config_sha256": config_sha256(cfg)}
    save_projector(model.projector, out_dir / "stage1_projector.pt", meta)
    manifest.add_artifact("stage1_projector", out_dir / "stage1_projector.pt", out_dir)
    save_projector(head, out_dir / "stage1_cls_head.pt", {**meta, "classes": targets.classes})
    manifest.add_artifact("stage1_cls_head", out_dir / "stage1_cls_head.pt", out_dir)
    s2 = cfg.align.stage2
    aux = None if not any(s2.to_dict().values()) else Stage2Aux(targets, head, s2, s1.temperature)
    record = {k: result[k] for k in ("history", "optimizer_steps", "best_val_align_loss", "freeze_audit")}
    record.update(n_classes=len(targets.classes), n_caption_targets=int(targets.vectors.shape[0]),
                  stage2_aux=s2.to_dict())
    return {"digests_start": digests_start, "aux": aux, "record": record,
            "lora_unchanged": True if model.has_lora else None}


def run_stitch(cfg: Cfg, splits, records, image_root: Path, out_dir: Path, device: str, manifest: RunManifest, log,
               holdout: dict | None = None):
    """Train the projector, evaluate on ``eval.split``, run the three diagnostics, record everything.

    Order matters: all sequences are length-checked before training; diagnostics and the probe use the
    trained projector and the same frozen tower; every count goes through ``manifest.record_count``.
    ``holdout`` (Wave 6): the record of ``holdout_defect_split``. In a zero-shot run the held-out labels are left
    out of the classify options and of the Stage 1 class head; a ``train_k_shot`` run trains on k groups of each, so
    they stay in both. The unseen-defect evaluation runs after the probe.
    """
    model, tokenizer, info = build_stitched_vlm(cfg, device)
    manifest.set("models", info)
    zero_shot = holdout is not None and holdout["train_k_shot"] is None
    held = frozenset(holdout["held_out_defects"]) if zero_shot else frozenset()  # labels no option may name
    seen_records = [r for r in records if r["label"] not in held]  # label metadata of the seen types
    space = label_space(records, exclude=held)
    samples = {s: build_task_samples(splits[s], list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt, space,
                                     cfg.split.seed, unseen_labels=held) for s in SPLITS}
    semantic_view = cfg.vision_semantic if "vision_semantic" in cfg else None  # dual-encoder: second image view

    def make_dataset(items, with_answer):
        return DefectDataset(items, image_root, tokenizer, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual,
                             with_answer, semantic_view)

    for split in SPLITS:  # fail fast: every sequence must fit chat.max_length before any GPU time is spent
        ds = make_dataset(samples[split], True)
        for s in ds.samples:
            ds.encode_sample(s)
    train_ds, val_ds = make_dataset(samples["train"], True), make_dataset(samples["val"], True)
    stage1 = None
    if "align" in cfg:  # two-stage run: Stage 1 alignment first, its projector is where Stage 2 starts
        stage1 = run_stage1(cfg, model, tokenizer, splits, seen_records, image_root, out_dir, manifest, log)
    meta = {"kind": cfg.projector.kind, "fusion": cfg.fusion.kind if "fusion" in cfg else None,
            "n_visual_tokens": model.n_visual, "two_stage": stage1 is not None, "config_sha256": config_sha256(cfg)}
    lora_cfg = cfg.llm.lora if "lora" in cfg.llm else None
    if lora_cfg is not None:
        meta["lora"] = lora_cfg.to_dict()
    steps_path = out_dir / "train_steps.jsonl"

    def save_best(epoch: int, val_nll: float, projector) -> None:
        save_projector(projector, out_dir / "projector.pt", {**meta, "epoch": epoch, "val_nll": val_nll})
        if lora_cfg is not None:  # the projector and the LoRA matrices of one epoch belong together
            save_lora(model.llm, out_dir / "lora.pt", {**meta, "epoch": epoch, "val_nll": val_nll})
        log(f"saved projector{'' if lora_cfg is None else ' + LoRA'} checkpoint (epoch {epoch}, "
            f"val_nll {val_nll:.4f})")

    lora_before_stage2 = lora_digests(model)
    result = train_projector(model, train_ds, val_ds, cfg.train, tokenizer.pad_token_id, cfg.run.seed, log,
                             step_log_path=steps_path, on_epoch_best=save_best,
                             aux_loss=None if stage1 is None else stage1["aux"],
                             lora_lr=None if lora_cfg is None else lora_cfg.lr)
    for epoch, seen in enumerate(result["samples_per_epoch"]):
        manifest.record_count(f"train_epoch{epoch}_samples", len(train_ds), seen)
    for epoch, seen in enumerate(result["val_samples_per_epoch"]):
        manifest.record_count(f"val_epoch{epoch}_samples", len(val_ds), seen)
    if stage1 is None:
        audit = dict(result["freeze_audit"])
    else:  # both stages: digests from before Stage 1 against the state after Stage 2 (raises on any change)
        assert_trainable_exact(model, "projector.", lora=lora_cfg is not None)
        overall = freeze_audit(stage1["digests_start"], frozen_digests(model.frozen_parts()))
        audit = {**overall, "scope": "stage1_start_to_stage2_end", "stage1": stage1["record"]["freeze_audit"],
                 "stage2": result["freeze_audit"]}
    if lora_cfg is not None:  # trainable, so outside the frozen digests above; their movement is recorded here
        lora_after = lora_digests(model)
        audit["lora"] = {"excluded_from_frozen_digests": True, "n_tensors": len(lora_after),
                         "n_changed_in_training": len(changed_tensors(lora_before_stage2, lora_after)),
                         "stage1_unchanged": None if stage1 is None else stage1["lora_unchanged"]}
    manifest.set("freeze_audit", audit)
    if not steps_path.exists():
        _write_jsonl(steps_path, result["step_log"])
    manifest.add_artifact("train_steps", steps_path, out_dir)
    save_projector(model.projector, out_dir / "projector.pt", meta)
    manifest.add_artifact("projector", out_dir / "projector.pt", out_dir)
    if lora_cfg is not None:
        save_lora(model.llm, out_dir / "lora.pt", meta)
        manifest.add_artifact("lora", out_dir / "lora.pt", out_dir)

    model.eval()
    scorer = StitchedScorer(model, tokenizer, make_dataset, cfg.eval, cfg.chat.answer_suffix)
    eval_samples = samples[cfg.eval.split]
    metrics, preds = evaluate_samples(scorer, eval_samples, cfg.eval)
    for task, n in metrics["n_samples"].items():
        manifest.record_count(f"eval_{task}", sum(s["task"] == task for s in eval_samples), n)
    _write_jsonl(out_dir / "predictions.jsonl", preds)
    manifest.add_artifact("predictions", out_dir / "predictions.jsonl", out_dir)
    val_letters = None
    if "classify" in cfg.data.tasks:  # val option log-probs: the only data a temperature may be fitted on
        val_letters = write_val_classify_logprobs(scorer, samples["val"], out_dir, manifest)

    d = cfg.diagnostics
    # a held-out image's classify sample has no reference answer, so it has no NLL to swap (Wave 6 only)
    diag = diagnose_sample_subset([s for s in eval_samples if s["answer"] is not None], d.n_images, d.swap_seed)
    first_per_image = list({s["image_relpath"]: s for s in reversed(diag)}.values())  # one prompt per image
    raw, proj, tok_samples, text_norms = collect_tokens(model, scorer.loader(first_per_image, False, "right",
                                                                             cfg.eval.batch_size))
    manifest.record_count("diagnostics_images", len(first_per_image), len(tok_samples))
    manifest.record_count("diagnostics_swap_samples", len(diag), len(diag))
    labels = [s["label"] for s in tok_samples]
    swap_reports, swap_deltas = image_swap_reports(scorer, diag, list(d.swap_modes), d.swap_seed, records)
    report = {"norm": norm_report(proj, text_norms, d.thresholds),  # raw: one entry per frozen vision tower
              "cosine": {**{tower: cosine_report(tokens, labels) for tower, tokens in raw.items()},
                         "projected": cosine_report(proj, labels)},
              "swap": swap_reports}
    probe = probe_features(model.vision, cfg, splits, image_root, device, manifest, model.vision_semantic, out_dir)
    report["probe_macro_f1"] = probe["test_macro_f1"]
    report["llm_macro_f1"] = metrics.get("classify", {}).get("macro_f1")
    report["verdict"] = verdict(report, d.thresholds)
    manifest.set("diagnostics", report)
    np.savez(out_dir / "diagnostics_arrays.npz",
             image_relpath=np.asarray([s["image_relpath"] for s in tok_samples]), label=np.asarray(labels),
             visual_norm=proj.float().norm(dim=-1).mean(dim=1).numpy(),       # [M] mean token L2 norm per image
             text_norm=np.asarray(text_norms["text_per_prompt"]),              # [M] mean text-token norm per prompt
             **{f"cosine_{tower}": pooled_cosine_matrix(tokens) for tower, tokens in raw.items()},  # [M, M] each
             cosine_projected=pooled_cosine_matrix(proj),                      # [M, M]
             swap_sample_id=np.asarray([s["sample_id"] for s in diag]),
             **{f"swap_delta_{mode}": v for mode, v in swap_deltas.items()})  # [S] per mode
    manifest.add_artifact("diagnostics_arrays", out_dir / "diagnostics_arrays.npz", out_dir)
    metrics_rec = {"eval": metrics, "train": {k: result[k] for k in ("history", "optimizer_steps", "overflow_skips",
                                                                     "best_val_nll", "grad_scaler")},
                   "probe": {k: v for k, v in probe.items() if k not in PROBE_NOT_IN_METRICS}}
    if holdout is not None:  # Wave 6: four detectors locked on val normals, explanation checks, reading rules
        unseen, rows = run_unseen_eval(cfg, model, samples, preds, val_letters, probe, splits, holdout, image_root,
                                       device)
        for split in ("val", "test"):
            manifest.record_count(f"unseen_eval_{split}_images", len(splits[split]),
                                  sum(r["split"] == split for r in rows))
        (out_dir / "unseen_report.json").write_text(json.dumps(unseen, indent=2, ensure_ascii=False), encoding="utf-8")
        _write_jsonl(out_dir / "unseen_predictions.jsonl", rows)
        manifest.add_artifact("unseen_report", out_dir / "unseen_report.json", out_dir)
        manifest.add_artifact("unseen_predictions", out_dir / "unseen_predictions.jsonl", out_dir)
        metrics_rec["unseen"] = unseen_summary(unseen)
        log(f"unseen-defect escape test, unseen miss rates: {json.dumps(metrics_rec['unseen']['miss_unseen'])}")
    if stage1 is not None:
        metrics_rec["stage1"] = {k: v for k, v in stage1["record"].items() if k != "freeze_audit"}
    manifest.set("metrics", metrics_rec)
    summary = summarize_batch(preds, eval_samples, list(cfg.eval.keywords.location),
                              list(cfg.eval.keywords.morphology), SUMMARY_TOP_K)
    (out_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "batch_summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    manifest.add_artifact("batch_summary", out_dir / "batch_summary.json", out_dir)


def run_linear_probe(cfg: Cfg, splits, image_root: Path, out_dir: Path, device: str, manifest: RunManifest):
    """Probe-only run: frozen tower features -> ridge probe + kNN caption retrieval (no LLM)."""
    tower, n_visual, info = build_vision_tower(cfg, device)
    manifest.set("models", {"vision": info, "n_visual_tokens": n_visual})
    probe = probe_features(tower, cfg, splits, image_root, device, manifest, out_dir=out_dir)
    manifest.set("metrics", {"probe": {k: v for k, v in probe.items() if k not in PROBE_NOT_IN_METRICS}})
    manifest.set("diagnostics", {"probe_macro_f1": probe["test_macro_f1"]})


def run_native_lora(cfg: Cfg, model, processor, samples: dict, image_root: Path, out_dir: Path,
                    manifest: RunManifest, log) -> dict:
    """Wave 7: LoRA on the native VLM's language model, trained on the train split and selected on val.

    Writes ``train_steps.jsonl`` (per optimizer step) and ``lora.pt`` (the selected epoch's LoRA tensors, also
    saved whenever the tracked epoch improves), records per-epoch sample counts and the freeze audit, and returns
    the ``metrics.train`` record."""
    lora_cfg = cfg.native_vlm.lora
    meta = {"kind": "native_vlm_lora", "model_id": cfg.native_vlm.model_id, "lora": lora_cfg.to_dict(),
            "config_sha256": config_sha256(cfg)}
    steps_path = out_dir / "train_steps.jsonl"

    def save_best(epoch: int, val_nll: float) -> None:
        save_lora(model, out_dir / "lora.pt", {**meta, "epoch": epoch, "val_nll": val_nll})
        log(f"saved native LoRA checkpoint (epoch {epoch}, val_nll {val_nll:.4f})")

    result = train_native_vlm_lora(model, processor, samples["train"], samples["val"], image_root, cfg.prompt.system,
                                   cfg.train, lora_cfg, cfg.run.seed, log, step_log_path=steps_path,
                                   on_epoch_best=save_best)
    for epoch, seen in enumerate(result["samples_per_epoch"]):
        manifest.record_count(f"train_epoch{epoch}_samples", len(samples["train"]), seen)
    for epoch, seen in enumerate(result["val_samples_per_epoch"]):
        manifest.record_count(f"val_epoch{epoch}_samples", len(samples["val"]), seen)
    manifest.set("freeze_audit", result["freeze_audit"])
    if not steps_path.exists():
        _write_jsonl(steps_path, result["step_log"])
    manifest.add_artifact("train_steps", steps_path, out_dir)
    save_lora(model, out_dir / "lora.pt", meta)
    manifest.add_artifact("lora", out_dir / "lora.pt", out_dir)
    return {**{k: result[k] for k in ("history", "optimizer_steps", "overflow_skips", "best_val_nll", "grad_scaler")},
            "n_lora_modules": len(result["lora_modules"])}


def run_native(cfg: Cfg, splits, records, image_root: Path, out_dir: Path, device: str, manifest: RunManifest,
               log=print):
    """Native VLM on the same eval samples (same prompts, same letter scoring): zero-shot, or after Wave 7 LoRA
    fine-tuning when ``native_vlm.lora`` is set (train / val samples built exactly as in a stitch run)."""
    model, processor, info = load_native_vlm(cfg, device)
    manifest.set("models", {"native_vlm": info})
    lora = "lora" in cfg.native_vlm
    space = label_space(records)
    wanted = dict.fromkeys(SPLITS if lora else (cfg.eval.split,))
    samples = {s: build_task_samples(splits[s], list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt, space,
                                     cfg.split.seed) for s in wanted}
    metrics_rec = {}
    if lora:
        metrics_rec["train"] = run_native_lora(cfg, model, processor, samples, image_root, out_dir, manifest, log)
    eval_samples = samples[cfg.eval.split]
    scorer = NativeVLMScorer(model, processor, image_root, cfg.prompt.system, cfg.eval)
    metrics, preds = evaluate_samples(scorer, eval_samples, cfg.eval)
    for task, n in metrics["n_samples"].items():
        manifest.record_count(f"eval_{task}", sum(s["task"] == task for s in eval_samples), n)
    _write_jsonl(out_dir / "predictions.jsonl", preds)
    manifest.add_artifact("predictions", out_dir / "predictions.jsonl", out_dir)
    if lora and "classify" in cfg.data.tasks:
        write_val_classify_logprobs(scorer, samples["val"], out_dir, manifest)
    manifest.set("metrics", {"eval": metrics, **metrics_rec})


def run(cfg: Cfg, data_dir: str | Path, out_dir: str | Path, device: str, fetch: Fetch, git: dict,
        code_root: Path = REPO_ROOT, overlays: list[dict] = ()) -> dict:
    """Execute one config and write ``<out_dir>/run_manifest.json``. ``overlays`` are the records
    returned by ``load_config_with_overlays``; each one is also listed as a deviation."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    log_path = out_dir / "run_log.txt"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    manifest = RunManifest(cfg.run.name, cfg.run.kind, cfg.to_dict(), config_sha256(cfg), git)
    manifest.set("overlays", list(overlays))
    for ov in overlays:
        manifest.add_deviation(json.dumps({"overlay": ov["name"], "path": ov["path"], "set": ov["applied"],
                                           "skipped_sections": ov["skipped_sections"]}, ensure_ascii=False))
    if git.get("dirty"):
        manifest.add_deviation("code tree had uncommitted changes when this run started")
    if "eval" in cfg and cfg.eval.split != "test":
        manifest.add_deviation(f"evaluated on the {cfg.eval.split} split instead of test")
    if cfg.run.deviated_from is not None:
        original = load_config(code_root / cfg.run.deviated_from)
        manifest.add_deviation(json.dumps({"deviated_from": cfg.run.deviated_from,
                                           "config_diff": config_diff(original.to_dict(), cfg.to_dict())},
                                          ensure_ascii=False))
    try:
        set_seed(cfg.run.seed, deterministic="deterministic" in cfg.run and cfg.run.deterministic)
        records, data_manifest = prepare_dataset(cfg, data_dir, fetch)
        manifest.record_count("records", data_manifest["n_records"], len(records))
        splits, holdout = split_with_holdout(cfg, records)
        image_root = dataset_dir(cfg, data_dir)
        data_rec = {"dataset_dir": str(image_root), "data_manifest": data_manifest,
                    "split_sizes": {s: len(splits[s]) for s in SPLITS},
                    "split_labels": {s: sorted({r["label"] for r in splits[s]}) for s in SPLITS}}
        if holdout is not None:  # Wave 6: held-out list and per-split expected / actual counts
            data_rec["holdout"] = holdout
            for name, c in holdout["counts"].items():
                manifest.record_count(f"holdout_{name}", c["expected"], c["actual"])
        manifest.set("data", data_rec)
        log(f"[{cfg.run.name}] records={len(records)} split sizes={ {s: len(splits[s]) for s in SPLITS} }")
        if cfg.run.kind == "stitch":
            run_stitch(cfg, splits, records, image_root, out_dir, device, manifest, log, holdout)
        elif cfg.run.kind == "linear_probe":
            run_linear_probe(cfg, splits, image_root, out_dir, device, manifest)
        else:
            run_native(cfg, splits, records, image_root, out_dir, device, manifest, log)
        manifest.add_artifact("run_log", log_path, out_dir)
        manifest.finish("completed")
    except BaseException as exc:  # record the failure in the manifest, then re-raise (never swallowed)
        manifest.set("error", "".join(traceback.format_exception(exc))[-4000:])
        manifest.finish("failed")
        manifest.write(out_dir / "run_manifest.json")
        raise
    manifest.write(out_dir / "run_manifest.json")
    return manifest.data


def main(argv: list[str] | None = None) -> None:
    """CLI: one config (+ overlays) -> one run folder. Git provenance comes from the bundle manifest on
    Colab, from ``git`` otherwise."""
    ap = argparse.ArgumentParser(description="Run one experiment config.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--overlay", action="append", default=[], help="partial config merged onto --config (repeatable)")
    ap.add_argument("--data-dir", required=True, help="dataset cache root (shared across runs)")
    ap.add_argument("--out-dir", required=True, help="new directory for this run's outputs")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--bundle-manifest", default=None, help="bundle_manifest.json when running from a Colab bundle")
    ap.add_argument("--hf-cache-dir", default=None)
    ap.add_argument("--local-mirror", default=None, help="folder mirroring the HF dataset files (skips download)")
    args = ap.parse_args(argv)
    cfg, overlays = load_config_with_overlays(args.config, args.overlay)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    if args.bundle_manifest:
        bm = json.loads(Path(args.bundle_manifest).read_text(encoding="utf-8"))
        git = {"commit": bm["git_commit"], "dirty": bm["git_dirty"], "source": "bundle",
               "bundle_manifest_sha256": sha256_file(args.bundle_manifest)}
    else:
        git = git_info(REPO_ROOT)
    fetch = (local_mirror_fetcher(args.local_mirror) if args.local_mirror
             else hf_fetcher(cfg.data.hf_repo_id, cfg.data.hf_revision, args.hf_cache_dir))
    data = run(cfg, args.data_dir, args.out_dir, args.device, fetch, git, overlays=overlays)
    print(json.dumps({"run": data["run_name"], "status": data["status"],
                      "diagnostics_verdict": data["diagnostics"].get("verdict")}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
