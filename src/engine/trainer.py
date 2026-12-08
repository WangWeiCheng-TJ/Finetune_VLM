"""Projector training loop (projector + LLM-LoRA matrices when ``llm.lora`` is configured).

Guards (all raise, none are logged-and-continued):
- the trainable set must be exactly ``projector.*``, checked before training and again at every
  optimizer step (a layer unfrozen mid-run stops the run at that step);
- the optimizer may only hold projector parameters; frozen modules must never receive ``.grad``;
- a non-finite (unscaled) loss stops the run at that step;
- projector weights must stay finite after every optimizer step;
- fp16 uses dynamic loss scaling (``GradScaler``, settings from ``make_grad_scaler``): an overflowing *scaled*
  gradient makes the scaler skip that step by design; skips are counted and the run stops once
  ``train.max_overflow_skips`` is exceeded. Every step record carries the ``loss_scale`` it ran at (null without
  a scaler), so the scale schedule and the LR-schedule shift on skipped steps (audit F5) are visible in the log;
- per-tensor SHA256 digests of every frozen part (``model.frozen_parts()``: the DINOv2 tower, the
  SigLIP / CLIP tower of a dual-encoder model, the LLM) are taken before and after training and must
  be identical; a mismatch names the part and the tensors that changed.

``aux_loss`` (two-stage runs, ``stage1_align.Stage2Aux``) adds a per-micro-batch term to the LM loss; the
logged ``loss``, the epoch means and model selection stay on the LM answer NLL alone.

LLM-LoRA runs (``model.has_lora``) train two AdamW parameter groups under the same warmup / decay schedule:
the projector at ``train.lr`` and the ``lora_A`` / ``lora_B`` matrices at ``lora_lr`` (``llm.lora.lr``). Every
guard above then admits exactly projector + LoRA; the freeze audit still covers every base LLM weight. Gradient
clipping, the finiteness check and ``select_by=val_loss`` cover both groups. Their pre-clip norms are logged
separately (``grad_norm_projector`` / ``grad_norm_lora``, audit P7): one global clip scales both groups by the same
factor, so the log shows which group dominates the clipped norm.
"""
from __future__ import annotations

import copy
import json
import math
import os
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import FP16_SCALER_DEFAULT
from src.data.defect_dataset import collate
from src.models.freeze_guard import (assert_no_frozen_grads, assert_optimizer_params, assert_trainable_exact,
                                     freeze_audit, frozen_digests)
from src.models.lora import load_lora_state, lora_state_dict
from src.utils.manifest import sha256_file


def lr_lambda(step: int, total: int, warmup: int, scheduler: str) -> float:
    """LR multiplier: linear warmup over ``warmup`` steps, then constant or cosine decay to 0 at ``total``."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    if scheduler == "constant":
        return 1.0
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def grad_scaler_settings(train_cfg) -> dict | None:
    """Resolved GradScaler settings: None unless ``train.precision`` is fp16; then ``train.fp16_scaler`` if the config
    has it, else ``FP16_SCALER_DEFAULT``. ``source`` says which, so a run's metrics show where the scale came from."""
    if train_cfg.precision != "fp16":
        return None
    if "fp16_scaler" in train_cfg:
        s = train_cfg.fp16_scaler
        return {"init_scale": float(s.init_scale), "growth_interval": int(s.growth_interval),
                "source": "train.fp16_scaler"}
    return {**FP16_SCALER_DEFAULT, "source": "default"}


def make_grad_scaler(device_type: str, train_cfg) -> tuple[torch.amp.GradScaler, dict | None]:
    """``(scaler, settings)``; a disabled scaler (a no-op) under bf16 / fp32, where ``settings`` is None."""
    settings = grad_scaler_settings(train_cfg)
    if settings is None:
        return torch.amp.GradScaler(device_type, enabled=False), None
    return torch.amp.GradScaler(device_type, init_scale=settings["init_scale"],
                                growth_interval=settings["growth_interval"], enabled=True), settings


def group_grad_norms(opt: torch.optim.Optimizer) -> list[float | None]:
    """Pre-clip L2 norm of the (already unscaled) gradients of each parameter group; None where non-finite."""
    norms = []
    for group in opt.param_groups:
        grads = [p.grad.detach().float() for p in group["params"] if p.grad is not None]
        if not grads:
            norms.append(0.0)
            continue
        norm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads])))
        norms.append(norm if math.isfinite(norm) else None)
    return norms


@torch.no_grad()
def mean_answer_nll(model, loader: DataLoader) -> tuple[float, int]:
    """Token-weighted mean NLL over a loader and the number of samples seen."""
    total, tokens, n = 0.0, 0, 0
    for batch in loader:
        sums, counts = model.answer_nll(batch)
        total += float(sums.sum())
        tokens += int(counts.sum())
        n += len(batch["samples"])
    return total / tokens, n


def train_projector(model, train_ds, val_ds, train_cfg, pad_token_id: int, seed: int, log=print,
                    step_log_path: str | Path | None = None, on_epoch_best=None, aux_loss=None,
                    lora_lr: float | None = None) -> dict:
    """Train ``model.projector`` in place. Returns history, per-step log, sample counts and the freeze audit.

    One optimizer step = ``train.grad_accum`` micro-batches (the last step of an epoch may use fewer).
    Model selection: ``select_by=val_loss`` restores the projector state of the epoch with the lowest
    validation answer NLL; ``last`` keeps the final state. Test data never enters this function.
    When ``step_log_path`` is set, each optimizer step is streamed and flushed to disk; ``on_epoch_best``
    (if provided) is called with ``(epoch, val_nll, model.projector)`` whenever the tracked checkpoint updates.
    ``aux_loss(model, batch) -> (loss, parts)`` is added to every micro-batch's LM loss before backward.
    ``lora_lr`` is required exactly when the model carries LoRA matrices; their state is restored and checked
    together with the projector's.
    """
    precision = train_cfg.precision
    # including_emulation=False: a T4 "supports" bf16 only through slow emulation, which must not pass
    if precision == "bf16" and model.device.type == "cuda" and not torch.cuda.is_bf16_supported(
            including_emulation=False):
        raise RuntimeError("train.precision=bf16 but this GPU has no native bf16 (e.g. T4); use fp16")
    lora = model.has_lora
    if lora and lora_lr is None:
        raise ValueError("the model has LoRA modules: lora_lr (llm.lora.lr) is required")
    if not lora and lora_lr is not None:
        raise ValueError(f"lora_lr={lora_lr} given but the model has no LoRA modules")
    assert_trainable_exact(model, "projector.", lora=lora)
    frozen = model.frozen_parts()  # {"vision", ["vision_semantic"], "llm"}
    digests_before = frozen_digests(frozen)  # LoRA matrices excluded, every base weight included
    lora_params = model.lora_parameters() if lora else []

    gen = torch.Generator().manual_seed(seed)
    col = partial(collate, pad_token_id=pad_token_id, padding_side="right")
    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True, generator=gen, collate_fn=col)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=col)

    groups = [{"params": list(model.projector.parameters()), "lr": train_cfg.lr}]
    if lora:
        groups.append({"params": lora_params, "lr": lora_lr})
    opt = torch.optim.AdamW(groups, weight_decay=train_cfg.weight_decay)
    assert_optimizer_params(opt, model.projector, lora_params)
    trainable = list(model.projector.parameters()) + lora_params
    steps_per_epoch = math.ceil(len(train_loader) / train_cfg.grad_accum)
    total_steps = steps_per_epoch * train_cfg.epochs
    warmup = int(train_cfg.warmup_ratio * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(lr_lambda, total=total_steps, warmup=warmup, scheduler=train_cfg.scheduler))
    scaler, scaler_settings = make_grad_scaler(model.device.type, train_cfg)

    history, step_log, best_val, best_state, overflow_skips, step = [], [], math.inf, None, 0, 0
    samples_per_epoch, val_samples_per_epoch = [], []
    for epoch in range(train_cfg.epochs):
        model.train()  # projector only; StitchedVLM.train keeps both frozen ends in eval mode
        seen, micro, running, window, aux_running, aux_window = 0, 0, 0.0, [], 0.0, []
        opt.zero_grad(set_to_none=True)
        for batch in train_loader:
            loss = model.loss(batch)  # token-mean answer NLL of this micro-batch, fp32
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {float(loss)} at epoch {epoch} step {step}")
            total = loss
            if aux_loss is not None:
                aux, _ = aux_loss(model, batch)
                if not torch.isfinite(aux):
                    raise FloatingPointError(f"non-finite auxiliary loss {float(aux)} at epoch {epoch} step {step}")
                total = loss + aux
                aux_running += float(aux)
                aux_window.append(float(aux))
            scaler.scale(total / train_cfg.grad_accum).backward()
            seen += len(batch["samples"])
            micro += 1
            running += float(loss)
            window.append(float(loss))
            last = seen == len(train_ds)
            if micro % train_cfg.grad_accum == 0 or last:
                assert_trainable_exact(model, "projector.", lora=lora)
                for part_name, part in frozen.items():
                    assert_no_frozen_grads(part, part_name, allow_lora=lora and part_name == "llm")
                scaler.unscale_(opt)
                group_norms = group_grad_norms(opt) if lora else None  # [projector, LoRA], before clipping
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, train_cfg.grad_clip))
                scale_before = scaler.get_scale() if scaler.is_enabled() else None
                lrs_used = sched.get_last_lr()  # one per parameter group: [projector] or [projector, LoRA]
                lr_used = lrs_used[0]
                scaler.step(opt)
                scaler.update()
                skipped = scaler.is_enabled() and scaler.get_scale() < scale_before
                if skipped:
                    overflow_skips += 1  # the scaler skipped this step and lowered the scale
                    if overflow_skips > train_cfg.max_overflow_skips:
                        raise FloatingPointError(f"{overflow_skips} fp16 overflow skips > train.max_overflow_skips")
                else:
                    sched.step()
                opt.zero_grad(set_to_none=True)
                bad = [n for n, p in model.projector.named_parameters() if not torch.isfinite(p).all()]
                if bad:
                    raise FloatingPointError(f"non-finite projector weights {bad} after step {step}")
                bad = [n for n, p in model.llm.named_parameters() if lora and p.requires_grad
                       and not torch.isfinite(p).all()]
                if bad:
                    raise FloatingPointError(f"non-finite LoRA weights {bad} after step {step}")
                step += 1
                step_rec = {"step": step, "epoch": epoch, "loss": sum(window) / len(window), "lr": lr_used,
                            "grad_norm": grad_norm if math.isfinite(grad_norm) else None,  # inf on fp16 overflow
                            "skipped": bool(skipped), "loss_scale": scale_before}  # null under bf16 / fp32
                if aux_loss is not None:
                    step_rec["aux_loss"] = sum(aux_window) / len(aux_window)
                if lora:
                    step_rec["lora_lr"] = lrs_used[1]
                    step_rec["grad_norm_projector"], step_rec["grad_norm_lora"] = group_norms
                step_log.append(step_rec)
                if step_log_path is not None:
                    with open(step_log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(step_rec, ensure_ascii=False) + "\n")
                        fh.flush()
                window, aux_window = [], []
                if step % train_cfg.log_every == 0:
                    log(f"epoch {epoch} step {step}/{total_steps} loss {running / micro:.4f} lr {lr_used:.2e}")
        if seen != len(train_ds):
            raise AssertionError(f"epoch {epoch} saw {seen} samples, dataset has {len(train_ds)}")
        samples_per_epoch.append(seen)
        model.eval()
        val_nll, val_seen = mean_answer_nll(model, val_loader)
        if val_seen != len(val_ds):
            raise AssertionError(f"validation saw {val_seen} samples, dataset has {len(val_ds)}")
        val_samples_per_epoch.append(val_seen)
        if not math.isfinite(val_nll):
            raise FloatingPointError(f"non-finite validation NLL {val_nll} after epoch {epoch}")
        history.append({"epoch": epoch, "train_loss_mean": running / max(1, micro), "val_nll": val_nll,
                        "optimizer_steps": step})
        if aux_loss is not None:
            history[-1]["train_aux_loss_mean"] = aux_running / max(1, micro)
        log(f"epoch {epoch} done: train {running / max(1, micro):.4f} val {val_nll:.4f}")
        if train_cfg.select_by == "val_loss" and val_nll < best_val:
            best_val = val_nll
            best_state = (copy.deepcopy(model.projector.state_dict()), lora_state_dict(model.llm) if lora else None)
            if on_epoch_best is not None:
                on_epoch_best(epoch, val_nll, model.projector)
        elif train_cfg.select_by == "last" and on_epoch_best is not None:
            on_epoch_best(epoch, val_nll, model.projector)
    if train_cfg.select_by == "val_loss":
        model.projector.load_state_dict(best_state[0])
        if lora:
            load_lora_state(model.llm, best_state[1])
    audit = freeze_audit(digests_before, frozen_digests(model.frozen_parts()))  # raises on any changed tensor
    return {"history": history, "step_log": step_log, "optimizer_steps": step, "overflow_skips": overflow_skips,
            "samples_per_epoch": samples_per_epoch, "val_samples_per_epoch": val_samples_per_epoch,
            "best_val_nll": best_val if best_state is not None else None, "freeze_audit": audit,
            "grad_scaler": scaler_settings}


def save_projector(projector, path, meta: dict) -> str:
    """Save only the projector (a few MB) atomically with its construction metadata; returns the file SHA256."""
    path = Path(path)
    state = {k: v.detach().cpu() for k, v in projector.state_dict().items()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": state, "meta": meta}, tmp)
    os.replace(tmp, path)
    return sha256_file(path)


def load_projector(projector, path, expected_sha256: str) -> dict:
    """Load a projector checkpoint after checking its SHA256 (``weights_only`` unpickling)."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"projector checkpoint SHA256 {actual} != expected {expected_sha256}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    projector.load_state_dict(blob["state_dict"])
    return blob["meta"]
