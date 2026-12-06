"""Two-stage training, Stage 1: vision-side alignment of the projector without the LLM decoder.

Per image (one item per image record, not per task sample)::

    pixel_values -> frozen tower(s) -> projector (trainable) -> [B, N_vis, D_llm] -> mean over tokens -> v [B, D_llm]

Two objectives, weighted by ``align.stage1``:

- ``contrastive``: the caption target ``t`` is the mean of the frozen LLM input-embedding rows of the caption
  tokens [D_llm] (one table lookup, the decoder never runs). Symmetric InfoNCE on cosine similarity / a fixed
  temperature, so both vectors are L2-normalised. Images with identical captions (every normal image carries
  ``data.normal_caption``) are positives of each other: row i's target is uniform over the batch items whose
  caption equals its own, instead of treating a copy of its own caption as a negative.
- ``cls``: ``stage1_cls_head`` = Linear(D_llm, n_classes) on ``v``, cross-entropy against the category/defect
  label (86 classes on DS-MVTec). The head lives outside ``StitchedVLM``; Stage 2 may use it frozen as an
  anchor (``align.stage2.aux_cls_weight``) but it is never part of the model that is evaluated.

Guards (all raise): the LLM decoder raises if it is called during Stage 1; the trainable set stays exactly
``projector.*`` (plus the head, which is outside the model); the optimizer holds exactly projector + head;
frozen parts never receive ``.grad``; non-finite losses or weights stop the run; per-tensor SHA256 digests of
every frozen part are compared before and after Stage 1; every epoch must see every image exactly once.

Stage 2 is ``trainer.train_projector`` with ``Stage2Aux`` as its ``aux_loss``.
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.data.defect_dataset import collate_images
from src.engine.trainer import lr_lambda
from src.models.freeze_guard import (assert_no_frozen_grads, assert_optimizer_params, assert_trainable_exact,
                                     freeze_audit, frozen_digests)


class AlignTargets:
    """Frozen per-record targets: caption vector [D_llm], caption group id and class index.

    ``vectors`` [K, D_llm] float32 on the model device, one row per distinct caption string; ``group`` maps a
    record's ``sample_id`` to its caption's row (equal captions share a row, hence a group id); ``classes`` is
    the sorted label list (category/defect folder names).
    """

    def __init__(self, vectors: torch.Tensor, group: dict[str, int], classes: list[str]):
        self.vectors, self.group, self.classes = vectors, group, classes
        self.class_index = {label: i for i, label in enumerate(classes)}

    def lookup(self, records: list[dict], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(caption vectors [B, D], caption group ids [B], class indices [B]) for image records or task samples
        (task samples carry the image's ``record_id``)."""
        ids = [r["record_id"] if "record_id" in r else r["sample_id"] for r in records]
        groups = torch.tensor([self.group[i] for i in ids], device=self.vectors.device)
        labels = torch.tensor([self.class_index[r["label"]] for r in records], device=device)
        return self.vectors[groups].to(device), groups.to(device), labels


@torch.no_grad()
def caption_vectors(llm: nn.Module, tokenizer, captions: list[str]) -> torch.Tensor:
    """Mean of the frozen input-embedding rows of each caption's tokens: [K, D_llm] float32 (no decoder)."""
    table = llm.get_input_embeddings()
    out = []
    for text in captions:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"caption {text!r} encodes to zero tokens")
        out.append(table(torch.tensor(ids, device=table.weight.device)).float().mean(dim=0))  # [L, D] -> [D]
    return torch.stack(out)


def build_targets(llm: nn.Module, tokenizer, records: list[dict], label_records: list[dict]) -> AlignTargets:
    """Targets for ``records`` (the Stage 1 train and val images); classes come from ``label_records`` (all
    records: label metadata, like ``defect_dataset.label_space``, not a statistic of any split)."""
    captions = sorted({r["caption"] for r in records})
    group = {c: i for i, c in enumerate(captions)}
    vectors = caption_vectors(llm, tokenizer, captions)  # one vector per distinct caption [K, D]
    by_record = {r["sample_id"]: group[r["caption"]] for r in records}
    if len(by_record) != len(records):
        raise ValueError("duplicate sample_id among the Stage 1 records")
    return AlignTargets(vectors, by_record, sorted({r["label"] for r in label_records}))


def info_nce(v: torch.Tensor, t: torch.Tensor, groups: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE with soft multi-positive targets.

    v, t [B, D]; groups [B] (equal id = same caption = positive pair). logits_ij = cos(v_i, t_j) / temperature.
    Image -> text: row i's target is uniform over {j : groups_j == groups_i}; text -> image likewise on the
    transposed logits (the positive mask is symmetric). With all-distinct groups this is CLIP's loss.
    """
    logits = F.normalize(v, dim=-1) @ F.normalize(t, dim=-1).T / temperature  # [B, B]
    pos = (groups[:, None] == groups[None, :]).float()                         # [B, B], diagonal is 1
    target = pos / pos.sum(dim=1, keepdim=True)
    i2t = -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    t2i = -(target * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
    return 0.5 * (i2t + t2i)


def mean_cross_image_cosine(v: torch.Tensor) -> torch.Tensor:
    """Mean off-diagonal cosine of the rows of v [M, D] (differentiable); 0 when M < 2 (no pair exists)."""
    m = v.shape[0]
    if m < 2:
        return v.sum() * 0.0
    x = F.normalize(v, dim=-1)
    sim = x @ x.T
    return (sim.sum() - sim.diagonal().sum()) / (m * (m - 1))


def pooled_visual(model, batch: dict) -> torch.Tensor:
    """Projected visual tokens mean-pooled over the token axis: [B, N_vis, D_llm] -> [B, D_llm] float32."""
    return model.visual_embeds(batch["pixel_values"], None, batch.get("pixel_values_semantic")).float().mean(dim=1)


@contextlib.contextmanager
def decoder_forbidden(llm: nn.Module):
    """Any forward call of the LLM decoder raises while the context is active (Stage 1 never runs it)."""

    def refuse(module, args, kwargs):
        raise RuntimeError("the LLM decoder ran during Stage 1 alignment")

    handle = llm.get_decoder().register_forward_pre_hook(refuse, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def stage1_loss(model, head: nn.Module, batch: dict, targets: AlignTargets, s1) -> tuple[torch.Tensor, dict]:
    """Weighted Stage 1 loss of one image batch and its parts (floats) incl. the number of correct class guesses."""
    v = pooled_visual(model, batch)                                   # [B, D_llm]
    t, groups, labels = targets.lookup(batch["samples"], model.device)
    contrastive = info_nce(v, t, groups, s1.temperature) if s1.contrastive_weight > 0 else v.sum() * 0.0
    logits = head(v)                                                  # [B, n_classes]
    cls = F.cross_entropy(logits, labels)
    loss = s1.contrastive_weight * contrastive + s1.cls_weight * cls
    correct = int((logits.argmax(dim=1) == labels).sum())
    return loss, {"contrastive": float(contrastive), "cls": float(cls), "correct": correct, "v": v.detach()}


@torch.no_grad()
def evaluate_stage1(model, head: nn.Module, loader: DataLoader, targets: AlignTargets, s1) -> dict:
    """Sample-weighted mean losses, class accuracy and the cross-image cosine of all pooled vectors."""
    totals, n, correct, pooled = {"align_loss": 0.0, "contrastive": 0.0, "cls": 0.0}, 0, 0, []
    for batch in loader:
        loss, parts = stage1_loss(model, head, batch, targets, s1)
        b = len(batch["samples"])
        totals["align_loss"] += float(loss) * b
        totals["contrastive"] += parts["contrastive"] * b
        totals["cls"] += parts["cls"] * b
        correct += parts["correct"]
        n += b
        pooled.append(parts["v"].cpu())
    return {**{k: v / n for k, v in totals.items()}, "cls_acc": correct / n, "n_samples": n,
            "cross_image_cosine": float(mean_cross_image_cosine(torch.cat(pooled).double()))}


def train_stage1(model, head: nn.Module, train_ds, val_ds, targets: AlignTargets, s1, seed: int, log=print,
                 step_log_path: str | Path | None = None) -> dict:
    """Train ``model.projector`` and ``head`` in place on image records. Returns history, step log, counts and
    the Stage 1 freeze audit. ``select_by=val_loss`` restores projector + head of the epoch with the lowest
    validation ``align_loss``."""
    assert_trainable_exact(model, "projector.")
    frozen = model.frozen_parts()
    digests_before = frozen_digests(frozen)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=s1.batch_size, shuffle=True, generator=gen,
                              collate_fn=collate_images)
    val_loader = DataLoader(val_ds, batch_size=s1.batch_size, shuffle=False, collate_fn=collate_images)
    trainable = nn.ModuleList([model.projector, head])  # container for the optimizer check only
    opt = torch.optim.AdamW(trainable.parameters(), lr=s1.lr, weight_decay=s1.weight_decay)
    assert_optimizer_params(opt, trainable)
    total_steps = len(train_loader) * s1.epochs
    warmup = int(s1.warmup_ratio * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(lr_lambda, total=total_steps, warmup=warmup, scheduler=s1.scheduler))

    history, step_log, step = [], [], 0
    best_val, best_state, samples_per_epoch, val_samples_per_epoch = math.inf, None, [], []
    with decoder_forbidden(model.llm):
        for epoch in range(s1.epochs):
            model.train()  # projector only; the frozen parts stay in eval mode
            head.train()
            seen, correct, loss_sum = 0, 0, 0.0
            for batch in train_loader:
                loss, parts = stage1_loss(model, head, batch, targets, s1)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite Stage 1 loss {float(loss)} at epoch {epoch} step {step}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                assert_trainable_exact(model, "projector.")
                for part_name, part in frozen.items():
                    assert_no_frozen_grads(part, part_name)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable.parameters(), s1.grad_clip))
                lr_used = sched.get_last_lr()[0]
                opt.step()
                sched.step()
                bad = [n for n, p in trainable.named_parameters() if not torch.isfinite(p).all()]
                if bad:
                    raise FloatingPointError(f"non-finite Stage 1 weights {bad} after step {step}")
                b = len(batch["samples"])
                seen += b
                correct += parts["correct"]
                loss_sum += float(loss) * b
                step += 1
                rec = {"step": step, "epoch": epoch, "align_loss": float(loss), "contrastive": parts["contrastive"],
                       "cls": parts["cls"], "cls_acc": parts["correct"] / b, "lr": lr_used, "grad_norm": grad_norm}
                step_log.append(rec)
                if step_log_path is not None:
                    with open(step_log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if step % s1.log_every == 0:
                    log(f"stage1 epoch {epoch} step {step}/{total_steps} align {float(loss):.4f} lr {lr_used:.2e}")
            if seen != len(train_ds):
                raise AssertionError(f"Stage 1 epoch {epoch} saw {seen} images, dataset has {len(train_ds)}")
            samples_per_epoch.append(seen)
            model.eval()
            head.eval()
            val = evaluate_stage1(model, head, val_loader, targets, s1)
            if val["n_samples"] != len(val_ds):
                raise AssertionError(f"Stage 1 validation saw {val['n_samples']} images, dataset has {len(val_ds)}")
            val_samples_per_epoch.append(val["n_samples"])
            if not math.isfinite(val["align_loss"]):
                raise FloatingPointError(f"non-finite Stage 1 validation loss after epoch {epoch}")
            history.append({"epoch": epoch, "train_align_loss": loss_sum / seen, "train_cls_acc": correct / seen,
                            "val_align_loss": val["align_loss"], "val_contrastive": val["contrastive"],
                            "val_cls": val["cls"], "val_cls_acc": val["cls_acc"],
                            "val_cross_image_cosine": val["cross_image_cosine"], "optimizer_steps": step})
            log(f"stage1 epoch {epoch} done: train {loss_sum / seen:.4f} val {val['align_loss']:.4f} "
                f"val cls_acc {val['cls_acc']:.3f} val cross-image cos {val['cross_image_cosine']:.3f}")
            if s1.select_by == "val_loss" and val["align_loss"] < best_val:
                best_val = val["align_loss"]
                best_state = (copy.deepcopy(model.projector.state_dict()), copy.deepcopy(head.state_dict()))
    if s1.select_by == "val_loss":
        model.projector.load_state_dict(best_state[0])
        head.load_state_dict(best_state[1])
    audit = freeze_audit(digests_before, frozen_digests(model.frozen_parts()))  # raises on any changed tensor
    return {"history": history, "step_log": step_log, "optimizer_steps": step,
            "samples_per_epoch": samples_per_epoch, "val_samples_per_epoch": val_samples_per_epoch,
            "best_val_align_loss": best_val if best_state is not None else None, "freeze_audit": audit}


class Stage2Aux:
    """Anti-collapse terms added to Stage 2's LM loss, computed on the distinct images of a micro-batch.

    Several task samples of one image (caption, classify, MCQs) can share a micro-batch; each image counts once
    (first occurrence by ``record_id``). Terms (weights from ``align.stage2``, 0 = off):
    ``aux_contrastive_weight`` x the Stage 1 InfoNCE, ``aux_cosine_weight`` x the mean cross-image cosine of the
    pooled projections, ``aux_cls_weight`` x the cross-entropy of the frozen Stage 1 head. The head's weights
    never change (no grad, not in the optimizer); gradients only pass through it to the projector.
    """

    def __init__(self, targets: AlignTargets, head: nn.Module, s2, temperature: float):
        self.targets, self.head, self.s2, self.temperature = targets, head, s2, temperature
        head.requires_grad_(False)
        head.eval()

    def __call__(self, model, batch: dict) -> tuple[torch.Tensor, dict]:
        first: dict[str, int] = {}
        for i, s in enumerate(batch["samples"]):
            first.setdefault(s["record_id"], i)
        idx = torch.tensor(list(first.values()))
        sub = {"pixel_values": batch["pixel_values"][idx], "samples": [batch["samples"][i] for i in idx.tolist()]}
        if "pixel_values_semantic" in batch:
            sub["pixel_values_semantic"] = batch["pixel_values_semantic"][idx]
        v = pooled_visual(model, sub)                                                 # [M, D_llm], M distinct
        t, groups, labels = self.targets.lookup(sub["samples"], model.device)
        zero = v.sum() * 0.0
        parts = {
            "contrastive": info_nce(v, t, groups, self.temperature) if self.s2.aux_contrastive_weight > 0 else zero,
            "cosine": mean_cross_image_cosine(v) if self.s2.aux_cosine_weight > 0 else zero,
            "cls": F.cross_entropy(self.head(v), labels) if self.s2.aux_cls_weight > 0 else zero,
        }
        loss = (self.s2.aux_contrastive_weight * parts["contrastive"] + self.s2.aux_cosine_weight * parts["cosine"]
                + self.s2.aux_cls_weight * parts["cls"])
        return loss, {**{k: float(x) for k, x in parts.items()}, "n_images": len(first)}
