"""Freeze guard for every frozen part: the vision encoder(s) and the LLM.

- ``freeze`` turns off gradients and puts the module in eval mode (dropout off).
- ``assert_trainable_exact`` checks that the parameters requiring grad are exactly the projector's.
- ``tensor_fingerprints`` hashes every parameter and buffer (dtype, shape, bytes) with SHA256; the
  trainer compares the per-tensor digests taken before and after training and raises naming the
  tensors that changed. ``fingerprint`` folds them into one digest for ``run_manifest.json``.
- ``frozen_digests`` / ``freeze_audit`` do this for a named set of frozen parts at once: ``vision`` and
  ``llm`` for a single-encoder model, plus ``vision_semantic`` (the SigLIP / CLIP tower) for a dual one.

LLM-LoRA runs (``llm.lora``): the ``lora_A`` / ``lora_B`` matrices inside the LLM are the only trainable tensors
outside ``projector.*``. ``assert_trainable_exact(..., lora=True)`` admits them (and requires that they train),
``frozen_digests`` leaves them out while still hashing every base LLM weight and every vision tower weight,
and ``assert_no_frozen_grads(..., allow_lora=True)`` lets them hold ``.grad``.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from src.models.lora import is_lora_param


def freeze(module: nn.Module) -> nn.Module:
    """requires_grad=False on every parameter and eval mode (dropout off)."""
    for p in module.parameters():
        p.requires_grad_(False)
    module.eval()
    return module


def assert_frozen(module: nn.Module, name: str) -> None:
    """No parameter of ``module`` may require grad."""
    live = [n for n, p in module.named_parameters() if p.requires_grad]
    if live:
        raise AssertionError(f"{name} has {len(live)} parameter(s) with requires_grad=True, e.g. {live[:3]}")


def assert_trainable_exact(model: nn.Module, prefix: str, lora: bool = False) -> list[str]:
    """Every trainable parameter must start with ``prefix`` and every ``prefix`` parameter must train.

    ``lora=True`` also admits the ``*.lora_A`` / ``*.lora_B`` parameters, and then every one of them must train
    and at least one must exist. With ``lora=False`` a LoRA parameter that requires grad is rejected like any
    other parameter outside ``prefix`` (Stage 1 of a two-stage LoRA run).
    """
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    outside = [n for n in trainable if not n.startswith(prefix) and not (lora and is_lora_param(n))]
    if outside:
        allowed = f"'{prefix}'" + (" and the LoRA matrices" if lora else "")
        raise AssertionError(f"parameters outside {allowed} require grad: {outside[:5]}")
    frozen_inside = [n for n, p in model.named_parameters() if n.startswith(prefix) and not p.requires_grad]
    if frozen_inside:
        raise AssertionError(f"projector parameters do not require grad: {frozen_inside[:5]}")
    if lora:
        lora_names = [n for n, _ in model.named_parameters() if is_lora_param(n)]
        if not lora_names:
            raise AssertionError("lora=True but the model has no LoRA parameters")
        frozen_lora = [n for n, p in model.named_parameters() if is_lora_param(n) and not p.requires_grad]
        if frozen_lora:
            raise AssertionError(f"LoRA parameters do not require grad: {frozen_lora[:5]}")
    if not trainable:
        raise AssertionError("no trainable parameters")
    return trainable


def assert_optimizer_params(optimizer: torch.optim.Optimizer, allowed: nn.Module, extra=()) -> None:
    """The optimizer holds exactly the parameters of ``allowed`` plus ``extra`` (by identity; ``extra`` is the
    list of LoRA parameters in an LLM-LoRA run): none outside, none missing."""
    allowed_ids = {id(p) for p in allowed.parameters()} | {id(p) for p in extra}
    opt_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    stray = [i for i in opt_ids if i not in allowed_ids]
    if stray:
        raise AssertionError(f"optimizer holds {len(stray)} parameter(s) outside the projector")
    if set(opt_ids) != allowed_ids:
        raise AssertionError("optimizer does not hold every projector parameter")


def assert_no_frozen_grads(module: nn.Module, name: str, allow_lora: bool = False) -> None:
    """No parameter of a frozen module may hold a ``.grad`` after backward (``allow_lora``: except LoRA matrices)."""
    with_grad = [n for n, p in module.named_parameters()
                 if p.grad is not None and not (allow_lora and is_lora_param(n))]
    if with_grad:
        raise AssertionError(f"{name} accumulated gradients in {with_grad[:3]}")


@torch.no_grad()
def tensor_fingerprints(module: nn.Module, exclude_lora: bool = False) -> dict[str, str]:
    """name -> SHA256(dtype, shape, raw bytes) for every parameter and buffer (copied to CPU one at a time).

    Bit-exact: a single flipped bit in any element changes that tensor's digest. ``exclude_lora`` leaves out
    the trainable ``lora_A`` / ``lora_B`` matrices and nothing else.
    """
    tensors = dict(module.named_parameters())
    tensors.update(dict(module.named_buffers()))
    if exclude_lora:
        tensors = {n: t for n, t in tensors.items() if not is_lora_param(n)}
    out = {}
    for name in sorted(tensors):
        t = tensors[name].detach()
        h = hashlib.sha256()
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.contiguous().reshape(-1).cpu().view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        out[name] = h.hexdigest()
    return out


def fingerprint(module: nn.Module, per_tensor: dict[str, str] | None = None) -> str:
    """One SHA256 over the sorted (name, tensor digest) pairs of ``tensor_fingerprints``."""
    per_tensor = tensor_fingerprints(module) if per_tensor is None else per_tensor
    h = hashlib.sha256()
    for name in sorted(per_tensor):
        h.update(name.encode())
        h.update(per_tensor[name].encode())
    return h.hexdigest()


def changed_tensors(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Names whose digest differs, plus tensors that appeared or disappeared."""
    return sorted(n for n in set(before) | set(after) if before.get(n) != after.get(n))


def assert_unchanged(before: dict[str, str], after: dict[str, str], name: str) -> None:
    changed = changed_tensors(before, after)
    if changed:
        raise AssertionError(f"{name} weights changed during training in {len(changed)} tensor(s): {changed[:5]}")


def frozen_digests(parts: dict[str, nn.Module]) -> dict[str, dict[str, str]]:
    """Per-tensor SHA256 digests of every frozen part: part name -> ``tensor_fingerprints(part)``.

    LoRA matrices injected into the LLM are trainable and left out; every other tensor (all base LLM weights,
    every vision tower weight and buffer) is hashed."""
    return {name: tensor_fingerprints(module, exclude_lora=True) for name, module in parts.items()}


def freeze_audit(before: dict[str, dict[str, str]], after: dict[str, dict[str, str]]) -> dict:
    """Compare two ``frozen_digests`` snapshots part by part (in order) and return the manifest record.

    Raises on the first part with any changed, added or removed tensor (naming the tensors), and when the
    two snapshots do not cover the same parts. The record holds, per part, one folded digest before and
    after (``<part>_sha256_before`` / ``_after``) and the tensor count (``n_<part>_tensors``).
    """
    if list(before) != list(after):
        raise AssertionError(f"frozen parts differ between snapshots: {list(before)} vs {list(after)}")
    for name in before:
        assert_unchanged(before[name], after[name], name)
    record: dict = {"parts": list(before)}
    for name in before:
        record[f"{name}_sha256_before"] = fingerprint(None, before[name])
        record[f"{name}_sha256_after"] = fingerprint(None, after[name])
        record[f"n_{name}_tensors"] = len(after[name])
    record["passed"] = True
    return record
