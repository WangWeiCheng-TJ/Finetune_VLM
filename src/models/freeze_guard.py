"""Freeze guard for both frozen ends (vision encoder and LLM).

- ``freeze`` turns off gradients and puts the module in eval mode (dropout off).
- ``assert_trainable_exact`` checks that the parameters requiring grad are exactly the projector's.
- ``tensor_fingerprints`` hashes every parameter and buffer (dtype, shape, bytes) with SHA256; the
  trainer compares the per-tensor digests taken before and after training and raises naming the
  tensors that changed. ``fingerprint`` folds them into one digest for ``run_manifest.json``.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn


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


def assert_trainable_exact(model: nn.Module, prefix: str) -> list[str]:
    """Every trainable parameter must start with ``prefix`` and every ``prefix`` parameter must train."""
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    outside = [n for n in trainable if not n.startswith(prefix)]
    if outside:
        raise AssertionError(f"parameters outside '{prefix}' require grad: {outside[:5]}")
    frozen_inside = [n for n, p in model.named_parameters() if n.startswith(prefix) and not p.requires_grad]
    if frozen_inside:
        raise AssertionError(f"projector parameters do not require grad: {frozen_inside[:5]}")
    if not trainable:
        raise AssertionError("no trainable parameters")
    return trainable


def assert_optimizer_params(optimizer: torch.optim.Optimizer, allowed: nn.Module) -> None:
    """The optimizer holds exactly the parameters of ``allowed`` (by identity): none outside, none missing."""
    allowed_ids = {id(p) for p in allowed.parameters()}
    opt_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    stray = [i for i in opt_ids if i not in allowed_ids]
    if stray:
        raise AssertionError(f"optimizer holds {len(stray)} parameter(s) outside the projector")
    if set(opt_ids) != allowed_ids:
        raise AssertionError("optimizer does not hold every projector parameter")


def assert_no_frozen_grads(module: nn.Module, name: str) -> None:
    """No parameter of a frozen module may hold a ``.grad`` after backward."""
    with_grad = [n for n, p in module.named_parameters() if p.grad is not None]
    if with_grad:
        raise AssertionError(f"{name} accumulated gradients in {with_grad[:3]}")


@torch.no_grad()
def tensor_fingerprints(module: nn.Module) -> dict[str, str]:
    """name -> SHA256(dtype, shape, raw bytes) for every parameter and buffer (copied to CPU one at a time).

    Bit-exact: a single flipped bit in any element changes that tensor's digest.
    """
    tensors = dict(module.named_parameters())
    tensors.update(dict(module.named_buffers()))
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
