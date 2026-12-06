"""Plain-PyTorch LoRA for the frozen LLM (no ``peft`` dependency).

``LoRALinear`` wraps one frozen ``nn.Linear`` (e.g. ``q_proj``) and adds a low-rank branch::

    y = base(x) + (alpha / rank) * (dropout(x) @ lora_A^T @ lora_B^T)        lora_A [r, in], lora_B [out, r]

``lora_A`` is Kaiming-uniform, ``lora_B`` starts at zero, so at step 0 the branch adds exactly 0 and the wrapped
LLM gives bit-identical outputs. Both LoRA matrices are float32 and the branch runs in float32; its result is cast
to the dtype of ``base(x)`` (fp16 / bf16 LLMs, or the compute dtype of a 4-bit layer) before the sum.

Parameter names end in ``.lora_A`` / ``.lora_B`` (``is_lora_param``); the base weights keep their tensors and
move one level down (``q_proj.weight`` -> ``q_proj.base.weight``), still frozen and still in the freeze audit.
``save_lora`` / ``load_lora`` store only the LoRA tensors (a few MB) with an SHA256 check, like the projector.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from torch import nn

from src.utils.manifest import sha256_file

LORA_SUFFIXES = (".lora_A", ".lora_B")


def is_lora_param(name: str) -> bool:
    """True for the trainable LoRA matrices (``...q_proj.lora_A`` / ``...q_proj.lora_B``)."""
    return name.endswith(LORA_SUFFIXES)


class LoRALinear(nn.Module):
    """Frozen ``base`` linear layer + trainable float32 low-rank update scaled by ``alpha / rank``."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.rank, self.alpha, self.scaling = rank, alpha, alpha / rank
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # nn.Linear's default init, as in the LoRA paper
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x.float()) @ self.lora_A.T @ self.lora_B.T) * self.scaling  # [..., out] float32
        return out + delta.to(out.dtype)


def inject_lora(llm: nn.Module, target_modules: list[str], rank: int, alpha: float, dropout: float) -> list[str]:
    """Replace every ``nn.Linear`` whose attribute name is in ``target_modules`` by a ``LoRALinear``.

    Returns the dotted names of the wrapped modules (sorted). Raises if a target name matches no linear layer,
    so a typo or a model without e.g. ``q_proj`` never trains with fewer adapters than configured.
    """
    targets = set(target_modules)
    hits = []
    for name, module in list(llm.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf in targets and isinstance(module, nn.Linear):
            hits.append(name)
    missing = sorted(t for t in targets if not any(h.rsplit(".", 1)[-1] == t for h in hits))
    if missing:
        raise ValueError(f"LoRA target module(s) {missing} match no nn.Linear in {type(llm).__name__}")
    for name in hits:
        parent_name, _, leaf = name.rpartition(".")
        parent = llm.get_submodule(parent_name) if parent_name else llm
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), rank, alpha, dropout))
    return sorted(hits)


def lora_state_dict(llm: nn.Module) -> dict[str, torch.Tensor]:
    """name -> detached CPU copy of every LoRA tensor of ``llm`` (names relative to ``llm``)."""
    return {n: p.detach().cpu().clone() for n, p in llm.named_parameters() if is_lora_param(n)}


@torch.no_grad()
def load_lora_state(llm: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Copy ``state`` into the LoRA tensors of ``llm``; the key sets and shapes must match exactly."""
    params = {n: p for n, p in llm.named_parameters() if is_lora_param(n)}
    if set(params) != set(state):
        missing, extra = sorted(set(params) - set(state)), sorted(set(state) - set(params))
        raise ValueError(f"LoRA state does not match the model: missing {missing[:3]}, unexpected {extra[:3]}")
    for n, p in params.items():
        if tuple(state[n].shape) != tuple(p.shape):
            raise ValueError(f"LoRA tensor {n} has shape {tuple(state[n].shape)}, model expects {tuple(p.shape)}")
        p.copy_(state[n].to(p.device, p.dtype))


def save_lora(llm: nn.Module, path, meta: dict) -> str:
    """Save only the LoRA tensors atomically with ``meta``; returns the file SHA256."""
    state = lora_state_dict(llm)
    if not state:
        raise ValueError("the model has no LoRA parameters to save")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": state, "meta": meta}, tmp)
    os.replace(tmp, path)
    return sha256_file(path)


def load_lora(llm: nn.Module, path, expected_sha256: str) -> dict:
    """Load a ``save_lora`` checkpoint after checking its SHA256 (``weights_only`` unpickling); returns ``meta``."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"LoRA checkpoint SHA256 {actual} != expected {expected_sha256}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    load_lora_state(llm, blob["state_dict"])
    return blob["meta"]
