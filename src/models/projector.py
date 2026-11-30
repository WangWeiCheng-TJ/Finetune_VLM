"""The only trainable module: maps frozen vision tokens [B, N, D_vis] to LLM embeddings [B, N', D_llm].

``mlp2``             : [LayerNorm] -> Linear(D_vis, H) -> GELU -> Linear(H, D_llm)        (LLaVA-1.5 ``mlp2x_gelu``)
``linear``           : [LayerNorm] -> Linear(D_vis, D_llm)                               (LLaVA-1 / Edge-yolo-lm control)
``pixel_shuffle_mlp``: [LayerNorm] -> f x f space-to-depth on the patch grid -> mlp2 on f*f*D_vis inputs.
                       A g x g grid is zero-padded to a multiple of f, so N' = ceil(g / f)^2
                       (518 px / patch 14: 37 x 37 = 1369 tokens -> 19 x 19 = 361 tokens for f = 2).

Output scale (``output_norm``), the knob for the norm-mismatch failure mode:

``none``           : raw MLP output; the diagnostics then see whatever scale training produces.
``match_text_rms`` : every token rescaled to a fixed RMS equal to the mean RMS of the LLM word embeddings.
``rmsnorm_gate``   : RMS-normalise each token, multiply by a learnable scalar gate exp(log_gate).
``layernorm_gate`` : LayerNorm without affine (zero mean, unit variance per token), times the same gate.

For the three non-``none`` modes ``calibrate(target_rms)`` must run once after construction (the
build code passes the RMS of the frozen embedding table). The gates start at exactly that value, so
at initialisation the visual tokens already sit at the text-embedding scale and training can move
the gate from there. ``forward`` raises while an output scale is still uncalibrated (NaN).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.config import Cfg

NORM_EPS = 1e-6  # numerical floor inside RMS / LayerNorm, not a tuning knob
OUTPUT_NORMS = ("none", "match_text_rms", "rmsnorm_gate", "layernorm_gate")


def pixel_shuffle(tokens: torch.Tensor, factor: int) -> torch.Tensor:
    """Space-to-depth on a square token grid: [B, g*g, D] -> [B, ceil(g/f)^2, f*f*D].

    The grid is row-major (as DINOv2 emits it). Rows/columns beyond g are zero-padded so the grid
    divides by ``factor``; each output token concatenates its f x f block in (dy, dx) row-major
    order, so no input token is dropped or duplicated.
    """
    b, n, d = tokens.shape
    g = math.isqrt(n)
    if g * g != n:
        raise ValueError(f"pixel_shuffle needs a square token grid, got {n} tokens")
    gp = -(-g // factor) * factor  # g rounded up to a multiple of factor
    x = tokens.reshape(b, g, g, d)
    if gp != g:
        x = F.pad(x, (0, 0, 0, gp - g, 0, gp - g))  # pad D: none, W: right, H: bottom
    m = gp // factor
    x = x.reshape(b, m, factor, m, factor, d).permute(0, 1, 3, 2, 4, 5)  # [B, m, m, f(dy), f(dx), D]
    return x.reshape(b, m * m, factor * factor * d)


class Projector(nn.Module):
    def __init__(self, kind: str, in_dim: int, out_dim: int, hidden_dim: int | None, activation: str | None,
                 merge_factor: int | None, pre_norm: bool, output_norm: str):
        super().__init__()
        self.kind, self.output_norm = kind, output_norm
        self.merge_factor = merge_factor if kind == "pixel_shuffle_mlp" else 1
        self.norm = nn.LayerNorm(in_dim) if pre_norm else nn.Identity()
        if kind in ("mlp2", "pixel_shuffle_mlp"):
            if activation != "gelu" or hidden_dim is None:
                raise ValueError(f"{kind} needs hidden_dim and activation='gelu'")
            if kind == "pixel_shuffle_mlp" and (merge_factor is None or merge_factor < 2):
                raise ValueError("pixel_shuffle_mlp needs merge_factor >= 2")
            mlp_in = in_dim * self.merge_factor ** 2
            self.net = nn.Sequential(nn.Linear(mlp_in, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))
        elif kind == "linear":
            if hidden_dim is not None or activation is not None:
                raise ValueError("linear projector takes no hidden_dim/activation")
            self.net = nn.Linear(in_dim, out_dim)
        else:
            raise ValueError(f"unknown projector kind {kind!r}")
        if kind != "pixel_shuffle_mlp" and merge_factor is not None:
            raise ValueError("merge_factor is only valid for pixel_shuffle_mlp")
        if output_norm not in OUTPUT_NORMS:
            raise ValueError(f"unknown output_norm {output_norm!r}")
        if output_norm != "none":
            # NaN until calibrate() is called; forward() refuses to run with an uncalibrated scale.
            self.register_buffer("target_rms", torch.tensor(float("nan")))
        if output_norm in ("rmsnorm_gate", "layernorm_gate"):
            self.log_gate = nn.Parameter(torch.tensor(float("nan")))

    def num_output_tokens(self, n_in: int) -> int:
        if self.merge_factor == 1:
            return n_in
        g = math.isqrt(n_in)
        return (-(-g // self.merge_factor)) ** 2

    @torch.no_grad()
    def calibrate(self, target_rms: float) -> None:
        """Set the output scale from the LLM embedding RMS (call once, before training)."""
        if self.output_norm == "none":
            raise RuntimeError("calibrate() needs output_norm != none")
        if not (math.isfinite(target_rms) and target_rms > 0):
            raise ValueError(f"target_rms must be a positive finite number, got {target_rms}")
        self.target_rms.fill_(float(target_rms))
        if self.output_norm in ("rmsnorm_gate", "layernorm_gate"):
            self.log_gate.fill_(math.log(target_rms))

    def gate(self) -> torch.Tensor | None:
        """Current output scale: the fixed target, the learnable gate, or None for ``none``."""
        if self.output_norm == "none":
            return None
        return self.target_rms if self.output_norm == "match_text_rms" else self.log_gate.exp()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B, N, D_vis] -> [B, N', D_llm] (N' = N unless pixel_shuffle_mlp)."""
        x = self.norm(tokens)
        if self.merge_factor > 1:
            x = pixel_shuffle(x, self.merge_factor)
        out = self.net(x)
        if self.output_norm == "none":
            return out
        if not torch.isfinite(self.target_rms) or (self.output_norm != "match_text_rms"
                                                   and not torch.isfinite(self.log_gate)):
            raise RuntimeError(f"output_norm={self.output_norm} but calibrate() was never called")
        if self.output_norm == "layernorm_gate":
            unit = F.layer_norm(out, out.shape[-1:], eps=NORM_EPS)  # per token: mean 0, RMS 1
        else:
            unit = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)  # per token: RMS 1
        return unit * self.gate()


def build_projector(cfg: Cfg, in_dim: int, out_dim: int) -> Projector:
    p = cfg.projector
    return Projector(p.kind, in_dim, out_dim, p.hidden_dim, p.activation, p.merge_factor, p.pre_norm, p.output_norm)


def embedding_rms(weight: torch.Tensor) -> float:
    """Mean per-row RMS of an embedding matrix [V, D] (float32). Row L2 norm = RMS * sqrt(D)."""
    w = weight.detach().float()
    return float(w.pow(2).mean(dim=-1).sqrt().mean())
