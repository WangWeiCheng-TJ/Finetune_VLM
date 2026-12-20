"""The only trainable module: maps frozen vision tokens [B, N, D_vis] to LLM embeddings [B, N', D_llm].

``mlp2``             : [LayerNorm] -> Linear(D_vis, H) -> GELU -> Linear(H, D_llm)        (LLaVA-1.5 ``mlp2x_gelu``)
``linear``           : [LayerNorm] -> Linear(D_vis, D_llm)                               (LLaVA-1 / Edge-yolo-lm control)
``pixel_shuffle_mlp``: [LayerNorm] -> f x f space-to-depth on the patch grid -> mlp2 on f*f*D_vis inputs.
                       A g x g grid is zero-padded to a multiple of f, so N' = ceil(g / f)^2
                       (518 px / patch 14: 37 x 37 = 1369 tokens -> 19 x 19 = 361 tokens for f = 2).
``cross_attn_resampler``: [LayerNorm] -> Q learnable queries cross-attend to the patch tokens (``num_layers``
                       pre-norm blocks of multi-head cross-attention + FFN of width H) -> LayerNorm ->
                       Linear(width, D_llm). N' = Q whatever the input grid (Flamingo's Perceiver Resampler
                       outputs 64 tokens; Qwen-VL uses one cross-attention layer with 256 queries). With
                       ``pos_embed=sincos_2d`` keys carry the 2D sin-cos code of their patch centre and the
                       queries the code of an s x s anchor grid laid over the same image (Qwen-VL adds 2D
                       absolute positions to the query-key pairs); values carry no position.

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
SINCOS_BASE = 10000.0  # frequency base of the sin-cos position code (Transformer / MAE convention)
QUERY_INIT_STD = 0.02  # truncated-normal std of the learnable queries (Qwen-VL resampler initialisation)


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


def grid_positions(rows: int, cols: int, frame: tuple[int, int]) -> torch.Tensor:
    """Cell centres of a rows x cols grid spread over the whole image, in units of the cells of a ``frame``
    grid: cell (i, j) -> ((i + 0.5) * frame_rows / rows, (j + 0.5) * frame_cols / cols). With
    ``frame == (rows, cols)`` this is (i + 0.5, j + 0.5). Returns [rows * cols, 2] float64, row-major.

    Expressing the query anchors (s x s) and the patch centres (g x g) in the same frame is what makes
    query (i, j) and the patches under it get similar position codes.
    """
    r = (torch.arange(rows, dtype=torch.float64) + 0.5) * frame[0] / rows
    c = (torch.arange(cols, dtype=torch.float64) + 0.5) * frame[1] / cols
    rr, cc = torch.meshgrid(r, c, indexing="ij")
    return torch.stack([rr.reshape(-1), cc.reshape(-1)], dim=1)


def sincos_2d(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """2D sin-cos position code: positions [P, 2] as (row, col) -> [P, dim] float32.

    q = dim / 4 frequencies w_k = SINCOS_BASE^(-k / q), k = 0..q-1; the code is
    [sin(row * w), cos(row * w), sin(col * w), cos(col * w)]. The dot product of two codes is
    sum_k cos(w_k * d_row) + cos(w_k * d_col): it depends only on the displacement and peaks at zero.
    """
    if dim % 4:
        raise ValueError(f"sin-cos width must be divisible by 4, got {dim}")
    q = dim // 4
    omega = SINCOS_BASE ** (-torch.arange(q, dtype=torch.float64) / q)  # [q]
    rows = positions[:, :1].double() * omega                           # [P, q]
    cols = positions[:, 1:].double() * omega                           # [P, q]
    return torch.cat([rows.sin(), rows.cos(), cols.sin(), cols.cos()], dim=1).float()


class ResamplerLayer(nn.Module):
    """One pre-norm resampler block on the queries:

        queries <- queries + CrossAttn(q = LN(queries) [+ pos_q], k = kv [+ pos_k], v = kv)
        queries <- queries + FFN(LN(queries))          FFN = Linear(W, H) -> GELU -> Linear(H, W)

    The attention is written out instead of calling a fused kernel so the maths stays inspectable;
    ``attend`` equals ``nn.MultiheadAttention`` given the same weights (tests/test_dual_vision_and_resampler.py).
    """

    def __init__(self, width: int, num_heads: int, ffn_dim: int):
        super().__init__()
        if width % num_heads:
            raise ValueError(f"width {width} is not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.q_norm = nn.LayerNorm(width)
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(width, width) for _ in range(4))
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, width))

    def attend(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        """Multi-head attention: q_in [B, Q, W], k_in / v_in [B, N, W] -> [B, Q, W]."""
        b, nq, w = q_in.shape
        h = self.num_heads
        d = w // h
        q = self.q_proj(q_in).reshape(b, nq, h, d).transpose(1, 2)               # [B, H, Q, d]
        k = self.k_proj(k_in).reshape(b, -1, h, d).transpose(1, 2)               # [B, H, N, d]
        v = self.v_proj(v_in).reshape(b, -1, h, d).transpose(1, 2)               # [B, H, N, d]
        weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d), dim=-1)  # [B, H, Q, N]; each row sums to 1
        out = (weights @ v).transpose(1, 2).reshape(b, nq, w)                    # heads concatenated: [B, Q, W]
        return self.o_proj(out)

    def forward(self, queries: torch.Tensor, kv: torch.Tensor, pos_q: torch.Tensor | None,
                pos_k: torch.Tensor | None) -> torch.Tensor:
        h = self.q_norm(queries)
        q_in = h if pos_q is None else h + pos_q   # positions enter the query-key match only
        k_in = kv if pos_k is None else kv + pos_k
        queries = queries + self.attend(q_in, k_in, kv)
        return queries + self.ffn(self.ffn_norm(queries))


class CrossAttentionResampler(nn.Module):
    """Q learnable queries read a patch grid [B, N, D_in] and return [B, Q, D_out], whatever N is.

    Keys / values: Linear(D_in, W) (identity when D_in == W) -> LayerNorm, computed once and shared by
    every layer. Queries: a [Q, W] parameter, truncated-normal initialised. Output: LayerNorm -> Linear(W, D_out).
    """

    def __init__(self, in_dim: int, out_dim: int, num_queries: int, num_layers: int, num_heads: int, width: int,
                 ffn_dim: int, pos_embed: str):
        super().__init__()
        if pos_embed not in ("sincos_2d", "none"):
            raise ValueError(f"unknown pos_embed {pos_embed!r}")
        side = math.isqrt(num_queries)
        if pos_embed == "sincos_2d" and side * side != num_queries:
            raise ValueError(f"pos_embed=sincos_2d needs a square number of queries, got {num_queries}")
        self.num_queries, self.width, self.pos_embed = num_queries, width, pos_embed
        self.kv_proj = nn.Linear(in_dim, width) if in_dim != width else nn.Identity()
        self.kv_norm = nn.LayerNorm(width)
        self.queries = nn.Parameter(torch.empty(num_queries, width))
        nn.init.trunc_normal_(self.queries, std=QUERY_INIT_STD)
        self.layers = nn.ModuleList(ResamplerLayer(width, num_heads, ffn_dim) for _ in range(num_layers))
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, out_dim)

    def positions(self, n_tokens: int, device) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """(pos_q [Q, W], pos_k [N, W]) for a square grid of ``n_tokens`` patches; (None, None) without positions.

        Keys sit at their patch centres (r + 0.5, c + 0.5); the s x s query anchors are spread over the same
        image, so for g = 16, s = 8 query (i, j) is centred on patches (2i..2i+1, 2j..2j+1).
        """
        if self.pos_embed == "none":
            return None, None
        g = math.isqrt(n_tokens)
        if g * g != n_tokens:
            raise ValueError(f"pos_embed=sincos_2d needs a square patch grid, got {n_tokens} tokens")
        s = math.isqrt(self.num_queries)
        pos_q = sincos_2d(grid_positions(s, s, (g, g)), self.width)
        pos_k = sincos_2d(grid_positions(g, g, (g, g)), self.width)
        return pos_q.to(device), pos_k.to(device)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B, N, D_in] (row-major patch grid) -> [B, Q, D_out]."""
        b, n, _ = tokens.shape
        kv = self.kv_norm(self.kv_proj(tokens))                 # [B, N, W]
        queries = self.queries.unsqueeze(0).expand(b, -1, -1)  # [B, Q, W], shared across the batch
        pos_q, pos_k = self.positions(n, tokens.device)
        for layer in self.layers:
            queries = layer(queries, kv, pos_q, pos_k)
        return self.out_proj(self.out_norm(queries))          # [B, Q, D_out]


class Projector(nn.Module):
    def __init__(self, kind: str, in_dim: int, out_dim: int, hidden_dim: int | None, activation: str | None,
                 merge_factor: int | None, pre_norm: bool, output_norm: str, resampler: dict | None = None):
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
        elif kind == "cross_attn_resampler":
            if activation != "gelu" or hidden_dim is None or resampler is None:
                raise ValueError("cross_attn_resampler needs hidden_dim (FFN width), activation='gelu' and the "
                                 "resampler settings")
            self.net = CrossAttentionResampler(in_dim, out_dim, resampler["num_queries"], resampler["num_layers"],
                                               resampler["num_heads"], resampler["width"], hidden_dim,
                                               resampler["pos_embed"])
        else:
            raise ValueError(f"unknown projector kind {kind!r}")
        if kind != "pixel_shuffle_mlp" and merge_factor is not None:
            raise ValueError("merge_factor is only valid for pixel_shuffle_mlp")
        if kind != "cross_attn_resampler" and resampler is not None:
            raise ValueError("resampler settings are only valid for cross_attn_resampler")
        if output_norm not in OUTPUT_NORMS:
            raise ValueError(f"unknown output_norm {output_norm!r}")
        if output_norm != "none":
            # NaN until calibrate() is called; forward() refuses to run with an uncalibrated scale.
            self.register_buffer("target_rms", torch.tensor(float("nan")))
        if output_norm in ("rmsnorm_gate", "layernorm_gate"):
            self.log_gate = nn.Parameter(torch.tensor(float("nan")))

    def num_output_tokens(self, n_in: int) -> int:
        """Visual tokens per image after the projector, for ``n_in`` tokens from the vision tower."""
        if self.kind == "cross_attn_resampler":
            return self.net.num_queries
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
        """tokens [B, N, D_vis] -> [B, N', D_llm] (N' = N unless pixel_shuffle_mlp or cross_attn_resampler)."""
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
    """Single-tower projector from ``cfg.projector`` (D_vis -> D_llm)."""
    p = cfg.projector
    resampler = None if p.resampler is None else p.resampler.to_dict()
    return Projector(p.kind, in_dim, out_dim, p.hidden_dim, p.activation, p.merge_factor, p.pre_norm, p.output_norm,
                     resampler)


def embedding_rms(weight: torch.Tensor) -> float:
    """Mean per-row RMS of an embedding matrix [V, D] (float32). Row L2 norm = RMS * sqrt(D)."""
    w = weight.detach().float()
    return float(w.pow(2).mean(dim=-1).sqrt().mean())
