"""Dual frozen vision encoders and the trainable head that fuses their patch tokens for the LLM.

Branch A (``vision_semantic``): a language-supervised ViT, SigLIP or CLIP. Branch B (``vision``): DINOv2,
built by ``stitched_vlm.build_vision_tower`` exactly as in the single-encoder runs. Main dual configs at
224 px: SigLIP-B/16 gives a 14x14 grid [B, 196, 768] (no CLS token), DINOv2-B/14 a 16x16 grid [B, 256, 768].

``channel_concat_mlp``  : both branches resized onto one common grid by 2D bilinear interpolation
                          (``resize_token_grid``; SigLIP 14x14 -> 16x16 when aligned to DINOv2), LayerNorm
                          per branch, concatenated along channels [B, 256, 768 + 768], one mlp2 / linear
                          head -> [B, 256, D_llm]. Same visual token count as the single-encoder main run.
                          Prismatic VLMs fuse DINOv2 + SigLIP patch features this way (on equal grids);
                          Cambrian-1 interpolates every tower to 576 tokens before concatenating channels.
``sequence_concat_mlp`` : LayerNorm and an own mlp2 / linear head per branch, then the two token blocks are
                          appended along the sequence, semantic block first: [B, 196 + 256, D_llm]. The
                          grids may differ and nothing is resized ("Sequence Append" in Eagle's comparison).
``channel_concat_resampler``: the same resize + per-branch LayerNorm + channel concat as
                          ``channel_concat_mlp`` ([B, 256, 1536] at 224 px), read by one
                          ``CrossAttentionResampler`` instead of the MLP: Q learnable queries with the 2D
                          sin-cos code of an s x s anchor grid over the common 16x16 key grid -> [B, Q, D_llm]
                          (Q = 64 in the Wave 4 config).

The fusion module is assigned to ``StitchedVLM.projector``, so all of its parameters are ``projector.*``
and the existing freeze contract (only ``projector.*`` trains) covers it unchanged. A token count that
does not match a declared grid raises: no branch is ever truncated or padded to make shapes fit.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.config import Cfg
from src.models.freeze_guard import assert_frozen, freeze
from src.models.projector import Projector

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
MODEL_TYPES = {"siglip": "siglip_vision_model", "clip": "clip_vision_model"}
CHANNEL_CONCAT = ("channel_concat_mlp", "channel_concat_resampler")


def resize_token_grid(tokens: torch.Tensor, src: tuple[int, int], dst: tuple[int, int]) -> torch.Tensor:
    """Row-major token grid [B, h*w, D] -> [B, H*W, D] by 2D bilinear interpolation.

    ``align_corners=False``: both grids are cell centres spanning the same image, so output cell (r, c)
    samples the input at the image location of its own centre, i.e. at input row (r + 0.5) * h / H - 0.5
    (clamped to the first / last input centre), and likewise for columns. Returns the input tensor itself
    when ``src == dst``. A token count other than h*w raises instead of being cut or padded.
    """
    b, n, d = tokens.shape
    h, w = src
    if n != h * w:
        raise ValueError(f"{n} tokens do not form the declared {h}x{w} grid")
    if tuple(src) == tuple(dst):
        return tokens
    x = tokens.transpose(1, 2).reshape(b, d, h, w)                               # [B, D, h, w]
    x = F.interpolate(x, size=tuple(dst), mode="bilinear", align_corners=False)  # [B, D, H, W]
    return x.flatten(2).transpose(1, 2)                                          # [B, H*W, D], row-major


class SemanticTower(nn.Module):
    """Frozen SigLIP / CLIP vision model with the ``forward_all`` interface of ``VisionTower``.

    Patch tokens are ``hidden_states[feature_layer]``: raw block outputs (before SigLIP's final LayerNorm),
    CLIP's CLS token removed, so ``-2`` is the penultimate-layer convention of LLaVA and Prismatic. The
    summary vector is the model's own image embedding (``pooler_output``: SigLIP's attention-pooling head,
    CLIP's post-LayerNorm CLS of the last block); only the linear probe's ``cls`` pooling reads it.
    """

    def __init__(self, model: nn.Module, family: str, patch_size: int, feature_layer: int):
        super().__init__()
        n_layers = model.config.num_hidden_layers
        if not -n_layers <= feature_layer <= -1:
            raise ValueError(f"feature_layer {feature_layer} must lie in [-{n_layers}, -1] for a {n_layers}-block "
                             "model (hidden_states[0] is the patch embedding, not a block output)")
        self.model, self.family, self.patch_size, self.feature_layer = model, family, patch_size, feature_layer
        self.n_prefix = 1 if family == "clip" else 0  # CLIP prepends a CLS token; SigLIP has none

    def forward_all(self, pixel_values: torch.Tensor):
        """Returns summary [B,D], registers [B,0,D] (none), patches [B,N,D] and the (rows, cols) patch grid."""
        out = self.model(pixel_values=pixel_values, output_hidden_states=True)
        hidden = out.hidden_states[self.feature_layer]  # [B, n_prefix + gh*gw, D]
        gh, gw = pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size
        if hidden.shape[1] != self.n_prefix + gh * gw:
            raise ValueError(f"{self.family} output has {hidden.shape[1]} tokens, expected {self.n_prefix} + {gh}x{gw}")
        if out.pooler_output is None:
            raise ValueError(f"the {self.family} checkpoint has no pooled image embedding")
        return out.pooler_output, hidden[:, :0], hidden[:, self.n_prefix:], (gh, gw)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.forward_all(pixel_values)[2]


class DualEncoderFusion(nn.Module):
    """Trainable fusion of semantic tokens [B, N_a, D_a] and DINOv2 tokens [B, N_b, D_b] -> [B, N', D_llm].

    ``pre_norm``: one LayerNorm per branch over that branch's own channels (the two towers' features live
    on different scales; SigLIP's penultimate block output has not been through a final LayerNorm).
    ``head_kind`` / ``hidden_dim`` / ``activation`` / ``output_norm`` configure each ``Projector`` head as in
    the single-encoder runs (``match_text_rms`` and the gates rescale every head's output tokens);
    ``channel_concat_resampler`` takes ``head_kind='cross_attn_resampler'`` plus the ``resampler`` settings.
    """

    def __init__(self, kind: str, sem_dim: int, geo_dim: int, out_dim: int, sem_grid: tuple[int, int],
                 geo_grid: tuple[int, int], target_grid: tuple[int, int] | None, head_kind: str,
                 hidden_dim: int | None, activation: str | None, pre_norm: bool, output_norm: str,
                 resampler: dict | None = None):
        super().__init__()
        if (kind in CHANNEL_CONCAT) != (target_grid is not None):
            raise ValueError("channel concat fusion needs a target grid; sequence_concat_mlp takes none")
        if kind == "channel_concat_resampler":
            if head_kind != "cross_attn_resampler" or resampler is None:
                raise ValueError("channel_concat_resampler needs head_kind='cross_attn_resampler' and its settings")
        elif head_kind not in ("mlp2", "linear"):
            raise ValueError(f"fusion heads are mlp2 or linear, got {head_kind!r}")
        self.kind = kind
        self.sem_grid, self.geo_grid = tuple(sem_grid), tuple(geo_grid)
        self.target_grid = None if target_grid is None else tuple(target_grid)
        self.norm_sem = nn.LayerNorm(sem_dim) if pre_norm else nn.Identity()
        self.norm_geo = nn.LayerNorm(geo_dim) if pre_norm else nn.Identity()

        def head(in_dim: int) -> Projector:
            return Projector(head_kind, in_dim, out_dim, hidden_dim, activation, None, False, output_norm, resampler)

        if kind in CHANNEL_CONCAT:
            self.head = head(sem_dim + geo_dim)
        elif kind == "sequence_concat_mlp":
            self.head_sem, self.head_geo = head(sem_dim), head(geo_dim)
        else:
            raise ValueError(f"unknown fusion kind {kind!r}")

    def heads(self) -> list[Projector]:
        return [self.head] if self.kind in CHANNEL_CONCAT else [self.head_sem, self.head_geo]

    def num_output_tokens(self) -> int:
        """Visual tokens per image handed to the LLM."""
        if self.kind in CHANNEL_CONCAT:  # resampler: num_queries whatever the grid; MLP: one token per cell
            return self.head.num_output_tokens(self.target_grid[0] * self.target_grid[1])
        return self.sem_grid[0] * self.sem_grid[1] + self.geo_grid[0] * self.geo_grid[1]

    def calibrate(self, target_rms: float) -> None:
        """Set every head's output scale from the LLM embedding RMS (see ``Projector.calibrate``)."""
        for h in self.heads():
            h.calibrate(target_rms)

    def forward(self, tokens: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        sem, geo = tokens
        for name, x, (gh, gw) in (("semantic", sem, self.sem_grid), ("vision", geo, self.geo_grid)):
            if x.shape[1] != gh * gw:
                raise ValueError(f"{name} branch has {x.shape[1]} tokens, not the declared {gh}x{gw} grid")
        if self.kind in CHANNEL_CONCAT:
            sem = resize_token_grid(sem, self.sem_grid, self.target_grid)  # [B, H*W, D_a]
            geo = resize_token_grid(geo, self.geo_grid, self.target_grid)  # [B, H*W, D_b]
            # [B, H*W, D_a + D_b] row-major on the common grid -> MLP [B, H*W, D_llm] or resampler [B, Q, D_llm]
            return self.head(torch.cat([self.norm_sem(sem), self.norm_geo(geo)], dim=-1))
        # sequence append: [B, N_a, D_llm] then [B, N_b, D_llm]
        return torch.cat([self.head_sem(self.norm_sem(sem)), self.head_geo(self.norm_geo(geo))], dim=1)


def build_tiny_semantic(cfg: Cfg):
    """Tiny random ``SiglipVisionModel`` / ``CLIPVisionModel`` from ``cfg.tiny.semantic_*`` (offline stub)."""
    from transformers import CLIPVisionConfig, CLIPVisionModel, SiglipVisionConfig, SiglipVisionModel

    t, s = cfg.tiny, cfg.vision_semantic
    torch.manual_seed(cfg.run.seed + 2)
    common = dict(hidden_size=t.semantic_hidden, num_hidden_layers=t.semantic_layers,
                  num_attention_heads=t.semantic_heads, intermediate_size=t.semantic_hidden * 2,
                  patch_size=t.semantic_patch_size, image_size=s.image_size)
    if s.family == "siglip":
        model = SiglipVisionModel(SiglipVisionConfig(**common))
    else:
        model = CLIPVisionModel(CLIPVisionConfig(**common))
    return model, t.semantic_patch_size, {"model_id": f"tiny-random-{s.family}", "revision": None, "commit": None}


def load_hf_semantic(cfg: Cfg):
    """Vision tower of a public SigLIP / CLIP checkpoint at ``vision_semantic.revision`` (text tower unused)."""
    from transformers import CLIPVisionModel, SiglipVisionModel

    s = cfg.vision_semantic
    model_cls = {"siglip": SiglipVisionModel, "clip": CLIPVisionModel}[s.family]
    model = model_cls.from_pretrained(s.model_id, revision=s.revision, dtype=DTYPES[s.dtype])
    if model.config.model_type != MODEL_TYPES[s.family]:
        raise ValueError(f"{s.model_id} loaded as {model.config.model_type}, expected {MODEL_TYPES[s.family]}")
    info = {"model_id": s.model_id, "revision": s.revision, "commit": getattr(model.config, "_commit_hash", None)}
    return model, model.config.patch_size, info


def build_semantic_tower(cfg: Cfg, device: str) -> tuple[SemanticTower, tuple[int, int], dict]:
    """Frozen Branch-A tower on ``device``; returns ``(tower, (rows, cols) patch grid, info)``."""
    s = cfg.vision_semantic
    if cfg.run.backend == "tiny_random":
        model, patch, info = build_tiny_semantic(cfg)
        model.to(DTYPES[s.dtype])
    else:
        model, patch, info = load_hf_semantic(cfg)
    if s.image_size % patch:
        raise ValueError(f"vision_semantic.image_size {s.image_size} is not a multiple of patch size {patch}")
    tower = SemanticTower(model, s.family, patch, s.feature_layer)
    freeze(tower)
    tower.to(device)
    assert_frozen(tower, "vision_semantic")
    return tower, (s.image_size // patch, s.image_size // patch), info


def build_fusion(cfg: Cfg, sem_dim: int, geo_dim: int, out_dim: int, sem_grid: tuple[int, int],
                 geo_grid: tuple[int, int]) -> DualEncoderFusion:
    """``DualEncoderFusion`` from ``cfg.fusion`` + ``cfg.projector``; the channel-concat target grid is the
    grid of the section named by ``fusion.align_grid_to``."""
    fu, p = cfg.fusion, cfg.projector
    target = {"vision": geo_grid, "vision_semantic": sem_grid, None: None}[fu.align_grid_to]
    resampler = None if p.resampler is None else p.resampler.to_dict()
    return DualEncoderFusion(fu.kind, sem_dim, geo_dim, out_dim, sem_grid, geo_grid, target, p.kind, p.hidden_dim,
                             p.activation, p.pre_norm, p.output_norm, resampler)
