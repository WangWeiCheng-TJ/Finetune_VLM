"""Frozen DINOv2 + trainable projector + frozen causal LLM.

Data path for one batch (main config shapes in brackets)::

    pixel_values [B,3,224,224] -> DINOv2 (frozen, no_grad) -> [B, 1+4+256, 768] = [CLS, reg x4, patches]
      -> token selection + optional patch_pool avg-pool   -> [B, 256, 768]
      -> Projector (fp32, the only trainable module)     -> [B, N_vis, 1536]   (N_vis = 256; 361 for the
         518px pixel-shuffle config, where 37x37 patches fold 2x2 into 19x19 tokens)
      -> masked_scatter into the IMAGE_TOKEN_ID positions of the text embeddings [B, L, 1536]
      -> LLM decoder (frozen) -> hidden [B, L, 1536] -> lm_head only where labels != -100

The projector may also be a ``cross_attn_resampler`` (64 tokens per image). A dual-encoder config adds a
second frozen tower (SigLIP / CLIP, ``vision_semantic``, fed from ``pixel_values_semantic``) and the
projector becomes a ``DualEncoderFusion`` over both token sets (``src/models/dual_vision.py``).

An LLM-LoRA config (``llm.lora``) wraps the named linear layers of the frozen LLM (e.g. ``q_proj`` / ``v_proj``)
in ``LoRALinear`` (``src/models/lora.py``): the base weights stay frozen and audited, only the float32
``lora_A`` / ``lora_B`` matrices train next to the projector.

Two backends: ``hf`` loads public checkpoints by id; ``tiny_random`` builds the same HF classes
(``Dinov2WithRegistersModel`` / ``Dinov2Model``, ``SiglipVisionModel`` / ``CLIPVisionModel`` and
``Qwen2ForCausalLM``) from tiny configs with a character-level ``ToyTokenizer`` (``build_tiny_vision`` /
``build_tiny_semantic`` / ``build_tiny_llm``), so the whole pipeline runs offline on CPU.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import (
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from src.config import Cfg
from src.data.defect_dataset import IGNORE_INDEX, IMAGE_TOKEN_ID
from src.models.dual_vision import build_fusion, build_semantic_tower
from src.models.freeze_guard import assert_frozen, assert_trainable_exact, freeze
from src.models.lora import LoRALinear, inject_lora, is_lora_param
from src.models.projector import build_projector, embedding_rms

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def num_visual_tokens(image_size: int, patch_size: int, num_registers: int, keep_cls: bool, keep_registers: bool,
                      patch_pool: int) -> int:
    """Tokens the vision tower emits per image: (grid / patch_pool)^2 patches [+ CLS] [+ registers]."""
    grid = image_size // patch_size
    if image_size % patch_size or grid % patch_pool:
        raise ValueError(f"image_size {image_size} / patch {patch_size} / pool {patch_pool} do not divide evenly")
    return (grid // patch_pool) ** 2 + int(keep_cls) + (num_registers if keep_registers else 0)


class VisionTower(nn.Module):
    """Wraps a DINOv2-style encoder whose ``last_hidden_state`` is [CLS, registers..., patches...]."""

    def __init__(self, model: nn.Module, patch_size: int, num_registers: int, keep_cls: bool, keep_registers: bool,
                 patch_pool: int):
        super().__init__()
        self.model = model
        self.patch_size, self.num_registers = patch_size, num_registers
        self.keep_cls, self.keep_registers, self.patch_pool = keep_cls, keep_registers, patch_pool

    def forward_all(self, pixel_values: torch.Tensor):
        """Returns cls [B,D], registers [B,R,D], patches [B,N,D] and the (rows, cols) patch grid."""
        hidden = self.model(pixel_values=pixel_values).last_hidden_state
        gh, gw = pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size
        n_prefix = 1 + self.num_registers
        if hidden.shape[1] != n_prefix + gh * gw:
            raise ValueError(f"vision output has {hidden.shape[1]} tokens, expected {n_prefix} + {gh}x{gw}")
        return hidden[:, 0], hidden[:, 1:n_prefix], hidden[:, n_prefix:], (gh, gw)

    def select(self, cls: torch.Tensor, regs: torch.Tensor, patches: torch.Tensor, grid: tuple[int, int]):
        """[CLS?] + [registers?] + patches (optionally p x p average-pooled on the grid) -> [B, N_tower, D]."""
        if self.patch_pool > 1:
            b, n, d = patches.shape
            gh, gw = grid
            if gh % self.patch_pool or gw % self.patch_pool:
                raise ValueError(f"patch grid {gh}x{gw} is not divisible by patch_pool={self.patch_pool}")
            x = patches.transpose(1, 2).reshape(b, d, gh, gw)                    # [B, D, gh, gw], row-major grid
            patches = F.avg_pool2d(x, self.patch_pool).flatten(2).transpose(1, 2)  # [B, (gh/p)*(gw/p), D]
        parts = ([cls[:, None]] if self.keep_cls else []) + ([regs] if self.keep_registers else []) + [patches]
        return torch.cat(parts, dim=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.select(*self.forward_all(pixel_values))


class StitchedVLM(nn.Module):
    """Frozen vision tower(s) + trainable projector + frozen causal LM. ``n_visual`` = tokens per image after
    the projector, i.e. the number of IMAGE_TOKEN_ID slots every input row must contain.

    ``vision_semantic`` (dual-encoder configs only) is the second frozen tower; the projector is then a
    ``DualEncoderFusion`` taking ``(semantic tokens, DINOv2 tokens)``.
    """

    def __init__(self, vision: VisionTower, projector: nn.Module, llm: nn.Module, n_visual: int,
                 vision_semantic: nn.Module | None = None):
        super().__init__()
        self.vision, self.projector, self.llm, self.n_visual = vision, projector, llm, n_visual
        self.vision_semantic = vision_semantic

    @property
    def device(self) -> torch.device:
        return self.llm.get_input_embeddings().weight.device

    @property
    def llm_hidden(self) -> int:
        return self.llm.get_input_embeddings().weight.shape[1]

    def frozen_parts(self) -> dict[str, nn.Module]:
        """Every frozen module by audit name, in a fixed order: vision, [vision_semantic], llm."""
        parts = {"vision": self.vision}
        if self.vision_semantic is not None:
            parts["vision_semantic"] = self.vision_semantic
        parts["llm"] = self.llm
        return parts

    @property
    def lora_modules(self) -> list[LoRALinear]:
        """The ``LoRALinear`` wrappers inside the LLM (empty unless ``llm.lora`` is configured)."""
        return [m for m in self.llm.modules() if isinstance(m, LoRALinear)]

    @property
    def has_lora(self) -> bool:
        return bool(self.lora_modules)

    def lora_parameters(self) -> list[nn.Parameter]:
        """Every ``lora_A`` / ``lora_B`` parameter of the LLM, in ``named_parameters`` order."""
        return [p for n, p in self.llm.named_parameters() if is_lora_param(n)]

    def set_lora_trainable(self, flag: bool) -> None:
        """Switch requires_grad of all LoRA matrices (off during Stage 1 of a two-stage run)."""
        if not self.has_lora:
            raise ValueError("the model has no LoRA modules")
        for p in self.lora_parameters():
            p.requires_grad_(flag)

    def train(self, mode: bool = True):
        """Only the projector (and the LoRA dropout, if any) switches to train mode; every frozen part stays in
        eval, so the frozen LLM's own dropout stays off."""
        super().train(mode)
        for part in self.frozen_parts().values():
            part.eval()
        for m in self.lora_modules:
            m.dropout.train(mode)
        return self

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor, pixel_values_semantic: torch.Tensor | None = None):
        """Frozen vision tokens in float32: [B, N_vis, D_vis] for one tower, or the pair
        (semantic [B, N_a, D_a], DINOv2 [B, N_b, D_b]) for a dual-encoder model."""
        vis_dtype = next(self.vision.parameters()).dtype
        geo = self.vision(pixel_values.to(self.device, vis_dtype)).float()
        if self.vision_semantic is None:
            if pixel_values_semantic is not None:
                raise ValueError("pixel_values_semantic given to a single-encoder model")
            return geo
        if pixel_values_semantic is None:
            raise ValueError("a dual-encoder model needs pixel_values_semantic")
        sem_dtype = next(self.vision_semantic.parameters()).dtype
        sem = self.vision_semantic(pixel_values_semantic.to(self.device, sem_dtype)).float()
        return sem, geo

    def visual_embeds(self, pixel_values: torch.Tensor, visual_override: str | None = None,
                      pixel_values_semantic: torch.Tensor | None = None) -> torch.Tensor:
        """Projected visual tokens [B, n_visual, D_llm]; ``visual_override='zero'`` blanks the image (blind check)."""
        if visual_override == "zero":
            return torch.zeros(pixel_values.shape[0], self.n_visual, self.llm_hidden, device=self.device)
        if visual_override is not None:
            raise ValueError(f"unknown visual_override {visual_override!r}")
        return self.projector(self.encode_images(pixel_values, pixel_values_semantic))

    def splice(self, input_ids: torch.Tensor, visual: torch.Tensor) -> torch.Tensor:
        """Text embeddings with the IMAGE_TOKEN_ID positions replaced, row by row, by ``visual``."""
        mask = input_ids == IMAGE_TOKEN_ID
        counts = mask.sum(dim=1)
        if not bool((counts == self.n_visual).all()):
            raise ValueError(f"each row needs {self.n_visual} image positions, got {counts.tolist()}")
        if tuple(visual.shape[:2]) != (input_ids.shape[0], self.n_visual):
            raise ValueError(f"visual tokens {tuple(visual.shape)} do not match {input_ids.shape[0]}x{self.n_visual}")
        text = self.llm.get_input_embeddings()(input_ids.masked_fill(mask, 0))  # [B, L, D]; -200 never hits the table
        # masked_scatter fills the True positions in row-major order from visual [B, N_vis, D]: row b's k-th image
        # slot receives visual[b, k]. Gradients flow back to the projector through ``visual``.
        return text.masked_scatter(mask.unsqueeze(-1), visual.to(text.dtype))

    def hidden_states(self, batch: dict, visual_override: str | None = None) -> torch.Tensor:
        """Final decoder hidden states [B, L, D] (right-padded batches: positions 0..len-1 are exact)."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        visual = self.visual_embeds(batch["pixel_values"], visual_override, batch.get("pixel_values_semantic"))
        embeds = self.splice(input_ids, visual)
        out = self.llm.get_decoder()(inputs_embeds=embeds, attention_mask=attention_mask, use_cache=False)
        return out.last_hidden_state

    def answer_nll(self, batch: dict, visual_override: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-row summed NLL [B] and answer-token counts [B]; lm_head runs only on answer positions."""
        hidden = self.hidden_states(batch, visual_override)
        targets = batch["labels"].to(self.device)[:, 1:]  # position t predicts token t+1 (HF's internal shift)
        mask = targets != IGNORE_INDEX                      # answer tokens only; prompt, image and pad are -100
        if not bool(mask.any(dim=1).all()):
            raise ValueError("every row needs at least one answer token")
        logits = self.llm.get_output_embeddings()(hidden[:, :-1][mask]).float()
        token_nll = F.cross_entropy(logits, targets[mask], reduction="none")
        # dense [B, T] then a row sum (audit P4): masked_scatter fills row-major, the order ``hidden[:, :-1][mask]``
        # produced, so the sums equal the old index_add ones up to summation order, without CUDA atomic adds
        dense = torch.zeros(mask.shape, device=self.device, dtype=token_nll.dtype).masked_scatter(mask, token_nll)
        return dense.sum(dim=1), mask.sum(dim=1)

    def loss(self, batch: dict) -> torch.Tensor:
        """Token-mean answer NLL over the batch (equals HF's ``labels=`` loss; see the tests)."""
        sums, counts = self.answer_nll(batch)
        return sums.sum() / counts.sum()

    def next_token_logprobs(self, batch: dict, visual_override: str | None = None) -> torch.Tensor:
        """log p(first answer token | image, prompt) for prompt-only batches: [B, V]."""
        hidden = self.hidden_states(batch, visual_override)
        idx = batch["prompt_len"].to(self.device) - 1  # last prompt position: the one that predicts the answer
        h = hidden[torch.arange(hidden.shape[0], device=self.device), idx]
        return torch.log_softmax(fp32_head_logits(self.llm.get_output_embeddings(), h), dim=-1)

    @torch.no_grad()
    def generate(self, batch: dict, max_new_tokens: int, eos_token_id: int, pad_token_id: int) -> torch.Tensor:
        """Greedy decoding from a left-padded prompt-only batch. Returns new token ids [B, T].

        The decoding settings are fully explicit (``greedy_config``): the checkpoint's own
        ``generation_config.json`` (Qwen2.5-Instruct ships sampling and repetition_penalty) is ignored.
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        if bool((attention_mask[:, -1] == 0).any()):
            raise ValueError("generate() needs a left-padded batch")
        embeds = self.splice(input_ids, self.visual_embeds(batch["pixel_values"], None,
                                                           batch.get("pixel_values_semantic")))
        return self.llm.generate(inputs_embeds=embeds, attention_mask=attention_mask, use_model_defaults=False,
                                 generation_config=greedy_config(max_new_tokens, eos_token_id, pad_token_id))


HEAD_CHUNK_ROWS = 16384  # vocabulary rows cast to fp32 at a time; memory only, every logit is the same dot product


def fp32_head_logits(head: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Output-head logits [..., V] computed in float32 from hidden states ``h`` [..., D] (Wave 12, audit P6 / F3).

    The head's own bf16 matmul puts option logits of magnitude 16-32 on a 0.125 grid, so two letters often tie
    exactly and ``pick_letter`` hands the tie to the lowest letter. Casting the head's output afterwards does not undo
    that; the matmul itself has to run in fp32. The weight is cast ``HEAD_CHUNK_ROWS`` rows at a time (a full fp32
    copy of Qwen2.5's 151,936 x 1536 head is 0.93 GB). Under fp32 weights the result equals ``head(h)``.
    Only a plain ``nn.Linear`` head is accepted: a quantised head has no fp32 weight to read, and raises."""
    if type(head) is not nn.Linear:
        raise TypeError(f"fp32 readout needs an nn.Linear output head, got {type(head).__name__}")
    x = h.float()
    parts = []
    for start in range(0, head.weight.shape[0], HEAD_CHUNK_ROWS):
        rows = slice(start, start + HEAD_CHUNK_ROWS)
        parts.append(F.linear(x, head.weight[rows].float(), None if head.bias is None else head.bias[rows].float()))
    return torch.cat(parts, dim=-1)


def greedy_config(max_new_tokens: int, eos_token_id, pad_token_id):
    """Pure greedy decoding (no sampling, no repetition penalty); pass with ``use_model_defaults=False``
    so HF does not refill unset fields from the checkpoint's ``generation_config.json``."""
    from transformers import GenerationConfig

    return GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, repetition_penalty=1.0,
                            eos_token_id=eos_token_id, pad_token_id=pad_token_id)


class ToyTokenizer:
    """Character-level tokenizer with Qwen-style chat specials, for offline tests only."""

    SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")

    def __init__(self):
        self.vocab = list(self.SPECIALS) + ["\n"] + [chr(c) for c in range(32, 127)]
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.pad_token_id = self.tok2id["<|endoftext|>"]
        self.eos_token_id = self.tok2id["<|im_end|>"]
        self.vocab_size = len(self.vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Specials are matched first, then one id per printable ASCII character; anything else raises."""
        ids, i = [], 0
        while i < len(text):
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    ids.append(self.tok2id[sp])
                    i += len(sp)
                    break
            else:
                if text[i] not in self.tok2id:
                    raise KeyError(f"ToyTokenizer has no token for {text[i]!r}")
                ids.append(self.tok2id[text[i]])
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        """Inverse of ``encode``; specials dropped by default."""
        toks = [self.vocab[int(i)] for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if t not in self.SPECIALS]
        return "".join(toks)


def build_tiny_vision(cfg: Cfg, attn_implementation: str | None = None):
    """Tiny random ``Dinov2WithRegistersModel`` (or ``Dinov2Model`` without registers) from ``cfg.tiny``.

    ``attn_implementation="eager"`` is only needed by tools that read attention maps.
    """
    from transformers import Dinov2Config, Dinov2Model, Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    t = cfg.tiny
    torch.manual_seed(cfg.run.seed)
    common = dict(hidden_size=t.vision_hidden, num_hidden_layers=t.vision_layers, num_attention_heads=t.vision_heads,
                  intermediate_size=t.vision_hidden * 2, patch_size=t.patch_size, image_size=cfg.vision.image_size)
    if attn_implementation is not None:
        common["attn_implementation"] = attn_implementation
    if t.num_register_tokens > 0:
        model = Dinov2WithRegistersModel(Dinov2WithRegistersConfig(num_register_tokens=t.num_register_tokens, **common))
    else:
        model = Dinov2Model(Dinov2Config(**common))
    info = {"model_id": "tiny-random-dinov2", "revision": None, "commit": None}
    return model, t.patch_size, t.num_register_tokens, info


def build_tiny_llm(cfg: Cfg):
    """Tiny random ``Qwen2ForCausalLM`` sized to the ``ToyTokenizer`` vocabulary."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    t = cfg.tiny
    torch.manual_seed(cfg.run.seed + 1)
    tokenizer = ToyTokenizer()
    llm_config = Qwen2Config(vocab_size=tokenizer.vocab_size, hidden_size=t.llm_hidden,
                             intermediate_size=t.llm_intermediate, num_hidden_layers=t.llm_layers,
                             num_attention_heads=t.llm_heads, num_key_value_heads=t.llm_kv_heads,
                             max_position_embeddings=4 * cfg.chat.max_length, tie_word_embeddings=True,
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    llm = Qwen2ForCausalLM._from_config(llm_config, attn_implementation=cfg.llm.attn_implementation)
    return llm, tokenizer, {"model_id": "tiny-random-qwen2", "revision": None, "commit": None}


def extract_submodule(model: nn.Module, dotted: str) -> nn.Module:
    """``language_model`` or ``a.b.c`` attribute path; the result must be a causal LM with embeddings."""
    sub = model
    for part in dotted.split("."):
        sub = getattr(sub, part)
    for method in ("get_input_embeddings", "get_output_embeddings", "get_decoder", "generate"):
        if not hasattr(sub, method):
            raise TypeError(f"submodule {dotted!r} ({type(sub).__name__}) has no {method}()")
    return sub


def load_hf_vision(cfg: Cfg, attn_implementation: str | None = None):
    """Public DINOv2 checkpoint at ``vision.revision`` -> (model, patch size, #registers, provenance)."""
    from transformers import AutoModel

    v = cfg.vision
    extra = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    model = AutoModel.from_pretrained(v.model_id, revision=v.revision, dtype=DTYPES[v.dtype], **extra)
    if model.config.model_type not in ("dinov2", "dinov2_with_registers"):
        raise ValueError(f"{v.model_id} is {model.config.model_type}, expected a DINOv2 checkpoint")
    regs = getattr(model.config, "num_register_tokens", 0)
    info = {"model_id": v.model_id, "revision": v.revision, "commit": getattr(model.config, "_commit_hash", None)}
    return model, model.config.patch_size, regs, info


_TEXT_CFG_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_act",
    "max_position_embeddings",
    "initializer_range",
    "rms_norm_eps",
    "use_cache",
    "tie_word_embeddings",
    "rope_theta",
    "use_sliding_window",
    "sliding_window",
    "max_window_layers",
    "attention_dropout",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
)


def qwen25_vl_text_from_vl(vl_model: nn.Module, attn_implementation: str = "sdpa") -> nn.Module:
    """Extract ``model.language_model`` + ``lm_head`` from a Qwen2.5-VL checkpoint into a plain ``Qwen2ForCausalLM``.

    Omits ``rope_scaling`` (M-RoPE) because 1D sequences in M-RoPE reduce identically to standard 1D RoPE;
    all weights are loaded with ``strict=True`` and checked for finiteness.
    """
    inner = getattr(vl_model, "model", None)
    if getattr(inner, "language_model", None) is None or getattr(vl_model, "lm_head", None) is None:
        raise TypeError("vl_model must expose model.language_model and lm_head")
    text_cfg = getattr(vl_model.config, "text_config", None)
    if text_cfg is None:
        text_cfg = vl_model.config
    kwargs = {k: getattr(text_cfg, k) for k in _TEXT_CFG_FIELDS if hasattr(text_cfg, k)}
    qwen2_cfg = Qwen2Config(**kwargs)
    qwen2 = Qwen2ForCausalLM._from_config(qwen2_cfg, attn_implementation=attn_implementation)
    qwen2 = qwen2.to(inner.language_model.embed_tokens.weight.dtype)
    qwen2.model.load_state_dict(inner.language_model.state_dict(), strict=True)
    qwen2.lm_head.load_state_dict(vl_model.lm_head.state_dict(), strict=True)
    if qwen2_cfg.tie_word_embeddings:
        qwen2.tie_weights()
        assert qwen2.get_output_embeddings().weight.data_ptr() == qwen2.get_input_embeddings().weight.data_ptr()
    for name, p in qwen2.state_dict().items():
        if not torch.isfinite(p).all():
            raise ValueError(f"non-finite weights in {name}")
    return qwen2


def load_qwen25_vl_text_as_qwen2(
    model_id: str,
    revision: str,
    dtype: torch.dtype,
    attn_implementation: str,
    trust_remote_code: bool,
    load_in_4bit: bool,
    device: str,
) -> tuple[nn.Module, Any, dict]:
    """Load a HuggingFace Qwen2.5-VL checkpoint, extract its text decoder into ``Qwen2ForCausalLM``, and drop ``visual``."""
    if load_in_4bit:
        raise ValueError("llm.load_in_4bit is not supported for load_mode=qwen25_vl_text")
    vl = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
    )
    commit = getattr(vl.config, "_commit_hash", None)
    llm = qwen25_vl_text_from_vl(vl, attn_implementation=attn_implementation)
    del vl
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, trust_remote_code=trust_remote_code
    )
    assert tokenizer.pad_token_id is not None
    return llm, tokenizer, {"model_id": model_id, "revision": revision, "commit": commit}


def patchify_qwen25_vl(pixel_values, patch_size=14, temporal_patch_size=2, merge_size=2):
    """Patchify still images ``[B, 3, H, W]`` into Qwen2.5-VL's ``(N_patches, 3*T*P*P)`` layout and ``grid_thw [B, 3]``."""
    if pixel_values.ndim != 4:
        raise ValueError(f"pixel_values must be [B, C, H, W], got ndim={pixel_values.ndim}")
    b, c, h, w = pixel_values.shape
    if c != 3:
        raise ValueError(f"expected 3 channels, got {c}")
    unit = patch_size * merge_size
    if h % unit != 0 or w % unit != 0:
        raise ValueError(f"H and W must be divisible by {unit}, got {h}x{w}")
    grid_t = 1
    grid_h = h // patch_size
    grid_w = w // patch_size
    x = pixel_values.unsqueeze(1).repeat(1, temporal_patch_size, 1, 1, 1)
    x = x.reshape(
        b, grid_t, temporal_patch_size, c,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    )
    x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    patches = x.reshape(b * grid_t * grid_h * grid_w, c * temporal_patch_size * patch_size * patch_size)
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]] * b, dtype=torch.long, device=pixel_values.device)
    return patches, grid_thw


class Qwen25VLVisionTower(nn.Module):
    """Frozen wrapper around Qwen2.5-VL's ``model.visual`` (post-merger tokens) matching ``VisionTower.forward_all``."""

    def __init__(self, visual, patch_size, temporal_patch_size, merge_size):
        super().__init__()
        self.model = visual
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size

    def forward_all(self, pixel_values):
        patches_flat, grid_thw = patchify_qwen25_vl(
            pixel_values, self.patch_size, self.temporal_patch_size, self.merge_size
        )
        b = pixel_values.shape[0]
        grid_h = int(grid_thw[0, 1])
        grid_w = int(grid_thw[0, 2])
        gh = grid_h // self.merge_size
        gw = grid_w // self.merge_size
        n_merged = gh * gw
        tokens = self.model(patches_flat, grid_thw=grid_thw)
        if tokens.ndim != 2 or tokens.shape[0] != b * n_merged:
            raise ValueError(f"unexpected vision output shape {tuple(tokens.shape)}, expected ({b * n_merged}, D)")
        d = tokens.shape[-1]
        tokens = tokens.reshape(b, n_merged, d)
        if not torch.isfinite(tokens).all():
            raise FloatingPointError("non-finite values in Qwen2.5-VL vision tokens")
        return tokens.mean(dim=1), tokens.new_empty(b, 0, d), tokens, (gh, gw)

    def forward(self, pixel_values):
        return self.forward_all(pixel_values)[2]


def build_tiny_qwen25_vl_vision(cfg):
    """Tiny random Qwen2.5-VL ``model.visual`` sized from ``cfg.tiny`` for offline CPU probe tests."""
    t = cfg.tiny
    torch.manual_seed(cfg.run.seed)
    patch_size = t.patch_size
    config = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 100,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        },
        vision_config={
            "depth": t.vision_layers,
            "hidden_size": t.vision_hidden,
            "intermediate_size": t.vision_hidden * 2,
            "num_heads": t.vision_heads,
            "out_hidden_size": t.vision_hidden,
            "patch_size": patch_size,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "window_size": patch_size * 2,
            "fullatt_block_indexes": [t.vision_layers - 1],
        },
    )
    m = Qwen2_5_VLForConditionalGeneration(config)
    visual = m.model.visual
    del m
    info = {"model_id": "tiny-random-qwen25-vl-vision", "revision": None, "commit": None}
    return visual, patch_size, 2, 2, info


def load_hf_llm(cfg: Cfg, device: str):
    """Causal LM (or the language submodule of a VLM) + tokenizer at ``llm.revision``; 4-bit if configured."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    m = cfg.llm
    if m.load_mode == "qwen25_vl_text":
        return load_qwen25_vl_text_as_qwen2(
            m.model_id, m.revision, DTYPES[m.dtype], m.attn_implementation,
            m.trust_remote_code, m.load_in_4bit, device,
        )
    kwargs = dict(revision=m.revision, dtype=DTYPES[m.dtype], attn_implementation=m.attn_implementation,
                  trust_remote_code=m.trust_remote_code)
    if m.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=DTYPES[m.dtype])
        kwargs["device_map"] = {"": device}
    if m.load_mode == "causal_lm":
        llm = AutoModelForCausalLM.from_pretrained(m.model_id, **kwargs)
        commit = getattr(llm.config, "_commit_hash", None)
    else:
        full = AutoModel.from_pretrained(m.model_id, **kwargs)
        commit = getattr(full.config, "_commit_hash", None)
        llm = extract_submodule(full, m.submodule)
        del full
    tokenizer = AutoTokenizer.from_pretrained(m.model_id, revision=m.revision, trust_remote_code=m.trust_remote_code)
    if tokenizer.pad_token_id is None:
        raise ValueError(f"{m.model_id} tokenizer has no pad token")
    return llm, tokenizer, {"model_id": m.model_id, "revision": m.revision, "commit": commit}


def build_vision_tower(cfg: Cfg, device: str, attn_implementation: str | None = None) -> tuple[nn.Module, int, dict]:
    """Frozen vision tower on ``device``; returns ``(tower, tokens per image, info)``."""
    v = cfg.vision
    if v.family == "qwen25_vl":
        if cfg.run.backend == "tiny_random":
            visual, patch, tpatch, merge, info = build_tiny_qwen25_vl_vision(cfg)
            visual.to(DTYPES[v.dtype])
        else:
            vl = Qwen2_5_VLForConditionalGeneration.from_pretrained(v.model_id, revision=v.revision, dtype=DTYPES[v.dtype])
            vc = vl.config.vision_config
            visual = vl.model.visual
            patch, tpatch, merge = vc.patch_size, vc.temporal_patch_size, vc.spatial_merge_size
            info = {"model_id": v.model_id, "revision": v.revision, "commit": getattr(vl.config, "_commit_hash", None)}
            del vl
        tower = Qwen25VLVisionTower(visual, patch, tpatch, merge)
        n_visual = (v.image_size // (patch * merge)) ** 2
        freeze(tower)
        tower.to(device)
        assert_frozen(tower, "vision")
        return tower, n_visual, info
    if cfg.run.backend == "tiny_random":
        vision_model, patch, regs, info = build_tiny_vision(cfg, attn_implementation)
        vision_model.to(DTYPES[cfg.vision.dtype])
    else:
        vision_model, patch, regs, info = load_hf_vision(cfg, attn_implementation)
    if v.keep_registers and regs == 0:
        raise ValueError("vision.keep_registers=true but the checkpoint has no register tokens")
    tower = VisionTower(vision_model, patch, regs, v.keep_cls, v.keep_registers, v.patch_pool)
    n_visual = num_visual_tokens(v.image_size, patch, regs, v.keep_cls, v.keep_registers, v.patch_pool)
    freeze(tower)
    tower.to(device)
    assert_frozen(tower, "vision")
    return tower, n_visual, info


def build_stitched_vlm(cfg: Cfg, device: str):
    """Returns ``(model, tokenizer, info)`` with every frozen part frozen and only ``projector.*`` trainable
    (plus the LLM's ``lora_A`` / ``lora_B`` when ``llm.lora`` is configured).

    Dual-encoder configs (``fusion`` present) also build the semantic tower and a ``DualEncoderFusion``
    whose grids come from the two image sizes / patch sizes: DINOv2 (image_size / patch) / patch_pool per
    side, SigLIP / CLIP image_size / patch.
    """
    tower, n_tower, vinfo = build_vision_tower(cfg, device)
    semantic, sinfo = None, None
    if "fusion" in cfg:
        semantic, sem_grid, sinfo = build_semantic_tower(cfg, device)
    if cfg.run.backend == "tiny_random":
        llm, tokenizer, linfo = build_tiny_llm(cfg)
        llm.to(DTYPES[cfg.llm.dtype])
    else:
        llm, tokenizer, linfo = load_hf_llm(cfg, device)
    d_llm = llm.get_input_embeddings().weight.shape[1]
    torch.manual_seed(cfg.run.seed)  # projector init depends on run.seed only
    if semantic is None:
        projector = build_projector(cfg, tower.model.config.hidden_size, d_llm)
        # pixel_shuffle_mlp folds f x f patches into one token; cross_attn_resampler always emits num_queries
        n_visual = projector.num_output_tokens(n_tower)
    else:
        side = cfg.vision.image_size // tower.patch_size // cfg.vision.patch_pool  # keep_cls / registers are off
        geo_grid = (side, side)
        projector = build_fusion(cfg, semantic.model.config.hidden_size, tower.model.config.hidden_size, d_llm,
                                 sem_grid, geo_grid)
        n_visual = projector.num_output_tokens()
    target_rms = None
    if cfg.projector.output_norm != "none":
        target_rms = embedding_rms(llm.get_input_embeddings().weight)
        projector.calibrate(target_rms)
    freeze(llm)
    lora = cfg.llm.lora if "lora" in cfg.llm else None
    lora_modules = []
    if lora is not None:  # after freeze(): only the new lora_A / lora_B require grad
        torch.manual_seed(cfg.run.seed + 2)  # lora_A init depends on run.seed only (lora_B starts at zero)
        lora_modules = inject_lora(llm, list(lora.target_modules), lora.rank, lora.alpha, lora.dropout)
    if not cfg.llm.load_in_4bit:
        llm.to(device)
    projector.to(device=device, dtype=torch.float32)
    model = StitchedVLM(tower, projector, llm, n_visual, semantic)
    if lora is None:
        assert_frozen(llm, "llm")
    elif sorted(n for n, p in llm.named_parameters() if p.requires_grad) != sorted(
            n for n, _ in llm.named_parameters() if is_lora_param(n)):
        raise AssertionError("after LoRA injection the LLM must train exactly its lora_A / lora_B matrices")
    assert_trainable_exact(model, "projector.", lora=lora is not None)
    info = {"vision": vinfo, "llm": linfo, "n_visual_tokens": n_visual,
            "projector_params": sum(p.numel() for p in projector.parameters()), "projector_target_rms": target_rms}
    if lora is not None:
        info["lora"] = {**lora.to_dict(), "modules": lora_modules, "n_modules": len(lora_modules),
                        "params": sum(p.numel() for p in model.lora_parameters())}
    if semantic is not None:
        info["vision_semantic"] = sinfo
        info["fusion"] = {"kind": cfg.fusion.kind, "semantic_grid": list(projector.sem_grid),
                          "vision_grid": list(projector.geo_grid),
                          "target_grid": None if projector.target_grid is None else list(projector.target_grid)}
    return model, tokenizer, info
