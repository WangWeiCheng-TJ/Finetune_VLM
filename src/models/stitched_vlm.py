"""Frozen DINOv2 + trainable projector + frozen causal LLM.

Data path for one batch (main config shapes in brackets)::

    pixel_values [B,3,224,224] -> DINOv2 (frozen, no_grad) -> [B, 1+4+256, 768] = [CLS, reg x4, patches]
      -> token selection + optional patch_pool avg-pool   -> [B, 256, 768]
      -> Projector (fp32, the only trainable module)     -> [B, N_vis, 1536]   (N_vis = 256; 361 for the
         518px pixel-shuffle config, where 37x37 patches fold 2x2 into 19x19 tokens)
      -> masked_scatter into the IMAGE_TOKEN_ID positions of the text embeddings [B, L, 1536]
      -> LLM decoder (frozen) -> hidden [B, L, 1536] -> lm_head only where labels != -100

Two backends: ``hf`` loads public checkpoints by id; ``tiny_random`` builds the same HF classes
(``Dinov2WithRegistersModel`` / ``Dinov2Model`` and ``Qwen2ForCausalLM``) from tiny configs with a
character-level ``ToyTokenizer`` (``build_tiny_vision`` / ``build_tiny_llm``), so the whole pipeline
runs offline on CPU.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.config import Cfg
from src.data.defect_dataset import IGNORE_INDEX, IMAGE_TOKEN_ID
from src.models.freeze_guard import assert_frozen, assert_trainable_exact, freeze
from src.models.projector import Projector, build_projector, embedding_rms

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
    """Frozen vision tower + trainable projector + frozen causal LM. ``n_visual`` = tokens per image after
    the projector, i.e. the number of IMAGE_TOKEN_ID slots every input row must contain."""

    def __init__(self, vision: VisionTower, projector: Projector, llm: nn.Module, n_visual: int):
        super().__init__()
        self.vision, self.projector, self.llm, self.n_visual = vision, projector, llm, n_visual

    @property
    def device(self) -> torch.device:
        return self.llm.get_input_embeddings().weight.device

    @property
    def llm_hidden(self) -> int:
        return self.llm.get_input_embeddings().weight.shape[1]

    def train(self, mode: bool = True):
        """Only the projector ever switches to train mode; both frozen ends stay in eval (no dropout)."""
        super().train(mode)
        self.vision.eval()
        self.llm.eval()
        return self

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Frozen vision tokens [B, N_vis, D_vis] in float32."""
        vis_dtype = next(self.vision.parameters()).dtype
        return self.vision(pixel_values.to(self.device, vis_dtype)).float()

    def visual_embeds(self, pixel_values: torch.Tensor, visual_override: str | None = None) -> torch.Tensor:
        """Projected visual tokens [B, N_vis, D_llm]; ``visual_override='zero'`` blanks the image (blind check)."""
        if visual_override == "zero":
            return torch.zeros(pixel_values.shape[0], self.n_visual, self.llm_hidden, device=self.device)
        if visual_override is not None:
            raise ValueError(f"unknown visual_override {visual_override!r}")
        return self.projector(self.encode_images(pixel_values))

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
        embeds = self.splice(input_ids, self.visual_embeds(batch["pixel_values"], visual_override))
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
        rows = mask.nonzero()[:, 0]
        sums = torch.zeros(mask.shape[0], device=self.device, dtype=token_nll.dtype).index_add(0, rows, token_nll)
        return sums, mask.sum(dim=1)

    def loss(self, batch: dict) -> torch.Tensor:
        """Token-mean answer NLL over the batch (equals HF's ``labels=`` loss; see the tests)."""
        sums, counts = self.answer_nll(batch)
        return sums.sum() / counts.sum()

    def next_token_logprobs(self, batch: dict, visual_override: str | None = None) -> torch.Tensor:
        """log p(first answer token | image, prompt) for prompt-only batches: [B, V]."""
        hidden = self.hidden_states(batch, visual_override)
        idx = batch["prompt_len"].to(self.device) - 1  # last prompt position: the one that predicts the answer
        h = hidden[torch.arange(hidden.shape[0], device=self.device), idx]
        return torch.log_softmax(self.llm.get_output_embeddings()(h).float(), dim=-1)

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
        embeds = self.splice(input_ids, self.visual_embeds(batch["pixel_values"]))
        return self.llm.generate(inputs_embeds=embeds, attention_mask=attention_mask, use_model_defaults=False,
                                 generation_config=greedy_config(max_new_tokens, eos_token_id, pad_token_id))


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


def load_hf_llm(cfg: Cfg, device: str):
    """Causal LM (or the language submodule of a VLM) + tokenizer at ``llm.revision``; 4-bit if configured."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    m = cfg.llm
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


def build_vision_tower(cfg: Cfg, device: str, attn_implementation: str | None = None) -> tuple[VisionTower, int, dict]:
    """Frozen vision tower on ``device``; returns ``(tower, tokens per image, info)``."""
    if cfg.run.backend == "tiny_random":
        vision_model, patch, regs, info = build_tiny_vision(cfg, attn_implementation)
        vision_model.to(DTYPES[cfg.vision.dtype])
    else:
        vision_model, patch, regs, info = load_hf_vision(cfg, attn_implementation)
    v = cfg.vision
    if v.keep_registers and regs == 0:
        raise ValueError("vision.keep_registers=true but the checkpoint has no register tokens")
    tower = VisionTower(vision_model, patch, regs, v.keep_cls, v.keep_registers, v.patch_pool)
    n_visual = num_visual_tokens(v.image_size, patch, regs, v.keep_cls, v.keep_registers, v.patch_pool)
    freeze(tower)
    tower.to(device)
    assert_frozen(tower, "vision")
    return tower, n_visual, info


def build_stitched_vlm(cfg: Cfg, device: str):
    """Returns ``(model, tokenizer, info)`` with both ends frozen and only ``projector.*`` trainable."""
    tower, n_visual, vinfo = build_vision_tower(cfg, device)
    if cfg.run.backend == "tiny_random":
        llm, tokenizer, linfo = build_tiny_llm(cfg)
        llm.to(DTYPES[cfg.llm.dtype])
    else:
        llm, tokenizer, linfo = load_hf_llm(cfg, device)
    torch.manual_seed(cfg.run.seed)  # projector init depends on run.seed only
    projector = build_projector(cfg, tower.model.config.hidden_size, llm.get_input_embeddings().weight.shape[1])
    if cfg.projector.output_norm != "none":
        projector.calibrate(embedding_rms(llm.get_input_embeddings().weight))
    n_visual = projector.num_output_tokens(n_visual)  # pixel_shuffle_mlp folds f x f patches into one token
    freeze(llm)
    if not cfg.llm.load_in_4bit:
        llm.to(device)
    projector.to(device=device, dtype=torch.float32)
    model = StitchedVLM(tower, projector, llm, n_visual)
    assert_frozen(llm, "llm")
    assert_trainable_exact(model, "projector.")
    info = {"vision": vinfo, "llm": linfo, "n_visual_tokens": n_visual,
            "projector_params": sum(p.numel() for p in projector.parameters()),
            "projector_target_rms": None if cfg.projector.output_norm == "none" else float(projector.target_rms)}
    return model, tokenizer, info
