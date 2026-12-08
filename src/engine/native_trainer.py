"""Wave 7: LoRA fine-tuning of a complete native VLM (Qwen2.5-VL-3B-Instruct), the fair counterpart of the stitch runs.

The zero-shot native baseline (``baseline_native_vlm_zero.yaml``) never saw a training image, while every stitch run
trained on the train split for 2 epochs. ``baseline_native_vlm_lora.yaml`` closes that gap: the same group split, the
same caption / classify / MCQ samples and prompts, 2 epochs, effective batch ``train.batch_size x train.grad_accum``
= 16, ``select_by=val_loss``, and the same ``NativeVLMScorer`` + ``evaluate_samples`` evaluation afterwards.

What trains: ``lora_A`` / ``lora_B`` (``src/models/lora.py``, no ``peft``) on the ``native_vlm.lora.target_modules``
linear layers (``q_proj`` / ``v_proj``) of the language model only. Every base weight stays frozen and is audited:

- the parts are taken from the module names (``model.visual.`` = vision tower + merger, ``model.language_model.`` =
  base LLM, ``lm_head.``, anything else under ``other``), so the digests cover every tensor of the model by
  construction;
- per-tensor SHA256 of every non-LoRA tensor before the first step and after model selection must be identical
  (``freeze_guard.freeze_audit`` raises naming the tensors that changed);
- at every optimizer step the trainable set must be exactly the LoRA matrices, the optimizer must hold exactly them,
  and no base tensor may hold ``.grad``.

Sequence layout (one sample per forward pass, like the scorer)::

    processor(chat_template(system, user[image, question], add_generation_prompt=True) + answer turn)
    loss positions: the tokens after the prompt (answer text + the template's end-of-turn tokens)

The prompt part is the exact text the scorer feeds at evaluation time (``evaluator.native_messages``); the processor
is run on the prompt alone as well and its ids must be a prefix of the full sequence, so image-token expansion and
tokenisation can never shift the loss mask. A micro-batch of ``train.batch_size`` samples is one token-mean NLL
(the stitch trainer's loss), computed sample by sample: each sample's summed NLL is divided by the micro-batch's
answer-token count before ``backward``, so only one sample's graph is alive at a time.
"""
from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path

import torch
from torch import nn

from src.engine.evaluator import native_messages
from src.engine.trainer import lr_lambda, make_grad_scaler
from src.models.freeze_guard import assert_no_frozen_grads, changed_tensors, freeze_audit, tensor_fingerprints
from src.models.lora import LoRALinear, inject_lora, is_lora_param, load_lora_state, lora_state_dict

# module-name prefix -> audit part (transformers 4.57 layout of Qwen2_5_VLForConditionalGeneration)
PART_PREFIXES = (("vision", "model.visual."), ("llm", "model.language_model."), ("lm_head", "lm_head."))


def native_parts(model: nn.Module) -> dict[str, nn.Module]:
    """``{"vision": model.model.visual, "llm": model.model.language_model}``; raises for any other layout."""
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "visual") or not hasattr(inner, "language_model"):
        raise TypeError(f"{type(model).__name__} does not have model.visual and model.language_model "
                        "(the Qwen2.5-VL layout of transformers 4.57)")
    return {"vision": inner.visual, "llm": inner.language_model}


def native_frozen_digests(model: nn.Module) -> dict[str, dict[str, str]]:
    """Per-tensor SHA256 of every non-LoRA parameter and buffer of the whole model, grouped by ``PART_PREFIXES``.

    Tensors under no known prefix go to ``other``; empty groups are dropped (a tied ``lm_head.weight`` is hashed once,
    under ``llm``). Every tensor of the model lands in exactly one group."""
    groups: dict[str, dict[str, str]] = {name: {} for name, _ in PART_PREFIXES}
    groups["other"] = {}
    for name, digest in tensor_fingerprints(model, exclude_lora=True).items():
        part = next((p for p, prefix in PART_PREFIXES if name.startswith(prefix)), "other")
        groups[part][name] = digest
    return {k: v for k, v in groups.items() if v}


def lora_digests(model: nn.Module) -> dict[str, str]:
    """Per-tensor SHA256 of the LoRA matrices only."""
    return {n: d for n, d in tensor_fingerprints(model).items() if is_lora_param(n)}


def assert_only_lora_trainable(model: nn.Module) -> list[nn.Parameter]:
    """The parameters requiring grad are exactly the (non-empty) set of LoRA matrices; returns them."""
    named = list(model.named_parameters())
    outside = [n for n, p in named if p.requires_grad and not is_lora_param(n)]
    if outside:
        raise AssertionError(f"native VLM parameters outside LoRA require grad: {outside[:5]}")
    frozen_lora = [n for n, p in named if is_lora_param(n) and not p.requires_grad]
    if frozen_lora:
        raise AssertionError(f"LoRA parameters do not require grad: {frozen_lora[:5]}")
    params = [p for n, p in named if is_lora_param(n)]
    if not params:
        raise AssertionError("the native VLM has no LoRA parameters")
    return params


def set_lora_dropout(model: nn.Module, training: bool) -> None:
    """Base model always in eval mode; only the LoRA branches' dropout follows ``training``."""
    model.eval()
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.dropout.train(training)


def chat_texts(processor, system: str, question: str, answer: str) -> tuple[str, str]:
    """(prompt text, prompt + answer turn) from the processor's chat template; the first must prefix the second."""
    messages = native_messages(system, question)
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    full = processor.apply_chat_template(
        messages + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}],
        add_generation_prompt=False, tokenize=False)
    if not full.startswith(prompt) or len(full) == len(prompt):
        raise ValueError("the chat template does not render the answer turn after the generation prompt")
    return prompt, full


def encode_native_sample(processor, image_root: Path, system: str, s: dict, device) -> tuple[dict, int]:
    """Processor inputs of prompt + answer for one sample and the prompt length in tokens (image tokens included)."""
    from PIL import Image

    if s["answer"] is None:
        raise ValueError(f"{s['sample_id']} has no reference answer to train on")
    prompt, full = chat_texts(processor, system, s["question"], s["answer"])
    with Image.open(Path(image_root) / s["image_relpath"]) as im:
        image = im.convert("RGB")
    inputs = processor(text=[full], images=[image], return_tensors="pt")
    prompt_ids = processor(text=[prompt], images=[image], return_tensors="pt")["input_ids"][0]
    ids = inputs["input_ids"][0]
    n = int(prompt_ids.shape[0])
    if ids.shape[0] <= n or not torch.equal(ids[:n], prompt_ids):
        raise ValueError(f"{s['sample_id']}: prompt token ids are not a prefix of prompt + answer")
    return inputs.to(device), n


def answer_nll(model: nn.Module, inputs, n_prompt: int) -> tuple[torch.Tensor, int]:
    """Summed NLL (float32) of the tokens after the prompt, and their count. Position t predicts token t + 1."""
    logits = model(**inputs).logits[0]                       # [L, V]
    targets = inputs["input_ids"][0, n_prompt:]              # [A]
    logp = torch.log_softmax(logits[n_prompt - 1:-1].float(), dim=-1)  # [A, V]
    return -logp.gather(1, targets[:, None]).sum(), int(targets.numel())


@torch.no_grad()
def mean_native_nll(model, processor, samples: list[dict], image_root: Path, system: str) -> tuple[float, int]:
    """Token-weighted mean answer NLL over ``samples`` and the number of samples seen."""
    total, tokens, n = 0.0, 0, 0
    for s in samples:
        inputs, n_prompt = encode_native_sample(processor, image_root, system, s, model.device)
        nll, count = answer_nll(model, inputs, n_prompt)
        total, tokens, n = total + float(nll), tokens + count, n + 1
    return total / tokens, n


def train_native_vlm_lora(model, processor, train_samples: list[dict], val_samples: list[dict], image_root,
                          system: str, train_cfg, lora_cfg, seed: int, log=print,
                          step_log_path: str | Path | None = None, on_epoch_best=None) -> dict:
    """Inject LoRA into the language model of ``model``, train it in place, select the best epoch, audit the rest.

    ``model``: a native VLM with the ``native_parts`` layout and a ``device`` attribute; ``processor``: its processor
    (``apply_chat_template``, ``__call__(text, images, return_tensors)``). ``train_cfg`` is the ``train`` section and
    ``lora_cfg`` the ``native_vlm.lora`` section. ``on_epoch_best(epoch, val_nll)`` is called whenever the tracked
    checkpoint updates (the pipeline writes ``lora.pt`` there). Test samples never enter this function.

    Returns history, per-step log, sample counts, the injected module names and the freeze audit (raises on any
    changed base tensor), whose ``lora`` record counts the LoRA tensors and how many of them training moved.
    """
    precision = train_cfg.precision
    if precision == "bf16" and model.device.type == "cuda" and not torch.cuda.is_bf16_supported(
            including_emulation=False):
        raise RuntimeError("train.precision=bf16 but this GPU has no native bf16 (e.g. T4); use fp16")
    if any(is_lora_param(n) for n, _ in model.named_parameters()):
        raise ValueError("the native VLM already carries LoRA matrices")
    for s in train_samples + val_samples:  # fail fast on the template before any GPU time is spent
        if s["answer"] is None:
            raise ValueError(f"{s['sample_id']} has no reference answer to train on")
        chat_texts(processor, system, s["question"], s["answer"])

    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)  # lora_A init depends on run.seed only
    wrapped = inject_lora(native_parts(model)["llm"], list(lora_cfg.target_modules), lora_cfg.rank, lora_cfg.alpha,
                          lora_cfg.dropout)
    lora_params = assert_only_lora_trainable(model)
    digests_before = native_frozen_digests(model)  # base tensors after injection (they keep their storage)
    lora_start = lora_digests(model)

    opt = torch.optim.AdamW(lora_params, lr=lora_cfg.lr, weight_decay=train_cfg.weight_decay)
    if {id(p) for g in opt.param_groups for p in g["params"]} != {id(p) for p in lora_params}:
        raise AssertionError("optimizer does not hold exactly the LoRA parameters")
    n_micro = math.ceil(len(train_samples) / train_cfg.batch_size)
    steps_per_epoch = math.ceil(n_micro / train_cfg.grad_accum)
    total_steps = steps_per_epoch * train_cfg.epochs
    warmup = int(train_cfg.warmup_ratio * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(lr_lambda, total=total_steps, warmup=warmup, scheduler=train_cfg.scheduler))
    scaler, scaler_settings = make_grad_scaler(model.device.type, train_cfg)  # Wave 12: shared fp16 settings
    gen = torch.Generator().manual_seed(seed)

    history, step_log, best_val, best_state, overflow_skips, step = [], [], math.inf, None, 0, 0
    samples_per_epoch, val_samples_per_epoch = [], []
    for epoch in range(train_cfg.epochs):
        set_lora_dropout(model, True)
        order = torch.randperm(len(train_samples), generator=gen).tolist()
        seen, micro, running, window = 0, 0, 0.0, []
        opt.zero_grad(set_to_none=True)
        for start in range(0, len(order), train_cfg.batch_size):
            batch = [train_samples[i] for i in order[start:start + train_cfg.batch_size]]
            encoded = [encode_native_sample(processor, image_root, system, s, model.device) for s in batch]
            n_tokens = sum(int(inp["input_ids"].shape[1]) - n for inp, n in encoded)
            batch_nll = 0.0
            for inputs, n_prompt in encoded:
                nll, _ = answer_nll(model, inputs, n_prompt)
                if not torch.isfinite(nll):
                    raise FloatingPointError(f"non-finite loss {float(nll)} at epoch {epoch} step {step}")
                scaler.scale(nll / n_tokens / train_cfg.grad_accum).backward()
                batch_nll += float(nll)
            loss = batch_nll / n_tokens  # token-mean answer NLL of this micro-batch
            seen += len(batch)
            micro += 1
            running += loss
            window.append(loss)
            if micro % train_cfg.grad_accum == 0 or seen == len(train_samples):
                assert_only_lora_trainable(model)
                assert_no_frozen_grads(model, "native_vlm", allow_lora=True)
                scaler.unscale_(opt)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, train_cfg.grad_clip))
                scale_before = scaler.get_scale() if scaler.is_enabled() else None
                lr_used = sched.get_last_lr()[0]
                scaler.step(opt)
                scaler.update()
                skipped = scaler.is_enabled() and scaler.get_scale() < scale_before
                if skipped:
                    overflow_skips += 1
                    if overflow_skips > train_cfg.max_overflow_skips:
                        raise FloatingPointError(f"{overflow_skips} fp16 overflow skips > train.max_overflow_skips")
                else:
                    sched.step()
                opt.zero_grad(set_to_none=True)
                bad = [n for n, p in model.named_parameters() if is_lora_param(n) and not torch.isfinite(p).all()]
                if bad:
                    raise FloatingPointError(f"non-finite LoRA weights {bad[:3]} after step {step}")
                step += 1
                rec = {"step": step, "epoch": epoch, "loss": sum(window) / len(window), "lr": lr_used,
                       "grad_norm": grad_norm if math.isfinite(grad_norm) else None, "skipped": bool(skipped),
                       "loss_scale": scale_before}  # null under bf16 / fp32
                step_log.append(rec)
                if step_log_path is not None:
                    with open(step_log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                window = []
                if step % train_cfg.log_every == 0:
                    log(f"epoch {epoch} step {step}/{total_steps} loss {running / micro:.4f} lr {lr_used:.2e}")
        if seen != len(train_samples):
            raise AssertionError(f"epoch {epoch} saw {seen} samples, the train split has {len(train_samples)}")
        samples_per_epoch.append(seen)
        set_lora_dropout(model, False)
        val_nll, val_seen = mean_native_nll(model, processor, val_samples, image_root, system)
        if val_seen != len(val_samples):
            raise AssertionError(f"validation saw {val_seen} samples, the val split has {len(val_samples)}")
        if not math.isfinite(val_nll):
            raise FloatingPointError(f"non-finite validation NLL {val_nll} after epoch {epoch}")
        val_samples_per_epoch.append(val_seen)
        history.append({"epoch": epoch, "train_loss_mean": running / max(1, micro), "val_nll": val_nll,
                        "optimizer_steps": step})
        log(f"epoch {epoch} done: train {running / max(1, micro):.4f} val {val_nll:.4f}")
        if train_cfg.select_by == "val_loss" and val_nll < best_val:
            best_val, best_state = val_nll, lora_state_dict(model)
            if on_epoch_best is not None:
                on_epoch_best(epoch, val_nll)
        elif train_cfg.select_by == "last" and on_epoch_best is not None:
            on_epoch_best(epoch, val_nll)
    if train_cfg.select_by == "val_loss":
        load_lora_state(model, best_state)
    set_lora_dropout(model, False)
    audit = freeze_audit(digests_before, native_frozen_digests(model))  # raises on any changed base tensor
    lora_end = lora_digests(model)
    audit["scope"] = "lora_injection_to_model_selection"
    audit["trainable"] = "lora_only"
    audit["lora"] = {"excluded_from_frozen_digests": True, "n_tensors": len(lora_end), "n_modules": len(wrapped),
                     "target_modules": list(lora_cfg.target_modules),
                     "n_parameters": int(sum(p.numel() for p in lora_params)),
                     "n_changed_in_training": len(changed_tensors(lora_start, lora_end))}
    return {"history": history, "step_log": step_log, "optimizer_steps": step, "overflow_skips": overflow_skips,
            "samples_per_epoch": samples_per_epoch, "val_samples_per_epoch": val_samples_per_epoch,
            "best_val_nll": best_val if best_state is not None else None, "lora_modules": wrapped,
            "freeze_audit": audit, "grad_scaler": scaler_settings}
