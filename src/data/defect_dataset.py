"""Task samples, prompt encoding and batching for the stitched VLM.

Sequence layout (one row)::

    [system/user prefix ids] [IMAGE_TOKEN_ID] * n_visual [user suffix ids] [answer ids] [answer_suffix ids]
    labels: -100 ...                -100 ...              -100 ...          answer ids   answer_suffix ids

``IMAGE_TOKEN_ID`` (-200, the LLaVA convention) is outside every vocabulary; the model replaces those
positions with projected visual tokens, so a row that reaches an embedding table un-spliced fails.
Sequences longer than ``chat.max_length`` raise instead of being truncated.
"""
from __future__ import annotations

import functools
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config import Cfg

IMAGE_TOKEN_ID = -200
IGNORE_INDEX = -100
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
RESAMPLE = {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR}
IMAGE_CACHE_SIZE = 2048  # decoded images kept in RAM (DS-MVTec has 1669 query images; ~0.8 MB each at 518 px)


def label_space(records: list[dict], exclude=()) -> dict[str, list[str]]:
    """category -> sorted defect names (folder names; metadata, not a statistic of any split).

    ``exclude``: ``category/defect`` labels left out, i.e. the held-out types of a Wave 6 run, so their names never
    appear among the classify options."""
    space: dict[str, set[str]] = {}
    for r in records:
        if r["label"] not in exclude:
            space.setdefault(r["category"], set()).add(r["defect"])
    return {c: sorted(v) for c, v in space.items()}


def format_options(options: dict[str, str], option_format: str) -> str:
    """{"A": "Yes.", "B": "No."} -> "A. Yes.\nB. No." with ``prompt.option_format``."""
    return "\n".join(option_format.format(letter=k, text=v) for k, v in options.items())


def classify_options(record_id: str, category: str, space: dict[str, list[str]], seed: int) -> dict[str, str]:
    """Letter -> defect name for one image's classify question: every label of ``category`` (incl. ``good``),
    shuffled with a seed derived from ``seed`` and the record id. Also used offline by
    ``colab/compare_sessions.py`` to map a predicted letter in ``predictions.jsonl`` back to its label."""
    names = list(space[category])
    random.Random(f"{seed}:classify:{record_id}").shuffle(names)
    if len(names) > len(LETTERS):
        raise ValueError(f"category {category} has more labels than option letters")
    return {LETTERS[i]: n for i, n in enumerate(names)}


def build_task_samples(records: list[dict], tasks: list[str], mcq_types: list[str], prompt: Cfg,
                       space: dict[str, list[str]], seed: int, unseen_labels=frozenset()) -> list[dict]:
    """Expand image records into caption / classify / mcq samples (deterministic order).

    caption : answer = the record's caption.
    classify: options = every defect label of the record's category (incl. ``good``), shuffled per image
              with a seed derived from ``seed`` and the sample id, so a letter never encodes a label.
              With ``unseen_labels`` (Wave 6 held-out types, absent from ``space``) such an image keeps the seen
              options of its category and gets ``answer=None``: any option but ``good`` is the correct behaviour.
    mcq     : MMAD's own questions, filtered to ``mcq_types``, in MMAD's option order.
    Every sample keeps ``record_id`` / ``image_relpath`` so all tasks of one image move together.
    """
    samples = []
    for r in records:
        base = {"record_id": r["sample_id"], "image_relpath": r["image_relpath"], "label": r["label"],
                "category": r["category"], "defect": r["defect"], "is_anomalous": r["is_anomalous"]}
        if "caption" in tasks:
            samples.append({**base, "sample_id": f"{r['sample_id']}::caption", "task": "caption",
                            "mcq_type": None, "question": prompt.caption_question, "answer": r["caption"],
                            "options": None})
        if "classify" in tasks:
            options = classify_options(r["sample_id"], r["category"], space, seed)
            if r["label"] in unseen_labels:
                if r["defect"] in options.values():
                    raise ValueError(f"held-out label {r['label']} is among the classify options")
                answer = None
            else:
                answer = LETTERS[list(options.values()).index(r["defect"])]
            samples.append({**base, "sample_id": f"{r['sample_id']}::classify", "task": "classify",
                            "mcq_type": None, "options": options, "answer": answer,
                            "question": prompt.classify_question.format(
                                options=format_options(options, prompt.option_format))})
        if "mcq" in tasks:
            for i, q in enumerate(r["mcq"]):
                if q["type"] not in mcq_types:
                    continue
                if q["answer"] not in q["options"]:
                    raise ValueError(f"{r['sample_id']} mcq {i}: answer {q['answer']!r} not among options")
                samples.append({**base, "sample_id": f"{r['sample_id']}::mcq{i}", "task": "mcq",
                                "mcq_type": q["type"], "options": dict(q["options"]), "answer": q["answer"],
                                "question": prompt.mcq_question.format(
                                    question=q["question"], options=format_options(q["options"], prompt.option_format))})
    return samples


def encode(tokenizer, system: str, question: str, answer: str | None, chat: Cfg, n_visual: int) -> dict:
    """Token ids, labels and attention mask for one sample. ``answer=None`` encodes the prompt only."""
    text = chat.template.format(system=system, question=question)
    pre, post = text.split(chat.image_placeholder)  # the config validator guarantees exactly one
    prompt_ids = (tokenizer.encode(pre, add_special_tokens=False) + [IMAGE_TOKEN_ID] * n_visual
                  + tokenizer.encode(post, add_special_tokens=False))
    answer_ids = [] if answer is None else tokenizer.encode(answer + chat.answer_suffix, add_special_tokens=False)
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > chat.max_length:
        raise ValueError(f"sequence length {len(input_ids)} exceeds chat.max_length={chat.max_length}")
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids),
            "prompt_len": len(prompt_ids)}


def letter_token_ids(tokenizer, letters: str) -> list[int]:
    """Each option letter must be exactly one token, otherwise next-token scoring is ill-defined."""
    ids = []
    for ch in letters:
        tok = tokenizer.encode(ch, add_special_tokens=False)
        if len(tok) != 1:
            raise ValueError(f"option letter {ch!r} is {len(tok)} tokens for this tokenizer")
        ids.append(tok[0])
    return ids


@functools.lru_cache(maxsize=IMAGE_CACHE_SIZE)
def _resized_rgb(path: str, size: int, resample: str, mtime_ns: int, nbytes: int) -> np.ndarray:
    """Decoded, resized uint8 RGB [size, size, 3], cached per (file, size, resample).

    Every image feeds several task samples (caption, classify, MCQs) per epoch, so caching the
    decode + resize removes most of the CPU time between GPU steps. ``mtime_ns`` and ``nbytes`` are
    part of the key, so a file rewritten in place is decoded again. The array is read-only.
    """
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB").resize((size, size), RESAMPLE[resample]), dtype=np.uint8)
    arr.flags.writeable = False
    return arr


def load_image(path: str | Path, vision: Cfg) -> torch.Tensor:
    """RGB -> square resize (no crop: border defects stay in view) -> [0,1] -> mean/std. Returns [3,H,W]."""
    st = os.stat(path)
    arr = _resized_rgb(str(path), vision.image_size, vision.resample, st.st_mtime_ns, st.st_size)
    mean = np.asarray(vision.image_mean, dtype=np.float32)
    std = np.asarray(vision.image_std, dtype=np.float32)
    x = (arr.astype(np.float32) / 255.0 - mean) / std  # [H, W, 3]
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class DefectDataset(Dataset):
    """Items: pixel_values [3,H,W], input_ids/labels/attention_mask lists, and the sample dict.

    With ``vision_semantic`` (dual-encoder configs) every item also holds ``pixel_values_semantic``: the
    same image resized and normalised with the second tower's own size and mean/std.
    """

    def __init__(self, samples: list[dict], image_root: str | Path, tokenizer, system: str, chat: Cfg,
                 vision: Cfg, n_visual: int, with_answer: bool, vision_semantic: Cfg | None = None):
        self.samples, self.image_root = samples, Path(image_root)
        self.tokenizer, self.system, self.chat, self.vision = tokenizer, system, chat, vision
        self.n_visual, self.with_answer, self.vision_semantic = n_visual, with_answer, vision_semantic

    def __len__(self) -> int:
        return len(self.samples)

    def encode_sample(self, s: dict) -> dict:
        """Token ids / labels / mask of one sample (no image I/O); used for the up-front length check."""
        return encode(self.tokenizer, self.system, s["question"], s["answer"] if self.with_answer else None,
                      self.chat, self.n_visual)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        item = self.encode_sample(s)
        path = self.image_root / s["image_relpath"]
        item["pixel_values"] = load_image(path, self.vision)
        if self.vision_semantic is not None:
            item["pixel_values_semantic"] = load_image(path, self.vision_semantic)
        item["sample"] = s
        return item


class ImageRecordDataset(Dataset):
    """One item per image record (no text); used for linear-probe feature extraction."""

    def __init__(self, records: list[dict], image_root: str | Path, vision: Cfg, vision_semantic: Cfg | None = None):
        self.records, self.image_root, self.vision = records, Path(image_root), vision
        self.vision_semantic = vision_semantic

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        path = self.image_root / r["image_relpath"]
        item = {"pixel_values": load_image(path, self.vision), "sample": r}
        if self.vision_semantic is not None:
            item["pixel_values_semantic"] = load_image(path, self.vision_semantic)
        return item


def _stack_semantic(items: list[dict], batch: dict) -> dict:
    """Add ``pixel_values_semantic`` [B, 3, H', W'] when the items carry the second view (all or none)."""
    has = ["pixel_values_semantic" in it for it in items]
    if any(has):
        if not all(has):
            raise ValueError("batch mixes items with and without pixel_values_semantic")
        batch["pixel_values_semantic"] = torch.stack([it["pixel_values_semantic"] for it in items])
    return batch


def collate_images(items: list[dict]) -> dict:
    """Image-only batch for feature extraction: pixel_values [B, 3, H, W] (+ the second view) and the records."""
    return _stack_semantic(items, {"pixel_values": torch.stack([it["pixel_values"] for it in items]),
                                   "samples": [it["sample"] for it in items]})


def collate(items: list[dict], pad_token_id: int, padding_side: str) -> dict:
    """Pad to the longest row. Labels pad with -100 and attention_mask with 0 on either side."""
    if padding_side not in ("left", "right"):
        raise ValueError(f"padding_side must be left or right, got {padding_side!r}")
    width = max(len(it["input_ids"]) for it in items)
    ids, labels, mask, prompt_len = [], [], [], []
    for it in items:
        pad = width - len(it["input_ids"])
        if padding_side == "right":
            ids.append(it["input_ids"] + [pad_token_id] * pad)
            labels.append(it["labels"] + [IGNORE_INDEX] * pad)
            mask.append(it["attention_mask"] + [0] * pad)
            prompt_len.append(it["prompt_len"])
        else:
            ids.append([pad_token_id] * pad + it["input_ids"])
            labels.append([IGNORE_INDEX] * pad + it["labels"])
            mask.append([0] * pad + it["attention_mask"])
            prompt_len.append(it["prompt_len"] + pad)
    return _stack_semantic(items, {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "prompt_len": torch.tensor(prompt_len, dtype=torch.long),
        "pixel_values": torch.stack([it["pixel_values"] for it in items]),
        "samples": [it["sample"] for it in items],
    })
