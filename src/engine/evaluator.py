"""Metrics and model scoring.

Text metrics use lower-cased ``[a-z0-9]+`` word tokens:
- BLEU-4: corpus-level, uniform 1-4 gram weights, brevity penalty, no smoothing (0 if any n-gram
  precision is 0).
- ROUGE-L: sentence-level LCS F1 (beta = 1), averaged over pairs.
- Keyword hit rate: for each config keyword list (defect location, defect morphology), recall of
  the reference caption's keywords in the generated caption, and precision of the generated ones.

Letter tasks (``classify``, ``mcq``) are scored by next-token log-probabilities restricted to the
sample's option letters, so there is no answer parsing step that could fail or be lenient. The output
head runs in float32 for this readout (``stitched_vlm.fp32_head_logits``, Wave 12): under bf16 the head's own
matmul quantises option logits to a 0.125 grid, and exact ties go to the lowest letter. Each letter metric also
reports ``n_logit_ties``, the samples whose top option log-prob is shared by two or more letters. Each
letter metric is reported with the score a constant guesser would reach on the same samples,
because a blind LLM can reach exactly that floor: the majority class for ``classify``, and per MCQ
type both the most frequent answer letter and the most frequent answer *text*. MMAD shuffles the
Yes/No order of its anomaly-detection question (letter floor ~0.5 on DS-MVTec), but 1226 of the
1669 DS-MVTec queries are defective, so always answering "Yes." scores 0.735 there.

Captions are decoded greedily with explicit settings (``stitched_vlm.greedy_config``); the
checkpoint's ``generation_config.json`` sampling / repetition-penalty defaults are not used.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.defect_dataset import LETTERS, collate, letter_token_ids

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    """Lower-cased ``[a-z0-9]+`` tokens; the single tokenisation shared by every text metric."""
    return _WORD.findall(text.lower())


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu4(hyps: list[str], refs: list[str]) -> float:
    """Corpus BLEU-4 = BP * exp(mean_n log p_n), p_n = clipped n-gram matches / hypothesis n-grams
    summed over the corpus, BP = exp(1 - ref_len / hyp_len) when hyp_len <= ref_len."""
    if len(hyps) != len(refs) or not hyps:
        raise ValueError("BLEU needs equally long, non-empty hypothesis and reference lists")
    clipped, totals = [0] * 4, [0] * 4
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        ht, rt = words(h), words(r)
        hyp_len, ref_len = hyp_len + len(ht), ref_len + len(rt)
        for n in range(1, 5):
            hc, rc = _ngrams(ht, n), _ngrams(rt, n)
            clipped[n - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            totals[n - 1] += max(len(ht) - n + 1, 0)
    if hyp_len == 0 or min(clipped) == 0:
        return 0.0
    log_precision = sum(math.log(clipped[i] / totals[i]) for i in range(4)) / 4
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return brevity * math.exp(log_precision)


def _lcs(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length, O(len(a) * len(b)) dynamic programming with one row."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l_f1(hyp: str, ref: str) -> float:
    """ROUGE-L F1: P = LCS / |hyp|, R = LCS / |ref|, F1 = 2PR / (P + R); 0 for empty text."""
    ht, rt = words(hyp), words(ref)
    if not ht or not rt:
        return 0.0
    lcs = _lcs(ht, rt)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(ht), lcs / len(rt)
    return 2 * p * r / (p + r)


def keyword_hits(hyps: list[str], refs: list[str], keywords: list[str]) -> dict:
    """Keyword recall (reference keywords found in the hypothesis) and precision, pooled over pairs.
    Keywords come from the config, never from caption statistics."""
    vocab = {k.lower() for k in keywords}
    bad = [k for k in vocab if not _WORD.fullmatch(k)]
    if bad:
        raise ValueError(f"keywords must be single [a-z0-9]+ words, got {bad}")
    hit = ref_total = hyp_total = 0
    for h, r in zip(hyps, refs):
        rk, hk = set(words(r)) & vocab, set(words(h)) & vocab
        hit += len(rk & hk)
        ref_total += len(rk)
        hyp_total += len(hk)
    return {"recall": hit / ref_total if ref_total else None, "precision": hit / hyp_total if hyp_total else None,
            "n_reference_keywords": ref_total, "n_generated_keywords": hyp_total}


def caption_metrics(hyps: list[str], refs: list[str], keywords) -> dict:
    """BLEU-4, mean ROUGE-L F1 and (when ``keywords`` is given) location / morphology keyword hits."""
    out = {"bleu4": corpus_bleu4(hyps, refs), "rouge_l_f1": sum(rouge_l_f1(h, r) for h, r in zip(hyps, refs)) / len(refs)}
    if keywords is not None:
        out["keywords_location"] = keyword_hits(hyps, refs, keywords.location)
        out["keywords_morphology"] = keyword_hits(hyps, refs, keywords.morphology)
    return out


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    """Mean per-label F1 over ``labels``; a label with no support and no predictions is left out."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("macro_f1 needs equally long, non-empty label lists")
    scores = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        if tp + fp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0


def accuracy(y_true: list, y_pred: list) -> float:
    """Fraction of exact matches."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("accuracy needs equally long, non-empty lists")
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


class StitchedScorer:
    """Scores samples with a ``StitchedVLM``. ``make_dataset(samples, with_answer)`` builds the dataset."""

    def __init__(self, model, tokenizer, make_dataset, eval_cfg, answer_suffix: str):
        self.model, self.tokenizer, self.make_dataset, self.cfg = model, tokenizer, make_dataset, eval_cfg
        self.letter_ids = dict(zip(LETTERS, letter_token_ids(tokenizer, LETTERS)))
        stop = tokenizer.encode(answer_suffix, add_special_tokens=False)
        if len(stop) != 1:
            raise ValueError(f"chat.answer_suffix {answer_suffix!r} must be a single token to stop generation")
        self.stop_id = stop[0]

    def loader(self, samples: list[dict], with_answer: bool, padding_side: str, batch_size: int) -> DataLoader:
        """Ordered loader; right padding for scoring, left padding for generation."""
        return DataLoader(self.make_dataset(samples, with_answer), batch_size=batch_size, shuffle=False,
                          collate_fn=partial(collate, pad_token_id=self.tokenizer.pad_token_id,
                                             padding_side=padding_side))

    @torch.no_grad()
    def letter_scores(self, samples: list[dict], visual_override: str | None = None) -> dict[str, dict]:
        """sample_id -> {letter: log p(letter | image, prompt)} over that sample's option letters only."""
        out = {}
        for batch in self.loader(samples, False, "right", self.cfg.batch_size):
            logp = self.model.next_token_logprobs(batch, visual_override)
            for row, s in enumerate(batch["samples"]):
                out[s["sample_id"]] = {k: float(logp[row, self.letter_ids[k]]) for k in s["options"]}
        return out

    @torch.no_grad()
    def generate(self, samples: list[dict]) -> dict[str, str]:
        """sample_id -> greedy caption (special tokens removed)."""
        out = {}
        for batch in self.loader(samples, False, "left", self.cfg.gen_batch_size):
            new = self.model.generate(batch, self.cfg.caption_max_new_tokens, self.stop_id, self.tokenizer.pad_token_id)
            for row, s in enumerate(batch["samples"]):
                out[s["sample_id"]] = self.tokenizer.decode(new[row].tolist(), skip_special_tokens=True).strip()
        return out

    @torch.no_grad()
    def answer_nll(self, samples: list[dict], visual_override: str | None = None) -> dict[str, float]:
        """Mean per-token NLL of each sample's reference answer (teacher forcing)."""
        out = {}
        for batch in self.loader(samples, True, "right", self.cfg.batch_size):
            sums, counts = self.model.answer_nll(batch, visual_override)
            for row, s in enumerate(batch["samples"]):
                out[s["sample_id"]] = float(sums[row] / counts[row])
        return out


def native_messages(system: str, question: str) -> list[dict]:
    """System + user turn (one image, then the question) for a native VLM's own chat template; shared by the
    scorer and the Wave 7 LoRA trainer (``native_trainer.py``), so training and evaluation prompts are identical."""
    return [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]


class NativeVLMScorer:
    """Native VLM baseline: a complete pretrained VLM (zero-shot, or with Wave 7 LoRA) answers the same questions on
    the same test images.

    Uses the model's own chat template and image processor (one sample per forward pass); letter
    scoring reads the next-token distribution right after the generation prompt, as for the
    stitched model.
    """

    def __init__(self, model, processor, image_root, system: str, eval_cfg):
        self.model, self.processor, self.system, self.cfg = model, processor, system, eval_cfg
        self.image_root = Path(image_root)
        self.letter_ids = dict(zip(LETTERS, letter_token_ids(processor.tokenizer, LETTERS)))

    def _inputs(self, s: dict):
        """The VLM's own chat template + processor on one image (no shared batching with the stitched model)."""
        from PIL import Image

        messages = native_messages(self.system, s["question"])
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        with Image.open(self.image_root / s["image_relpath"]) as im:
            image = im.convert("RGB")
        return self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)

    @torch.no_grad()
    def letter_scores(self, samples: list[dict], visual_override: str | None = None) -> dict[str, dict]:
        if visual_override is not None:
            raise ValueError("visual_override is not supported for the native VLM baseline")
        from src.models.stitched_vlm import fp32_head_logits

        out = {}
        for s in samples:
            head_in = []  # the lm_head input of this forward pass, re-read below in fp32 (Wave 12, audit P6)
            handle = self.model.lm_head.register_forward_pre_hook(lambda _m, args: head_in.append(args[0]))
            try:
                self.model(**self._inputs(s))
            finally:
                handle.remove()
            if len(head_in) != 1:
                raise RuntimeError(f"expected one lm_head call per forward pass, got {len(head_in)}")
            logp = torch.log_softmax(fp32_head_logits(self.model.lm_head, head_in[0][0, -1]), dim=-1)
            out[s["sample_id"]] = {k: float(logp[self.letter_ids[k]]) for k in s["options"]}
        return out

    @torch.no_grad()
    def answer_nll(self, samples: list[dict], visual_override: str | None = None) -> dict[str, float]:
        """Mean per-token NLL of each sample's ``answer`` (teacher forcing), on the loss positions of the Wave 7
        trainer (``native_trainer.encode_native_sample`` / ``answer_nll``), like ``StitchedScorer.answer_nll``."""
        if visual_override is not None:
            raise ValueError("visual_override is not supported for the native VLM baseline")
        from src.engine import native_trainer  # lazy: native_trainer imports native_messages from this module

        out = {}
        for s in samples:
            inputs, n_prompt = native_trainer.encode_native_sample(self.processor, self.image_root, self.system, s,
                                                                   self.model.device)
            nll, count = native_trainer.answer_nll(self.model, inputs, n_prompt)
            out[s["sample_id"]] = float(nll) / count
        return out

    @torch.no_grad()
    def generate(self, samples: list[dict]) -> dict[str, str]:
        """Pure greedy captions; stop/pad tokens come from the checkpoint, nothing else does."""
        from src.models.stitched_vlm import greedy_config

        gen_cfg = greedy_config(self.cfg.caption_max_new_tokens, self.model.generation_config.eos_token_id,
                                self.model.generation_config.pad_token_id)
        out = {}
        for s in samples:
            inputs = self._inputs(s)
            ids = self.model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            new = ids[0, inputs["input_ids"].shape[1]:]
            out[s["sample_id"]] = self.processor.tokenizer.decode(new, skip_special_tokens=True).strip()
        return out


def load_native_vlm(cfg, device: str):
    """Complete pretrained VLM (e.g. Qwen2.5-VL-3B-Instruct) in eval mode, with its processor."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    n = cfg.native_vlm
    dtypes = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    model = AutoModelForImageTextToText.from_pretrained(n.model_id, revision=n.revision, dtype=dtypes[n.dtype],
                                                        attn_implementation=n.attn_implementation).to(device).eval()
    processor = AutoProcessor.from_pretrained(n.model_id, revision=n.revision, min_pixels=n.min_pixels,
                                              max_pixels=n.max_pixels)
    info = {"model_id": n.model_id, "revision": n.revision, "commit": getattr(model.config, "_commit_hash", None)}
    return model, processor, info


def pick_letter(scores: dict[str, float]) -> str:
    return max(sorted(scores), key=lambda k: scores[k])  # sorted() makes ties deterministic (lowest letter)


def is_logit_tie(scores: dict[str, float]) -> bool:
    """True when two or more letters share the top log-prob exactly, i.e. ``pick_letter`` decided by letter order."""
    top = max(scores.values())
    return sum(v == top for v in scores.values()) > 1


def evaluate_samples(scorer, samples: list[dict], eval_cfg) -> tuple[dict, list[dict]]:
    """Run every task present in ``samples``; returns (metrics, per-sample predictions)."""
    metrics: dict = {"n_samples": {}}
    predictions: list[dict] = []
    by_task: dict[str, list[dict]] = {}
    for s in samples:
        by_task.setdefault(s["task"], []).append(s)

    if "caption" in by_task:
        caps = by_task["caption"]
        gen = scorer.generate(caps)
        hyps, refs = [gen[s["sample_id"]] for s in caps], [s["answer"] for s in caps]
        metrics["caption"] = caption_metrics(hyps, refs, eval_cfg.keywords)
        metrics["n_samples"]["caption"] = len(gen)
        predictions += [{"sample_id": s["sample_id"], "task": "caption", "label": s["label"],
                         "reference": s["answer"], "generated": gen[s["sample_id"]]} for s in caps]

    for task in ("classify", "mcq"):
        if task not in by_task:
            continue
        items = by_task[task]
        scores = scorer.letter_scores(items)
        preds = {sid: pick_letter(sc) for sid, sc in scores.items()}
        n_ties = sum(is_logit_tie(sc) for sc in scores.values())
        metrics["n_samples"][task] = len(scores)
        if task == "classify":
            y_true = [s["label"] for s in items]
            y_pred = [f"{s['category']}/{s['options'][preds[s['sample_id']]]}" for s in items]
            # Macro-F1 over the labels a sample can answer: a held-out (Wave 6) image has answer None and only
            # counts as a false positive of whatever seen label it was put under
            labels = sorted({s["label"] for s in items if s["answer"] is not None})
            anomalous_pred = [p.split("/", 1)[1] != "good" for p in y_pred]
            metrics["classify"] = {
                "macro_f1": macro_f1(y_true, y_pred, labels), "accuracy": accuracy(y_true, y_pred),
                "anomaly_accuracy": accuracy([s["is_anomalous"] for s in items], anomalous_pred),
                "majority_class_accuracy": Counter(y_true).most_common(1)[0][1] / len(y_true),
                "n_logit_ties": n_ties,
            }
            n_unseen = sum(s["answer"] is None for s in items)
            if n_unseen:
                metrics["classify"]["n_held_out_samples"] = n_unseen
        else:
            per_type: dict[str, list[bool]] = {}
            answers: dict[str, Counter] = {}
            answer_texts: dict[str, Counter] = {}
            for s in items:
                per_type.setdefault(s["mcq_type"], []).append(preds[s["sample_id"]] == s["answer"])
                answers.setdefault(s["mcq_type"], Counter())[s["answer"]] += 1
                answer_texts.setdefault(s["mcq_type"], Counter())[s["options"][s["answer"]].strip().lower()] += 1
            metrics["mcq"] = {"accuracy": sum(map(sum, per_type.values())) / len(items),
                              "accuracy_by_type": {k: sum(v) / len(v) for k, v in sorted(per_type.items())},
                              "constant_letter_accuracy_by_type": {k: c.most_common(1)[0][1] / sum(c.values())
                                                                   for k, c in sorted(answers.items())},
                              "constant_text_accuracy_by_type": {k: c.most_common(1)[0][1] / sum(c.values())
                                                                 for k, c in sorted(answer_texts.items())},
                              "n_by_type": {k: len(v) for k, v in sorted(per_type.items())},
                              "n_logit_ties": n_ties}
        for s in items:
            predictions.append({"sample_id": s["sample_id"], "task": task, "label": s["label"],
                                "mcq_type": s["mcq_type"], "answer": s["answer"], "predicted": preds[s["sample_id"]],
                                "letter_logprobs": scores[s["sample_id"]]})
    return metrics, predictions
