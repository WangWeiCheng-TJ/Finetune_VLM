"""Prompt-conditioned and 1-shot open-set verification of the Wave 6 held-out (unseen) defect types.

    python scripts/eval_promptable_oneshot.py --config configs/unseen_dinov2_resampler_hires518_2stage_lora.yaml
        --data-dir <dataset cache root> --device cuda --out results/<session>/promptable_oneshot.json
        [--settings configs/eval/eval_promptable_oneshot.yaml] [--native-config configs/baseline_native_vlm_zero.yaml]
        [--stitch-run-dir results/<session>/<stitch run>] [--arms native_zeroshot native_oneshot ...]
        [--overlay FILE ...] [--local-mirror DIR | --hf-cache-dir DIR]

Question: given a defect type C the model was never trained on, can it verify "does this image show C?", and does the
verdict follow the prompt? RetailNext-style: the condition is named in the prompt (0-shot) and / or shown by one
reference image (1-shot). One binary verification episode per held-out type C and reference draw:

- Positive            test images of C (the reference image's merged group is removed from the queries).
- Easy negative       test normal images of C's object category.
- Hard negative       test images of the *seen* defect types of the same category (held-out types excluded).
- Calibration         val normal images of the category: the only data any threshold is locked on.

Arms, one clean ``VerificationScorer`` each (``score(requests) -> margin``, higher = "C is present"):

- ``native_zeroshot``  Qwen2.5-VL-3B, text condition only, query image + 2-option Yes/No letter question.
- ``native_oneshot``   the same model, multi-image visual prompt [positive ref, normal ref, query] + the same question.
- ``stitch_zeroshot``  the fine-tuned Stitched VL-3B (a finished stitch run) on the same 0-shot prompt: does the
                       fine-tuning keep the promptability of the LM?
- ``dinov2_oneshot``   frozen DINOv2, cosine to the 1-shot prototypes, no LM and no prompt.

The LM arms read the Yes/No answer as a 2-option letter question, so ``NativeVLMScorer`` / ``StitchedScorer`` letter
scoring is reused unchanged; the score is ``log p(Yes) - log p(No)`` over the two letters (the order of Yes / No is
shuffled per request). The 1-shot LM prompt names the condition as well, so the 0-shot vs 1-shot difference isolates
the visual reference.

Metrics per arm (macro over types, mean over reference draws, std over draws reported next to it):

- Pos-vs-Normal and Pos-vs-HardNeg: AUROC; balanced accuracy and recall / FPR at the natural threshold
  (``metrics.natural_threshold``) and at the thresholds locked on val normals at ``metrics.fpr_budgets`` (5 % and
  10 %: the (k+1)-th largest val normal score, ``unseen_eval.lock_threshold``). ``pooled`` locks one threshold per
  draw over all types' val normals, ``per_episode`` one per type; ``metrics.headline_scope`` picks the headline.
- Counterfactual prompt swap on the positive queries (LM arms): the same image under a wrong-condition prompt (another
  seen defect type of the category) and under the negated prompt ("free of C?"). ?NLL = NLL(Yes | counterfactual) -
  NLL(Yes | true prompt), the 2-way renormalised letter distribution, positive when the answer depends on the prompt;
  flip rate = share of images whose Yes / No decision changes (also given the true prompt answered Yes). DINOv2 has no
  prompt and reports no swap.

All episode building, prompt formatting, thresholding and metric aggregation are pure functions of records and score
dicts (no model, no GPU); only the ``build_*_scorer`` functions and ``main`` load weights. No error is caught: a
missing checkpoint or a count mismatch stops the invocation, so run an arm that cannot start separately with
``--arms``. A held-out type that cannot form an episode is listed under ``skipped_types`` / ``deviations`` and the
type count is asserted (``expected.n_held_out_types``).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import string
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import read_yaml  # noqa: E402
from src.data.defect_dataset import LETTERS, format_options  # noqa: E402
from src.engine.evaluator import NativeVLMScorer  # noqa: E402
from src.engine.unseen_eval import auroc, lock_threshold  # noqa: E402

ARMS = ("native_zeroshot", "native_oneshot", "stitch_zeroshot", "dinov2_oneshot")
SPLIT_NAMES = ("train", "val", "test")
CONTRASTS = (("pos_vs_normal", "easy_neg"), ("pos_vs_hard_neg", "hard_neg"))
SWAP_KINDS = ("wrong_condition", "negated")
SCOPES = ("pooled", "per_episode")


# ---------------------------------------------------------------- settings

SETTINGS_SPEC = {
    "run": {"name": str, "seed": int},
    "expected": {"n_held_out_types": int},
    "episodes": {"n_ref_draws": int, "min_positives": int, "min_easy_negatives": int, "min_hard_negatives": int,
                 "min_val_normals": int, "positive_ref_split": frozenset(SPLIT_NAMES),
                 "normal_ref_split": frozenset(SPLIT_NAMES), "query_split": frozenset(SPLIT_NAMES),
                 "calibration_split": frozenset(SPLIT_NAMES)},
    "metrics": {"fpr_budgets": list, "natural_threshold": (int, float), "headline_scope": frozenset(SCOPES)},
    "prompts": {"condition_question": str, "negated_question": str, "ref_pos_text": str, "ref_normal_text": str,
                "query_text": str, "yes_text": str, "no_text": str, "option_seed": int},
    "dinov2": {"pooling": list, "score": frozenset(("diff", "pos_cos"))},
}
TEMPLATE_FIELDS = {"condition_question": {"object", "condition"}, "negated_question": {"object", "condition"},
                   "ref_pos_text": {"object", "condition"}, "ref_normal_text": {"object"}}


def _check_section(data, spec, path: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{path or 'settings'} must be a mapping, got {type(data).__name__}")
    unknown, missing = sorted(set(data) - set(spec)), sorted(set(spec) - set(data))
    if unknown or missing:
        raise ValueError(f"{path or 'settings'}: unknown keys {unknown}, missing keys {missing}")
    for key, want in spec.items():
        where, value = f"{path}.{key}".lstrip("."), data[key]
        if isinstance(want, dict):
            _check_section(value, want, where)
        elif isinstance(want, frozenset):
            if value not in want:
                raise ValueError(f"{where} must be one of {sorted(want)}, got {value!r}")
        elif isinstance(value, bool) or not isinstance(value, want):
            raise ValueError(f"{where} must be {want}, got {value!r}")


def validate_settings(raw: dict) -> dict:
    """Strict schema + cross checks of the settings mapping; returns it unchanged."""
    _check_section(raw, SETTINGS_SPEC, "")
    ep, m, p = raw["episodes"], raw["metrics"], raw["prompts"]
    if ep["n_ref_draws"] < 1 or min(ep["min_positives"], ep["min_easy_negatives"], ep["min_hard_negatives"],
                                    ep["min_val_normals"]) < 1:
        raise ValueError("episodes.n_ref_draws and every episodes.min_* must be >= 1")
    if ep["query_split"] == ep["calibration_split"]:
        raise ValueError("episodes.calibration_split must differ from episodes.query_split")
    if ep["normal_ref_split"] in (ep["query_split"], ep["calibration_split"]):
        raise ValueError("episodes.normal_ref_split must be neither the query nor the calibration split")
    budgets = m["fpr_budgets"]
    if (not budgets or len(set(budgets)) != len(budgets)
            or any(isinstance(b, bool) or not isinstance(b, (int, float)) or not 0.0 <= b < 1.0 for b in budgets)):
        raise ValueError(f"metrics.fpr_budgets must be distinct numbers in [0, 1), got {budgets}")
    if p["yes_text"] == p["no_text"]:
        raise ValueError("prompts.yes_text and prompts.no_text must differ")
    for name, want in TEMPLATE_FIELDS.items():
        got = {f for _, f, _, _ in string.Formatter().parse(p[name]) if f}
        if got != want:
            raise ValueError(f"prompts.{name} must use exactly the fields {sorted(want)}, got {sorted(got)}")
    if not raw["dinov2"]["pooling"] or not set(raw["dinov2"]["pooling"]) <= {"cls", "mean", "max"}:
        raise ValueError("dinov2.pooling must be a non-empty subset of cls / mean / max")
    return raw


def load_settings(path) -> dict:
    return validate_settings(read_yaml(path))


def settings_sha256(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- episodes (pure)

def condition_text(label: str) -> str:
    """'bottle/broken_small' (or 'broken_small') -> 'broken small'."""
    return label.rsplit("/", 1)[-1].replace("_", " ")


def object_text(category: str) -> str:
    return category.replace("_", " ")


def fpr_key(budget: float) -> str:
    return f"fpr_{budget:g}"


def _slim(r: dict) -> dict:
    return {"sample_id": r["sample_id"], "image_relpath": r["image_relpath"], "label": r["label"]}


@dataclass(frozen=True, eq=False)
class Episode:
    """One held-out type x one reference draw. Records are slim dicts (sample_id, image_relpath, label)."""
    episode_id: str
    label: str
    category: str
    draw: int
    pos_ref: str                      # image_relpath
    normal_ref: str
    positives: tuple
    easy_negatives: tuple
    hard_negatives: tuple
    val_normals: tuple
    wrong_conditions: dict            # positive sample_id -> the wrong condition label named in its swap prompt


@dataclass(frozen=True)
class VerifyRequest:
    """One scoring request. ``condition`` is what the prompt asks about, ``ref_condition`` what the positive reference
    is said to show (they differ only in a wrong-condition swap request, where just the question is swapped)."""
    request_id: str
    episode_id: str
    role: str                         # pos | easy_neg | hard_neg | val_normal
    kind: str                         # verify | wrong_condition | negated
    sample_id: str
    query: str
    category: str
    condition: str
    ref_condition: str
    negated: bool
    pos_refs: tuple
    normal_refs: tuple

    def cache_key(self) -> tuple:
        """What a reference-free scorer's output depends on."""
        return (self.query, self.category, self.condition, self.negated)


def make_request_id(episode_id: str, kind: str, role: str, sample_id: str) -> str:
    return f"{episode_id}|{kind}|{role}|{sample_id}"


def assert_episode_clean(ep: Episode) -> None:
    """No reference is a query, no image is queried twice, calibration images are not queries."""
    queries = [r["image_relpath"] for r in (*ep.positives, *ep.easy_negatives, *ep.hard_negatives)]
    calib = [r["image_relpath"] for r in ep.val_normals]
    if len(set(queries)) != len(queries):
        raise AssertionError(f"{ep.episode_id}: an image is queried in two roles")
    if {ep.pos_ref, ep.normal_ref} & (set(queries) | set(calib)):
        raise AssertionError(f"{ep.episode_id}: a reference image is also a query or calibration image")
    if set(queries) & set(calib):
        raise AssertionError(f"{ep.episode_id}: a calibration image is also a query")
    if ep.pos_ref == ep.normal_ref:
        raise AssertionError(f"{ep.episode_id}: both references are the same image")


def _label_episodes(label: str, splits: dict, held: set, ep_cfg: dict, seed: int) -> tuple[list[Episode], str | None]:
    """The episodes (one per reference draw) of one held-out type, or ([], reason it cannot form them)."""
    category, n = label.split("/", 1)[0], ep_cfg["n_ref_draws"]
    pos_pool = [r for r in splits[ep_cfg["positive_ref_split"]] if r["label"] == label]
    groups = sorted({r["merged_group"] for r in pos_pool})
    if len(groups) < n:
        return [], f"{len(groups)} positive group(s) in {ep_cfg['positive_ref_split']}, {n} distinct references needed"
    normal_pool = sorted((r for r in splits[ep_cfg["normal_ref_split"]]
                          if r["category"] == category and r["defect"] == "good"), key=lambda r: r["sample_id"])
    if len(normal_pool) < n:
        return [], f"{len(normal_pool)} normal image(s) in {ep_cfg['normal_ref_split']}, {n} references needed"
    query = splits[ep_cfg["query_split"]]
    easy = [r for r in query if r["category"] == category and r["defect"] == "good"]
    hard = [r for r in query if r["category"] == category and r["defect"] != "good" and r["label"] != label
            and r["label"] not in held]
    val_normals = [r for r in splits[ep_cfg["calibration_split"]] if r["category"] == category and r["defect"] == "good"]
    for name, rows, need in (("easy negative", easy, ep_cfg["min_easy_negatives"]),
                             ("hard negative", hard, ep_cfg["min_hard_negatives"]),
                             ("val normal", val_normals, ep_cfg["min_val_normals"])):
        if len(rows) < need:
            return [], f"{len(rows)} {name} image(s), {need} needed"
    ref_groups = random.Random(f"{seed}:pos_ref:{label}").sample(groups, n)
    ref_normals = random.Random(f"{seed}:normal_ref:{label}").sample(normal_pool, n)
    hard_labels = sorted({r["label"] for r in hard})
    out = []
    for draw in range(n):
        ref = min((r for r in pos_pool if r["merged_group"] == ref_groups[draw]), key=lambda r: r["sample_id"])
        positives = [r for r in query if r["label"] == label and r["merged_group"] != ref_groups[draw]
                     and r["image_sha256"] != ref["image_sha256"]]
        if len(positives) < ep_cfg["min_positives"]:
            return [], f"draw {draw}: {len(positives)} positive(s) left after the reference, {ep_cfg['min_positives']} needed"
        ep_id = f"{label}#d{draw}"
        wrong = {r["sample_id"]: random.Random(f"{seed}:wrong:{ep_id}:{r['sample_id']}").choice(hard_labels)
                 for r in positives}
        ep = Episode(ep_id, label, category, draw, ref["image_relpath"], ref_normals[draw]["image_relpath"],
                     tuple(map(_slim, positives)), tuple(map(_slim, easy)), tuple(map(_slim, hard)),
                     tuple(map(_slim, val_normals)), wrong)
        assert_episode_clean(ep)
        out.append(ep)
    return out, None


def build_episodes(splits: dict[str, list[dict]], held_out: Sequence[str], ep_cfg: dict,
                   seed: int) -> tuple[list[Episode], list[dict]]:
    """Episodes of every held-out type that can form one for each reference draw, and the skipped types with reasons.

    ``splits``: split name -> records (``sample_id``, ``image_relpath``, ``image_sha256``, ``merged_group``,
    ``category``, ``defect``, ``label``). Deterministic in (splits, held_out, ep_cfg, seed)."""
    held = set(held_out)
    episodes, skipped = [], []
    for label in sorted(held):
        eps, reason = _label_episodes(label, splits, held, ep_cfg, seed)
        if reason is None:
            episodes.extend(eps)
        else:
            skipped.append({"label": label, "reason": reason})
    return episodes, skipped


def episode_requests(ep: Episode) -> list[VerifyRequest]:
    """Every scoring request of an episode: the true-prompt request of each query and calibration image, and the two
    counterfactual-prompt requests of each positive."""
    def req(kind, role, rec, condition, negated):
        return VerifyRequest(make_request_id(ep.episode_id, kind, role, rec["sample_id"]), ep.episode_id, role, kind,
                             rec["sample_id"], rec["image_relpath"], ep.category, condition, ep.label, negated,
                             (ep.pos_ref,), (ep.normal_ref,))

    out = [req("verify", role, rec, ep.label, False)
           for role, rows in (("pos", ep.positives), ("easy_neg", ep.easy_negatives),
                              ("hard_neg", ep.hard_negatives), ("val_normal", ep.val_normals)) for rec in rows]
    out += [req("wrong_condition", "pos", rec, ep.wrong_conditions[rec["sample_id"]], False) for rec in ep.positives]
    out += [req("negated", "pos", rec, ep.label, True) for rec in ep.positives]
    ids = [r.request_id for r in out]
    if len(set(ids)) != len(ids):
        raise AssertionError(f"{ep.episode_id}: duplicate request ids")
    return out


# ---------------------------------------------------------------- prompts (pure)

def option_order(request_id: str, prompts: dict) -> dict[str, str]:
    """{letter: option text} with Yes / No in a per-request shuffled order (no letter encodes the answer)."""
    names = [prompts["yes_text"], prompts["no_text"]]
    random.Random(f"{prompts['option_seed']}:verify:{request_id}").shuffle(names)
    return {LETTERS[i]: n for i, n in enumerate(names)}


def format_request_prompt(req: VerifyRequest, prompts: dict, wrapper: str,
                          option_format: str) -> tuple[str, dict[str, str], str]:
    """(question text, options, letter of Yes). ``wrapper`` / ``option_format`` are the model config's
    ``prompt.mcq_question`` / ``prompt.option_format``, so a stitched model sees the MCQ layout it was trained on."""
    options = option_order(req.request_id, prompts)
    template = prompts["negated_question"] if req.negated else prompts["condition_question"]
    stem = template.format(object=object_text(req.category), condition=condition_text(req.condition))
    question = wrapper.format(question=stem, options=format_options(options, option_format))
    yes = next(k for k, v in options.items() if v == prompts["yes_text"])
    return question, options, yes


def content_plan(req: VerifyRequest, prompts: dict, question: str, include_refs: bool) -> list[tuple[str, str]]:
    """Ordered ("text", str) / ("image", relpath) parts of the user turn. 0-shot: query image then the question (the
    layout of ``native_messages``). 1-shot: positive ref, normal ref, query, question."""
    if not include_refs:
        return [("image", req.query), ("text", question)]
    if len(req.pos_refs) != 1 or len(req.normal_refs) != 1:
        raise ValueError(f"{req.request_id}: a 1-shot prompt needs exactly one positive and one normal reference")
    obj = object_text(req.category)
    return [("text", prompts["ref_pos_text"].format(object=obj, condition=condition_text(req.ref_condition))),
            ("image", req.pos_refs[0]),
            ("text", prompts["ref_normal_text"].format(object=obj)), ("image", req.normal_refs[0]),
            ("text", prompts["query_text"]), ("image", req.query), ("text", question)]


def request_to_sample(req: VerifyRequest, prompts: dict, wrapper: str, option_format: str,
                      include_refs: bool) -> dict:
    """The sample dict the repo's letter scorers take (plus ``content_plan`` for the multi-image scorer)."""
    question, options, yes = format_request_prompt(req, prompts, wrapper, option_format)
    return {"sample_id": req.request_id, "task": "verify", "image_relpath": req.query, "category": req.category,
            "question": question, "options": options, "answer": None, "yes_letter": yes,
            "content_plan": content_plan(req, prompts, question, include_refs)}


def yes_margin(letter_logprobs: dict[str, float], yes_letter: str) -> float:
    """log p(Yes) - log p(No) from the two option-letter log-probs (the shared normaliser cancels)."""
    if len(letter_logprobs) != 2 or yes_letter not in letter_logprobs:
        raise ValueError(f"need exactly two option letters including {yes_letter!r}, got {sorted(letter_logprobs)}")
    no_letter = next(k for k in letter_logprobs if k != yes_letter)
    m = float(letter_logprobs[yes_letter] - letter_logprobs[no_letter])
    if not math.isfinite(m):
        raise FloatingPointError(f"non-finite Yes/No margin from {letter_logprobs}")
    return m


def plan_to_messages(system: str, plan: Sequence[tuple[str, str]]) -> tuple[list[dict], list[str]]:
    """HF chat messages (system turn, then one user turn with the parts in order) and the image relpaths in the order
    their ``{"type": "image"}`` placeholders appear."""
    content, images = [], []
    for kind, value in plan:
        if kind == "text":
            content.append({"type": "text", "text": value})
        elif kind == "image":
            content.append({"type": "image"})
            images.append(value)
        else:
            raise ValueError(f"unknown content part {kind!r}")
    if not images:
        raise ValueError("a content plan needs at least one image")
    return ([{"role": "system", "content": [{"type": "text", "text": system}]},
             {"role": "user", "content": content}], images)


def prototype_score(query: np.ndarray, pos_refs: Sequence[np.ndarray], normal_refs: Sequence[np.ndarray],
                    mode: str) -> float:
    """Cosine to the positive prototype minus (``diff``) / alone (``pos_cos``) cosine to the normal prototype; a
    prototype is the L2-normalised mean of the L2-normalised reference features."""
    def unit(v):
        v = np.asarray(v, dtype=np.float64)
        n = np.linalg.norm(v)
        if not n > 0 or not np.isfinite(n):
            raise FloatingPointError("a feature vector has zero or non-finite norm")
        return v / n

    if not len(pos_refs) or not len(normal_refs):
        raise ValueError("prototype scoring needs at least one positive and one normal reference")
    q = unit(query)
    pos, normal = unit(np.mean([unit(v) for v in pos_refs], axis=0)), unit(np.mean([unit(v) for v in normal_refs], axis=0))
    if mode == "pos_cos":
        return float(q @ pos)
    if mode == "diff":
        return float(q @ pos - q @ normal)
    raise ValueError(f"unknown prototype score mode {mode!r}")


# ---------------------------------------------------------------- scorer protocol

class VerificationScorer(Protocol):
    """One arm. ``score`` returns one margin per request (higher = the condition is present, 0 = natural threshold)."""
    name: str
    uses_references: bool             # False: the output ignores the reference images (scores are cached across draws)
    supports_prompt_swap: bool        # False: only ``kind == "verify"`` requests are sent

    def score(self, requests: Sequence[VerifyRequest]) -> list[float]: ...


class PromptedLetterScorer:
    """An LM arm: any backend with ``letter_scores(samples) -> {sample_id: {letter: log-prob}}`` (``NativeVLMScorer``,
    ``MultiImageNativeScorer``, ``StitchedScorer``) behind the ``VerificationScorer`` protocol."""
    supports_prompt_swap = True

    def __init__(self, name: str, backend, prompts: dict, wrapper: str, option_format: str, include_refs: bool):
        self.name, self.backend, self.prompts = name, backend, prompts
        self.wrapper, self.option_format, self.include_refs = wrapper, option_format, include_refs
        self.uses_references = include_refs

    def score(self, requests: Sequence[VerifyRequest]) -> list[float]:
        samples = [request_to_sample(r, self.prompts, self.wrapper, self.option_format, self.include_refs)
                   for r in requests]
        logprobs = self.backend.letter_scores(samples)
        if set(logprobs) != {s["sample_id"] for s in samples}:
            raise AssertionError(f"{self.name}: the backend scored {len(logprobs)} of {len(samples)} requests")
        return [yes_margin(logprobs[s["sample_id"]], s["yes_letter"]) for s in samples]


class DinoPrototypeScorer:
    """Frozen DINOv2 1-shot cosine prototype scorer. ``feature_fn(relpaths) -> {relpath: vector}``; no LM, no prompt."""
    uses_references = True
    supports_prompt_swap = False

    def __init__(self, name: str, feature_fn: Callable[[list[str]], dict], mode: str):
        self.name, self.feature_fn, self.mode = name, feature_fn, mode

    def score(self, requests: Sequence[VerifyRequest]) -> list[float]:
        bad = [r.request_id for r in requests if r.kind != "verify"]
        if bad:
            raise ValueError(f"{self.name} has no prompt to swap, got counterfactual requests {bad[:2]}")
        rels = sorted({r.query for r in requests} | {p for r in requests for p in (*r.pos_refs, *r.normal_refs)})
        feats = self.feature_fn(rels)
        return [prototype_score(feats[r.query], [feats[p] for p in r.pos_refs], [feats[p] for p in r.normal_refs],
                                self.mode) for r in requests]


def score_requests(scorer: VerificationScorer, requests: Sequence[VerifyRequest]) -> dict[str, float]:
    """request_id -> margin for every request the arm supports. A reference-free arm scores each distinct
    (image, category, condition, negation) once. Raises if a count or a value is off."""
    wanted = [r for r in requests if scorer.supports_prompt_swap or r.kind == "verify"]
    todo = wanted if scorer.uses_references else list({r.cache_key(): r for r in wanted}.values())
    values = scorer.score(todo)
    if len(values) != len(todo):
        raise AssertionError(f"{scorer.name}: {len(values)} scores for {len(todo)} requests")
    if not all(math.isfinite(v) for v in values):
        raise FloatingPointError(f"{scorer.name}: non-finite score")
    if scorer.uses_references:
        return {r.request_id: v for r, v in zip(todo, values, strict=True)}
    by_key = {r.cache_key(): v for r, v in zip(todo, values, strict=True)}
    return {r.request_id: by_key[r.cache_key()] for r in wanted}


# ---------------------------------------------------------------- metrics (pure)

def locked_thresholds(val_normal_scores: Sequence[float], budgets: Sequence[float]) -> dict[str, float]:
    """Thresholds locked on val normal scores only: {fpr_key: (k+1)-th largest}, flag = score > t."""
    return {fpr_key(b): lock_threshold(val_normal_scores, b) for b in budgets}


def threshold_stats(pos: np.ndarray, neg: np.ndarray, t: float) -> dict[str, float]:
    recall, fpr = float((pos > t).mean()), float((neg > t).mean())
    return {"recall": recall, "fpr": fpr, "bal_acc": (recall + 1.0 - fpr) / 2.0}


def _contrast_flat(prefix: str, pos: np.ndarray, neg: np.ndarray, thresholds: dict[str, dict[str, float]],
                   natural: float, budgets: Sequence[float]) -> dict:
    out = {f"{prefix}/n_pos": len(pos), f"{prefix}/n_neg": len(neg), f"{prefix}/auroc": auroc(
        np.concatenate([pos, neg]), np.concatenate([np.ones(len(pos), bool), np.zeros(len(neg), bool)]))}
    out |= {f"{prefix}/natural/{k}": v for k, v in threshold_stats(pos, neg, natural).items()}
    for scope, thr in thresholds.items():
        for b in budgets:
            out |= {f"{prefix}/calibrated/{scope}/{fpr_key(b)}/{k}": v
                    for k, v in threshold_stats(pos, neg, thr[fpr_key(b)]).items()}
    return out


def prompt_swap_metrics(orig: np.ndarray, counterfactual: np.ndarray, natural: float) -> dict:
    """Same images, true prompt vs a counterfactual prompt; arrays of Yes/No margins.

    p(Yes) = sigmoid(margin), so ?NLL = NLL(Yes | cf) - NLL(Yes | true) = log p_true(Yes) - log p_cf(Yes); positive
    means the counterfactual prompt made "Yes" less likely. A flip is a changed decision (margin > ``natural``)."""
    orig, cf = np.asarray(orig, dtype=np.float64), np.asarray(counterfactual, dtype=np.float64)
    if orig.shape != cf.shape or orig.ndim != 1 or not len(orig):
        raise ValueError("prompt_swap_metrics needs two equally long, non-empty 1-D arrays")
    delta = -np.logaddexp(0.0, -orig) + np.logaddexp(0.0, -cf)  # log sigmoid(orig) - log sigmoid(cf)
    yes = orig > natural
    flip = yes != (cf > natural)
    return {"n_pos_queries": len(orig), "n_orig_yes": int(yes.sum()), "delta_nll_mean": float(delta.mean()),
            "delta_nll_median": float(np.median(delta)), "fraction_delta_positive": float((delta > 0).mean()),
            "flip_rate": float(flip.mean()), "flip_rate_given_orig_yes": float(flip[yes].mean()) if yes.any() else None}


def episode_metrics(ep: Episode, scores: dict[str, float], thresholds: dict[str, dict[str, float]], natural: float,
                    budgets: Sequence[float], with_swap: bool) -> dict:
    """Flat ``a/b/c -> number`` metrics of one episode (see ``reduce_flat``)."""
    def col(kind, role, rows):
        return np.array([scores[make_request_id(ep.episode_id, kind, role, r["sample_id"])] for r in rows])

    pos = col("verify", "pos", ep.positives)
    rows_by_role = {"easy_neg": ep.easy_negatives, "hard_neg": ep.hard_negatives}
    out = {}
    for prefix, role in CONTRASTS:
        out |= _contrast_flat(prefix, pos, col("verify", role, rows_by_role[role]), thresholds, natural, budgets)
    if with_swap:
        for kind in SWAP_KINDS:
            out |= {f"prompt_swap/{kind}/{k}": v
                    for k, v in prompt_swap_metrics(pos, col(kind, "pos", ep.positives), natural).items()}
    return out


def reduce_flat(rows: Sequence[dict]) -> dict:
    """Combine flat metric dicts with identical keys: ``n_*`` counts are summed, everything else is averaged over the
    non-None values (None when every value is None)."""
    keys = list(rows[0])
    if any(list(r) != keys for r in rows):
        raise ValueError("flat metric dicts have different keys")
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r[k] is not None]
        if k.rsplit("/", 1)[-1].startswith("n_"):
            out[k] = sum(vals)
        else:
            out[k] = float(np.mean(vals)) if vals else None
    return out


def std_flat(rows: Sequence[dict]) -> dict:
    """Sample standard deviation (ddof 1) of every non-count key over ``rows``; None with fewer than 2 values."""
    out = {}
    for k in rows[0]:
        if k.rsplit("/", 1)[-1].startswith("n_"):
            continue
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else None
    return out


def unflatten(flat: dict) -> dict:
    out: dict = {}
    for key, value in flat.items():
        node = out
        *parents, leaf = key.split("/")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return out


def headline(macro: dict, scope: str, budgets: Sequence[float], with_swap: bool) -> dict:
    out = {}
    for prefix, _ in CONTRASTS:
        h = {"auroc": macro[f"{prefix}/auroc"], "bal_acc_natural": macro[f"{prefix}/natural/bal_acc"]}
        for b in budgets:
            base = f"{prefix}/calibrated/{scope}/{fpr_key(b)}"
            h |= {f"recall_at_{fpr_key(b)}": macro[f"{base}/recall"], f"neg_fpr_at_{fpr_key(b)}": macro[f"{base}/fpr"],
                  f"bal_acc_at_{fpr_key(b)}": macro[f"{base}/bal_acc"]}
        out[prefix] = h
    if with_swap:
        out["prompt_swap"] = {kind: {k: macro[f"prompt_swap/{kind}/{k}"]
                                     for k in ("delta_nll_mean", "flip_rate", "flip_rate_given_orig_yes")}
                              for kind in SWAP_KINDS}
    return out


def expected_request_count(episodes: Sequence[Episode], supports_swap: bool) -> int:
    """Requests an arm must score, from the episode sizes alone (the accounting check of ``evaluate_arm``)."""
    return sum(len(ep.positives) + len(ep.easy_negatives) + len(ep.hard_negatives) + len(ep.val_normals)
               + (2 * len(ep.positives) if supports_swap else 0) for ep in episodes)


def evaluate_arm(episodes: Sequence[Episode], scores: dict[str, float], settings: dict, supports_swap: bool,
                 n_expected_scores: int | None = None) -> dict:
    """Thresholds, per-type and macro metrics of one arm from its request scores.

    Thresholds use val-normal scores only: ``pooled`` = one per draw over every type's val normals, ``per_episode`` =
    one per type and draw. Asserts the score count against the episode sizes."""
    m = settings["metrics"]
    budgets, natural = m["fpr_budgets"], m["natural_threshold"]
    want = expected_request_count(episodes, supports_swap) if n_expected_scores is None else n_expected_scores
    if len(scores) != want:
        raise AssertionError(f"{len(scores)} scores, the episodes need {want}")
    by_draw: dict[int, list[Episode]] = defaultdict(list)
    for ep in episodes:
        by_draw[ep.draw].append(ep)

    def val_scores(eps):
        return [scores[make_request_id(e.episode_id, "verify", "val_normal", r["sample_id"])]
                for e in eps for r in e.val_normals]

    pooled = {d: locked_thresholds(val_scores(eps), budgets) for d, eps in by_draw.items()}
    per_episode = {ep.episode_id: locked_thresholds(val_scores([ep]), budgets) for ep in episodes}
    flat = {ep.episode_id: episode_metrics(ep, scores, {"pooled": pooled[ep.draw],
                                                        "per_episode": per_episode[ep.episode_id]},
                                           natural, budgets, supports_swap) for ep in episodes}
    per_type = {label: reduce_flat([flat[e.episode_id] for e in episodes if e.label == label])
                for label in sorted({e.label for e in episodes})}
    macro_by_draw = {d: reduce_flat([flat[e.episode_id] for e in eps]) for d, eps in sorted(by_draw.items())}
    macro = reduce_flat(list(macro_by_draw.values()))
    out = {"n_scored_requests": len(scores), "n_episodes": len(episodes), "n_types": len(per_type),
           "n_ref_draws": len(by_draw), "headline_scope": m["headline_scope"],
           "headline": headline(macro, m["headline_scope"], budgets, supports_swap),
           "macro_over_types_and_draws": unflatten(macro),
           "std_over_draws": unflatten(std_flat(list(macro_by_draw.values()))),
           "per_type": {label: unflatten(v) for label, v in per_type.items()},
           "thresholds": {"natural": natural, "pooled_by_draw": {str(d): t for d, t in sorted(pooled.items())},
                          "per_episode": per_episode}}
    if not supports_swap:
        out["prompt_swap"] = None
        out["prompt_swap_note"] = "no prompt to swap (no LM, the condition is only the reference image)"
    return out


# ---------------------------------------------------------------- model adapters (load weights; not unit-tested)

class MultiImageNativeScorer(NativeVLMScorer):
    """``NativeVLMScorer`` whose prompt is the sample's ``content_plan``: any number of images interleaved with text,
    in the model's own chat template. A one-image plan is the same prompt as ``native_messages``."""

    def _inputs(self, s: dict):
        from PIL import Image

        messages, rels = plan_to_messages(self.system, s["content_plan"])
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        images = []
        for rel in rels:
            with Image.open(self.image_root / rel) as im:
                images.append(im.convert("RGB"))
        return self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)


def build_native_scorer(arm: str, loaded: tuple, native_cfg, image_root, prompts: dict):
    """``loaded`` = ``load_native_vlm`` output, shared by the two native arms."""
    model, processor, info = loaded
    backend = MultiImageNativeScorer(model, processor, image_root, native_cfg.prompt.system, native_cfg.eval)
    scorer = PromptedLetterScorer(arm, backend, prompts, native_cfg.prompt.mcq_question,
                                  native_cfg.prompt.option_format, include_refs=arm == "native_oneshot")
    return scorer, {"native_vlm": info}


def build_stitch_scorer(cfg, run_dir, image_root, device: str, prompts: dict):
    """A finished stitch run (manifest verified, config hash equal to ``cfg``) rebuilt from its checkpoints."""
    from src.config import config_sha256, validate_config
    from src.data.defect_dataset import DefectDataset
    from src.engine.evaluator import StitchedScorer
    from src.engine.trainer import load_projector
    from src.models.lora import load_lora
    from src.models.stitched_vlm import build_stitched_vlm
    from src.utils.manifest import verify_manifest

    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise ValueError(f"{run_dir} does not verify: {problems}")
    if manifest["run_kind"] != "stitch":
        raise ValueError(f"{run_dir} is a {manifest['run_kind']!r} run, stitch_zeroshot needs a stitch run")
    run_cfg = validate_config(manifest["config"])
    if config_sha256(run_cfg) != config_sha256(cfg):
        raise ValueError("--config (with its overlays) is not the config of --stitch-run-dir: the split would differ")
    model, tokenizer, _ = build_stitched_vlm(cfg, device)
    arts = manifest["artifacts"]
    loaded = {"projector_sha256": arts["projector"]["sha256"]}
    load_projector(model.projector, run_dir / arts["projector"]["path"], arts["projector"]["sha256"])
    if ("lora" in cfg.llm) != ("lora" in arts):
        raise ValueError("llm.lora in the config and the 'lora' artifact of the manifest disagree")
    if "lora" in arts:
        load_lora(model.llm, run_dir / arts["lora"]["path"], arts["lora"]["sha256"])
        loaded["lora_sha256"] = arts["lora"]["sha256"]
    model.eval()
    semantic = cfg.vision_semantic if "vision_semantic" in cfg else None

    def make_dataset(items, with_answer):
        return DefectDataset(items, image_root, tokenizer, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual,
                             with_answer, semantic)

    backend = StitchedScorer(model, tokenizer, make_dataset, cfg.eval, cfg.chat.answer_suffix)
    scorer = PromptedLetterScorer("stitch_zeroshot", backend, prompts, cfg.prompt.mcq_question,
                                  cfg.prompt.option_format, include_refs=False)
    return scorer, {"stitch_run": {"dir": str(run_dir), "run_name": manifest["run_name"],
                                   "manifest_status": manifest["status"], "git": manifest.get("git"), **loaded}}


def build_dino_scorer(cfg, image_root, device: str, dino: dict):
    from torch.utils.data import DataLoader

    from src.data.defect_dataset import ImageRecordDataset, collate_images
    from src.models.dinov2_probe import extract_features
    from src.models.stitched_vlm import build_vision_tower

    tower, _, vinfo = build_vision_tower(cfg, device)
    cache: dict[str, np.ndarray] = {}

    def feature_fn(relpaths: list[str]) -> dict:
        todo = sorted(set(relpaths) - cache.keys())
        if todo:
            ds = ImageRecordDataset([{"image_relpath": p} for p in todo], image_root, cfg.vision)
            loader = DataLoader(ds, batch_size=cfg.eval.batch_size, shuffle=False, collate_fn=collate_images)
            x, samples = extract_features(tower, loader, list(dino["pooling"]), device)
            if len(samples) != len(todo):
                raise AssertionError(f"extracted {len(samples)} of {len(todo)} DINOv2 features")
            cache.update({s["image_relpath"]: v for s, v in zip(samples, x, strict=True)})
        return {p: cache[p] for p in relpaths}

    return DinoPrototypeScorer("dinov2_oneshot", feature_fn, dino["score"]), {"vision": vinfo,
                                                                              "pooling": list(dino["pooling"])}


# ---------------------------------------------------------------- run

def run_arms(arms: Sequence[str], episodes: Sequence[Episode], settings: dict,
             build: Callable[[str], tuple[VerificationScorer, dict]], log=print) -> dict:
    """Score every arm over the same episodes. ``build(arm)`` returns (scorer, provenance); arms run one after the
    other so only one model is in memory (the caller frees it when ``build`` is called again)."""
    requests = [r for ep in episodes for r in episode_requests(ep)]
    results = {}
    for arm in arms:
        scorer, info = build(arm)
        scores = score_requests(scorer, requests)
        log(f"[{arm}] scored {len(scores)} requests")
        results[arm] = {**evaluate_arm(episodes, scores, settings, scorer.supports_prompt_swap), "provenance": info}
        del scorer  # the arm's model must be unreachable before the next arm is built
    return results


def accounting(held_out: Sequence[str], episodes: Sequence[Episode], skipped: Sequence[dict], settings: dict) -> dict:
    """Held-out type count against ``expected.n_held_out_types`` and every type either episoded or skipped."""
    n_expected = settings["expected"]["n_held_out_types"]
    types = sorted({e.label for e in episodes})
    if len(held_out) != n_expected:
        raise AssertionError(f"{len(held_out)} held-out types, settings.expected.n_held_out_types is {n_expected}")
    if sorted(types + [s["label"] for s in skipped]) != sorted(held_out):
        raise AssertionError("every held-out type must be either in an episode or in skipped_types")
    return {"n_held_out_types": len(held_out), "n_types_evaluated": len(types), "n_types_skipped": len(skipped),
            "n_episodes": len(episodes),
            "queries": {"positives": sum(len(e.positives) for e in episodes),
                        "easy_negatives": sum(len(e.easy_negatives) for e in episodes),
                        "hard_negatives": sum(len(e.hard_negatives) for e in episodes),
                        "val_normals": sum(len(e.val_normals) for e in episodes)}}


def main(argv: list[str] | None = None) -> int:
    import torch

    from src.config import config_sha256, load_config, load_config_with_overlays
    from src.data.download_mmad import dataset_dir, hf_fetcher, prepare_dataset
    from src.engine.evaluator import load_native_vlm
    from src.engine.pipeline import local_mirror_fetcher, split_with_holdout
    from src.utils.manifest import git_info

    ap = argparse.ArgumentParser(description="Prompt-conditioned and 1-shot verification of the held-out defects.")
    ap.add_argument("--config", required=True, help="Wave 6 unseen config (data, split.holdout_defects, DINOv2 / stitch)")
    ap.add_argument("--overlay", action="append", default=[])
    ap.add_argument("--settings", default=str(REPO_ROOT / "configs" / "eval" / "eval_promptable_oneshot.yaml"))
    ap.add_argument("--native-config", default=str(REPO_ROOT / "configs" / "baseline_native_vlm_zero.yaml"))
    ap.add_argument("--stitch-run-dir", default=None, help="finished stitch run (needed by stitch_zeroshot)")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--out", required=True, help="result JSON; must not exist yet")
    ap.add_argument("--hf-cache-dir", default=None)
    ap.add_argument("--local-mirror", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    if "stitch_zeroshot" in args.arms and not args.stitch_run_dir:
        raise SystemExit("stitch_zeroshot needs --stitch-run-dir")

    settings = load_settings(args.settings)
    cfg, overlays = load_config_with_overlays(args.config, args.overlay)
    fetch = (local_mirror_fetcher(args.local_mirror) if args.local_mirror
             else hf_fetcher(cfg.data.hf_repo_id, cfg.data.hf_revision, args.hf_cache_dir))
    records, data_manifest = prepare_dataset(cfg, args.data_dir, fetch)
    splits, holdout = split_with_holdout(cfg, records)
    if holdout is None:
        raise ValueError(f"{args.config} has no split.holdout_defects: there are no unseen types to verify")
    image_root = dataset_dir(cfg, args.data_dir)
    held_out = holdout["held_out_defects"]
    episodes, skipped = build_episodes(splits, held_out, settings["episodes"], settings["run"]["seed"])
    acct = accounting(held_out, episodes, skipped, settings)
    print(json.dumps(acct, ensure_ascii=False), flush=True)

    native_cfg = load_config(args.native_config) if {"native_zeroshot", "native_oneshot"} & set(args.arms) else None
    native_loaded: list = []  # [(model, processor, info)] while a native arm may still need it

    def build(arm: str):
        if arm in ("native_zeroshot", "native_oneshot"):
            if not native_loaded:
                native_loaded.append(load_native_vlm(native_cfg, args.device))
            return build_native_scorer(arm, native_loaded[0], native_cfg, image_root, settings["prompts"])
        if native_loaded:  # 3B + 3B (or + the stitched model) do not fit a T4 together
            native_loaded.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if arm == "stitch_zeroshot":
            return build_stitch_scorer(cfg, args.stitch_run_dir, image_root, args.device, settings["prompts"])
        return build_dino_scorer(cfg, image_root, args.device, settings["dinov2"])

    results = run_arms(args.arms, episodes, settings, build)
    record = {"run": settings["run"]["name"], "settings": settings, "settings_sha256": settings_sha256(settings),
              "config": {"path": str(args.config), "overlays": [o["name"] for o in overlays],
                         "config_sha256": config_sha256(cfg)},
              "native_config": None if native_cfg is None else {"path": str(args.native_config),
                                                                "config_sha256": config_sha256(native_cfg)},
              "git": git_info(REPO_ROOT), "records_sha256": data_manifest["records_sha256"],
              "held_out_defects": held_out, "accounting": acct, "skipped_types": skipped,
              "episodes": [{"episode_id": e.episode_id, "pos_ref": e.pos_ref, "normal_ref": e.normal_ref,
                            "n_positives": len(e.positives), "n_easy_negatives": len(e.easy_negatives),
                            "n_hard_negatives": len(e.hard_negatives), "n_val_normals": len(e.val_normals)}
                           for e in episodes],
              "arms": results,
              "deviations": [f"skipped {s['label']}: {s['reason']}" for s in skipped]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({arm: r["headline"] for arm, r in results.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
