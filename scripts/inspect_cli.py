"""Wave 11: inspection CLI, one structured decision per image through the whole pipeline.

    python scripts/inspect_cli.py --replay-run <RUN_DIR> [--image <SUBSTRING>] [--limit N]
        [--case-type all|conflict|escape|matched] [--unseen-report <JSON>] [--min-score 0.35] [--top-k 3]
        [--json-out <JSON>]
    python scripts/inspect_cli.py --checkpoint <RUN_DIR> --image <PATH> [--category <CAT>] [--device cuda|cpu]
        [--allow-download] [--json-out <JSON>]

Both modes end in the same decision step (``decide``) and print one block per image; ``--json-out`` also writes the
decisions, parameters and provenance as JSON (the file must not exist yet).

``--replay-run`` (offline, CPU, no weights). The run must pass ``verify_manifest``. Every eval image of the run is
decided from its own artifacts, then ``--image`` (substring of the image path), ``--case-type`` and ``--limit`` pick
what is shown:

- VLM: classify option log-probs of ``predictions.jsonl`` (options rebuilt from the split seed, as in
  ``case_rag.image_level_rows``); caption = ``vlm_explanation``.
- Probe: ``probe_predictions.jsonl`` (label) when the manifest lists it; a Wave 6 run's ``unseen_predictions.jsonl``
  adds the ridge-probe margin ``B_probe`` as ``probe_anomaly_score``.
- Val lock: the run's own ``unseen_report.json`` (or ``--unseen-report``, which must name the same run): thresholds of
  A_vlm and B_probe locked on val normal images, and the val-fitted temperature T. A report of another run is
  refused: its thresholds belong to another model.
- Case-RAG: ``case_rag.HistoricalCaseBank`` over the eval split's GT captions, leave-one-image-out (``eval_loo``), with
  the probe label as the visual reading (``visual_grounded``) when the run has a probe, ``text_only`` otherwise.

``--checkpoint`` (live PyTorch). A stitch run's config rebuilds the model (``build_stitched_vlm``), ``projector.pt``
and ``lora.pt`` load after their SHA256 check, and the image gets the run's caption and classify prompts. Public
weights must already be in the Hugging Face cache unless ``--allow-download``; a missing checkpoint stops with an
error that names it. No probe runs live (it needs the train-split features), so the cascade reads the VLM alone and
Case-RAG runs ``text_only`` on the same ``eval_loo`` bank (an image that is itself a bank case is left out of it).

Decision (``InspectionDecision``):

- ``vlm_anomaly_score`` = 1 - p(good) at T = 1, the score the val threshold was locked on; ``calibrated_confidence``
  = probability of the predicted option at the val T (T = 1 and ``calibration: uncalibrated_T1`` when the run has
  no fitted T). T only rescales the confidence; the argmax does not move.
- Flags (``flag_rule``): with a val lock, ``A_vlm > threshold`` and ``B_probe > threshold`` (the Wave 6 flags; on a
  Wave 6 run they are checked against ``unseen_predictions.jsonl``); without one, a predicted label other than
  ``good``.
- ``cascade_decision`` (E = VLM OR probe): no flag -> ``PASS_NORMAL``; both flag -> ``DEFECT_DETECTED``; exactly one
  -> ``ESCALATE_REVIEW`` (E flags the image, the two readings disagree). Probe absent: the VLM flag alone decides.
- ``case_rag_status``: ``MATCHED`` (top case id, score and its verified caption as the SOP record),
  ``REFUSED_VISUAL_TEXT_CONFLICT``, ``REFUSED_LOW_SIMILARITY`` (``INSUFFICIENT_EVIDENCE_MANUAL_REVIEW``: best score
  below ``--min-score`` or no case of the category) or ``SKIPPED_NORMAL`` (the VLM says ``good``: no retrieval).

``--case-type``: ``conflict`` / ``matched`` by Case-RAG status; ``escape``: GT defect that the cascade passes as
normal (replay only, it needs the GT label).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.defect_dataset import classify_options, format_options  # noqa: E402
from src.engine import case_rag  # noqa: E402
from src.engine.evaluator import pick_letter  # noqa: E402
from src.utils.manifest import git_info, sha256_file, verify_manifest  # noqa: E402

PASS, DEFECT, ESCALATE = "PASS_NORMAL", "DEFECT_DETECTED", "ESCALATE_REVIEW"
MATCHED, CONFLICT, LOW_SIM, SKIPPED = ("MATCHED", "REFUSED_VISUAL_TEXT_CONFLICT", "REFUSED_LOW_SIMILARITY",
                                       "SKIPPED_NORMAL")
RAG_STATUS = {case_rag.STATUS_MATCH: MATCHED, case_rag.STATUS_CONFLICT: CONFLICT, case_rag.STATUS_REFUSE: LOW_SIM,
              case_rag.STATUS_NORMAL: SKIPPED}
CASE_TYPES = ("all", "conflict", "escape", "matched")
FLAG_TOL = 1e-9  # recomputed A_vlm vs the value unseen_predictions.jsonl recorded


class WeightsUnavailableError(RuntimeError):
    """A public checkpoint or a run checkpoint the live path needs is not available."""


@dataclass
class InspectionDecision:
    image_path: str
    gt_label: str | None
    vlm_pred_label: str
    vlm_anomaly_score: float
    calibrated_confidence: float
    calibration: str
    temperature: float
    probe_pred_label: str | None
    probe_anomaly_score: float | None
    vlm_flag: bool
    probe_flag: bool | None
    flag_rule: str
    cascade_decision: str
    case_rag_status: str
    case_rag_reason: str
    matched_case_id: str | None
    matched_case_label: str | None
    matched_case_score: float | None
    matched_case_caption: str | None
    visual_consensus_label: str | None
    vlm_explanation: str | None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- pure decision logic

def option_probs(letter_logprobs: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    """softmax(log-prob / T) over the sample's own option letters."""
    if not temperature > 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    scaled = {k: v / temperature for k, v in letter_logprobs.items()}
    top = max(scaled.values())
    z = sum(math.exp(v - top) for v in scaled.values())
    return {k: math.exp(v - top) / z for k, v in scaled.items()}


def vlm_reading(letter_logprobs: dict[str, float], options: dict[str, str], category: str,
                temperature: float | None) -> dict:
    """Predicted label (argmax, ties to the lowest letter as in evaluation), 1 - p(good) at T = 1, confidence of
    the prediction at T = 1 and at the val temperature."""
    if set(letter_logprobs) != set(options):
        raise ValueError("letter log-probs and options cover different letters")
    good = [k for k, v in options.items() if v == "good"]
    if len(good) != 1:
        raise ValueError(f"classify options must contain 'good' exactly once, got {options}")
    letter = pick_letter(letter_logprobs)
    raw = option_probs(letter_logprobs)
    cal = raw if temperature is None else option_probs(letter_logprobs, temperature)
    return {"predicted_label": f"{category}/{options[letter]}", "anomaly_score": 1.0 - raw[good[0]],
            "confidence": raw[letter], "calibrated_confidence": cal[letter]}


def cascade_verdict(vlm_flag: bool, probe_flag: bool | None) -> str:
    """E = VLM OR probe: both -> DEFECT_DETECTED, one -> ESCALATE_REVIEW, none -> PASS_NORMAL (no probe: VLM alone)."""
    if probe_flag is None:
        return DEFECT if vlm_flag else PASS
    if vlm_flag and probe_flag:
        return DEFECT
    return ESCALATE if vlm_flag or probe_flag else PASS


def decide(sample_id: str, category: str, letter_logprobs: dict, options: dict, caption: str | None, lock: dict,
           bank, keywords, min_score: float, top_k: int, gt_label: str | None = None, probe_label: str | None = None,
           probe_score: float | None = None, exclude_case_ids=()) -> InspectionDecision:
    """One image through the cascade and the Case-RAG gate. ``lock``: ``load_val_lock`` output."""
    v = vlm_reading(letter_logprobs, options, category, lock["temperature"])
    a_thr, b_thr = lock["A_vlm_threshold"], lock["B_probe_threshold"]
    if a_thr is not None:
        vlm_flag, rule = v["anomaly_score"] > a_thr, "val_locked_threshold"
    else:
        vlm_flag, rule = not v["predicted_label"].endswith("/good"), "argmax_label"
    if probe_score is not None and b_thr is not None:
        probe_flag = probe_score > b_thr
    elif probe_label is not None:
        probe_flag = not probe_label.endswith("/good")
    else:
        probe_flag = None
    attr = case_rag.extract_structured_attributes(
        {"sample_id": sample_id, "category": category, "predicted_label": v["predicted_label"],
         "confidence": v["confidence"], "caption": caption}, keywords)
    visual = {} if probe_label is None else {"visual_consensus_label": probe_label, "visual_source": "dinov2_probe"}
    res = bank.query_with_refusal(attr, top_k=top_k, min_score=min_score, exclude_case_ids=exclude_case_ids, **visual)
    top = res["retrieved_cases"][0] if res["retrieved_cases"] else None
    return InspectionDecision(
        image_path=sample_id, gt_label=gt_label, vlm_pred_label=v["predicted_label"],
        vlm_anomaly_score=v["anomaly_score"], calibrated_confidence=v["calibrated_confidence"],
        calibration="uncalibrated_T1" if lock["temperature"] is None else "val_temperature",
        temperature=1.0 if lock["temperature"] is None else lock["temperature"],
        probe_pred_label=probe_label, probe_anomaly_score=probe_score, vlm_flag=bool(vlm_flag),
        probe_flag=None if probe_flag is None else bool(probe_flag), flag_rule=rule,
        cascade_decision=cascade_verdict(vlm_flag, probe_flag), case_rag_status=RAG_STATUS[res["status"]],
        case_rag_reason=res["reason"], matched_case_id=None if top is None else top["case_id"],
        matched_case_label=None if top is None else top["label"], matched_case_score=None if top is None else top["score"],
        matched_case_caption=None if top is None else top["verified_caption"],
        visual_consensus_label=probe_label, vlm_explanation=caption)


def is_escape(d: InspectionDecision) -> bool:
    return d.gt_label is not None and not d.gt_label.endswith("/good") and d.cascade_decision == PASS


def select(decisions: list[InspectionDecision], image: str | None = None, case_type: str = "all",
           limit: int | None = None) -> list[InspectionDecision]:
    """Filter by image-path substring and case type, then keep the first ``limit``."""
    if case_type not in CASE_TYPES:
        raise ValueError(f"case_type must be one of {CASE_TYPES}, got {case_type!r}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    out = decisions
    if image is not None:
        out = [d for d in out if image in d.image_path]
        if not out:
            raise ValueError(f"no image of the run matches {image!r}")
    keep = {"all": lambda d: True, "conflict": lambda d: d.case_rag_status == CONFLICT,
            "matched": lambda d: d.case_rag_status == MATCHED, "escape": is_escape}[case_type]
    out = [d for d in out if keep(d)]
    return out if limit is None else out[:limit]


def summarize(decisions: list[InspectionDecision]) -> dict:
    """Counts over every decided image (before any filter)."""
    defects = [d for d in decisions if d.gt_label is not None and not d.gt_label.endswith("/good")]
    return {"n_images": len(decisions),
            "cascade_decision": {k: sum(d.cascade_decision == k for d in decisions) for k in (PASS, DEFECT, ESCALATE)},
            "case_rag_status": {k: sum(d.case_rag_status == k for d in decisions)
                                for k in (MATCHED, CONFLICT, LOW_SIM, SKIPPED)},
            "n_gt_defect": len(defects), "n_escape": sum(is_escape(d) for d in decisions),
            "n_vlm_miss_flagged_by_probe": sum(not d.vlm_flag and bool(d.probe_flag) for d in defects),
            "n_conflict_on_wrong_vlm_label": sum(d.case_rag_status == CONFLICT and d.gt_label is not None
                                                 and d.vlm_pred_label != d.gt_label for d in decisions)}


# ---------------------------------------------------------------- run folder -> inputs

def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_run(run_dir) -> tuple[Path, dict]:
    run_dir = Path(run_dir)
    mpath = run_dir / "run_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"{mpath} does not exist")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise ValueError(f"{run_dir} does not pass verify_manifest: {problems}")
    return run_dir, manifest


def load_val_lock(run_dir: Path, manifest: dict, unseen_report=None) -> dict:
    """Thresholds of A_vlm / B_probe and the val temperature from the run's ``unseen_report.json``; all None when the
    run has none. An explicit report must carry the run's name."""
    path = None
    if unseen_report is not None:
        path = Path(unseen_report)
    elif "unseen_report" in manifest["artifacts"]:
        path = run_dir / manifest["artifacts"]["unseen_report"]["path"]
    if path is None:
        return {"source": None, "sha256": None, "A_vlm_threshold": None, "B_probe_threshold": None,
                "temperature": None, "calibration_status": None, "fpr_budget": None}
    rep = json.loads(path.read_text(encoding="utf-8"))
    if rep["run_name"] != manifest["run_name"]:
        raise ValueError(f"{path} belongs to run {rep['run_name']!r}, not {manifest['run_name']!r}: its val "
                         f"thresholds and temperature do not apply to this model")
    cal = rep.get("calibration") or {}
    fitted = cal.get("status") == "fitted_on_val"
    return {"source": path.as_posix(), "sha256": sha256_file(path), "A_vlm_threshold": rep["thresholds"]["A_vlm"],
            "B_probe_threshold": rep["thresholds"]["B_probe"], "temperature": cal["temperature"] if fitted else None,
            "calibration_status": cal.get("status"), "fpr_budget": rep["unseen_eval"]["fpr_budget"]}


def eval_bank(rows: list[dict], keywords):
    """``eval_loo`` case bank: the eval split's GT captions."""
    if any(r["reference"] is None for r in rows):
        raise ValueError("the Case-RAG bank needs the caption task (GT captions of the eval images)")
    return case_rag.HistoricalCaseBank.from_records(
        [{"sample_id": r["sample_id"], "category": r["category"], "label": r["label"], "caption": r["reference"]}
         for r in rows], keywords)


def replay(run_dir, unseen_report=None, min_score: float = 0.35, top_k: int = 3) -> dict:
    """Decide every eval image of a finished run from its artifacts; returns the report (``decisions`` included)."""
    run_dir, manifest = load_run(run_dir)
    pred_path = run_dir / manifest["artifacts"]["predictions"]["path"]
    preds = _read_jsonl(pred_path)
    rows = case_rag.image_level_rows(manifest, preds)
    expected = manifest["counts"]["eval_classify"]["actual"]
    if len(rows) != expected:
        raise AssertionError(f"{len(rows)} image rows, the manifest records {expected} classify samples")
    keywords = manifest["config"]["eval"]["keywords"]
    seed, space = manifest["config"]["split"]["seed"], case_rag.label_space_from_manifest(manifest)
    letters = {p["sample_id"].rsplit("::", 1)[0]: p for p in preds if p["task"] == "classify"}
    probe = case_rag._probe_labels(manifest, run_dir, rows) if "probe_predictions" in manifest["artifacts"] else None
    lock = load_val_lock(run_dir, manifest, unseen_report)
    unseen = None
    if "unseen_predictions" in manifest["artifacts"]:
        split = manifest["config"]["eval"]["split"]
        unseen = {r["sample_id"]: r for r in _read_jsonl(run_dir / manifest["artifacts"]["unseen_predictions"]["path"])
                  if r["split"] == split}
    bank = eval_bank(rows, keywords)
    decisions = []
    for r in rows:
        p = letters[r["sample_id"]]
        options = classify_options(r["sample_id"], r["category"], space, seed)
        probe_score = None
        if unseen is not None:
            probe_score = unseen[r["sample_id"]]["scores"]["B_probe"]
        d = decide(r["sample_id"], r["category"], p["letter_logprobs"], options, r["caption"], lock, bank, keywords,
                   min_score, top_k, gt_label=r["label"], probe_label=None if probe is None else probe[r["sample_id"]],
                   probe_score=probe_score, exclude_case_ids=[r["sample_id"]])
        if d.vlm_pred_label != r["predicted_label"]:
            raise AssertionError(f"{r['sample_id']}: argmax {d.vlm_pred_label} != recorded {r['predicted_label']}")
        if unseen is not None:
            rec = unseen[r["sample_id"]]
            if abs(rec["scores"]["A_vlm"] - d.vlm_anomaly_score) > FLAG_TOL:
                raise AssertionError(f"{r['sample_id']}: A_vlm {d.vlm_anomaly_score} != recorded {rec['scores']['A_vlm']}")
            if lock["A_vlm_threshold"] is not None and (d.vlm_flag or bool(d.probe_flag)) != rec["flags"]["E_vlm_or_probe"]:
                raise AssertionError(f"{r['sample_id']}: E flag disagrees with unseen_predictions.jsonl")
        decisions.append(d)
    if len(decisions) != expected:
        raise AssertionError(f"decided {len(decisions)} images, expected {expected}")
    provenance = {"run_manifest_sha256": sha256_file(run_dir / "run_manifest.json"),
                  "predictions_sha256": sha256_file(pred_path), "run_git_commit": manifest["git"].get("commit"),
                  "inspect_cli_git": git_info(REPO_ROOT), "unseen_report_sha256": lock["sha256"]}
    if probe is not None:
        provenance["probe_predictions_sha256"] = manifest["artifacts"]["probe_predictions"]["sha256"]
    return {"mode": "replay", "run_name": manifest["run_name"], "run_dir": run_dir.as_posix(),
            "provenance": provenance,
            "params": {"min_score": min_score, "top_k": top_k, "bank_source": "eval_loo",
                       "case_rag_mode": "text_only" if probe is None else "visual_grounded",
                       "val_lock": {k: v for k, v in lock.items() if k != "sha256"}},
            "counts": {"images": {"expected": expected, "actual": len(decisions)}, "bank_cases": len(bank.cases)},
            "summary": summarize(decisions), "decisions": decisions}


# ---------------------------------------------------------------- live inference

def _hf_cached(model_id: str, revision: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(model_id, "config.json", revision=revision), str)


def missing_weights(cfg) -> list[str]:
    """Public checkpoints of a ``hf`` backend config that are not in the local Hugging Face cache."""
    if cfg.run.backend != "hf":
        return []
    parts = [cfg.vision, cfg.llm] + ([cfg.vision_semantic] if "vision_semantic" in cfg else [])
    return [f"{p.model_id}@{p.revision}" for p in parts if not _hf_cached(p.model_id, p.revision)]


def infer_category(image: Path, categories: list[str]) -> str:
    hits = sorted(set(image.parts) & set(categories))
    if len(hits) != 1:
        raise ValueError(f"cannot tell the category of {image} from its path (matches {hits}); pass --category")
    return hits[0]


def live(checkpoint, image, category: str | None = None, unseen_report=None, min_score: float = 0.35,
         top_k: int = 3, device: str = "cpu", allow_download: bool = False) -> dict:
    """Run the stitched model of ``checkpoint`` on one image file and decide it."""
    import torch

    from src.config import validate_config
    from src.data.defect_dataset import DefectDataset
    from src.engine.evaluator import StitchedScorer
    from src.engine.trainer import load_projector
    from src.models.lora import load_lora
    from src.models.stitched_vlm import build_stitched_vlm

    run_dir, manifest = load_run(checkpoint)
    if manifest["run_kind"] != "stitch":
        raise ValueError(f"live inference covers stitch runs, {manifest['run_name']} is {manifest['run_kind']!r}")
    image = Path(image)
    if not image.is_file():
        raise FileNotFoundError(f"image {image} does not exist")
    cfg = validate_config(manifest["config"])
    category = category or infer_category(image, list(cfg.data.categories))
    space = case_rag.label_space_from_manifest(manifest)
    if category not in space:
        raise ValueError(f"category {category!r} is not one the run was trained on: {sorted(space)}")
    if "classify" not in cfg.data.tasks:
        raise ValueError("the run has no classify task: no label to decide on")
    missing = [] if allow_download else missing_weights(cfg)
    if missing:
        raise WeightsUnavailableError(f"public weights not in the Hugging Face cache: {missing}; download them once "
                                      f"(huggingface-cli download <id>) or pass --allow-download")
    try:
        model, tokenizer, _ = build_stitched_vlm(cfg, device)
    except OSError as exc:  # transformers raises OSError for a checkpoint it can neither find nor fetch
        raise WeightsUnavailableError(f"cannot load the public weights of {manifest['run_name']}: {exc}") from exc
    arts = manifest["artifacts"]
    load_projector(model.projector, run_dir / arts["projector"]["path"], arts["projector"]["sha256"])
    if "lora" in cfg.llm:
        load_lora(model.llm, run_dir / arts["lora"]["path"], arts["lora"]["sha256"])
    model.eval()

    preds = _read_jsonl(run_dir / arts["predictions"]["path"])
    rows = case_rag.image_level_rows(manifest, preds)
    in_bank = [r["sample_id"] for r in rows if image.as_posix().endswith(r["sample_id"])]
    record_id = in_bank[0] if in_bank else image.name  # a run image keeps the option order it was evaluated with
    options = classify_options(record_id, category, space, cfg.split.seed)
    base = {"record_id": record_id, "image_relpath": image.name, "label": None, "category": category,
            "mcq_type": None, "answer": None}
    cls = {**base, "sample_id": f"{record_id}::classify", "task": "classify", "options": options,
           "question": cfg.prompt.classify_question.format(options=format_options(options, cfg.prompt.option_format))}
    cap = {**base, "sample_id": f"{record_id}::caption", "task": "caption", "options": None,
           "question": cfg.prompt.caption_question}
    semantic_view = cfg.vision_semantic if "vision_semantic" in cfg else None

    def make_dataset(items, with_answer):
        return DefectDataset(items, image.parent, tokenizer, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual,
                             with_answer, semantic_view)

    scorer = StitchedScorer(model, tokenizer, make_dataset, cfg.eval, cfg.chat.answer_suffix)
    with torch.no_grad():
        letters = scorer.letter_scores([cls])[cls["sample_id"]]
        caption = scorer.generate([cap])[cap["sample_id"]] if "caption" in cfg.data.tasks else None
    keywords = manifest["config"]["eval"]["keywords"]
    bank = eval_bank(rows, keywords)
    lock = load_val_lock(run_dir, manifest, unseen_report)
    d = decide(image.as_posix(), category, letters, options, caption, lock, bank, keywords, min_score, top_k,
               exclude_case_ids=in_bank)
    return {"mode": "live", "run_name": manifest["run_name"], "run_dir": run_dir.as_posix(),
            "provenance": {"run_manifest_sha256": sha256_file(run_dir / "run_manifest.json"),
                           "projector_sha256": arts["projector"]["sha256"],
                           "lora_sha256": arts["lora"]["sha256"] if "lora" in cfg.llm else None,
                           "image_sha256": sha256_file(image), "inspect_cli_git": git_info(REPO_ROOT),
                           "unseen_report_sha256": lock["sha256"]},
            "params": {"min_score": min_score, "top_k": top_k, "bank_source": "eval_loo", "case_rag_mode": "text_only",
                       "device": device, "record_id": record_id, "left_out_of_bank": in_bank,
                       "val_lock": {k: v for k, v in lock.items() if k != "sha256"}},
            "counts": {"images": {"expected": 1, "actual": 1}, "bank_cases": len(bank.cases)},
            "summary": summarize([d]), "decisions": [d]}


# ---------------------------------------------------------------- output

def _f(x, fmt: str = ".3f") -> str:
    return "-" if x is None else format(x, fmt)


def format_decision(d: InspectionDecision, i: int, n: int) -> str:
    gt = "" if d.gt_label is None else f"  (GT {d.gt_label})"
    cal = "uncalibrated, T=1" if d.calibration == "uncalibrated_T1" else f"val T={d.temperature:.3f}"
    probe = "not available" if d.probe_pred_label is None and d.probe_flag is None else (
        f"{d.probe_pred_label or '-'}  margin={_f(d.probe_anomaly_score)}  flag={d.probe_flag}")
    if d.case_rag_status == MATCHED:
        rag = f"{d.case_rag_status}  SOP case {d.matched_case_id} ({d.matched_case_label}, score {d.matched_case_score:.3f})"
    else:
        rag = f"{d.case_rag_status}  {d.case_rag_reason}"
    lines = [f"[{i}/{n}] {d.image_path}{gt}",
             f"  VLM     : {d.vlm_pred_label}  anomaly={d.vlm_anomaly_score:.3f}  confidence={d.calibrated_confidence:.3f} "
             f"({cal})  flag={d.vlm_flag}",
             f"  Probe   : {probe}",
             f"  Cascade : {d.cascade_decision}  (E = VLM OR probe, flags by {d.flag_rule})",
             f"  CaseRAG : {rag}"]
    if d.matched_case_caption is not None:
        lines.append(f"  SOP     : {d.matched_case_caption}")
    lines.append(f"  Caption : {d.vlm_explanation if d.vlm_explanation is not None else '-'}")
    return "\n".join(lines)


def format_report(rep: dict, shown: list[InspectionDecision]) -> str:
    s = rep["summary"]
    head = [f"run {rep['run_name']} ({rep['mode']}), Case-RAG {rep['params']['case_rag_mode']}, "
            f"min_score={rep['params']['min_score']}, top_k={rep['params']['top_k']}",
            f"decided {s['n_images']} image(s): " + ", ".join(f"{k} {v}" for k, v in s["cascade_decision"].items())
            + " | " + ", ".join(f"{k} {v}" for k, v in s["case_rag_status"].items()),
            f"showing {len(shown)}", ""]
    return "\n".join(head + [format_decision(d, i, len(shown)) + "\n" for i, d in enumerate(shown, 1)])


def to_json(rep: dict, shown: list[InspectionDecision], filters: dict) -> dict:
    out = {k: v for k, v in rep.items() if k != "decisions"}
    out["filters"] = filters
    out["counts"] = {**rep["counts"], "shown": len(shown)}
    out["decisions"] = [d.to_dict() for d in shown]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspection decisions: cascade E = VLM OR probe + Case-RAG gate.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--replay-run", help="finished run folder: decide its eval images offline")
    src.add_argument("--checkpoint", help="finished stitch run folder: run its model on --image")
    ap.add_argument("--image", help="replay: substring of the image path; live: image file")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--case-type", choices=CASE_TYPES, default="all")
    ap.add_argument("--unseen-report", default=None, help="unseen_report.json of the same run (val lock)")
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--category", default=None, help="live: category of the image (default: from its path)")
    ap.add_argument("--device", default=None, help="live: torch device (default cuda when available)")
    ap.add_argument("--allow-download", action="store_true", help="live: let transformers fetch missing weights")
    ap.add_argument("--json-out", default=None, help="new JSON file with the shown decisions")
    args = ap.parse_args(argv)
    json_out = None if args.json_out is None else Path(args.json_out)
    try:
        if json_out is not None and json_out.exists():
            raise FileExistsError(f"{json_out} exists; pick a new path")
        if args.replay_run:
            rep = replay(args.replay_run, args.unseen_report, args.min_score, args.top_k)
            shown = select(rep["decisions"], args.image, args.case_type, args.limit)
        else:
            if args.image is None:
                raise ValueError("--checkpoint needs --image <path>")
            if args.case_type != "all":
                raise ValueError("--case-type needs the GT labels of --replay-run")
            device = args.device
            if device is None:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            rep = live(args.checkpoint, args.image, args.category, args.unseen_report, args.min_score, args.top_k,
                       device, args.allow_download)
            shown = rep["decisions"]
    except (ValueError, FileNotFoundError, FileExistsError, WeightsUnavailableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(rep, shown))
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        filters = {"image": args.image, "case_type": args.case_type, "limit": args.limit}
        json_out.write_text(json.dumps(to_json(rep, shown, filters), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {json_out.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
