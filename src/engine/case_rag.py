"""Wave 7 / 8: controlled-vocabulary attributes -> historical case retrieval, with a refusal gate.

    python -m src.engine.case_rag --run-dir <RUN_DIR> --out-dir <OUT_DIR> [--min-score 0.35] [--top-k 3]
        [--bank-source eval_loo | train_split --data-dir <DIR> --local-mirror <MIRROR>]
        [--mode text_only | visual_grounded | compare] [--visual-source probe | knn] [--features <NPZ>]
        [--min-visual-sim <COS>] [--visual-k 5]

The production idea agreed in Round 3 of ``docs/tsmc_vlm_debate_report.md``: the VLM never states a root cause on
its own. It only fills a fixed schema whose words come from a controlled vocabulary (``eval.keywords`` of the run's
config: location and morphology words); the schema is matched against labelled historical defect cases, and when no
case supports it the answer is a refusal that routes the image to manual review.

1. ``extract_structured_attributes(row, keywords)``: one image-level prediction row -> ``{sample_id, category,
   predicted_label, is_anomalous, confidence, location_terms, morphology_terms, raw_caption}``. Terms are the
   caption words that are in the vocabulary, nothing else; a word outside it never becomes an attribute.
2. ``HistoricalCaseBank``: labelled defect cases (``case_id``, ``category``, ``label``, ``location_terms``,
   ``morphology_terms``, ``verified_caption``, optional feature vector). Only cases of the query's ``category``
   are candidates. Score = weighted mean of the components present (``DEFAULT_WEIGHTS``):
   ``label`` 1 if the case label equals the predicted label else 0; ``location`` / ``morphology`` Jaccard of the
   term sets (two empty sets count 0: no words is no evidence); ``visual`` max(0, cosine) only when both the query
   and the case carry a feature vector.
3. ``query_with_refusal(attr, top_k, min_score)``: predicted normal -> ``NORMAL_NO_DEFECT`` (no retrieval); no
   candidate of the category or best score < ``min_score`` -> ``INSUFFICIENT_EVIDENCE_MANUAL_REVIEW`` with
   ``retrieved_cases == []``; otherwise ``CASE_MATCHED`` with up to ``top_k`` cases at or above ``min_score``, each
   with its score, components and the shared terms as evidence. The module never generates a root cause: the only
   explanatory text it returns is the ``verified_caption`` of a retrieved historical case.
4. Wave 8 visual grounding (optional arguments of ``query_with_refusal``; without them the answer is the Wave 7 one).
   The text gate cannot catch a self-consistent error: when the VLM picks the wrong defect type its caption follows
   the wrong label, and the attributes retrieve cases of that wrong type. Two checks read the image without the VLM:
   ``visual_consensus_label`` (the frozen DINOv2 probe's label, or ``HistoricalCaseBank.visual_consensus``: the
   majority label of the top-k cosine neighbours among the category's feature-bearing cases) different from the
   predicted label -> ``REFUSED_VISUAL_TEXT_CONFLICT`` with both readings as evidence; ``min_visual_sim``: the best
   cosine between the query feature and the cases carrying the predicted label below it ->
   ``INSUFFICIENT_EVIDENCE_MANUAL_REVIEW``. A predicted-normal image still never reaches the gate (the disagreement
   is recorded in ``visual_check`` only).

CLI. The run must pass ``verify_manifest``. Classify rows give the predicted label (options rebuilt with
``defect_dataset.classify_options`` from the manifest's split seed and label lists; every recorded GT letter must map
back to the GT defect) and the confidence (softmax over the sample's own option letters); caption rows give the raw
caption. The case bank comes from ``--bank-source``:

- ``eval_loo`` (default, needs only the run folder): the eval split's own GT captions as the case history, queried
  leave-one-image-out (an image never retrieves itself). A proxy for a real defect history.
- ``train_split``: the run's train split rebuilt from the dataset (``--data-dir`` + ``--local-mirror``; split sizes
  must equal the manifest's), i.e. only images the model was trained on form the history.

``--mode visual_grounded`` adds the visual checks. ``--visual-source probe`` reads the run's
``probe_predictions.jsonl`` artifact (ridge probe on frozen DINOv2 features fitted on the train split; its GT labels
must agree with the predictions); ``knn`` votes among bank neighbours and needs ``--features`` (an ``.npz`` with
``sample_id`` and ``feature`` arrays covering every query and every bank case). ``--min-visual-sim`` also needs
``--features``. ``--mode compare`` writes both modes into ``<OUT_DIR>/text_only`` and ``<OUT_DIR>/visual_grounded``
plus ``case_rag_comparison.json`` / ``.md``.

Outputs ``case_rag_report.json`` (provenance, parameters, per-group rates, every image's result) and
``case_rag_report.md``. Groups: correct defect type (retrieval hit rate), wrong defect type and false positive on a
normal image (refusal rate: both refusal statuses), missed defect (predicted normal: the gate never sees it, counted
separately).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from src.data.defect_dataset import classify_options
from src.engine.evaluator import words

STATUS_NORMAL = "NORMAL_NO_DEFECT"
STATUS_REFUSE = "INSUFFICIENT_EVIDENCE_MANUAL_REVIEW"
STATUS_MATCH = "CASE_MATCHED"
STATUS_CONFLICT = "REFUSED_VISUAL_TEXT_CONFLICT"
STATUSES = (STATUS_MATCH, STATUS_REFUSE, STATUS_CONFLICT, STATUS_NORMAL)
REFUSAL_STATUSES = (STATUS_REFUSE, STATUS_CONFLICT)
MODES = ("text_only", "visual_grounded")
VISUAL_SOURCES = ("probe", "knn")
DEFAULT_WEIGHTS = {"label": 1.0, "location": 1.0, "morphology": 1.0, "visual": 1.0}
FACETS = ("location", "morphology")
ATTRIBUTE_KEYS = ("sample_id", "category", "predicted_label", "is_anomalous", "confidence", "location_terms",
                  "morphology_terms", "raw_caption")
REPO_ROOT = Path(__file__).resolve().parents[2]
N_EXAMPLES = 5


def _vocab(keywords) -> dict[str, set[str]]:
    """``eval.keywords`` (a ``Cfg`` or a dict) -> facet -> set of lower-case single words (validated)."""
    kw = keywords.to_dict() if hasattr(keywords, "to_dict") else dict(keywords)
    out = {}
    for facet in FACETS:
        vocab = {w.lower() for w in kw[facet]}
        bad = sorted(w for w in vocab if words(w) != [w])
        if bad:
            raise ValueError(f"keywords.{facet} must be single [a-z0-9]+ words, got {bad}")
        out[facet] = vocab
    return out


def controlled_terms(text: str | None, vocab: set[str]) -> list[str]:
    """Sorted vocabulary words found in ``text`` (empty for None)."""
    return sorted(set(words(text)) & vocab) if text else []


def _split_label(label: str) -> tuple[str, str]:
    cat, sep, defect = label.partition("/")
    if not sep or not cat or not defect or "/" in defect:
        raise ValueError(f"{label!r} is not a category/defect label")
    return cat, defect


def extract_structured_attributes(prediction_row: dict, keywords) -> dict:
    """Image-level row (``sample_id``, ``category``, ``predicted_label``, ``confidence``, ``caption``) -> the fixed
    attribute schema ``ATTRIBUTE_KEYS``. ``is_anomalous`` is ``predicted defect != good``; terms are vocabulary words
    of the caption only."""
    vocab = _vocab(keywords)
    cat, defect = _split_label(prediction_row["predicted_label"])
    if cat != prediction_row["category"]:
        raise ValueError(f"{prediction_row['sample_id']}: predicted label {prediction_row['predicted_label']!r} is "
                         f"outside its category {prediction_row['category']!r}")
    conf = float(prediction_row["confidence"])
    if not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
        raise ValueError(f"{prediction_row['sample_id']}: confidence {conf} is not a probability")
    caption = prediction_row.get("caption")
    return {"sample_id": prediction_row["sample_id"], "category": cat, "predicted_label": prediction_row["predicted_label"],
            "is_anomalous": defect != "good", "confidence": conf,
            "location_terms": controlled_terms(caption, vocab["location"]),
            "morphology_terms": controlled_terms(caption, vocab["morphology"]), "raw_caption": caption}


def jaccard(a, b) -> float:
    """|A & B| / |A | B|; 0 when both are empty (no words is no evidence)."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


class HistoricalCaseBank:
    """Labelled historical defect cases indexed by category; ``query_with_refusal`` is the only answer path."""

    CASE_KEYS = ("case_id", "category", "label", "location_terms", "morphology_terms", "verified_caption")

    def __init__(self, cases: list[dict], weights: dict | None = None):
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        unknown = sorted(set(self.weights) - set(DEFAULT_WEIGHTS))
        if unknown or any(w < 0 for w in self.weights.values()):
            raise ValueError(f"weights must be non-negative and among {list(DEFAULT_WEIGHTS)}, got {self.weights}")
        if sum(self.weights.get(k, 0.0) for k in ("label", *FACETS)) <= 0:
            raise ValueError("at least one of the label / location / morphology weights must be positive")
        self.cases, self.by_category, seen = [], {}, set()
        for c in cases:
            missing = [k for k in self.CASE_KEYS if k not in c]
            if missing:
                raise ValueError(f"case {c.get('case_id')!r} misses {missing}")
            cat, defect = _split_label(c["label"])
            if cat != c["category"]:
                raise ValueError(f"case {c['case_id']}: label {c['label']!r} is outside category {c['category']!r}")
            if defect == "good":
                raise ValueError(f"case {c['case_id']} is a normal image: the bank holds defect cases only")
            if c["case_id"] in seen:
                raise ValueError(f"duplicate case_id {c['case_id']!r}")
            seen.add(c["case_id"])
            case = {k: c[k] for k in self.CASE_KEYS}
            case["location_terms"], case["morphology_terms"] = sorted(c["location_terms"]), sorted(c["morphology_terms"])
            feat = c.get("feature")
            case["feature"] = None if feat is None else _unit(feat, c["case_id"])
            self.cases.append(case)
            self.by_category.setdefault(cat, []).append(case)

    @classmethod
    def from_records(cls, records: list[dict], keywords, weights: dict | None = None,
                     features: dict | None = None) -> "HistoricalCaseBank":
        """Cases from labelled image records (``sample_id``, ``category``, ``label``, ``caption``); normal records are
        left out. ``features``: optional record id -> feature vector."""
        vocab = _vocab(keywords)
        cases = []
        for r in records:
            if _split_label(r["label"])[1] == "good":
                continue
            cases.append({"case_id": r["sample_id"], "category": r["category"], "label": r["label"],
                          "location_terms": controlled_terms(r["caption"], vocab["location"]),
                          "morphology_terms": controlled_terms(r["caption"], vocab["morphology"]),
                          "verified_caption": r["caption"],
                          "feature": None if features is None else features.get(r["sample_id"])})
        return cls(cases, weights)

    def score(self, attr: dict, case: dict, feature=None) -> tuple[float, dict]:
        """Weighted mean of the available components and the components themselves."""
        comp = {"label": 1.0 if case["label"] == attr["predicted_label"] else 0.0,
                "location": jaccard(attr["location_terms"], case["location_terms"]),
                "morphology": jaccard(attr["morphology_terms"], case["morphology_terms"])}
        if feature is not None and case["feature"] is not None:
            comp["visual"] = max(0.0, float(np.dot(_unit(feature, attr["sample_id"]), case["feature"])))
        total = sum(self.weights.get(k, 0.0) for k in comp)
        return sum(self.weights.get(k, 0.0) * v for k, v in comp.items()) / total, comp

    def visual_consensus(self, feature, category: str, k: int = 5, exclude_case_ids=()) -> str | None:
        """Majority label of the ``k`` feature-bearing cases of ``category`` closest to ``feature`` by cosine (ties
        in cosine by case_id; ties in votes by the larger summed cosine, then the label). None when the category has
        no feature-bearing case. The bank holds defect cases only, so the vote never reads ``good``."""
        if k < 1:
            raise ValueError(f"need k >= 1, got {k}")
        q = _unit(feature, "visual_consensus query")
        excluded = set(exclude_case_ids)
        sims = sorted(((float(np.dot(q, c["feature"])), c["case_id"], c["label"])
                       for c in self.by_category.get(category, [])
                       if c["feature"] is not None and c["case_id"] not in excluded), key=lambda t: (-t[0], t[1]))[:k]
        if not sims:
            return None
        votes: dict[str, list[float]] = {}
        for sim, _, label in sims:
            votes.setdefault(label, []).append(sim)
        return min(votes, key=lambda lab: (-len(votes[lab]), -sum(votes[lab]), lab))

    def query_with_refusal(self, attr: dict, top_k: int = 3, min_score: float = 0.35, feature=None,
                           exclude_case_ids=(), visual_consensus_label: str | None = None,
                           visual_source: str | None = None, min_visual_sim: float | None = None) -> dict:
        """Retrieve supporting cases or refuse. ``exclude_case_ids`` keeps an image from retrieving itself.

        Visual grounding (``visual_consensus_label`` or ``min_visual_sim`` given): a consensus label that differs
        from the predicted label -> ``REFUSED_VISUAL_TEXT_CONFLICT``; ``min_visual_sim`` (needs ``feature``) ->
        refuse when the best cosine to a case carrying the predicted label is below it. The result then carries a
        ``visual_check`` record; without them the answer is exactly the text-only one."""
        if top_k < 1 or not 0.0 < min_score <= 1.0:
            raise ValueError(f"need top_k >= 1 and min_score in (0, 1], got {top_k}, {min_score}")
        if min_visual_sim is not None and (feature is None or not -1.0 < min_visual_sim <= 1.0):
            raise ValueError(f"min_visual_sim needs a query feature and a value in (-1, 1], got {min_visual_sim}")
        missing = [k for k in ATTRIBUTE_KEYS if k not in attr]
        if missing:
            raise ValueError(f"attributes of {attr.get('sample_id')!r} miss {missing}")
        if visual_consensus_label is not None:
            _split_label(visual_consensus_label)
        out = {"sample_id": attr["sample_id"], "category": attr["category"], "predicted_label": attr["predicted_label"],
               "confidence": attr["confidence"], "top_score": None, "n_candidates": 0, "retrieved_cases": []}
        if visual_consensus_label is not None or min_visual_sim is not None:
            out["visual_check"] = {"visual_source": visual_source, "visual_consensus_label": visual_consensus_label,
                                   "agrees": None if visual_consensus_label is None
                                   else visual_consensus_label == attr["predicted_label"],
                                   "min_visual_sim": min_visual_sim, "max_same_label_cosine": None}
        if not attr["is_anomalous"]:
            return {**out, "status": STATUS_NORMAL, "reason": "predicted normal: no root-cause retrieval"}
        excluded = set(exclude_case_ids)
        candidates = [c for c in self.by_category.get(attr["category"], []) if c["case_id"] not in excluded]
        out["n_candidates"] = len(candidates)
        if visual_consensus_label is not None and visual_consensus_label != attr["predicted_label"]:
            out["visual_check"]["conflict_evidence"] = {
                "vlm_predicted_label": attr["predicted_label"], "vlm_confidence": attr["confidence"],
                "vlm_location_terms": attr["location_terms"], "vlm_morphology_terms": attr["morphology_terms"],
                "visual_consensus_label": visual_consensus_label, "visual_source": visual_source}
            return {**out, "status": STATUS_CONFLICT,
                    "reason": f"VLM predicts {attr['predicted_label']!r} but the frozen visual reading "
                              f"({visual_source}) is {visual_consensus_label!r}"}
        if not candidates:
            return {**out, "status": STATUS_REFUSE,
                    "reason": f"no historical case of category {attr['category']!r}"}
        if min_visual_sim is not None:
            q = _unit(feature, attr["sample_id"])
            sims = [float(np.dot(q, c["feature"])) for c in candidates
                    if c["label"] == attr["predicted_label"] and c["feature"] is not None]
            best_sim = max(sims) if sims else None
            out["visual_check"]["max_same_label_cosine"] = best_sim
            if best_sim is None:
                return {**out, "status": STATUS_REFUSE,
                        "reason": f"no feature-bearing case labelled {attr['predicted_label']!r}"}
            if best_sim < min_visual_sim:
                return {**out, "status": STATUS_REFUSE,
                        "reason": f"best visual cosine {best_sim:.3f} to {attr['predicted_label']!r} cases "
                                  f"< min_visual_sim {min_visual_sim}"}
        scored = sorted(((*self.score(attr, c, feature), c) for c in candidates), key=lambda t: (-t[0], t[2]["case_id"]))
        best = scored[0][0]
        out["top_score"] = best
        if best < min_score:
            return {**out, "status": STATUS_REFUSE, "reason": f"best score {best:.3f} < min_score {min_score}"}
        retrieved = []
        for score, comp, c in scored[:top_k]:
            if score < min_score:
                break
            retrieved.append({
                "case_id": c["case_id"], "label": c["label"], "score": score, "components": comp,
                "evidence": {"label_agrees": c["label"] == attr["predicted_label"],
                             "shared_location_terms": sorted(set(attr["location_terms"]) & set(c["location_terms"])),
                             "shared_morphology_terms": sorted(set(attr["morphology_terms"]) & set(c["morphology_terms"]))},
                "verified_caption": c["verified_caption"]})
        return {**out, "status": STATUS_MATCH, "reason": f"{len(retrieved)} case(s) with score >= {min_score}",
                "retrieved_cases": retrieved}


def _unit(vec, name: str) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(v).all() or norm == 0.0:
        raise ValueError(f"feature vector of {name!r} is non-finite or zero")
    return v / norm


# ---------------------------------------------------------------- run folder -> image-level rows

def label_space_from_manifest(m: dict) -> dict[str, list[str]]:
    """category -> sorted defect names of the classify options, from the manifest's split label lists (the held-out
    types of a zero-shot Wave 6 run were never options; a ``train_k_shot`` run keeps them)."""
    holdout = m["data"].get("holdout") or {}
    held = set(holdout.get("held_out_defects", [])) if holdout.get("train_k_shot") is None else set()
    space: dict[str, set[str]] = {}
    for labels in m["data"]["split_labels"].values():
        for lab in labels:
            if lab not in held:
                cat, defect = _split_label(lab)
                space.setdefault(cat, set()).add(defect)
    return {c: sorted(v) for c, v in space.items()}


def image_level_rows(manifest: dict, predictions: list[dict]) -> list[dict]:
    """One row per classify question: record id, GT label / caption, predicted label, confidence and the generated
    caption (None when the run has no caption task). Raises when a rebuilt option list contradicts a GT letter."""
    seed, space = manifest["config"]["split"]["seed"], label_space_from_manifest(manifest)
    captions = {p["sample_id"].rsplit("::", 1)[0]: p for p in predictions if p["task"] == "caption"}
    rows = []
    for p in predictions:
        if p["task"] != "classify":
            continue
        rid = p["sample_id"].rsplit("::", 1)[0]
        cat, defect = _split_label(p["label"])
        options = classify_options(rid, cat, space, seed)
        if p["answer"] is not None and options[p["answer"]] != defect:
            raise ValueError(f"{rid}: rebuilt classify options put {defect!r} under a different letter than the "
                             f"recorded answer {p['answer']!r}")
        lp = p["letter_logprobs"]
        top = max(lp.values())
        z = sum(math.exp(v - top) for v in lp.values())
        cap = captions.get(rid)
        rows.append({"sample_id": rid, "category": cat, "label": p["label"], "gt_anomalous": defect != "good",
                     "predicted_label": f"{cat}/{options[p['predicted']]}",
                     "confidence": math.exp(lp[p["predicted"]] - top) / z,
                     "caption": None if cap is None else cap["generated"],
                     "reference": None if cap is None else cap["reference"]})
    if not rows:
        raise ValueError("predictions.jsonl has no classify rows: no predicted label to build attributes from")
    return rows


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _group(row: dict, attr: dict) -> str:
    if row["gt_anomalous"]:
        if not attr["is_anomalous"]:
            return "missed_defect"
        return "correct_defect" if attr["predicted_label"] == row["label"] else "wrong_defect_type"
    return "false_positive" if attr["is_anomalous"] else "correct_normal"


def _rate(num: int, den: int):
    return num / den if den else None


def summarize(results: list[dict]) -> dict:
    """Per-group counts, status counts and the hit / refusal rates of the report."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(r["group"], []).append(r)
    out = {}
    for g in ("correct_defect", "wrong_defect_type", "false_positive", "missed_defect", "correct_normal"):
        rs = groups.get(g, [])
        status = {s: sum(r["status"] == s for r in rs) for s in STATUSES}
        rec = {"n": len(rs), "status_counts": status, "match_rate": _rate(status[STATUS_MATCH], len(rs)),
               "refusal_rate": _rate(sum(status[s] for s in REFUSAL_STATUSES), len(rs)),
               "conflict_rate": _rate(status[STATUS_CONFLICT], len(rs))}
        matched = [r for r in rs if r["status"] == STATUS_MATCH]
        rec["top1_case_label_is_gt"] = _rate(sum(r["retrieved_cases"][0]["label"] == r["label"] for r in matched),
                                             len(matched))
        out[g] = rec
    return out


def load_features(path) -> dict[str, np.ndarray]:
    """``.npz`` with ``sample_id`` (N strings) and ``feature`` (N, D finite floats) -> record id -> vector."""
    with np.load(Path(path), allow_pickle=False) as z:
        if set(z.files) != {"sample_id", "feature"}:
            raise ValueError(f"{path}: need exactly the arrays sample_id and feature, got {sorted(z.files)}")
        ids, feats = [str(i) for i in z["sample_id"]], np.asarray(z["feature"], dtype=np.float64)
    if feats.ndim != 2 or feats.shape[0] != len(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: feature must be (N, D) with N unique sample ids, got {feats.shape} for {len(ids)} ids")
    if not np.isfinite(feats).all():
        raise ValueError(f"{path}: non-finite feature values")
    return dict(zip(ids, feats))


def _probe_labels(manifest: dict, run_dir: Path, rows: list[dict]) -> dict[str, str]:
    """Record id -> label predicted by the run's frozen-feature probe; every query row needs one, with the same GT."""
    art = manifest["artifacts"].get("probe_predictions")
    if art is None:
        raise ValueError("visual_source=probe needs the run's probe_predictions.jsonl artifact (stitch runs only)")
    probe = {r["sample_id"]: r for r in _read_jsonl(run_dir / art["path"])}
    missing = [r["sample_id"] for r in rows if r["sample_id"] not in probe]
    if missing:
        raise AssertionError(f"probe_predictions.jsonl misses {len(missing)} query images, e.g. {missing[:3]}")
    bad = [r["sample_id"] for r in rows if probe[r["sample_id"]]["label"] != r["label"]]
    if bad:
        raise AssertionError(f"probe_predictions.jsonl disagrees with predictions.jsonl on the GT of {bad[:3]}")
    return {r["sample_id"]: probe[r["sample_id"]]["predicted"] for r in rows}


def run_case_rag(run_dir, out_dir, min_score: float = 0.35, top_k: int = 3, bank_source: str = "eval_loo",
                 data_dir=None, local_mirror=None, weights: dict | None = None, mode: str = "text_only",
                 visual_source: str = "probe", features=None, min_visual_sim: float | None = None,
                 visual_k: int = 5) -> dict:
    """Build attributes for every eval image of a verified run, query the case bank, write both reports.

    ``mode="visual_grounded"`` adds the visual checks of ``query_with_refusal``: the consensus label comes from the
    run's probe (``visual_source="probe"``) or from the top-``visual_k`` bank neighbours (``"knn"``, needs
    ``features``); ``min_visual_sim`` also needs ``features`` (path of an ``.npz``, see ``load_features``). With
    ``features`` every query and bank case carries a vector, so the visual cosine also enters the score (Wave 7)."""
    from src.utils.manifest import git_info, sha256_file, verify_manifest

    if mode not in MODES or visual_source not in VISUAL_SOURCES:
        raise ValueError(f"mode must be one of {MODES} and visual_source one of {VISUAL_SOURCES}, "
                         f"got {mode!r}, {visual_source!r}")
    grounded = mode == "visual_grounded"
    if not grounded and (features is not None or min_visual_sim is not None):
        raise ValueError("features / min_visual_sim belong to mode=visual_grounded")
    if grounded and features is None and (visual_source == "knn" or min_visual_sim is not None):
        raise ValueError("visual_source=knn and min_visual_sim need features (an .npz of sample_id and feature)")
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    mpath = run_dir / "run_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise ValueError(f"{run_dir} does not pass verify_manifest: {problems}")
    pred_path = run_dir / manifest["artifacts"]["predictions"]["path"]
    rows = image_level_rows(manifest, _read_jsonl(pred_path))
    expected = manifest["counts"]["eval_classify"]["actual"]
    if len(rows) != expected:
        raise AssertionError(f"{len(rows)} image rows, the manifest records {expected} classify samples")
    keywords = manifest["config"]["eval"]["keywords"]

    if bank_source == "eval_loo":
        if any(r["reference"] is None for r in rows):
            raise ValueError("bank_source=eval_loo needs the caption task (GT captions of the eval images)")
        bank_records = [{"sample_id": r["sample_id"], "category": r["category"], "label": r["label"],
                         "caption": r["reference"]} for r in rows]
    elif bank_source == "train_split":
        bank_records = _train_split_records(manifest, data_dir, local_mirror)
    else:
        raise ValueError(f"bank_source must be eval_loo or train_split, got {bank_source!r}")
    feats = None if features is None else load_features(features)
    if feats is not None:
        need = [r["sample_id"] for r in rows] + [r["sample_id"] for r in bank_records
                                                 if _split_label(r["label"])[1] != "good"]
        missing = sorted({i for i in need if i not in feats})
        if missing:
            raise AssertionError(f"{features} misses {len(missing)} query / bank images, e.g. {missing[:3]}")
    bank = HistoricalCaseBank.from_records(bank_records, keywords, weights, features=feats)
    probe = _probe_labels(manifest, run_dir, rows) if grounded and visual_source == "probe" else None

    results = []
    for row in rows:
        attr = extract_structured_attributes(row, keywords)
        exclude = [row["sample_id"]] if bank_source == "eval_loo" else []
        feature = None if feats is None else feats[row["sample_id"]]
        visual = {}
        if grounded:
            consensus = (probe[row["sample_id"]] if probe is not None
                         else bank.visual_consensus(feature, row["category"], visual_k, exclude))
            visual = {"visual_consensus_label": consensus, "min_visual_sim": min_visual_sim,
                      "visual_source": "dinov2_probe" if probe is not None else f"knn_top{visual_k}"}
        res = bank.query_with_refusal(attr, top_k=top_k, min_score=min_score, feature=feature,
                                      exclude_case_ids=exclude, **visual)
        if res["status"] != STATUS_MATCH and res["retrieved_cases"]:
            raise AssertionError(f"{row['sample_id']}: a {res['status']} answer carries retrieved cases")
        results.append({**res, "label": row["label"], "group": _group(row, attr), "attributes": attr})
    if len(results) != expected:
        raise AssertionError(f"queried {len(results)} images, expected {expected}")

    matched = sorted((r for r in results if r["status"] == STATUS_MATCH), key=lambda r: (-r["top_score"], r["sample_id"]))
    refused = sorted((r for r in results if r["status"] in REFUSAL_STATUSES and r["group"] != "correct_defect"),
                     key=lambda r: (-r["confidence"], r["sample_id"]))
    provenance = {"run_manifest_sha256": sha256_file(mpath), "predictions_sha256": sha256_file(pred_path),
                  "run_config_sha256": manifest["config_sha256"], "run_git_commit": manifest["git"].get("commit"),
                  "case_rag_git": git_info(REPO_ROOT)}
    if probe is not None:
        provenance["probe_predictions_sha256"] = manifest["artifacts"]["probe_predictions"]["sha256"]
    if features is not None:
        provenance["features_sha256"] = sha256_file(features)
    report = {
        "run_name": manifest["run_name"], "run_kind": manifest["run_kind"], "run_dir": run_dir.as_posix(),
        "provenance": provenance,
        "params": {"mode": mode, "min_score": min_score, "top_k": top_k, "weights": bank.weights,
                   "bank_source": bank_source, "keywords": keywords,
                   "visual_source": visual_source if grounded else None,
                   "visual_k": visual_k if grounded and probe is None else None,
                   "min_visual_sim": min_visual_sim, "features": None if features is None else Path(features).name},
        "counts": {"images": {"expected": expected, "actual": len(results)}, "bank_cases": len(bank.cases),
                   "bank_categories": len(bank.by_category)},
        "bank_case_ids": [c["case_id"] for c in bank.cases],
        "status_counts": {s: sum(r["status"] == s for r in results) for s in STATUSES},
        "groups": summarize(results),
        "examples": {"matched": matched[:N_EXAMPLES], "refused": refused[:N_EXAMPLES]},
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "case_rag_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "case_rag_report.md").write_text(report_markdown(report), encoding="utf-8")
    return report


COMPARE_GROUPS = ("correct_defect", "wrong_defect_type", "false_positive", "missed_defect")


def compare_modes(text_rep: dict, visual_rep: dict) -> dict:
    """Per-group match / refusal rates of the two modes on the same images (sample ids must line up)."""
    ids = [r["sample_id"] for r in text_rep["results"]]
    if ids != [r["sample_id"] for r in visual_rep["results"]]:
        raise AssertionError("the two reports do not cover the same images in the same order")
    groups = {}
    for g in COMPARE_GROUPS:
        t, v = text_rep["groups"][g], visual_rep["groups"][g]
        groups[g] = {"n": t["n"], "text_only": {k: t[k] for k in ("match_rate", "refusal_rate", "status_counts")},
                     "visual_grounded": {k: v[k] for k in ("match_rate", "refusal_rate", "conflict_rate",
                                                           "status_counts")}}
    flipped = [{"sample_id": a["sample_id"], "group": a["group"], "label": a["label"],
                "predicted_label": a["predicted_label"], "text_only": a["status"], "visual_grounded": b["status"],
                "visual_consensus_label": (b.get("visual_check") or {}).get("visual_consensus_label")}
               for a, b in zip(text_rep["results"], visual_rep["results"]) if a["status"] != b["status"]]
    return {"run_name": text_rep["run_name"], "params": {"text_only": text_rep["params"],
                                                         "visual_grounded": visual_rep["params"]},
            "provenance": visual_rep["provenance"], "counts": text_rep["counts"], "groups": groups,
            "n_status_changed": len(flipped), "status_changed": flipped}


def run_case_rag_comparison(run_dir, out_dir, **kwargs) -> dict:
    """Both modes on the same run (``<out_dir>/text_only``, ``<out_dir>/visual_grounded``) and the comparison
    (``case_rag_comparison.json`` / ``.md``). ``features`` / ``min_visual_sim`` apply to the grounded mode only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    text_kw = {k: v for k, v in kwargs.items() if k not in ("features", "min_visual_sim", "visual_source", "visual_k")}
    text_rep = run_case_rag(run_dir, out_dir / "text_only", mode="text_only", **text_kw)
    visual_rep = run_case_rag(run_dir, out_dir / "visual_grounded", mode="visual_grounded", **kwargs)
    cmp = compare_modes(text_rep, visual_rep)
    (out_dir / "case_rag_comparison.json").write_text(json.dumps(cmp, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "case_rag_comparison.md").write_text(comparison_markdown(cmp), encoding="utf-8")
    return cmp


def _train_split_records(manifest: dict, data_dir, local_mirror) -> list[dict]:
    """The run's train split, rebuilt from the dataset with the run's own config (sizes must match the manifest)."""
    from src.config import validate_config
    from src.data.download_mmad import prepare_dataset
    from src.engine.pipeline import local_mirror_fetcher, make_splits

    if data_dir is None or local_mirror is None:
        raise ValueError("bank_source=train_split needs data_dir and local_mirror")
    cfg = validate_config(manifest["config"])
    records, _ = prepare_dataset(cfg, data_dir, local_mirror_fetcher(local_mirror))
    train = make_splits(cfg, records)["train"]
    if len(train) != manifest["data"]["split_sizes"]["train"]:
        raise AssertionError(f"rebuilt train split has {len(train)} images, the manifest records "
                             f"{manifest['data']['split_sizes']['train']}")
    return train


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}"


GROUP_NAMES = {"correct_defect": "分類正確的瑕疵", "wrong_defect_type": "瑕疵類型判錯", "false_positive": "正常圖誤報",
               "missed_defect": "漏檢(判成good)", "correct_normal": "正常圖判正常"}


def report_markdown(rep: dict) -> str:
    """Human-readable summary: group table, then named matches and refusals."""
    p, g = rep["params"], rep["groups"]
    mode = p.get("mode", "text_only")
    visual = ""
    if mode == "visual_grounded":
        visual = (f"；視覺讀法`{p['visual_source']}`" + (f"(k={p['visual_k']})" if p["visual_k"] else "")
                  + ("" if p["min_visual_sim"] is None else f"、`min_visual_sim={p['min_visual_sim']}`"))
    lines = [f"# Case-RAG拒答閘門：{rep['run_name']}", "",
             f"- 模式：`{mode}`{visual}",
             f"- 歷史case來源：`{p['bank_source']}`，{rep['counts']['bank_cases']}個瑕疵case、"
             f"{rep['counts']['bank_categories']}個類別；`min_score={p['min_score']}`、`top_k={p['top_k']}`",
             f"- 查詢影像：{rep['counts']['images']['actual']}張(manifest記錄{rep['counts']['images']['expected']}張)",
             f"- 狀態：" + "、".join(f"`{k}` {v}" for k, v in rep["status_counts"].items()), "",
             "| 群組 | N | 命中(CASE_MATCHED) | 拒答(兩種合計) | 其中視覺衝突 | 判正常 | top-1 case標籤=GT |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, name in GROUP_NAMES.items():
        r = g[key]
        lines.append(f"| {name} | {r['n']} | {_fmt(r['match_rate'])} | {_fmt(r['refusal_rate'])} | "
                     f"{r['status_counts'][STATUS_CONFLICT]} | {r['status_counts'][STATUS_NORMAL]} | "
                     f"{_fmt(r['top1_case_label_is_gt'])} |")
    lines += ["", "漏檢的瑕疵在閘門前就被判為正常，閘門看不到，只能靠前段的視覺閘門與val鎖門檻處理。", "",
              f"## Top-{N_EXAMPLES}具名case匹配", ""]
    for r in rep["examples"]["matched"]:
        c = r["retrieved_cases"][0]
        lines.append(f"- `{r['sample_id']}`(GT `{r['label']}`、預測`{r['predicted_label']}`、p={r['confidence']:.2f}) "
                     f"-> `{c['case_id']}` score {c['score']:.3f}；共同部位{c['evidence']['shared_location_terms']}、"
                     f"共同型態{c['evidence']['shared_morphology_terms']}；歷史紀錄：{c['verified_caption']}")
    lines += ["", f"## 拒答範例(判錯或誤報、依信心排序前{N_EXAMPLES})", ""]
    for r in rep["examples"]["refused"]:
        a = r["attributes"]
        lines.append(f"- `{r['sample_id']}`(GT `{r['label']}`、預測`{r['predicted_label']}`、p={r['confidence']:.2f})："
                     f"`{r['status']}` {r['reason']}；抽出部位{a['location_terms']}、型態{a['morphology_terms']}")
    return "\n".join(lines) + "\n"


def comparison_markdown(cmp: dict) -> str:
    """text_only vs visual_grounded on the same images: one row per group."""
    vp = cmp["params"]["visual_grounded"]
    lines = [f"# Case-RAG消融：text_only vs visual_grounded({cmp['run_name']})", "",
             f"- 查詢影像：{cmp['counts']['images']['actual']}張；歷史case：`{vp['bank_source']}`，"
             f"{cmp['counts']['bank_cases']}個瑕疵case；`min_score={vp['min_score']}`、`top_k={vp['top_k']}`",
             f"- 視覺讀法：`{vp['visual_source']}`" + (f"(k={vp['visual_k']})" if vp["visual_k"] else "")
             + ("" if vp["min_visual_sim"] is None else f"；`min_visual_sim={vp['min_visual_sim']}`"),
             f"- 狀態改變的影像：{cmp['n_status_changed']}張", "",
             "| 群組 | N | text_only命中 | text_only拒答 | visual_grounded命中 | visual_grounded拒答 | 其中視覺衝突 |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in COMPARE_GROUPS:
        r = cmp["groups"][key]
        t, v = r["text_only"], r["visual_grounded"]
        lines.append(f"| {GROUP_NAMES[key]} | {r['n']} | {_fmt(t['match_rate'])} | {_fmt(t['refusal_rate'])} | "
                     f"{_fmt(v['match_rate'])} | {_fmt(v['refusal_rate'])} | {_fmt(v['conflict_rate'])} |")
    lines += ["", "拒答 = `INSUFFICIENT_EVIDENCE_MANUAL_REVIEW` + `REFUSED_VISUAL_TEXT_CONFLICT`。漏檢的瑕疵兩種模式都判正常，"
              "閘門看不到。", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Controlled-attribute case retrieval with a refusal gate on one run.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True, help="new directory for case_rag_report.json / .md")
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--bank-source", choices=["eval_loo", "train_split"], default="eval_loo")
    ap.add_argument("--data-dir", default=None, help="dataset cache root (bank-source train_split)")
    ap.add_argument("--local-mirror", default=None, help="folder with mmad.json + the archive (train_split)")
    ap.add_argument("--mode", choices=[*MODES, "compare"], default="text_only",
                    help="compare: both modes into <out-dir>/text_only and <out-dir>/visual_grounded + comparison")
    ap.add_argument("--visual-source", choices=list(VISUAL_SOURCES), default="probe",
                    help="probe: the run's probe_predictions.jsonl; knn: majority of bank neighbours (needs --features)")
    ap.add_argument("--features", default=None, help=".npz with sample_id and feature arrays (knn, --min-visual-sim)")
    ap.add_argument("--min-visual-sim", type=float, default=None)
    ap.add_argument("--visual-k", type=int, default=5)
    args = ap.parse_args(argv)
    common = {"min_score": args.min_score, "top_k": args.top_k, "bank_source": args.bank_source,
              "data_dir": args.data_dir, "local_mirror": args.local_mirror}
    visual = {"visual_source": args.visual_source, "features": args.features, "min_visual_sim": args.min_visual_sim,
              "visual_k": args.visual_k}
    if args.mode == "compare":
        cmp = run_case_rag_comparison(args.run_dir, args.out_dir, **common, **visual)
        print(json.dumps({"run": cmp["run_name"], "n_status_changed": cmp["n_status_changed"],
                          **{f"{g}_refusal_rate": {m: cmp["groups"][g][m]["refusal_rate"]
                                                   for m in ("text_only", "visual_grounded")}
                             for g in ("correct_defect", "wrong_defect_type", "false_positive")}},
                         ensure_ascii=False))
        return
    if args.mode == "text_only":  # --features / --min-visual-sim still reach run_case_rag, which refuses them
        visual = {"features": args.features, "min_visual_sim": args.min_visual_sim}
    rep = run_case_rag(args.run_dir, args.out_dir, mode=args.mode, **common, **visual)
    g = rep["groups"]
    print(json.dumps({"run": rep["run_name"], "mode": args.mode, "status_counts": rep["status_counts"],
                      "correct_defect_match_rate": g["correct_defect"]["match_rate"],
                      "wrong_defect_type_refusal_rate": g["wrong_defect_type"]["refusal_rate"],
                      "false_positive_refusal_rate": g["false_positive"]["refusal_rate"]}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
