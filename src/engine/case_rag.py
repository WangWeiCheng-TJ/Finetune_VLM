"""Wave 7: controlled-vocabulary attributes -> historical case retrieval, with a refusal gate.

    python -m src.engine.case_rag --run-dir <RUN_DIR> --out-dir <OUT_DIR> [--min-score 0.35] [--top-k 3]
        [--bank-source eval_loo | train_split --data-dir <DIR> --local-mirror <MIRROR>]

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

CLI. The run must pass ``verify_manifest``. Classify rows give the predicted label (options rebuilt with
``defect_dataset.classify_options`` from the manifest's split seed and label lists; every recorded GT letter must map
back to the GT defect) and the confidence (softmax over the sample's own option letters); caption rows give the raw
caption. The case bank comes from ``--bank-source``:

- ``eval_loo`` (default, needs only the run folder): the eval split's own GT captions as the case history, queried
  leave-one-image-out (an image never retrieves itself). A proxy for a real defect history.
- ``train_split``: the run's train split rebuilt from the dataset (``--data-dir`` + ``--local-mirror``; split sizes
  must equal the manifest's), i.e. only images the model was trained on form the history.

Outputs ``case_rag_report.json`` (provenance, parameters, per-group rates, every image's result) and
``case_rag_report.md``. Groups: correct defect type (retrieval hit rate), wrong defect type and false positive on a
normal image (refusal rate), missed defect (predicted normal: the gate never sees it, counted separately).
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

    def query_with_refusal(self, attr: dict, top_k: int = 3, min_score: float = 0.35, feature=None,
                           exclude_case_ids=()) -> dict:
        """Retrieve supporting cases or refuse. ``exclude_case_ids`` keeps an image from retrieving itself."""
        if top_k < 1 or not 0.0 < min_score <= 1.0:
            raise ValueError(f"need top_k >= 1 and min_score in (0, 1], got {top_k}, {min_score}")
        missing = [k for k in ATTRIBUTE_KEYS if k not in attr]
        if missing:
            raise ValueError(f"attributes of {attr.get('sample_id')!r} miss {missing}")
        out = {"sample_id": attr["sample_id"], "category": attr["category"], "predicted_label": attr["predicted_label"],
               "confidence": attr["confidence"], "top_score": None, "n_candidates": 0, "retrieved_cases": []}
        if not attr["is_anomalous"]:
            return {**out, "status": STATUS_NORMAL, "reason": "predicted normal: no root-cause retrieval"}
        excluded = set(exclude_case_ids)
        candidates = [c for c in self.by_category.get(attr["category"], []) if c["case_id"] not in excluded]
        out["n_candidates"] = len(candidates)
        if not candidates:
            return {**out, "status": STATUS_REFUSE,
                    "reason": f"no historical case of category {attr['category']!r}"}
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
        status = {s: sum(r["status"] == s for r in rs) for s in (STATUS_MATCH, STATUS_REFUSE, STATUS_NORMAL)}
        rec = {"n": len(rs), "status_counts": status, "match_rate": _rate(status[STATUS_MATCH], len(rs)),
               "refusal_rate": _rate(status[STATUS_REFUSE], len(rs))}
        matched = [r for r in rs if r["status"] == STATUS_MATCH]
        rec["top1_case_label_is_gt"] = _rate(sum(r["retrieved_cases"][0]["label"] == r["label"] for r in matched),
                                             len(matched))
        out[g] = rec
    return out


def run_case_rag(run_dir, out_dir, min_score: float = 0.35, top_k: int = 3, bank_source: str = "eval_loo",
                 data_dir=None, local_mirror=None, weights: dict | None = None) -> dict:
    """Build attributes for every eval image of a verified run, query the case bank, write both reports."""
    from src.utils.manifest import git_info, sha256_file, verify_manifest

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
    bank = HistoricalCaseBank.from_records(bank_records, keywords, weights)

    results = []
    for row in rows:
        attr = extract_structured_attributes(row, keywords)
        res = bank.query_with_refusal(attr, top_k=top_k, min_score=min_score,
                                      exclude_case_ids=[row["sample_id"]] if bank_source == "eval_loo" else ())
        if res["status"] != STATUS_MATCH and res["retrieved_cases"]:
            raise AssertionError(f"{row['sample_id']}: a {res['status']} answer carries retrieved cases")
        results.append({**res, "label": row["label"], "group": _group(row, attr), "attributes": attr})
    if len(results) != expected:
        raise AssertionError(f"queried {len(results)} images, expected {expected}")

    matched = sorted((r for r in results if r["status"] == STATUS_MATCH), key=lambda r: (-r["top_score"], r["sample_id"]))
    refused = sorted((r for r in results if r["status"] == STATUS_REFUSE and r["group"] != "correct_defect"),
                     key=lambda r: (-r["confidence"], r["sample_id"]))
    report = {
        "run_name": manifest["run_name"], "run_kind": manifest["run_kind"], "run_dir": run_dir.as_posix(),
        "provenance": {"run_manifest_sha256": sha256_file(mpath), "predictions_sha256": sha256_file(pred_path),
                       "run_config_sha256": manifest["config_sha256"], "run_git_commit": manifest["git"].get("commit"),
                       "case_rag_git": git_info(REPO_ROOT)},
        "params": {"min_score": min_score, "top_k": top_k, "weights": bank.weights, "bank_source": bank_source,
                   "keywords": keywords},
        "counts": {"images": {"expected": expected, "actual": len(results)}, "bank_cases": len(bank.cases),
                   "bank_categories": len(bank.by_category)},
        "bank_case_ids": [c["case_id"] for c in bank.cases],
        "status_counts": {s: sum(r["status"] == s for r in results) for s in (STATUS_MATCH, STATUS_REFUSE, STATUS_NORMAL)},
        "groups": summarize(results),
        "examples": {"matched": matched[:N_EXAMPLES], "refused": refused[:N_EXAMPLES]},
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "case_rag_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "case_rag_report.md").write_text(report_markdown(report), encoding="utf-8")
    return report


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


def report_markdown(rep: dict) -> str:
    """Human-readable summary: group table, then named matches and refusals."""
    p, g = rep["params"], rep["groups"]
    lines = [f"# Case-RAG拒答閘門：{rep['run_name']}", "",
             f"- 歷史case來源：`{p['bank_source']}`，{rep['counts']['bank_cases']}個瑕疵case、"
             f"{rep['counts']['bank_categories']}個類別；`min_score={p['min_score']}`、`top_k={p['top_k']}`",
             f"- 查詢影像：{rep['counts']['images']['actual']}張(manifest記錄{rep['counts']['images']['expected']}張)",
             f"- 狀態：" + "、".join(f"`{k}` {v}" for k, v in rep["status_counts"].items()), "",
             "| 群組 | N | 命中(CASE_MATCHED) | 拒答(INSUFFICIENT) | 判正常 | top-1 case標籤=GT |",
             "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    names = {"correct_defect": "分類正確的瑕疵", "wrong_defect_type": "瑕疵類型判錯", "false_positive": "正常圖誤報",
             "missed_defect": "漏檢(判成good)", "correct_normal": "正常圖判正常"}
    for key, name in names.items():
        r = g[key]
        lines.append(f"| {name} | {r['n']} | {_fmt(r['match_rate'])} | {_fmt(r['refusal_rate'])} | "
                     f"{r['status_counts'][STATUS_NORMAL]} | {_fmt(r['top1_case_label_is_gt'])} |")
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
                     f"{r['reason']}；抽出部位{a['location_terms']}、型態{a['morphology_terms']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Controlled-attribute case retrieval with a refusal gate on one run.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True, help="new directory for case_rag_report.json / .md")
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--bank-source", choices=["eval_loo", "train_split"], default="eval_loo")
    ap.add_argument("--data-dir", default=None, help="dataset cache root (bank-source train_split)")
    ap.add_argument("--local-mirror", default=None, help="folder with mmad.json + the archive (train_split)")
    args = ap.parse_args(argv)
    rep = run_case_rag(args.run_dir, args.out_dir, args.min_score, args.top_k, args.bank_source, args.data_dir,
                       args.local_mirror)
    g = rep["groups"]
    print(json.dumps({"run": rep["run_name"], "status_counts": rep["status_counts"],
                      "correct_defect_match_rate": g["correct_defect"]["match_rate"],
                      "wrong_defect_type_refusal_rate": g["wrong_defect_type"]["refusal_rate"],
                      "false_positive_refusal_rate": g["false_positive"]["refusal_rate"]}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
