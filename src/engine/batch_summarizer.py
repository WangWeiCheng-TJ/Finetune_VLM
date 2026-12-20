"""Aggregate per-image predictions of one evaluation batch into a production-line anomaly summary.

Template-based and deterministic (no LLM call): per category it counts images flagged anomalous,
the predicted defect-type distribution (from the ``classify`` task) and the defect-location and
morphology keywords that appear in the generated captions.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from src.engine.evaluator import words


def summarize_batch(predictions: list[dict], samples: list[dict], location_words: list[str],
                    morphology_words: list[str], top_k: int) -> dict:
    """category -> images seen, images whose predicted defect type is not ``good``, the predicted type
    counts, and the ``top_k`` location / morphology keywords of the generated captions."""
    by_id = {s["sample_id"]: s for s in samples}
    cats: dict[str, dict] = defaultdict(lambda: {"images": set(), "flagged": set(), "defect_types": Counter(),
                                                 "locations": Counter(), "morphology": Counter()})
    loc, mor = {w.lower() for w in location_words}, {w.lower() for w in morphology_words}
    for p in predictions:
        s = by_id[p["sample_id"]]
        c = cats[s["category"]]
        c["images"].add(s["record_id"])
        if p["task"] == "classify":
            defect = s["options"][p["predicted"]]
            c["defect_types"][defect] += 1
            if defect != "good":
                c["flagged"].add(s["record_id"])
        elif p["task"] == "caption":
            toks = set(words(p["generated"]))
            c["locations"].update(sorted(toks & loc))
            c["morphology"].update(sorted(toks & mor))
    out = {}
    for cat in sorted(cats):
        c = cats[cat]
        out[cat] = {"n_images": len(c["images"]), "n_flagged_anomalous": len(c["flagged"]),
                    "flag_rate": len(c["flagged"]) / len(c["images"]),
                    "predicted_defect_types": dict(c["defect_types"].most_common()),
                    "top_locations": c["locations"].most_common(top_k),
                    "top_morphology": c["morphology"].most_common(top_k)}
    return out


def summary_markdown(summary: dict) -> str:
    """One Markdown table row per category."""
    lines = ["| 類別 | 影像數 | 判定異常 | 異常率 | 預測缺陷分布 | 高頻部位 | 高頻型態 |",
             "| :--- | ---: | ---: | ---: | :--- | :--- | :--- |"]
    for cat, s in summary.items():
        types = ", ".join(f"{k}:{v}" for k, v in s["predicted_defect_types"].items()) or "-"
        locs = ", ".join(f"{k}({v})" for k, v in s["top_locations"]) or "-"
        mors = ", ".join(f"{k}({v})" for k, v in s["top_morphology"]) or "-"
        lines.append(f"| {cat} | {s['n_images']} | {s['n_flagged_anomalous']} | {s['flag_rate']:.2f} | {types} | "
                     f"{locs} | {mors} |")
    return "\n".join(lines) + "\n"
