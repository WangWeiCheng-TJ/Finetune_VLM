"""Open Item O2 (reasoning dimension): caption quality and per-type MCQ accuracy of the completed Wave 13 runs
(read-only, no torch).

    python scripts/reasoning_dimension_report.py [--results-root results] [--out-dir results/wave13_summary]
        [--config CONFIG.json]

Runs are the ``runs`` of ``scripts/wave13_mcnemar_and_two_level.py`` (same session / run_name lookup; Runs 5/6/7 are
optional and skipped with a reason when absent). Probe entries have no caption or MCQ output and are listed as
not applicable. A run enters only when ``verify_manifest`` finds no problem and every recomputed number matches the
manifest (caption BLEU-4, ROUGE-L, location / morphology keyword precision and recall, MCQ accuracy overall and per
type, with the per-type counts); otherwise the whole run is skipped and listed with the reason (no sample is ever
skipped inside a run). The exit code is 1 when a required run was skipped.

Per run, from ``predictions.jsonl`` (caption rows: ``reference`` / ``generated``; mcq rows: ``mcq_type`` / ``answer`` /
``predicted``) and the keyword lists of the run's own ``config.eval.keywords``:

- Caption: corpus BLEU-4, mean ROUGE-L F1, keyword precision / recall for location and morphology words.
- MCQ: accuracy per MMAD question type (Anomaly Detection, Defect Classification, Defect Localization, Defect
  Description; all four are required) and overall, next to the constant-letter / constant-text floors and the
  nearest-training-caption baseline that the run's manifest recorded (reference values, copied, not recomputed).

Outputs in ``--out-dir``: ``reasoning_report.json`` and ``reasoning_report.md``. Every result-defining parameter lives
in ``DEFAULT_CONFIG`` (or the ``--config`` JSON, whose top-level keys replace the defaults). The text metrics are
torch-free copies of ``src/engine/evaluator.py``; ``tests/test_o2_o13_reports.py`` pins them to the original.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave13_mcnemar_and_two_level as w13  # noqa: E402
from src.utils.manifest import git_info, sha256_file, verify_manifest  # noqa: E402

TOL = 1e-9
RunSkip = w13.RunSkip

DEFAULT_CONFIG = {
    "results_root": "results",
    "out_dir": "results/wave13_summary",
    "expected_caption": 302,
    "expected_mcq": 946,
    "mcq_types": ["Anomaly Detection", "Defect Classification", "Defect Localization", "Defect Description"],
    # Same runs as the two-level / McNemar script (one definition of "the completed Wave 13 runs").
    "runs": copy.deepcopy(w13.DEFAULT_CONFIG["runs"]),
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- text metrics (torch-free copy of evaluator.py)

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


def caption_metrics(hyps: list[str], refs: list[str], keywords: dict) -> dict:
    """BLEU-4, mean ROUGE-L F1 and location / morphology keyword hits (``keywords``: {location, morphology})."""
    return {"bleu4": corpus_bleu4(hyps, refs),
            "rouge_l_f1": sum(rouge_l_f1(h, r) for h, r in zip(hyps, refs)) / len(refs),
            "keywords_location": keyword_hits(hyps, refs, keywords["location"]),
            "keywords_morphology": keyword_hits(hyps, refs, keywords["morphology"])}


# ---------------------------------------------------------------- MCQ

def mcq_by_type(mcq: list[dict], types: list[str]) -> dict:
    """Accuracy overall and per question type; every type in ``types`` must occur, no other type may."""
    seen = {r["mcq_type"] for r in mcq}
    _require(seen == set(types), f"mcq types {sorted(seen)} differ from the expected {sorted(types)}")
    out = {"accuracy": sum(r["predicted"] == r["answer"] for r in mcq) / len(mcq), "n": len(mcq),
           "accuracy_by_type": {}, "n_by_type": {}}
    for t in types:
        sub = [r for r in mcq if r["mcq_type"] == t]
        out["accuracy_by_type"][t] = sum(r["predicted"] == r["answer"] for r in sub) / len(sub)
        out["n_by_type"][t] = len(sub)
    return out


# ---------------------------------------------------------------- audit against the manifest

def _close(name: str, got, want) -> None:
    if got is None or want is None:
        _require(got is None and want is None, f"recomputed {name}={got!r} differs from the manifest's {want!r}")
        return
    _require(abs(got - want) <= TOL, f"recomputed {name}={got!r} differs from the manifest's {want!r}")


def audit_against_manifest(cap: dict, mcq: dict, manifest: dict) -> None:
    ev = (manifest.get("metrics") or {}).get("eval")
    if ev is None or "caption" not in ev or "mcq" not in ev:
        raise RunSkip("manifest has no metrics.eval.caption / metrics.eval.mcq to audit the recomputed numbers against")
    mc = ev["caption"]
    for key in ("bleu4", "rouge_l_f1"):
        _close(f"caption.{key}", cap[key], mc[key])
    for fam in ("keywords_location", "keywords_morphology"):
        for key in ("recall", "precision", "n_reference_keywords", "n_generated_keywords"):
            _close(f"caption.{fam}.{key}", cap[fam][key], mc[fam][key])
    _close("mcq.accuracy", mcq["accuracy"], ev["mcq"]["accuracy"])
    _require(set(ev["mcq"]["accuracy_by_type"]) == set(mcq["accuracy_by_type"]),
             "manifest mcq types differ from the recomputed ones")
    for t, acc in mcq["accuracy_by_type"].items():
        _close(f"mcq.accuracy_by_type[{t}]", acc, ev["mcq"]["accuracy_by_type"][t])
    for t, n in mcq["n_by_type"].items():
        _require(ev["mcq"]["n_by_type"][t] == n, f"mcq n_by_type[{t}] {n} != manifest {ev['mcq']['n_by_type'][t]}")


# ---------------------------------------------------------------- run loading

def load_run(entry: dict, cfg: dict, root: Path) -> dict:
    """Verified run -> record with caption and MCQ numbers plus provenance. Raises RunSkip / AssertionError."""
    run_dir = w13.locate_run(root, entry)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    problems = verify_manifest(manifest, run_dir)
    if problems:
        raise RunSkip(f"verify_manifest: {problems[:3]}")
    _require(manifest["run_name"] == entry["run_name"], f"{run_dir}: manifest run_name is {manifest['run_name']!r}")
    keywords = (manifest["config"].get("eval") or {}).get("keywords")
    if not keywords or not {"location", "morphology"} <= set(keywords):
        raise RunSkip("manifest config.eval.keywords lacks the location / morphology lists")
    used = run_dir / "predictions.jsonl"
    rows = w13._read_jsonl(used)
    caps = [r for r in rows if r["task"] == "caption"]
    mcq = [r for r in rows if r["task"] == "mcq"]
    counts = manifest["counts"]
    _require(len(caps) == counts["eval_caption"]["actual"] == cfg["expected_caption"],
             f"{run_dir}: {len(caps)} caption rows, manifest counts {counts['eval_caption']['actual']}, "
             f"expected {cfg['expected_caption']}")
    _require(len(mcq) == counts["eval_mcq"]["actual"] == cfg["expected_mcq"],
             f"{run_dir}: {len(mcq)} mcq rows, manifest counts {counts['eval_mcq']['actual']}, "
             f"expected {cfg['expected_mcq']}")
    _require(len({r["sample_id"] for r in caps}) == len(caps), f"{run_dir}: duplicate caption ids")
    _require(len({r["sample_id"] for r in mcq}) == len(mcq), f"{run_dir}: duplicate mcq ids")
    cap_rec = caption_metrics([r["generated"] for r in caps], [r["reference"] for r in caps], keywords)
    mcq_rec = mcq_by_type(mcq, cfg["mcq_types"])
    audit_against_manifest(cap_rec, mcq_rec, manifest)
    ev = manifest["metrics"]["eval"]
    reference = {"knn_caption_baseline": ev.get("knn_caption_baseline"),
                 "mcq_constant_letter_accuracy_by_type": ev["mcq"].get("constant_letter_accuracy_by_type"),
                 "mcq_constant_text_accuracy_by_type": ev["mcq"].get("constant_text_accuracy_by_type")}
    return {"key": entry["key"], "label": entry["label"], "run_name": entry["run_name"],
            "required": bool(entry.get("required", False)), "run_dir": run_dir.as_posix(),
            "session": run_dir.parent.name, "run_kind": manifest["run_kind"],
            "git_commit": (manifest.get("git") or {}).get("commit"),
            "predictions_file": used.name, "predictions_sha256": sha256_file(used),
            "n_caption": len(caps), "n_mcq": len(mcq), "audited_against_manifest": True,
            "caption": cap_rec, "mcq": mcq_rec, "manifest_reference": reference}


# ---------------------------------------------------------------- driver

def run_summary(cfg: dict) -> dict:
    root = Path(cfg["results_root"])
    runs, skipped, not_applicable = [], [], []
    for entry in cfg["runs"]:
        item = {"key": entry["key"], "run_name": entry["run_name"], "required": bool(entry.get("required", False))}
        if entry.get("source", "predictions") != "predictions":
            not_applicable.append({**item, "reason": "probe entries have no caption or MCQ output"})
            continue
        try:
            runs.append(load_run(entry, cfg, root))
        except (RunSkip, AssertionError) as e:
            skipped.append({**item, "reason": str(e)})
    return {"script": "scripts/reasoning_dimension_report.py", "git": git_info(REPO_ROOT),
            "params": {k: v for k, v in cfg.items() if k != "runs"} | {"runs": copy.deepcopy(cfg["runs"])},
            "counts": {"runs_configured": len(cfg["runs"]), "runs_evaluated": len(runs),
                       "runs_skipped": len(skipped), "runs_not_applicable": len(not_applicable)},
            "runs": runs, "skipped_runs": skipped, "not_applicable": not_applicable}


def failed_required(report: dict) -> bool:
    return any(s["required"] for s in report["skipped_runs"])


def _f(v, nd: int = 3) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def report_markdown(rep: dict) -> str:
    c, types = rep["counts"], rep["params"]["mcq_types"]
    lines = ["# Wave 13 reasoning dimension (O2): captions and per-type MCQ", "",
             f"- Runs: {c['runs_evaluated']} of {c['runs_configured']} evaluated, {c['runs_skipped']} skipped, "
             f"{c['runs_not_applicable']} not applicable (probes).",
             f"- Evaluation code commit: `{(rep['git'] or {}).get('commit')}`.",
             "- Every number is recomputed from `predictions.jsonl` and equals the run manifest's value (tolerance "
             f"{TOL}); keyword lists are the run's own `config.eval.keywords`.",
             "- Caption: corpus BLEU-4, mean ROUGE-L F1, keyword precision (P) / recall (R) against the reference "
             "caption. MCQ: accuracy per MMAD question type.", "",
             "## Caption quality", "",
             "| Run | BLEU-4 | ROUGE-L | Location R | Location P | Morphology R | Morphology P |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["runs"]:
        k = r["caption"]
        lines.append(f"| {r['label']} (`{r['key']}`) | {_f(k['bleu4'])} | {_f(k['rouge_l_f1'])} | "
                     f"{_f(k['keywords_location']['recall'])} | {_f(k['keywords_location']['precision'])} | "
                     f"{_f(k['keywords_morphology']['recall'])} | {_f(k['keywords_morphology']['precision'])} |")
    knn = [r for r in rep["runs"] if r["manifest_reference"]["knn_caption_baseline"]]
    if knn:
        lines += ["", "Reference (copied from the manifest, not recomputed): the nearest-training-caption (kNN) "
                  "baseline on the same test captions.", "",
                  "| Run | BLEU-4 | ROUGE-L | Location R | Location P | Morphology R | Morphology P |",
                  "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in knn:
            k = r["manifest_reference"]["knn_caption_baseline"]
            lines.append(f"| kNN captions ({r['key']}) | {_f(k['bleu4'])} | {_f(k['rouge_l_f1'])} | "
                         f"{_f(k['keywords_location']['recall'])} | {_f(k['keywords_location']['precision'])} | "
                         f"{_f(k['keywords_morphology']['recall'])} | {_f(k['keywords_morphology']['precision'])} |")
    n_by_type = rep["runs"][0]["mcq"]["n_by_type"] if rep["runs"] else {}
    lines += ["", "## MCQ accuracy by question type", "",
              "| Run | " + " | ".join(f"{t} (n={n_by_type.get(t, '-')})" for t in types) + " | Overall |",
              "| :--- | " + " | ".join("---:" for _ in types) + " | ---: |"]
    for r in rep["runs"]:
        lines.append(f"| {r['label']} (`{r['key']}`) | "
                     + " | ".join(_f(r["mcq"]["accuracy_by_type"][t]) for t in types)
                     + f" | {_f(r['mcq']['accuracy'])} |")
    floors = [r for r in rep["runs"] if r["manifest_reference"]["mcq_constant_letter_accuracy_by_type"]]
    if floors:
        r0 = floors[0]
        lines += ["", f"Floors of the same questions (manifest of `{r0['key']}`; identical for every run on this test "
                  "split): the most frequent answer letter / the most frequent answer text.", "",
                  "| Floor | " + " | ".join(types) + " |", "| :--- | " + " | ".join("---:" for _ in types) + " |"]
        for name, key in (("constant letter", "mcq_constant_letter_accuracy_by_type"),
                          ("constant text", "mcq_constant_text_accuracy_by_type")):
            vals = r0["manifest_reference"][key] or {}
            lines.append(f"| {name} | " + " | ".join(_f(vals.get(t)) for t in types) + " |")
    lines += ["", "## Deviations from spec", ""]
    lines += [f"- run `{s['key']}` ({'required' if s['required'] else 'optional'}) skipped: {s['reason']}"
              for s in rep["skipped_runs"]]
    lines += [f"- run `{s['key']}` not applicable: {s['reason']}" for s in rep["not_applicable"]]
    if not rep["skipped_runs"] and not rep["not_applicable"]:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reasoning_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "reasoning_report.md").write_text(report_markdown(rep), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="O2: caption quality and per-type MCQ accuracy of the Wave 13 runs.")
    ap.add_argument("--results-root")
    ap.add_argument("--out-dir")
    ap.add_argument("--config", type=Path, help="JSON whose top-level keys replace DEFAULT_CONFIG's")
    args = ap.parse_args(argv)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config:
        cfg.update(json.loads(args.config.read_text(encoding="utf-8")))
    if args.results_root:
        cfg["results_root"] = args.results_root
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    rep = run_summary(cfg)
    write_report(rep, Path(cfg["out_dir"]))
    print(json.dumps({"counts": rep["counts"], "skipped_runs": [(s["key"], s["reason"]) for s in rep["skipped_runs"]],
                      "not_applicable": [s["key"] for s in rep["not_applicable"]]}, indent=1, ensure_ascii=False))
    print(f"wrote {Path(cfg['out_dir']).as_posix()}/reasoning_report.json and reasoning_report.md")
    return 1 if failed_required(rep) else 0


if __name__ == "__main__":
    sys.exit(main())
