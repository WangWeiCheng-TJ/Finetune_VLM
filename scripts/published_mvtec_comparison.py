"""Our runs, rescored under each paper's MVTec-only metric definition, next to the published numbers (Route 2).

No model, no GPU, no torch: reads predictions.jsonl / probe_predictions.jsonl of the runs listed in the config and
recomputes, per comparison:
  A  VELM Table 1 (MVTec-AD)      : per-object Acc / VELM-Acc / macro-F1 / kappa (eval_mvtec_ac_metrics.score),
                                    14 objects and 15 objects (with toothbrush), all_class and defective_only.
  B  AD-FM Table 1 (MVTec)        : binary accuracy and balanced accuracy, MCQ Anomaly Detection and binary readouts
                                    (defect_presence_prf.scores).
  C  OmniAD Table 4 (MVTec-AD)    : F1 (positive = defective) and accuracy, same readouts; macro-F1 for reference.
  D  MMAD leaderboard, MVTec-AD   : MCQ accuracy per question type (AD, DC, DL, DD; we have no DA).
  E  numbers kept as unusable, with the reason; not compared.
Published numbers and their sources live in the config. Probes have no MCQ rows, so they appear in A, B and C only.

Self-checks (assert): our recomputed numbers equal the existing result files (defect_presence_prf/task_scatter_runs,
wave13_report, mvtec_ac_comparison, the probe manifests) and the spot values in the config.

Usage:
  python scripts/published_mvtec_comparison.py --config configs/eval/published_mvtec_comparison.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defect_presence_prf import (binary_pairs, classify_options, label_space, mcq_pairs, scores,  # noqa: E402
                                 sha256_file)
from eval_mvtec_ac_metrics import METRICS, PROTOCOLS, evaluate_run, mean, score  # noqa: E402
from per_object_breakdown import breakdown, class_average  # noqa: E402

INPUTS: dict[str, str] = {}  # every file read -> sha256


def read_json(path: Path) -> dict:
    INPUTS[path.as_posix()] = sha256_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    INPUTS[path.as_posix()] = sha256_file(path)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def is_def(label: str) -> bool:
    return label.split("/")[1] != "good"


def a_metrics(triples: list[tuple[str, str, str]], objects: list[str]) -> dict:
    """VELM-style per-object scores (eval_mvtec_ac_metrics.score) over full `object/defect` labels, then the
    unweighted mean over objects. A prediction from another object's label set is just an error."""
    per_obj = {}
    for obj in objects:
        p = [(g, pr) for o, g, pr in triples if o == obj]
        assert p, f"no classify rows for {obj}"
        d = [(g, pr) for g, pr in p if is_def(g)]
        with warnings.catch_warnings():  # toothbrush defective_only has one class: kappa is undefined (None)
            warnings.simplefilter("ignore", RuntimeWarning)
            per_obj[obj] = {"all_class": score([g for g, _ in p], [pr for _, pr in p]),
                            "defective_only": score([g for g, _ in d], [pr for _, pr in d])}
    means = {pr: {m: mean(o[pr][m] for o in per_obj.values()) for m in METRICS} for pr in PROTOCOLS}
    for pr in PROTOCOLS:
        means[pr]["n_images"] = sum(o[pr]["n"] for o in per_obj.values())
        means[pr]["n_objects_kappa"] = sum(o[pr]["kappa"] is not None for o in per_obj.values())
    return {"per_object": per_obj, "mean": means}


def load_run(entry: dict, cfg: dict, root: Path, mmad: dict, mmad_sha: str, counts: list[dict]) -> dict:
    run_dir = root / entry["session"] / entry["run_name"]
    manifest = read_json(run_dir / "run_manifest.json")
    assert manifest["run_name"] == entry["run_name"], f"{run_dir}: manifest run_name {manifest['run_name']!r}"
    mcfg = manifest["config"]
    assert mcfg["data"].get("annotation_sha256") in (None, mmad_sha), f"{run_dir}: mmad.json sha256 mismatch"
    space = label_space(mmad, mcfg["data"]["subset"], mcfg["data"]["categories"])
    seed = mcfg["split"]["seed"]
    exp = cfg["expected"]
    key = entry["key"]

    def count(what: str, expected: int, actual: int) -> None:
        counts.append({"run": key, "what": what, "expected": expected, "actual": actual})
        assert expected == actual, f"{key}: {what} expected {expected}, got {actual}"

    out = {"key": key, "label": entry["label"], "source": entry["source"], "run_dir": run_dir.as_posix(),
           "run_name": manifest["run_name"], "run_git_commit": (manifest.get("git") or {}).get("commit"),
           "classify_seed": seed}
    if entry["source"] == "predictions":
        path = run_dir / "predictions.jsonl"
        rows = read_jsonl(path)
        cls = [r for r in rows if r["task"] == "classify"]
        mcq = [r for r in rows if r["task"] == "mcq"]
        count("classify rows (manifest)", manifest["counts"]["eval_classify"]["actual"], len(cls))
        count("classify rows", exp["n_images"], len(cls))
        count("mcq rows (manifest)", manifest["counts"]["eval_mcq"]["actual"], len(mcq))
        count("mcq rows", exp["n_mcq"], len(mcq))
        triples = []
        for r in cls:
            obj, defect = r["label"].split("/")
            options = classify_options(r["sample_id"].split("::")[0], obj, space, seed)
            assert options[r["answer"]] == defect, f"option rebuild mismatch at {r['sample_id']}"
            triples.append((obj, r["label"], f"{obj}/{options[r['predicted']]}"))
        ids = [r["sample_id"].split("::")[0] for r in cls]
        out["prf"] = {"mcq": scores(*mcq_pairs(rows, mmad)), "binary": scores(*binary_pairs(rows, space, seed))}
        by_type = {}
        for t in cfg["mcq_types"]:
            hits = [r["predicted"] == r["answer"] for r in mcq if r["mcq_type"] == t]
            count(f"mcq {t}", exp["n_mcq_by_type"][t], len(hits))
            by_type[t] = sum(hits) / len(hits)
        assert sum(exp["n_mcq_by_type"].values()) == len(mcq), f"{key}: mcq types outside {cfg['mcq_types']}"
        out["mcq_by_type"] = by_type
        ca = class_average(breakdown(rows, mmad, space, seed))
        out["type_acc"], n_type = ca["type_acc_pooled"], ca["n_defective_type_acc_pooled"]
        # 14-object VELM scores through the existing evaluator, cross-checked against the generic path below
        out["a14_evaluate_run"] = evaluate_run(run_dir, mmad, mmad_sha, cfg["objects_14"], exp["n_images"])["mean"]
    else:
        art = manifest["artifacts"]["probe_predictions"]
        path = run_dir / art["path"]
        assert sha256_file(path) == art["sha256"], f"{path}: sha256 differs from the manifest artifact"
        rows = read_jsonl(path)
        count("probe rows (manifest)", manifest["counts"]["probe_features_test"]["actual"], len(rows))
        count("probe rows", exp["n_images"], len(rows))
        triples = [(r["label"].split("/")[0], r["label"], r["predicted"]) for r in rows]
        ids = [r["sample_id"] for r in rows]
        out["prf"] = {"binary": scores([is_def(g) for _, g, _ in triples], [is_def(p) for _, _, p in triples])}
        out["mcq_by_type"] = None
        single = {o for o, names in space.items() if len(names) - ("good" in names) == 1}
        scored = [(g, p) for o, g, p in triples if is_def(g) and o not in single]
        out["type_acc"], n_type = sum(g == p for g, p in scored) / len(scored), len(scored)
        out["plain_classify_accuracy"] = sum(g == p for _, g, p in triples) / len(triples)
        out["manifest_probe_test_accuracy"] = manifest["metrics"]["probe"]["test_accuracy"]
    assert len(set(ids)) == len(ids), f"{key}: duplicate sample ids"
    out["test_ids"] = sorted(ids)
    out["predictions_file"], out["predictions_sha256"] = path.as_posix(), sha256_file(path)
    count("type_acc scored defective", exp["type_acc_n_scored"], n_type)
    count("defective images", exp["n_defective"], out["prf"]["binary"]["n_defective"])
    out["a"] = {"14": a_metrics(triples, cfg["objects_14"]),
                "15": a_metrics(triples, cfg["objects_14"] + cfg["objects_15_extra"])}
    for n_obj in ("14", "15"):
        for pr in PROTOCOLS:
            count(f"A {n_obj} objects {pr} images", exp["a_images"][n_obj][pr], out["a"][n_obj]["mean"][pr]["n_images"])
    return out


def close(a, b, tol: float) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= tol
    return a == b


def self_checks(runs: dict, cfg: dict) -> list[dict]:
    sc, tol = cfg["self_check"], cfg["self_check"]["tolerance"]
    prf = read_json(Path(sc["prf"]))["runs"]
    w13 = {r["key"]: r for r in read_json(Path(sc["w13"]))["runs"]}
    velm = {r["run_dir"]: r for r in read_json(Path(sc["mvtec_ac"]))["runs"].values()}
    checks = []

    def check(name: str, ours, ref, t: float = tol) -> None:
        checks.append({"check": name, "ours": ours, "reference": ref, "ok": close(ours, ref, t)})

    for key, r in runs.items():
        if r["run_dir"] in prf and r["source"] == "predictions":
            ref = prf[r["run_dir"]]
            check(f"{key}: predictions sha256 = {sc['prf']}", r["predictions_sha256"], ref["predictions_sha256"])
            for ro in ("mcq", "binary"):
                check(f"{key}: {ro} PRF = {sc['prf']}", r["prf"][ro], ref[ro])
        if key in w13:
            ref = w13[key]
            check(f"{key}: predictions sha256 = {sc['w13']}", r["predictions_sha256"], ref["predictions_sha256"])
            check(f"{key}: type_acc = {sc['w13']}", r["type_acc"], ref["identification"]["type_acc"])
            for m in ("accuracy", "balanced_accuracy"):
                check(f"{key}: binary {m} = {sc['w13']} detection", r["prf"]["binary"][m], ref["detection"][m])
            if r["mcq_by_type"] is not None:
                check(f"{key}: mcq by type = {sc['w13']}", r["mcq_by_type"], ref["mcq"]["accuracy_by_type"])
        if r["run_dir"] in velm and r["source"] == "predictions":
            ref = velm[r["run_dir"]]
            check(f"{key}: predictions sha256 = {sc['mvtec_ac']}", r["predictions_sha256"], ref["predictions_sha256"])
            check(f"{key}: A 14-object means = {sc['mvtec_ac']}", r["a"]["14"]["mean"], ref["mean"])
        if "a14_evaluate_run" in r:
            check(f"{key}: A 14-object means = eval_mvtec_ac_metrics.evaluate_run", r["a"]["14"]["mean"],
                  r["a14_evaluate_run"])
        if r["source"] == "probe":
            check(f"{key}: plain classify accuracy = manifest probe.test_accuracy", r["plain_classify_accuracy"],
                  r["manifest_probe_test_accuracy"])
    for s in sc["spot"]:
        v = runs[s["run"]]
        for part in s["what"].split(".", 1):
            v = v[part]
        check(f"spot: {s['run']} {s['what']} = {s['value']}", v, s["value"], s["tol"])
    ids = {k: r["test_ids"] for k, r in runs.items()}
    first = next(iter(ids))
    for k in ids:
        check(f"{k}: test image ids = {first}", ids[k], ids[first])
    bad = [c for c in checks if not c["ok"]]
    assert not bad, f"self-check failed: {[c['check'] for c in bad]}"
    return checks


# ---------------------------------------------------------------- markdown

def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def num(x) -> str:
    return "—" if x is None else str(x)


def caveats(lines: list[str]) -> list[str]:
    return ["> **Caveats**", ">"] + [f"> - {c}" for c in lines] + [""]


def setting(r: dict) -> str:
    if r["source"] == "probe":
        return "ridge probe, DS-MVTec train"
    return "0-shot" if r["key"] == "native_zero" else "fine-tuned, DS-MVTec train"


def render_md(rep: dict, cfg: dict) -> str:
    pub, runs = cfg["published"], rep["runs"]
    pred_runs = [r for r in runs.values() if r["source"] == "predictions"]
    L = ["# Our runs vs. published MVTec-only numbers (Route 2)", "",
         f"Script `{rep['script']}`, config `{rep['config']}` (sha256 `{rep['config_sha256'][:12]}`), "
         f"git `{rep['git_commit']}`{' (dirty)' if rep['git_dirty'] else ''}. "
         f"Self-checks: {sum(c['ok'] for c in rep['self_checks'])}/{len(rep['self_checks'])} passed. "
         f"Count checks: {len(rep['counts'])} passed.", "",
         "Ours: DS-MVTec held-out test split (302 images: 219 defective / 83 normal; 946 MCQ). All numbers in %.", ""]

    # A
    a = pub["A"]
    s = a["source"]
    L += [f"## A. VELM Table 1, MVTec-AD (arXiv {s['arxiv']}{s['version']}, {s['table']})", ""]
    L += caveats(a["caveats"] + [a["metric_note"],
                                 "VELM-Acc is VELM's Eq. 1 on our predictions; Acc is plain accuracy. "
                                 "Means are unweighted over objects; kappa means skip objects where kappa is undefined "
                                 "(toothbrush defective_only: one class)."])
    L += ["| System | Setting | Objects | Protocol | VELM-Acc | macro-F1 | Kappa | Acc | n images |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p in a["rows"]:
        L.append(f"| {p['system']} (published) | 0-shot | not stated | MVTec-AD test | {num(p['acc'])} | "
                 f"{num(p['f1'])} | {num(p['kappa'])} | — | full test |")
    for pr in PROTOCOLS:
        for n_obj in ("14", "15"):
            for r in runs.values():
                m = r["a"][n_obj]["mean"][pr]
                L.append(f"| {r['label']} | {setting(r)} | {n_obj} | {pr} | {pct(m['velm_macro_acc'])} | "
                         f"{pct(m['macro_f1'])} | {pct(m['kappa'])} | {pct(m['acc'])} | {m['n_images']} |")
    L.append("")

    # B
    b = pub["B"]
    s = b["source"]
    L += [f"## B. AD-FM Table 1, MVTec binary accuracy (arXiv {s['arxiv']}{s['version']}, {s['table']}, "
          f"{s['column']} column)", ""]
    L += caveats(b["caveats"] + [b["metric_note"],
                                 "Readouts: `mcq` = MMAD Anomaly Detection question (Yes/No); `binary` = classify "
                                 "answer `good` vs. any defect label (probes: predicted label `good` vs. defect)."])
    L += ["| System | Size / setting | Readout | Acc | Balanced acc | n |", "|---|---|---|---|---|---|"]
    for p in b["rows"]:
        L.append(f"| {p['system']} (published) | {num(p['size'])} | not stated | {p['acc']} | not stated | 80% split |")
    for r in runs.values():
        for ro, v in r["prf"].items():
            L.append(f"| {r['label']} | {setting(r)} | {ro} | {pct(v['accuracy'])} | "
                     f"{pct(v['balanced_accuracy'])} | {v['n']} |")
    L.append("")

    # C
    c = pub["C"]
    s = c["source"]
    L += [f"## C. OmniAD Table 4, MVTec-AD image-level (arXiv {s['arxiv']}{s['version']}, {s['table']})", ""]
    L += caveats(c["caveats"] + [c["metric_note"]])
    L += ["| System | Setting | Readout | F1 | Acc | macro-F1 |", "|---|---|---|---|---|---|"]
    for p in c["rows"]:
        for shot in ("shot0", "shot1"):
            if p[shot] is not None:
                L.append(f"| {p['system']} (published) | {shot[-1]}-shot | — | {p[shot][0]} | {p[shot][1]} | — |")
    for r in runs.values():
        for ro, v in r["prf"].items():
            L.append(f"| {r['label']} | {setting(r)} | {ro} | {pct(v['defective']['f1'])} | {pct(v['accuracy'])} | "
                     f"{pct(v['macro_f1'])} |")
    L.append("")

    # D
    d = pub["D"]
    types = cfg["metric_selection"]["D"]["types"]
    L += [f"## D. MMAD leaderboard, MVTec-AD only ({d['source_url']}, '{d['section']}', fetched {d['fetch_date']})",
          ""]
    L += caveats(d["caveats"] + ["Sources: " + "; ".join(sorted({f"{p['system'].split()[0]} arXiv "
                                                                  f"{p['source']['arxiv']}{p['source']['version']}"
                                                                  for p in d["rows"]}))])
    L += ["| System | Shot / setting | AD | DC | DL | DD | DA | Mean (AD–DD) | Mean (5 types) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p in d["rows"]:
        m4 = sum(p[t] for t in types) / 4
        m5 = (sum(p[t] for t in types) + p["DA"]) / 5
        L.append(f"| {p['system']} (published) | {p['shot']} | " + " | ".join(str(p[t]) for t in types) +
                 f" | {p['DA']} | {m4:.2f} | {m5:.2f} |")
    for r in pred_runs:
        v = [r["mcq_by_type"][types[t]] for t in types]
        L.append(f"| {r['label']} | {setting(r)} | " + " | ".join(pct(x) for x in v) +
                 f" | — | {pct(sum(v) / len(v))} | — |")
    L += ["", "Probes have no MCQ answers and are not in this table.", ""]

    # E
    L += ["## E. Unusable published numbers (recorded, not compared)", ""]
    for e in pub["E_unusable"]:
        vals = ", ".join(f"{k} {v}" for k, v in e["values"].items())
        L.append(f"- **{e['paper']} {e['source']['table']}** ({e['source']['column']}: {vals}): {e['reason']}")
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/eval/published_mvtec_comparison.json"))
    a = ap.parse_args()
    cfg = read_json(a.config)
    # our run list must be the task-scatter run list (plus probes)
    iccv = read_json(Path(cfg["run_list_source"]))["runs"]
    ours = {r["key"]: r["run_name"] for r in cfg["runs"] if r["source"] == "predictions"}
    assert ours == {k: v["run_name"] for k, v in iccv.items()}, f"run list differs from {cfg['run_list_source']}"

    mmad_path = Path(cfg["mmad_json"]).expanduser()
    mmad = read_json(mmad_path)
    mmad_sha = INPUTS[mmad_path.as_posix()]
    counts: list[dict] = []
    root = Path(cfg["results_root"])
    runs = {e["key"]: load_run(e, cfg, root, mmad, mmad_sha, counts) for e in cfg["runs"]}
    checks = self_checks(runs, cfg)
    for r in runs.values():
        r.pop("test_ids")
        r.pop("a14_evaluate_run", None)

    rep = {"script": "scripts/published_mvtec_comparison.py", "config": a.config.as_posix(),
           "config_sha256": sha256_file(a.config), "git_commit": git("rev-parse", "HEAD"),
           "git_dirty": bool(git("status", "--porcelain", "--", "scripts", "configs")),
           "mmad_json_sha256": mmad_sha, "inputs_sha256": dict(INPUTS), "counts": counts,
           "self_checks": checks, "published": cfg["published"], "metric_selection": cfg["metric_selection"],
           "runs": runs}
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "published_mvtec_comparison.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    md = render_md(rep, cfg)
    (out / "published_mvtec_comparison.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\nwrote {out / 'published_mvtec_comparison.json'} and .md")


if __name__ == "__main__":
    main()
