"""scripts/stitch_label_free_and_native_cosine.py on synthetic fixtures: CPU only, no HF download, no real dataset.

Three layers:

* pure functions (average ranks, Spearman + permutation p, within-image cosine, subset order) against numbers worked out
  by hand in the comments;
* the label-free swap on a stub scorer whose answers depend on the image path alone (the setup of
  ``test_native_swap_diagnostic.py``), including a reference-answer leak guard;
* the real orchestration on one finished toy stitch run (tiny random DINOv2 + Qwen2, toy MMAD, written by the production
  ``pipeline.run``): verify -> rebuild -> label-free swap -> recorded metrics, tampered / mismatching run folders,
  the native Qwen2.5-VL cosine on the tiny random tower, report files, ``main`` and the exit code.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from conftest import REPO

from scripts import stitch_label_free_and_native_cosine as sl
from src.config import apply_overlay, load_config, load_config_with_overlays, read_yaml
from src.data.toy_mmad import make_toy_mmad
from src.engine.diagnostics import LABEL_FREE_MODE, cosine_report, diagnose_sample_subset, swap_partner_map
from src.engine.pipeline import local_mirror_fetcher, run
from src.utils.manifest import REQUIRED_FIELDS, sha256_file

LEAK = "<<ground truth must not be read>>"
DELTA = 1.9  # NLL 2.0 on a mismatching image minus 0.1 on the matching one
DUMMY_GIT = {"commit": "0" * 40, "dirty": False}
TOY_OVERLAY = REPO / "configs/overlays/toy_tiny.yaml"
NSD = sl.nsd


# ================================================================ Spearman (pure)

def test_average_ranks_gives_tied_values_the_mean_rank():
    assert sl.average_ranks([10, 20, 20, 20, 5]).tolist() == [2.0, 4.0, 4.0, 4.0, 1.0]  # 20s span ranks 3, 4, 5
    assert sl.average_ranks([3.0]).tolist() == [1.0]
    assert sl.average_ranks([1, 1, 1]).tolist() == [2.0, 2.0, 2.0]


def test_spearman_matches_the_closed_form_without_ties():
    # d = (0, -1, 1, 0) -> sum d^2 = 2 -> rho = 1 - 6 * 2 / (4 * 15) = 0.8
    assert sl.spearman_rho([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8, abs=1e-12)
    assert sl.spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0, abs=1e-12)
    assert sl.spearman_rho([5, 1, 9], [0.2, 0.1, 0.9]) == pytest.approx(1.0, abs=1e-12)  # monotone, not linear


def test_spearman_with_ties_is_pearson_on_average_ranks():
    # ranks x = (1, 2.5, 2.5, 4), y = (1, 2, 3, 4): cov = 4.5, var_x = 4.5, var_y = 5 -> 4.5 / sqrt(22.5)
    assert sl.spearman_rho([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(4.5 / 22.5 ** 0.5, abs=1e-12)


def test_spearman_is_none_for_a_constant_column_and_rejects_bad_input():
    assert sl.spearman_rho([1, 1, 1], [1, 2, 3]) is None
    with pytest.raises(ValueError, match="at least 2"):
        sl.spearman_rho([1], [1])
    with pytest.raises(ValueError, match="equally long"):
        sl.spearman_rho([1, 2], [1, 2, 3])


def test_exact_permutation_p_matches_the_known_small_n_distribution():
    # n = 3 perfect agreement: only the identity and the reversal reach |rho| = 1 -> 2 / 6
    p3 = sl.spearman_permutation_p([1, 2, 3], [1, 2, 3], exact_max_n=8, n_perm=10, seed=0)
    assert p3 == {"p": pytest.approx(2 / 6), "method": "exact", "n_permutations": 6}
    # n = 4, rho = 0.8 (sum d^2 = 2): sum d^2 is 0 / 2 / 18 / 20 for 1 / 3 / 3 / 1 of the 24 permutations -> 8 / 24
    p4 = sl.spearman_permutation_p([1, 2, 3, 4], [1, 3, 2, 4], exact_max_n=8, n_perm=10, seed=0)
    assert p4["p"] == pytest.approx(8 / 24) and p4["n_permutations"] == 24
    assert sl.spearman_permutation_p([1, 1, 1], [1, 2, 3], 8, 10, 0) is None


def test_monte_carlo_permutation_p_is_seeded_and_small_for_perfect_agreement():
    x = list(range(10))
    a = sl.spearman_permutation_p(x, x, exact_max_n=4, n_perm=200, seed=7)
    b = sl.spearman_permutation_p(x, x, exact_max_n=4, n_perm=200, seed=7)
    assert a == b and a["method"] == "monte_carlo" and a["n_permutations"] == 200
    assert a["p"] < 0.05 and a["p"] >= 1 / 201  # (1 + hits) / (1 + n_perm) is never 0
    # an unrelated column does not look significant: sum d^2 = 108 -> rho = 1 - 6 * 108 / 990 = 0.345, p ~ 0.33
    c = sl.spearman_permutation_p(x, [5, 2, 8, 1, 9, 3, 7, 4, 10, 6], exact_max_n=4, n_perm=200, seed=7)
    assert c["p"] > 0.05


def _rows(rlf, dl, f1):
    return [{"key": f"r{i}", "random_label_free_delta_nll": a, "different_label_delta_nll": b, "macro_f1": c}
            for i, (a, b, c) in enumerate(zip(rlf, dl, f1))]


def test_correlation_table_pairs_and_small_n():
    cfg = {"spearman_exact_max_n": 8, "spearman_permutations": 50, "spearman_seed": 0}
    tab = sl.correlation_table(_rows([1, 2, 3, 4], [1, 3, 2, 4], [4, 3, 2, 1]), cfg)
    assert tab["n_runs"] == 4 and tab["runs"] == ["r0", "r1", "r2", "r3"]
    assert tab["pairs"]["random_label_free_vs_different_label"]["rho"] == pytest.approx(0.8)
    assert tab["pairs"]["random_label_free_vs_macro_f1"]["rho"] == pytest.approx(-1.0)
    assert tab["pairs"]["different_label_vs_macro_f1"]["rho"] == pytest.approx(-0.8)  # (1,3,2,4) vs reversed ranks
    assert tab["pairs"]["random_label_free_vs_different_label"]["permutation"]["method"] == "exact"
    json.dumps(tab)

    few = sl.correlation_table(_rows([1, 2], [1, 2], [1, 2]), cfg)
    assert all(p["rho"] is None and p["reason"] == "fewer than 3 runs" for p in few["pairs"].values())
    const = sl.correlation_table(_rows([1, 1, 1], [1, 2, 3], [3, 2, 1]), cfg)
    assert const["pairs"]["random_label_free_vs_macro_f1"]["rho"] is None
    assert const["pairs"]["random_label_free_vs_macro_f1"]["reason"] == "a column is constant"


# ================================================================ within-image cosine and subset order (pure)

def test_within_image_token_cosine_hand_computed():
    # image 0: orthogonal tokens -> 0; image 1: parallel tokens -> 1; mean 0.5. Scale does not matter.
    tokens = torch.tensor([[[1.0, 0.0], [0.0, 3.0]], [[2.0, 0.0], [5.0, 0.0]]])
    assert sl.within_image_token_cosine_mean(tokens) == pytest.approx(0.5, abs=1e-12)
    opposite = torch.tensor([[[1.0, 0.0], [-4.0, 0.0]]])
    assert sl.within_image_token_cosine_mean(opposite) == pytest.approx(-1.0, abs=1e-12)
    # 3 tokens: cos(a, b) = 0, cos(a, c) = 1, cos(b, c) = 0 -> off-diagonal mean = 2 * 1 / 6
    three = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]]])
    assert sl.within_image_token_cosine_mean(three) == pytest.approx(1 / 3, abs=1e-12)
    with pytest.raises(ValueError, match="N >= 2"):
        sl.within_image_token_cosine_mean(torch.ones(2, 1, 3))
    with pytest.raises(ValueError):
        sl.within_image_token_cosine_mean(torch.ones(4, 3))


def test_first_per_image_matches_run_stitch_order_and_keeps_one_sample_per_image():
    diag = [{"sample_id": "a::c", "image_relpath": "a.png"}, {"sample_id": "a::k", "image_relpath": "a.png"},
            {"sample_id": "b::c", "image_relpath": "b.png"}]
    out = sl.first_per_image(diag)
    assert [s["image_relpath"] for s in out] == ["b.png", "a.png"]  # reversed first-seen order, as pipeline.run_stitch
    assert [s["sample_id"] for s in out] == ["b::c", "a::c"]        # the earliest sample of each image


# ================================================================ label-free swap on a stub scorer

def pool_records() -> list[dict]:
    """2 categories x 2 labels (good / scratch) x 3 images = 12 images."""
    return [{"image_relpath": f"{cat}/{defect}/{i}.png", "category": cat, "defect": defect, "label": f"{cat}/{defect}"}
            for cat in ("widget", "gadget") for defect in ("good", "scratch") for i in range(3)]


def labelled_samples(pool: list[dict], leak: bool = False) -> list[dict]:
    out = []
    for r in pool:
        base = {"image_relpath": r["image_relpath"], "category": r["category"], "label": r["label"],
                "defect": r["defect"]}
        letter = "A" if r["defect"] == "good" else "B"
        out.append({**base, "sample_id": r["image_relpath"] + "::classify", "task": "classify",
                    "options": {"A": "good", "B": "scratch"}, "answer": LEAK if leak else letter})
        out.append({**base, "sample_id": r["image_relpath"] + "::caption", "task": "caption", "options": None,
                    "answer": LEAK if leak else f"{r['defect']} here"})
    return out


class PathScorer:
    """``seeing``: answer follows the image's defect; blind: always ``scratch``. NLL 0.1 when the scored answer matches
    what the scorer sees, 2.0 otherwise. Raises when a reference answer (LEAK) reaches ``answer_nll``."""

    def __init__(self, seeing: bool = True):
        self.seeing = seeing
        self.nll_calls: list[list[str]] = []

    def _seen(self, s):
        return s["image_relpath"].split("/")[1] if self.seeing else "scratch"

    def letter_scores(self, samples, visual_override=None):
        return {s["sample_id"]: {k: (0.0 if v == self._seen(s) else -5.0) for k, v in s["options"].items()}
                for s in samples}

    def generate(self, samples):
        return {s["sample_id"]: f"{self._seen(s)} here" for s in samples}

    def answer_nll(self, samples, visual_override=None):
        self.nll_calls.append([s["answer"] for s in samples])
        assert all(s["answer"] != LEAK for s in samples), "a reference answer reached the scorer"
        return {s["sample_id"]: 0.1 if (s["options"][s["answer"]] if s["options"] is not None
                                        else s["answer"].split()[0]) == self._seen(s) else 2.0 for s in samples}


def stub_ref(n_images: int = 12, seed: int = 0, leak: bool = False) -> dict:
    pool = pool_records()
    samples = labelled_samples(pool, leak=leak)
    diag = diagnose_sample_subset(samples, n_images, seed)
    return {"records": pool, "eval_samples": samples, "diag": diag, "n_images": n_images, "swap_seed": seed,
            "subset": NSD.subset_fingerprint(diag)}


def test_label_free_run_never_shows_the_scorer_a_reference_answer():
    ref, scorer = stub_ref(leak=True), PathScorer()
    out = sl.label_free_run(scorer, ref)
    rep = out["report"]
    assert rep["uses_ground_truth"] is False and rep["n_samples"] == 24 and rep["mode"] == LABEL_FREE_MODE
    scored = {a for call in scorer.nll_calls for a in call}
    assert scored <= {"A", "B", "good here", "scratch here"}
    assert out["subset"]["sample_ids_sha256"] == ref["subset"]["sample_ids_sha256"]


def test_label_free_run_seeing_model_matches_the_hand_computed_partner_effect():
    ref = stub_ref(n_images=12, seed=0)
    out = sl.label_free_run(PathScorer(), ref)["report"]
    partner = swap_partner_map(ref["diag"], "random", 0, ref["records"])  # the draw the labelled 'random' mode uses
    changed = [partner[s["sample_id"]].split("/")[1] != s["defect"] for s in ref["diag"]]
    assert 0 < sum(changed) < len(changed)
    assert out["delta_nll_mean"] == pytest.approx(DELTA * sum(changed) / len(changed))
    letter = [c for c, s in zip(changed, ref["diag"]) if s["options"] is not None]
    assert out["flip_rate"] == pytest.approx(sum(letter) / 12)


def test_label_free_run_blind_model_has_zero_delta_and_no_flips():
    out = sl.label_free_run(PathScorer(seeing=False), stub_ref())["report"]
    assert out["delta_nll_mean"] == 0 and out["flip_rate"] == 0


def test_label_free_run_rejects_a_subset_that_is_not_the_reference_subset():
    ref = stub_ref()
    ref["subset"] = {**ref["subset"], "sample_ids_sha256": "0" * 64}
    with pytest.raises(AssertionError, match="not the reference subset"):
        sl.label_free_run(PathScorer(), ref)


def test_label_free_run_subset_is_capped_and_seeded():
    small = stub_ref(n_images=5, seed=3)
    out = sl.label_free_run(PathScorer(), small)
    assert out["subset"]["n_images"] == 5 and out["report"]["n_samples"] == 10
    assert out["subset"] == small["subset"] | {"expected_images": 5}


# ================================================================ synthetic native runs

def write_native_run(root: Path, f1: float | None = 0.5) -> Path:
    run_dir = root / "native_run"
    run_dir.mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text('{"sample_id": "a"}\n', encoding="utf-8")
    manifest = {name: None for name in REQUIRED_FIELDS}
    metrics = {"eval": {"classify": {"macro_f1": f1}}} if f1 is not None else {"eval": {}}
    manifest.update({"manifest_version": 1, "run_name": "toy_native", "run_kind": "native_vlm", "status": "completed",
                     "config": {"data": {"tasks": ["caption"]}, "native_vlm": {}}, "config_sha256": "c" * 64,
                     "data": {}, "models": {"native_vlm": {}}, "counts": {}, "freeze_audit": {}, "overlays": [],
                     "deviations": [], "metrics": metrics,
                     "artifacts": {"predictions": {"path": "predictions.jsonl",
                                                   "sha256": sha256_file(run_dir / "predictions.jsonl")}}})
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


def write_native_swap(path: Path, run_dir: Path, subset: dict, dl: float, rlf: float, manifest_sha: str | None = None):
    rec = {"run": {"name": "toy_native", "dir": str(run_dir), "lora_sha256": None,
                   "manifest_sha256": manifest_sha or sha256_file(run_dir / "run_manifest.json")},
           "subset": subset, "swap": {"different_label": {"delta_nll_mean": dl}, LABEL_FREE_MODE: {"delta_nll_mean": rlf}}}
    path.write_text(json.dumps(rec), encoding="utf-8")


def test_native_row_reads_both_swap_modes_and_the_verified_macro_f1(tmp_path):
    ref = stub_ref()
    run_dir = write_native_run(tmp_path, f1=0.42)
    write_native_swap(tmp_path / "native_swap_zero.json", run_dir, ref["subset"], dl=1.5, rlf=0.9)
    row = sl.native_row({"key": "native_zero", "label": "n", "file": "native_swap_zero.json", "run_dir": None},
                        tmp_path, ref)
    assert (row["source"], row["macro_f1"], row["different_label_delta_nll"],
            row["random_label_free_delta_nll"]) == ("native", 0.42, 1.5, 0.9)
    assert row["swap_json_sha256"] == sha256_file(tmp_path / "native_swap_zero.json")
    # an explicit run_dir replaces the one recorded in the swap file (e.g. a Colab path)
    write_native_swap(tmp_path / "moved.json", tmp_path / "gone", ref["subset"], 1.0, 1.0,
                      manifest_sha=sha256_file(run_dir / "run_manifest.json"))
    moved = sl.native_row({"key": "m", "label": "m", "file": "moved.json", "run_dir": str(run_dir)}, tmp_path, ref)
    assert moved["macro_f1"] == 0.42


@pytest.mark.parametrize("case, match", [("missing_file", "not found"), ("other_subset", "not the reference subset"),
                                         ("wrong_manifest_sha", "not the manifest"),
                                         ("no_f1", "no metrics.eval.classify.macro_f1"),
                                         ("one_mode", "no swap report"), ("no_run_dir", "no run_manifest.json"),
                                         ("tampered", "does not verify")])
def test_native_row_skips_the_run_when_anything_does_not_match(tmp_path, case, match):
    ref = stub_ref()
    run_dir = write_native_run(tmp_path, f1=None if case == "no_f1" else 0.5)
    entry = {"key": "n", "label": "n", "file": "n.json", "run_dir": None}
    subset = {**ref["subset"], "sample_ids_sha256": "f" * 64} if case == "other_subset" else ref["subset"]
    write_native_swap(tmp_path / "n.json", run_dir, subset, 1.0, 1.0,
                      manifest_sha="1" * 64 if case == "wrong_manifest_sha" else None)
    if case == "missing_file":
        (tmp_path / "n.json").unlink()
    if case == "one_mode":
        rec = json.loads((tmp_path / "n.json").read_text(encoding="utf-8"))
        del rec["swap"][LABEL_FREE_MODE]
        (tmp_path / "n.json").write_text(json.dumps(rec), encoding="utf-8")
    if case == "no_run_dir":
        shutil.rmtree(run_dir)
    if case == "tampered":
        (run_dir / "predictions.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(sl.RunSkip, match=match):
        sl.native_row(entry, tmp_path, ref)


# ================================================================ default config sanity

def test_default_config_lists_the_ten_core_runs_with_unique_keys_and_sessions():
    runs = sl.DEFAULT_CONFIG["runs"]
    assert [r["session"] for r in runs] == [
        "w14l4-vl3b-mlp-e5", "w14l4-vl3b-resampler-e5", "w14l4-vl3b-resampler-lora-e5", "w14l4-vl3b-2stage-frozen-e5",
        "w13l4-vl3b-2stage-lora-e5", "w13l4-vl3b-hires518-lora-e5", "w13l4-vl3b-s1-infonce-e5", "w13l4-vl3b-s1-ce-e5",
        "w14l4-vl3b-q36-e5", "w14l4-vl3b-q144-e5"]
    assert len({r["key"] for r in runs}) == 10 and all("bf16" in r["run_name"] and "epochs5" in r["run_name"]
                                                       for r in runs)
    assert sl.run_dir_of(runs[0], "results") == Path("results") / runs[0]["session"] / runs[0]["run_name"]
    assert sl.run_dir_of({"run_dir": "x/y"}, "results") == Path("x/y")
    assert (sl.DEFAULT_CONFIG["expected_n_images"], sl.DEFAULT_CONFIG["expected_swap_seed"],
            sl.DEFAULT_CONFIG["expected_native_image_size"], sl.DEFAULT_CONFIG["expected_native_tokens"]) == (96, 0, 448, 256)
    for name in ("reference_config", "native_tower_config"):  # real configs of the repo, in the production schema
        assert (REPO / sl.DEFAULT_CONFIG[name]).is_file()
    ref = load_config(REPO / sl.DEFAULT_CONFIG["reference_config"])
    assert (ref.diagnostics.n_images, ref.diagnostics.swap_seed) == (96, 0)
    tower = load_config(REPO / sl.DEFAULT_CONFIG["native_tower_config"])
    assert tower.vision.family == "qwen25_vl" and tower.vision.image_size == 448


# ================================================================ end to end on one finished toy stitch run

@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A toy MMAD cache, one finished tiny 2-stage + LoRA stitch run written by the production pipeline, and the toy
    reference / native-tower YAML configs the script reads."""
    root = tmp_path_factory.mktemp("lf_cos")
    mirror, data_dir = root / "mirror", root / "data"
    make_toy_mmad(mirror)
    cfg, overlays = load_config_with_overlays(REPO / "configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml",
                                              [TOY_OVERLAY])
    results = root / "results"
    run_dir = results / "sess" / cfg.run.name
    run_dir.parent.mkdir(parents=True)
    manifest = run(cfg, data_dir, run_dir, "cpu", local_mirror_fetcher(mirror), DUMMY_GIT, overlays=overlays)
    ref_yaml = root / "ref.yaml"
    ref_yaml.write_text(yaml.safe_dump(manifest["config"]), encoding="utf-8")
    tower_raw, _ = apply_overlay(read_yaml(REPO / "configs/baseline_qwen25_vl_linear_probe.yaml"),
                                 read_yaml(TOY_OVERLAY), "toy_tiny")
    tower_yaml = root / "tower.yaml"
    tower_yaml.write_text(yaml.safe_dump(tower_raw), encoding="utf-8")
    config = copy.deepcopy(sl.DEFAULT_CONFIG)
    config.update({"reference_config": str(ref_yaml), "native_tower_config": str(tower_yaml),
                   "results_root": str(results), "out_dir": str(root / "out"), "expected_n_images": 8,
                   "expected_native_image_size": 56, "expected_native_tokens": 4, "feature_batch_size": 3,
                   "spearman_permutations": 50,
                   "runs": [{"key": "toy", "label": "Toy run", "session": "sess", "run_name": manifest["run_name"],
                             "required": True}]})
    # the toy test split holds fewer images than diagnostics.n_images (8), so the subset is capped at what is there
    n_images = manifest["counts"]["diagnostics_images"]["actual"]
    assert 2 <= n_images <= 8
    return {"root": root, "data_dir": data_dir, "config": config, "manifest": manifest, "run_dir": run_dir,
            "n_images": n_images}


def prep_copy(prep: dict) -> dict:
    """A prep whose manifest and hashes can be edited without touching the original."""
    return {**prep, "manifest": copy.deepcopy(prep["manifest"]), "shas": dict(prep["shas"])}


@pytest.fixture(scope="module")
def ref(world):
    return sl.reference_subset(world["config"], world["data_dir"])


def test_reference_subset_is_the_runs_own_diagnostic_subset(world, ref):
    assert ref["n_images"] == 8 and ref["swap_seed"] == 0
    assert ref["subset"]["n_images"] == world["n_images"] and ref["subset"]["n_samples"] == len(ref["diag"])
    with np.load(world["run_dir"] / "diagnostics_arrays.npz") as z:
        assert set(z["swap_sample_id"].tolist()) == {s["sample_id"] for s in ref["diag"]}
    assert ref["records_sha256"] == world["manifest"]["data"]["data_manifest"]["records_sha256"]
    assert all(s["answer"] is not None for s in ref["diag"])


def test_reference_subset_rejects_a_config_that_is_not_the_96_image_analysis(world):
    bad = {**world["config"], "expected_n_images": 96}
    with pytest.raises(ValueError, match="expects 96 / 0"):
        sl.reference_subset(bad, world["data_dir"])
    with pytest.raises(FileNotFoundError, match="cached dataset only"):
        sl.reference_subset(world["config"], world["root"] / "empty_cache")


def test_prepare_run_accepts_the_finished_run_and_hashes_its_checkpoints(world, ref):
    prep = sl.prepare_run(world["config"]["runs"][0], world["config"]["results_root"], ref)
    arts = world["manifest"]["artifacts"]
    assert prep["shas"] == {"projector": arts["projector"]["sha256"], "lora": arts["lora"]["sha256"]}
    assert prep["manifest_sha256"] == sha256_file(world["run_dir"] / "run_manifest.json")
    assert prep["cfg"].diagnostics.n_images == 8


def _copy_run(world, tmp_path) -> dict:
    """A private copy of the finished run folder; returns an entry pointing at it."""
    dst = tmp_path / "copy"
    shutil.copytree(world["run_dir"], dst)
    return {**world["config"]["runs"][0], "run_dir": str(dst)}


def test_prepare_run_skips_missing_unverifiable_and_tampered_runs(world, ref, tmp_path):
    entry = world["config"]["runs"][0]
    with pytest.raises(sl.RunSkip, match="no run_manifest.json"):
        sl.prepare_run({**entry, "session": "absent"}, world["config"]["results_root"], ref)
    for name in ("lora.pt", "projector.pt"):
        dst = tmp_path / name
        dst.mkdir()
        copy_entry = _copy_run(world, dst)
        path = Path(copy_entry["run_dir"]) / name
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 0xFF
        path.write_bytes(bytes(raw))
        with pytest.raises(sl.RunSkip, match="manifest does not verify.*SHA256 mismatch"):
            sl.prepare_run(copy_entry, world["config"]["results_root"], ref)


def _rewrite_manifest(entry: dict, edit) -> None:
    path = Path(entry["run_dir"]) / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_prepare_run_skips_a_run_that_is_not_the_reference_analysis(world, ref, tmp_path):
    root = world["config"]["results_root"]
    entry = _copy_run(world, tmp_path)
    with pytest.raises(sl.RunSkip, match="manifest run_name"):
        sl.prepare_run({**entry, "run_name": "another_run"}, root, ref)
    with pytest.raises(sl.RunSkip, match="diagnostics n_images differs"):
        sl.prepare_run(entry, root, {**ref, "n_images": 96})
    with pytest.raises(sl.RunSkip, match="diagnostics swap_seed differs"):
        sl.prepare_run(entry, root, {**ref, "swap_seed": 1})
    with pytest.raises(sl.RunSkip, match="data signature differs"):
        sl.prepare_run(entry, root, {**ref, "data_signature": "other"})
    with pytest.raises(sl.RunSkip, match="records_sha256 differs"):
        sl.prepare_run(entry, root, {**ref, "records_sha256": "0" * 64})
    _rewrite_manifest(entry, lambda m: m.update(run_kind="linear_probe"))
    with pytest.raises(sl.RunSkip, match="does not verify|not 'stitch'"):
        sl.prepare_run(entry, root, ref)


def test_prepare_run_skips_a_run_without_its_recorded_diagnostics(world, ref, tmp_path):
    entry = _copy_run(world, tmp_path)
    _rewrite_manifest(entry, lambda m: m["diagnostics"]["swap"].pop("different_label"))
    with pytest.raises(sl.RunSkip, match="no diagnostics.swap.different_label"):
        sl.prepare_run(entry, world["config"]["results_root"], ref)


def test_recorded_metrics_equal_the_manifest_and_check_the_subset(world, ref):
    prep = sl.prepare_run(world["config"]["runs"][0], world["config"]["results_root"], ref)
    rec = sl.recorded_metrics(prep, ref["diag"])
    m = world["manifest"]
    assert rec["different_label"]["delta_nll_mean"] == m["diagnostics"]["swap"]["different_label"]["delta_nll_mean"]
    assert rec["macro_f1"] == m["metrics"]["eval"]["classify"]["macro_f1"]
    assert rec["n_visual_tokens"] == m["models"]["n_visual_tokens"]
    assert set(rec["recorded_cosine"]) == {"vision", "projected"}
    with pytest.raises(AssertionError, match="subset differs"):
        sl.recorded_metrics(prep, ref["diag"][:-1] + [{**ref["diag"][-1], "sample_id": "not::a-sample"}])
    wrong = prep_copy(prep)
    wrong["manifest"]["diagnostics"]["swap"]["different_label"]["delta_nll_mean"] += 1.0
    with pytest.raises(AssertionError, match="recorded different_label"):
        sl.recorded_metrics(wrong, ref["diag"])


def test_load_stitched_run_rebuilds_the_model_and_checks_commit_tokens_and_config(world, ref, monkeypatch):
    prep = sl.prepare_run(world["config"]["runs"][0], world["config"]["results_root"], ref)
    model, tokenizer, info = sl.load_stitched_run(prep, "cpu")
    assert model.n_visual == world["manifest"]["models"]["n_visual_tokens"] and not model.training
    assert model.has_lora and info["llm"]["model_id"] == "tiny-random-qwen2"
    again, _, _ = sl.load_stitched_run(prep, "cpu")  # a clean second rebuild gives the same weights
    for (n1, p1), (n2, p2) in zip(model.projector.named_parameters(), again.projector.named_parameters()):
        torch.testing.assert_close(p1, p2, atol=0, rtol=0, msg=n1)

    commit = prep_copy(prep)
    commit["manifest"]["models"]["llm"]["commit"] = "deadbeef"
    with pytest.raises(sl.RunSkip, match="llm commit"):
        sl.load_stitched_run(commit, "cpu")
    tokens = prep_copy(prep)
    tokens["manifest"]["models"]["n_visual_tokens"] += 1
    with pytest.raises(sl.RunSkip, match="visual tokens"):
        sl.load_stitched_run(tokens, "cpu")
    other = prep_copy(prep)  # checkpoints trained under another config hash
    other["manifest"]["config_sha256"] = "9" * 64
    with pytest.raises(sl.RunSkip, match="projector.pt was trained under config"):
        sl.load_stitched_run(other, "cpu")


@pytest.fixture(autouse=True)
def _non_empty_toy_captions(monkeypatch):
    real_make = sl.make_scorer

    def wrapped(model, tokenizer, cfg, image_root):
        scorer = real_make(model, tokenizer, cfg, image_root)
        real_gen = scorer.generate

        def safe_gen(samples):
            out = real_gen(samples)
            return {k: (v if v.strip() else "toy caption") for k, v in out.items()}

        scorer.generate = safe_gen
        return scorer

    monkeypatch.setattr(sl, "make_scorer", wrapped)


def test_evaluate_run_end_to_end_on_the_toy_run(world, ref, monkeypatch):
    prep = sl.prepare_run(world["config"]["runs"][0], world["config"]["results_root"], ref)
    seen_answers: list[list[str]] = []
    real_make = sl.make_scorer

    def spy(model, tokenizer, cfg, image_root):
        scorer = real_make(model, tokenizer, cfg, image_root)
        real_nll = scorer.answer_nll

        def answer_nll(samples, visual_override=None):
            seen_answers.append([s["answer"] for s in samples])
            return real_nll(samples, visual_override)

        scorer.answer_nll = answer_nll
        return scorer

    monkeypatch.setattr(sl, "make_scorer", spy)
    rec = sl.evaluate_run(prep, ref, "cpu")
    m = world["manifest"]
    rep = rec["random_label_free"]
    assert rec["key"] == "toy" and rec["source"] == "stitch" and rec["run_name"] == m["run_name"]
    assert rep["uses_ground_truth"] is False and rep["mode"] == LABEL_FREE_MODE
    assert rep["n_samples"] == len(ref["diag"]) == rec["counts"]["swap_samples"]["expected"]
    assert rec["counts"]["images"] == {"expected": world["n_images"], "actual": world["n_images"]}
    assert np.isfinite(rec["random_label_free_delta_nll"]) and rec["random_label_free_delta_nll"] == rep["delta_nll_mean"]
    assert rec["different_label_delta_nll"] == m["diagnostics"]["swap"]["different_label"]["delta_nll_mean"]
    assert rec["macro_f1"] == m["metrics"]["eval"]["classify"]["macro_f1"]
    assert rec["projector_sha256"] == m["artifacts"]["projector"]["sha256"]
    assert rec["lora_sha256"] == m["artifacts"]["lora"]["sha256"]
    assert rec["manifest_sha256"] == sha256_file(world["run_dir"] / "run_manifest.json") and rec["run_git"] == m["git"]
    assert rec["n_visual_tokens"] == m["models"]["n_visual_tokens"]
    assert set(rec["eval_counts"]) == {k[len("eval_"):] for k in m["counts"] if k.startswith("eval_")}
    json.dumps(rec)
    # the scorer saw the model's own answers only: letters / generations, scored on true then partner images
    assert len(seen_answers) == 2 and seen_answers[0] == seen_answers[1]
    assert not any(a is None for a in seen_answers[0])
    # the whole evaluation is deterministic and rebuilds cleanly: a second run gives the same ΔNLL
    monkeypatch.setattr(sl, "make_scorer", real_make)
    again = sl.evaluate_run(prep, ref, "cpu")
    assert again["random_label_free_delta_nll"] == rec["random_label_free_delta_nll"]
    assert again["random_label_free"]["flip_rate"] == rep["flip_rate"]


def test_native_cosine_on_the_tiny_random_qwen_tower(world, ref):
    n = world["n_images"]
    out = sl.native_cosine(ref, world["config"], "cpu")
    assert (out["n_images"], out["n_tokens_per_image"], out["image_size"]) == (n, 4, 56)
    assert out["counts"]["images"] == {"expected": n, "actual": n}
    assert out["tower"]["model_id"] == "tiny-random-qwen25-vl-vision" and out["note"] == sl.TOKEN_NOTE
    rep = out["cosine_report"]
    assert rep["n_images"] == n and -1.0 <= rep["pooled_cosine_mean"] <= 1.0
    assert set(rep) == set(cosine_report(torch.randn(3, 4, 5), ["a", "b", "a"]))
    assert -1.0 <= out["within_image_token_cosine_mean"] <= 1.0

    # an independent extraction on the same images gives the same cosine report (order-invariant statistic)
    from src.models.stitched_vlm import build_vision_tower
    tcfg = load_config(world["config"]["native_tower_config"])
    tower, n_visual, info = build_vision_tower(tcfg, "cpu")
    images = sl.first_per_image(ref["diag"])
    tokens, seen = sl.extract_native_tokens(tower, images[::-1], ref["image_root"], tcfg.vision, 5, "cpu")
    assert tokens.shape == (n, n_visual, tokens.shape[2]) and n_visual == 4
    expect = cosine_report(tokens, [s["label"] for s in seen])
    for key, val in expect.items():  # float32 forward passes under another batch split agree to ~1e-6
        assert rep[key] == pytest.approx(val, abs=1e-5), key
    assert out["within_image_token_cosine_mean"] == pytest.approx(sl.within_image_token_cosine_mean(tokens), abs=1e-5)
    assert out["image_relpaths_sha256"] == sl.hashlib.sha256(
        "\n".join(sorted(s["image_relpath"] for s in images)).encode()).hexdigest()


def test_native_cosine_asserts_the_token_count_and_the_tower_config(world, ref):
    with pytest.raises(AssertionError, match="native tokens per image"):
        sl.native_cosine(ref, {**world["config"], "expected_native_tokens": 256}, "cpu")
    with pytest.raises(ValueError, match="expected qwen25_vl / 448"):
        sl.native_cosine(ref, {**world["config"], "expected_native_image_size": 448}, "cpu")
    dino = REPO / "configs/baseline_dinov2_linear_probe.yaml"
    with pytest.raises(ValueError, match="expected qwen25_vl"):
        sl.native_cosine(ref, {**world["config"], "native_tower_config": str(dino)}, "cpu")


def test_native_cosine_injected_tower_must_match_the_subset(world, ref):
    from src.models.stitched_vlm import build_vision_tower
    tower, n_visual, info = build_vision_tower(load_config(world["config"]["native_tower_config"]), "cpu")
    out = sl.native_cosine(ref, world["config"], "cpu", tower=tower, n_visual=n_visual, tower_info=info)
    assert out["n_tokens_per_image"] == n_visual
    with pytest.raises(AssertionError, match="native tokens per image"):
        sl.native_cosine(ref, world["config"], "cpu", tower=tower, n_visual=9, tower_info=info)


# ---------------------------------------------------------------- full analysis, report files, main

def test_run_analysis_skips_absent_runs_merges_native_runs_and_writes_the_report(world, tmp_path):
    cfg = copy.deepcopy(world["config"])
    cfg["runs"] = [world["config"]["runs"][0],
                   {"key": "optional_missing", "label": "o", "session": "none", "run_name": "none", "required": False},
                   {"key": "required_missing", "label": "r", "session": "none2", "run_name": "none2", "required": True}]
    ref = sl.reference_subset(cfg, world["data_dir"])
    native_dir = tmp_path / "native"
    native_dir.mkdir()
    run_dir = write_native_run(native_dir, f1=0.3)
    write_native_swap(native_dir / "native_swap_zero.json", run_dir, ref["subset"], dl=0.5, rlf=0.4)
    write_native_swap(native_dir / "native_swap_lora_e5.json", run_dir, ref["subset"], dl=2.0, rlf=1.5)
    rep = sl.run_analysis(cfg, world["data_dir"], "cpu", native_dir)

    assert rep["counts"] == {"runs_configured": 3, "runs_evaluated": 1, "runs_skipped": 2, "native_configured": 2,
                             "native_merged": 2, "native_skipped": 0}
    assert [s["key"] for s in rep["skipped_runs"]] == ["optional_missing", "required_missing"]
    assert all("no run_manifest.json" in s["reason"] for s in rep["skipped_runs"])
    assert rep["git"]["commit"] and len(rep["git"]["commit"]) == 40
    assert rep["reference"]["subset"]["n_images"] == world["n_images"] and rep["reference"]["n_images"] == 8
    assert rep["correlations"]["stitch"]["n_runs"] == 1
    assert all(p["rho"] is None for p in rep["correlations"]["stitch"]["pairs"].values())  # one run: no rank correlation
    both = rep["correlations"]["stitch_plus_native"]
    assert both["n_runs"] == 3 and both["runs"] == ["toy", "native_zero", "native_lora_e5"]
    assert all(p["n"] == 3 for p in both["pairs"].values())
    assert rep["native_cosine"]["n_tokens_per_image"] == 4
    json.dumps(rep)

    md = sl.report_markdown(rep)
    assert "native Qwen2.5-VL ViT emits 256 post-merger tokens" in md and "36 / 64 / 144 / 256" in md
    assert "within-image token cosine mean" in md and "Spearman" in md and "| `toy` | stitch |" in md
    assert "required_missing" in md and "(required) skipped" in md and "(optional) skipped" in md
    assert not md.rstrip().endswith("None.")  # the deviations section lists the skipped runs

    out = tmp_path / "out"
    sl.write_report(rep, out)
    assert json.loads((out / "label_free_and_cosine_report.json").read_text(encoding="utf-8"))["counts"] == rep["counts"]
    assert (out / "label_free_and_cosine_report.md").read_text(encoding="utf-8") == md
    with pytest.raises(FileExistsError):
        sl.write_report(rep, out)


def test_run_analysis_without_native_dir_leaves_the_merged_table_empty_and_says_none_skipped(world):
    cfg = {**world["config"], "spearman_permutations": 20}
    rep = sl.run_analysis(cfg, world["data_dir"], "cpu", None)
    assert rep["counts"]["runs_skipped"] == 0 and rep["counts"]["native_merged"] == 0
    assert rep["correlations"]["stitch_plus_native"] is None and rep["skipped_runs"] == []
    md = sl.report_markdown(rep)
    assert "No native swap results merged" in md and md.rstrip().endswith("None.")


def test_main_writes_the_report_and_returns_the_required_skip_exit_code(world, tmp_path, capsys):
    cfg_ok = {**world["config"], "out_dir": str(tmp_path / "ok")}
    cfg_json = tmp_path / "cfg.json"
    cfg_json.write_text(json.dumps(cfg_ok), encoding="utf-8")
    code = sl.main(["--data-dir", str(world["data_dir"]), "--device", "cpu", "--config-json", str(cfg_json)])
    assert code == 0 and (tmp_path / "ok" / "label_free_and_cosine_report.json").is_file()
    printed = capsys.readouterr().out
    assert '"runs_evaluated": 1' in printed and "label_free_and_cosine_report.json" in printed
    with pytest.raises(FileExistsError):  # refuses before any model is built
        sl.main(["--data-dir", str(world["data_dir"]), "--device", "cpu", "--config-json", str(cfg_json)])

    cfg_missing = {**world["config"], "out_dir": str(tmp_path / "miss"),
                   "runs": [{"key": "gone", "label": "g", "session": "x", "run_name": "y", "required": True}]}
    cfg_json.write_text(json.dumps(cfg_missing), encoding="utf-8")
    code = sl.main(["--data-dir", str(world["data_dir"]), "--device", "cpu", "--config-json", str(cfg_json),
                    "--out-dir", str(tmp_path / "miss2")])
    assert code == 1
    rep = json.loads((tmp_path / "miss2" / "label_free_and_cosine_report.json").read_text(encoding="utf-8"))
    assert rep["skipped_runs"][0]["key"] == "gone" and rep["counts"]["runs_evaluated"] == 0
    assert rep["correlations"]["stitch"]["n_runs"] == 0


def test_main_cli_overrides_and_cuda_guard(world, tmp_path):
    if torch.cuda.is_available():
        pytest.skip("CUDA present: the guard does not fire")
    with pytest.raises(SystemExit, match="CUDA is not available"):
        sl.main(["--data-dir", str(world["data_dir"]), "--device", "cuda", "--out-dir", str(tmp_path / "x")])
