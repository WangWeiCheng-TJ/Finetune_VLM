"""scripts/native_swap_diagnostic.py on a synthetic fixture (CPU, no model, no dataset, no HF download).

The scorer is a tiny stub whose answers depend on the image path alone, over a pool where every category has exactly
two labels, so ``different_label`` partners are forced and every expected number below is worked out by hand:

* a *seeing* scorer answers (and scores NLL) by the defect named in the image path; swapping to a different-label
  image changes the defect, so dNLL = 2.0 - 0.1 = 1.9 for every sample and every letter flips;
* a *blind* scorer always sees ``scratch``: dNLL = 0 and nothing flips.

Run folders (manifest + artifacts + SHA256) are written into tmp_path; ``main`` is exercised with the model, dataset
and config-validation layers replaced by stubs.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import native_swap_diagnostic as nsd
from src.engine import evaluator as evaluator_mod
from src.engine.diagnostics import (LABEL_FREE_MODE, diagnose_sample_subset, own_answers, swap_partner_map)
from src.utils.manifest import REQUIRED_FIELDS, sha256_file

LEAK = "<<ground truth must not be read>>"
DELTA = 1.9  # NLL 2.0 on a mismatching image minus 0.1 on the matching one


# ---------------------------------------------------------------- fixtures

def pool_records() -> list[dict]:
    """2 categories x 2 labels (good / scratch) x 3 images = 12 images."""
    out = []
    for cat in ("widget", "gadget"):
        for defect in ("good", "scratch"):
            for i in range(3):
                out.append({"image_relpath": f"{cat}/{defect}/{i}.png", "category": cat, "defect": defect,
                            "label": f"{cat}/{defect}"})
    return out


def defect_of(path: str) -> str:
    return path.split("/")[1]


def labelled_samples(pool: list[dict], with_caption: bool = True, leak: bool = False) -> list[dict]:
    """One classify (letter) sample per image, plus a caption sample when asked. The reference answer is the letter
    of the image's own defect (or the leak sentinel)."""
    out = []
    for r in pool:
        base = {"image_relpath": r["image_relpath"], "category": r["category"], "label": r["label"],
                "defect": r["defect"]}
        options = {"A": "good", "B": "scratch"}
        letter = "A" if r["defect"] == "good" else "B"
        out.append({**base, "sample_id": r["image_relpath"] + "::classify", "task": "classify", "options": options,
                    "answer": LEAK if leak else letter})
        if with_caption:
            out.append({**base, "sample_id": r["image_relpath"] + "::caption", "task": "caption", "options": None,
                        "answer": LEAK if leak else f"{r['defect']} here"})
    return out


class PathScorer:
    """``seeing``: answer follows the image's defect; blind: always ``scratch``. NLL is 0.1 when the scored answer
    matches what the scorer sees and 2.0 otherwise. Refuses reference answers when ``forbid_leak``."""

    def __init__(self, seeing: bool = True, forbid_leak: bool = True, empty_caption: bool = False):
        self.seeing, self.forbid_leak, self.empty_caption = seeing, forbid_leak, empty_caption
        self.nll_calls: list[list[tuple[str, str]]] = []

    def _seen(self, s):
        return defect_of(s["image_relpath"]) if self.seeing else "scratch"

    def letter_scores(self, samples, visual_override=None):
        return {s["sample_id"]: {k: (0.0 if v == self._seen(s) else -5.0) for k, v in s["options"].items()}
                for s in samples}

    def generate(self, samples):
        return {s["sample_id"]: "" if self.empty_caption else f"{self._seen(s)} here" for s in samples}

    def answer_nll(self, samples, visual_override=None):
        self.nll_calls.append([(s["image_relpath"], s["answer"]) for s in samples])
        if self.forbid_leak:
            assert all(s["answer"] != LEAK for s in samples), "a reference answer reached the scorer"
        out = {}
        for s in samples:
            said = s["options"][s["answer"]] if s["options"] is not None else s["answer"].split()[0]
            out[s["sample_id"]] = 0.1 if said == self._seen(s) else 2.0
        return out


@pytest.fixture
def pool():
    return pool_records()


# ---------------------------------------------------------------- different_label: dNLL and flip rate

def test_seeing_model_different_label_delta_and_flip_rate(pool):
    samples = labelled_samples(pool)
    out = nsd.compute_swap_diagnostic(PathScorer(seeing=True, forbid_leak=False), samples, pool, 12, 0,
                                      ["different_label"])
    rep = out["swap"]["different_label"]
    assert rep["mode"] == "different_label" and rep["n_samples"] == 24 and rep["n_letter_samples"] == 12
    assert rep["delta_nll_mean"] == pytest.approx(DELTA) and rep["delta_nll_median"] == pytest.approx(DELTA)
    assert rep["fraction_delta_positive"] == 1.0
    assert rep["flip_rate"] == 1.0  # every partner has the other defect, so the argmax letter always changes
    assert rep["letter_accuracy_true_image"] == 1.0 and rep["letter_accuracy_swapped_image"] == 0.0
    assert out["deltas"]["different_label"].tolist() == pytest.approx([DELTA] * 24)
    json.dumps(rep)


def test_blind_model_has_zero_delta_and_no_flips(pool):
    samples = labelled_samples(pool)
    out = nsd.compute_swap_diagnostic(PathScorer(seeing=False, forbid_leak=False), samples, pool, 12, 0,
                                      ["different_label"])
    rep = out["swap"]["different_label"]
    assert rep["delta_nll_mean"] == 0 and rep["fraction_delta_positive"] == 0 and rep["flip_rate"] == 0
    # the blind model answers "B" (scratch): right on the 6 scratch images, wrong on the 6 good ones, on both images
    assert rep["letter_accuracy_true_image"] == rep["letter_accuracy_swapped_image"] == pytest.approx(0.5)
    assert not out["deltas"]["different_label"].any()


def test_different_label_partner_always_has_another_label(pool):
    samples = labelled_samples(pool)
    partner = swap_partner_map(samples, "different_label", 0, pool)
    for s in samples:
        assert defect_of(partner[s["sample_id"]]) != s["defect"]
        assert partner[s["sample_id"]].split("/")[0] == s["category"]


def test_classify_only_subset_has_no_free_text_group(pool):
    samples = labelled_samples(pool, with_caption=False)
    out = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 12, 0, ["different_label"])
    assert out["swap"]["different_label"]["n_samples"] == 12
    assert "n_letter_samples" in out["swap"]["different_label"]


def test_caption_only_subset_reports_delta_but_no_flip_rate(pool):
    samples = [s for s in labelled_samples(pool) if s["task"] == "caption"]
    out = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 12, 0, ["different_label"])
    rep = out["swap"]["different_label"]
    assert rep["delta_nll_mean"] == pytest.approx(DELTA) and "flip_rate" not in rep


# ---------------------------------------------------------------- random_label_free self-consistency

def test_label_free_never_reads_the_reference_answers(pool):
    samples = labelled_samples(pool, leak=True)
    scorer = PathScorer()  # asserts that no LEAK reaches answer_nll
    out = nsd.compute_swap_diagnostic(scorer, samples, pool, 12, 0, [LABEL_FREE_MODE])
    rep = out["swap"][LABEL_FREE_MODE]
    assert rep["uses_ground_truth"] is False and rep["n_samples"] == 24
    scored = {a for call in scorer.nll_calls for _, a in call}
    assert scored <= {"A", "B", "good here", "scratch here"}


def test_label_free_seeing_model_matches_hand_computed_partner_effect(pool):
    samples = labelled_samples(pool)
    out = nsd.compute_swap_diagnostic(PathScorer(), samples, pool, 12, 0, [LABEL_FREE_MODE])
    diag = out["diag"]
    partner = swap_partner_map(diag, "random", 0, pool)  # the same draw the labelled 'random' mode would use
    changed = [defect_of(partner[s["sample_id"]]) != s["defect"] for s in diag]
    assert 0 < sum(changed) < len(diag)  # fixture exercises both a flip and a same-defect partner
    rep, deltas = out["swap"][LABEL_FREE_MODE], out["deltas"][LABEL_FREE_MODE]
    assert deltas.tolist() == pytest.approx([DELTA if c else 0.0 for c in changed])
    assert rep["delta_nll_mean"] == pytest.approx(DELTA * sum(changed) / len(diag))
    letter = [c for c, s in zip(changed, diag) if s["options"] is not None]
    assert rep["flip_rate"] == pytest.approx(sum(letter) / 12) == rep["by_task"]["letter"]["flip_rate"]
    assert "flip_rate" not in rep["by_task"]["free_text"]


def test_label_free_blind_model_is_self_consistent_everywhere(pool):
    out = nsd.compute_swap_diagnostic(PathScorer(seeing=False), labelled_samples(pool), pool, 12, 0, [LABEL_FREE_MODE])
    rep = out["swap"][LABEL_FREE_MODE]
    assert rep["delta_nll_mean"] == 0 and rep["flip_rate"] == 0 and not out["deltas"][LABEL_FREE_MODE].any()


def test_label_free_scores_one_own_answer_on_true_and_partner_image(pool):
    samples = labelled_samples(pool, leak=True)
    scorer = PathScorer()
    nsd.compute_swap_diagnostic(scorer, samples, pool, 12, 3, [LABEL_FREE_MODE])
    diag = diagnose_sample_subset(samples, 12, 3)
    partner = swap_partner_map(diag, "random", 3, pool)
    true_call, swapped_call = scorer.nll_calls
    assert [p for p, _ in true_call] == [s["image_relpath"] for s in diag]
    assert [p for p, _ in swapped_call] == [partner[s["sample_id"]] for s in diag]
    assert [a for _, a in true_call] == [a for _, a in swapped_call]


def test_label_free_empty_generation_is_rejected(pool):
    with pytest.raises(ValueError, match="empty own answer"):
        own_answers(PathScorer(empty_caption=True), labelled_samples(pool))


def test_both_modes_together_share_the_subset_and_have_matching_lengths(pool):
    out = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), labelled_samples(pool), pool, 6, 1,
                                      ["different_label", "random", LABEL_FREE_MODE])
    assert set(out["swap"]) == set(out["deltas"]) == {"different_label", "random", LABEL_FREE_MODE}
    assert all(len(d) == len(out["diag"]) == 12 for d in out["deltas"].values())
    assert out["subset"]["n_images"] == out["subset"]["expected_images"] == 6


# ---------------------------------------------------------------- subset, verdict, error paths

def test_subset_matches_diagnose_sample_subset_and_is_seeded(pool):
    samples = labelled_samples(pool)
    a = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 5, 3, ["different_label"])
    b = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 5, 3, ["different_label"])
    expect = diagnose_sample_subset(samples, 5, 3)
    assert [s["sample_id"] for s in a["diag"]] == [s["sample_id"] for s in expect]
    assert a["subset"] == b["subset"] and a["subset"]["n_samples"] == 10
    other = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 5, 4, ["different_label"])
    assert other["subset"]["sample_ids_sha256"] != a["subset"]["sample_ids_sha256"]
    capped = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 99, 3, ["different_label"])
    assert capped["subset"]["n_images"] == capped["subset"]["expected_images"] == 12


def test_samples_without_a_reference_answer_stay_out_of_the_subset(pool):
    samples = labelled_samples(pool)
    for s in samples:
        if s["category"] == "widget":
            s["answer"] = None  # a held-out image's classify sample
    out = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), [s for s in samples if s["answer"] is not None],
                                      pool, 99, 0, ["different_label"])
    assert out["subset"]["n_images"] == 6 and all(s["category"] == "gadget" for s in out["diag"])


def test_subset_fingerprint_is_order_independent_and_changes_with_ids():
    diag = [{"sample_id": f"s{i}", "image_relpath": f"{i // 2}.png"} for i in range(4)]
    fp = nsd.subset_fingerprint(diag)
    assert (fp["n_images"], fp["n_samples"]) == (2, 4)
    assert nsd.subset_fingerprint(list(reversed(diag))) == fp
    assert nsd.subset_fingerprint(diag[:3])["sample_ids_sha256"] != fp["sample_ids_sha256"]


@pytest.mark.parametrize("bad", [[], ["zero"], ["different_label", "nonsense"]])
def test_unknown_or_empty_modes_are_rejected(pool, bad):
    with pytest.raises(ValueError, match="modes must be"):
        nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), labelled_samples(pool), pool, 4, 0, bad)


def test_single_image_subset_is_rejected(pool):
    one = [s for s in labelled_samples(pool) if s["image_relpath"] == pool[0]["image_relpath"]]
    with pytest.raises(ValueError, match="at least 2 distinct images"):
        nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), one, pool, 4, 0, ["different_label"])


def test_no_partner_in_the_pool_raises_instead_of_keeping_the_image():
    pool = [{"image_relpath": "a/good/0.png", "category": "a", "defect": "good", "label": "a/good"},
            {"image_relpath": "a/good/1.png", "category": "a", "defect": "good", "label": "a/good"}]
    samples = labelled_samples(pool)
    with pytest.raises(ValueError, match="no 'different_label' swap partner"):
        nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 2, 0, ["different_label"])


def test_verdict_flags_a_blind_model_and_passes_a_seeing_one(pool):
    thresholds = nsd.reference_settings(nsd.REPO_ROOT / nsd.DEFAULT_REFERENCE_CONFIG)["thresholds"]
    samples = labelled_samples(pool)
    blind = nsd.compute_swap_diagnostic(PathScorer(seeing=False, forbid_leak=False), samples, pool, 12, 0,
                                        ["different_label"], thresholds)
    assert any(v.startswith("blind LLM") for v in blind["verdict"])
    sees = nsd.compute_swap_diagnostic(PathScorer(forbid_leak=False), samples, pool, 12, 0, ["different_label"],
                                       thresholds)
    assert sees["verdict"] == ["no failure mode triggered"]
    only_free = nsd.compute_swap_diagnostic(PathScorer(), samples, pool, 12, 0, [LABEL_FREE_MODE], thresholds)
    assert "verdict" not in only_free  # the verdict reads the labelled different_label report only


def test_assert_same_subset_compares_sets_not_order(tmp_path):
    diag = [{"sample_id": f"r{i}::classify", "image_relpath": f"{i}.png"} for i in range(4)]
    run = tmp_path / "stitch"
    run.mkdir()
    np.savez(run / "diagnostics_arrays.npz", swap_sample_id=np.asarray([s["sample_id"] for s in reversed(diag)]))
    assert nsd.assert_same_subset(diag, run) == 4
    np.savez(run / "diagnostics_arrays.npz", swap_sample_id=np.asarray([s["sample_id"] for s in diag[:3]] + ["x"]))
    with pytest.raises(AssertionError, match="subset differs"):
        nsd.assert_same_subset(diag, run)


# ---------------------------------------------------------------- manifest + SHA256 checks on a synthetic run folder

def write_run(root, *, lora: bool = False, run_kind: str = "native_vlm", status: str = "completed",
              counts: dict | None = None):
    """A tiny but ``verify_manifest``-clean native run folder (zero-shot, or with a LoRA checkpoint)."""
    run = root / "run"
    run.mkdir()
    (run / "predictions.jsonl").write_text('{"sample_id": "a"}\n', encoding="utf-8")
    artifacts = {"predictions": {"path": "predictions.jsonl", "sha256": sha256_file(run / "predictions.jsonl")}}
    config = {"data": {"tasks": ["caption"]}, "native_vlm": {}}
    freeze = {}
    if lora:
        config["native_vlm"]["lora"] = {"rank": 2}
        for name, fname in (("lora", "lora.pt"), ("train_steps", "train_steps.jsonl")):
            (run / fname).write_bytes(f"payload-{name}".encode())
            artifacts[name] = {"path": fname, "sha256": sha256_file(run / fname)}
        freeze = {"passed": True, "parts": ["vision", "llm"], "vision_sha256_before": "v", "vision_sha256_after": "v",
                  "llm_sha256_before": "l", "llm_sha256_after": "l", "trainable": "lora_only",
                  "lora": {"excluded_from_frozen_digests": True, "n_tensors": 2, "n_changed_in_training": 2}}
    manifest = {name: None for name in REQUIRED_FIELDS}
    manifest.update({"manifest_version": 1, "run_name": "toy_native", "run_kind": run_kind, "status": status,
                     "config": config, "config_sha256": "c" * 64, "data": {}, "models": {"native_vlm": {}},
                     "counts": counts or {"eval_caption": {"expected": 1, "actual": 1}}, "artifacts": artifacts,
                     "freeze_audit": freeze, "overlays": [], "deviations": []})
    (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run, manifest


def test_load_verified_manifest_accepts_zero_shot_and_lora_runs(tmp_path):
    run, _ = write_run(tmp_path)
    assert nsd.load_verified_manifest(run)["run_name"] == "toy_native"
    lora_root = tmp_path / "l"
    lora_root.mkdir()
    lora_run, _ = write_run(lora_root, lora=True)
    # the LoRA run needs its val logprobs only when classify is a task; here it is caption only
    assert nsd.load_verified_manifest(lora_run)["artifacts"]["lora"]["path"] == "lora.pt"


def test_load_verified_manifest_rejects_a_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        nsd.load_verified_manifest(tmp_path)


def test_a_tampered_lora_checkpoint_fails_the_sha256_check(tmp_path):
    run, _ = write_run(tmp_path, lora=True)
    raw = bytearray((run / "lora.pt").read_bytes())
    raw[-1] ^= 0xFF
    (run / "lora.pt").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="'lora' SHA256 mismatch"):
        nsd.load_verified_manifest(run)


def test_a_missing_artifact_and_a_tampered_predictions_file_fail(tmp_path):
    run, _ = write_run(tmp_path, lora=True)
    (run / "predictions.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'predictions' SHA256 mismatch"):
        nsd.load_verified_manifest(run)
    (run / "lora.pt").unlink()
    with pytest.raises(ValueError, match="artifact 'lora' missing"):
        nsd.load_verified_manifest(run)


def test_failed_status_count_mismatch_and_wrong_run_kind_are_rejected(tmp_path):
    for name, kwargs, match in (("a", {"status": "failed"}, "status is 'failed'"),
                                ("b", {"counts": {"eval_caption": {"expected": 2, "actual": 1}}}, "expected 2"),
                                ("c", {"run_kind": "stitch"}, "does not verify|stitch")):
        root = tmp_path / name
        root.mkdir()
        run, _ = write_run(root, **kwargs)
        with pytest.raises(ValueError, match=match):
            nsd.load_verified_manifest(run)


def test_lora_checkpoint_follows_the_manifest(tmp_path):
    run, m = write_run(tmp_path, lora=True)
    path, sha = nsd.lora_checkpoint(m, run)
    assert path == run / "lora.pt" and sha == sha256_file(path) == m["artifacts"]["lora"]["sha256"]

    zero = json.loads(json.dumps(m))
    del zero["config"]["native_vlm"]["lora"], zero["artifacts"]["lora"]
    assert nsd.lora_checkpoint(zero, run) is None

    no_artifact = json.loads(json.dumps(m))
    del no_artifact["artifacts"]["lora"]
    with pytest.raises(ValueError, match="native_vlm.lora in config: True"):
        nsd.lora_checkpoint(no_artifact, run)
    stray = json.loads(json.dumps(m))
    del stray["config"]["native_vlm"]["lora"]
    with pytest.raises(ValueError, match="native_vlm.lora in config: False"):
        nsd.lora_checkpoint(stray, run)
    (run / "lora.pt").unlink()
    with pytest.raises(FileNotFoundError):
        nsd.lora_checkpoint(m, run)


def test_checkpoint_meta_and_model_commit_checks():
    m = {"config_sha256": "c" * 64, "models": {"native_vlm": {"commit": "abc"}}}
    meta = {"kind": "native_vlm_lora", "config_sha256": "c" * 64}
    nsd.check_lora_meta(meta, m)
    with pytest.raises(ValueError, match="kind"):
        nsd.check_lora_meta({**meta, "kind": "llm_lora"}, m)
    with pytest.raises(ValueError, match="trained under config"):
        nsd.check_lora_meta({**meta, "config_sha256": "0" * 64}, m)
    nsd.check_model_commit({"commit": "abc"}, m)
    with pytest.raises(ValueError, match="model commit"):
        nsd.check_model_commit({"commit": "def"}, m)
    nsd.check_model_commit({"commit": "anything"}, {"models": {"native_vlm": {"commit": None}}})  # none recorded


def test_check_eval_counts_per_task():
    m = {"counts": {"records": {"actual": 9}, "eval_caption": {"actual": 2}, "eval_classify": {"actual": 1}}}
    samples = [{"task": "caption"}, {"task": "caption"}, {"task": "classify"}]
    assert nsd.check_eval_counts(m, samples) == {"caption": {"expected": 2, "actual": 2},
                                                 "classify": {"expected": 1, "actual": 1}}
    with pytest.raises(AssertionError, match="manifest counts"):
        nsd.check_eval_counts(m, samples[:-1])
    with pytest.raises(AssertionError, match="manifest counts"):
        nsd.check_eval_counts(m, samples + [{"task": "mcq"}])


# ---------------------------------------------------------------- main() with model / dataset / config stubbed out

def test_main_refuses_to_overwrite_existing_outputs(tmp_path):
    out = tmp_path / "swap.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        nsd.main(["--run-dir", str(tmp_path), "--data-dir", str(tmp_path), "--device", "cpu", "--out", str(out)])
    out.unlink()
    out.with_suffix(".npz").write_bytes(b"")
    with pytest.raises(FileExistsError):
        nsd.main(["--run-dir", str(tmp_path), "--data-dir", str(tmp_path), "--device", "cpu", "--out", str(out)])


def test_main_rejects_an_unverifiable_run_before_writing_anything(tmp_path):
    run, _ = write_run(tmp_path, lora=True)
    (run / "lora.pt").write_bytes(b"tampered")
    out = tmp_path / "o" / "swap.json"
    with pytest.raises(ValueError, match="'lora' SHA256 mismatch"):
        nsd.main(["--run-dir", str(run), "--data-dir", str(tmp_path), "--device", "cpu", "--out", str(out)])
    assert not out.exists()


@pytest.fixture
def stubbed_main(tmp_path, monkeypatch, pool):
    """Run folder + monkeypatched dataset / model / config layers; returns (argv builder, samples, run, manifest)."""
    run, manifest = write_run(tmp_path, lora=True)
    samples = labelled_samples(pool)
    manifest["counts"] = {"records": {"expected": 12, "actual": 12},
                          "eval_caption": {"expected": 12, "actual": 12}, "eval_classify": {"expected": 12, "actual": 12}}
    manifest["data"] = {"data_manifest": {"records_sha256": "r" * 64}}
    manifest["config_sha256"] = "c" * 64
    (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    import src.data.download_mmad as dl
    import src.engine.pipeline as pipeline

    cfg = SimpleNamespace(data=SimpleNamespace(hf_repo_id="x", hf_revision="y"), prompt=SimpleNamespace(system="s"),
                          eval=SimpleNamespace())
    monkeypatch.setattr(nsd, "validate_config", lambda raw: cfg)
    monkeypatch.setattr(nsd, "config_sha256", lambda c: "c" * 64)
    monkeypatch.setattr(dl, "hf_fetcher", lambda *a, **k: None)
    monkeypatch.setattr(dl, "dataset_dir", lambda c, root: tmp_path)
    monkeypatch.setattr(dl, "prepare_dataset", lambda c, root, fetch: (pool, {"records_sha256": "r" * 64}))
    monkeypatch.setattr(pipeline, "local_mirror_fetcher", lambda d: None)
    monkeypatch.setattr(nsd, "eval_samples_of", lambda c, records: samples)
    sha = manifest["artifacts"]["lora"]["sha256"]
    monkeypatch.setattr(nsd, "load_run_model",
                        lambda c, m, d, dev: (None, None, {"native_vlm": {"commit": None}, "lora_sha256": sha}))
    monkeypatch.setattr(evaluator_mod, "NativeVLMScorer",
                        lambda *a, **k: PathScorer(forbid_leak=False))

    def argv(out, *extra):
        return ["--run-dir", str(run), "--data-dir", str(tmp_path), "--device", "cpu", "--out", str(out), *extra]

    return argv, samples, run, manifest


def test_main_writes_report_arrays_and_run_accounting(stubbed_main, tmp_path, capsys):
    argv, samples, run, manifest = stubbed_main
    out = tmp_path / "res" / "swap.json"
    nsd.main(argv(out))
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["run"]["name"] == "toy_native" and rec["run"]["mode"] == "lora"
    assert rec["run"]["manifest_sha256"] == sha256_file(run / "run_manifest.json")
    assert rec["run"]["lora_sha256"] == manifest["artifacts"]["lora"]["sha256"]
    assert rec["reference"]["n_images"] == 96 and rec["reference"]["swap_seed"] == 0  # read from the stitch config
    assert rec["subset"]["n_images"] == rec["subset"]["expected_images"] == 12  # 96 capped at the 12 images present
    assert set(rec["swap"]) == {"different_label", LABEL_FREE_MODE}
    assert rec["swap"]["different_label"]["delta_nll_mean"] == pytest.approx(DELTA)
    assert rec["swap"]["different_label"]["flip_rate"] == 1.0
    assert rec["swap"][LABEL_FREE_MODE]["uses_ground_truth"] is False
    assert rec["deviations"] == [] and rec["compare_stitch_run"] is None and len(rec["git"]["commit"]) == 40
    assert all(c["expected"] == c["actual"] for c in rec["eval_counts"].values())
    with np.load(out.with_suffix(".npz")) as z:
        assert z["sample_id"].shape == (24,)
        assert z["delta_different_label"].tolist() == pytest.approx([DELTA] * 24)
        assert z[f"delta_{LABEL_FREE_MODE}"].shape == (24,)
    assert LABEL_FREE_MODE in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        nsd.main(argv(out))


def test_main_label_free_only_and_stitch_subset_comparison(stubbed_main, tmp_path):
    argv, samples, _, _ = stubbed_main
    stitch = tmp_path / "stitch"
    stitch.mkdir()
    diag = diagnose_sample_subset(samples, 96, 0)
    np.savez(stitch / "diagnostics_arrays.npz", swap_sample_id=np.asarray([s["sample_id"] for s in diag]))
    out = tmp_path / "a.json"
    nsd.main(argv(out, "--modes", LABEL_FREE_MODE, "--compare-stitch-run", str(stitch)))
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert set(rec["swap"]) == {LABEL_FREE_MODE} and rec["verdict"] is None
    assert rec["compare_stitch_run"]["n_identical_samples"] == len(diag) == 24


def test_main_fails_and_writes_nothing_when_the_stitch_subset_differs(stubbed_main, tmp_path):
    argv, _, _, _ = stubbed_main
    stitch = tmp_path / "stitch"
    stitch.mkdir()
    np.savez(stitch / "diagnostics_arrays.npz", swap_sample_id=np.asarray(["not::a-sample"]))
    out = tmp_path / "b.json"
    with pytest.raises(AssertionError, match="subset differs"):
        nsd.main(argv(out, "--modes", "different_label", "--compare-stitch-run", str(stitch)))
    assert not out.exists() and not out.with_suffix(".npz").exists()


def test_main_fails_when_the_dataset_cache_is_not_the_runs_dataset(stubbed_main, tmp_path, monkeypatch, pool):
    argv, _, _, _ = stubbed_main
    import src.data.download_mmad as dl
    monkeypatch.setattr(dl, "prepare_dataset", lambda c, root, fetch: (pool, {"records_sha256": "other"}))
    with pytest.raises(AssertionError, match="records_sha256 differs"):
        nsd.main(argv(tmp_path / "c.json"))
    monkeypatch.setattr(dl, "prepare_dataset", lambda c, root, fetch: (pool[:-1], {"records_sha256": "r" * 64}))
    with pytest.raises(AssertionError, match="records, the run had 12"):
        nsd.main(argv(tmp_path / "c.json"))


def test_main_rejects_unknown_modes_via_argparse(stubbed_main, tmp_path):
    argv, _, _, _ = stubbed_main
    with pytest.raises(SystemExit):
        nsd.main(argv(tmp_path / "d.json", "--modes", "zero"))
