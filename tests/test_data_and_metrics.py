"""Downloader / cache, task-sample construction, image loading and the known-answer metric tests."""
from __future__ import annotations

import io
import json
import os
import zipfile
from collections import Counter

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import toy_raw
from src.config import validate_config
from src.data.defect_dataset import build_task_samples, collate, label_space, letter_token_ids, load_image
from src.data.download_mmad import dataset_dir, prepare_dataset, select_query_keys
from src.data.toy_mmad import make_toy_mmad, toy_fetcher
from src.engine.batch_summarizer import summarize_batch, summary_markdown
from src.engine.evaluator import (accuracy, caption_metrics, corpus_bleu4, evaluate_samples, keyword_hits, macro_f1,
                                  rouge_l_f1, words)

# ---------------------------------------------------------------- downloader and cache


def test_select_query_keys_caps_each_label(toy):
    ann = json.loads(toy["annotation"].read_text(encoding="utf-8"))
    keys = select_query_keys(ann, "DS-MVTec", ["widget", "gadget"], 3, seed=0)
    per_label = Counter(k.split("/")[1] + "/" + k.split("/")[3] for k in keys)
    assert set(per_label.values()) == {3} and len(per_label) == 6
    assert keys == select_query_keys(ann, "DS-MVTec", ["widget", "gadget"], 3, seed=0)
    assert keys != select_query_keys(ann, "DS-MVTec", ["widget", "gadget"], 3, seed=1)
    assert len(select_query_keys(ann, "DS-MVTec", ["widget"], None, seed=0)) == 18
    with pytest.raises(ValueError, match="no MMAD queries"):
        select_query_keys(ann, "DS-MVTec", ["widget", "sprocket"], None, seed=0)


def test_prepare_dataset_records_captions_masks_and_hashes(toy_records):
    records, root = toy_records
    assert len(records) == 36
    defects = [r for r in records if r["is_anomalous"]]
    goods = [r for r in records if not r["is_anomalous"]]
    assert len(defects) == 24 and len(goods) == 12
    assert all(r["caption"] == "No defect is visible on the object." and r["mask_relpath"] is None for r in goods)
    for r in defects:
        assert r["defect"] in r["caption"]  # captions.xlsx "defect description" names the defect
        mask = np.asarray(Image.open(root / r["mask_relpath"])) > 0
        img = np.asarray(Image.open(root / r["image_relpath"]).convert("L")).astype(int)
        drawn = (img >= 240) if r["defect"] == "scratch" else (img <= 20)
        assert mask.any() and (mask == drawn).mean() > 0.99  # the mask marks the drawn defect pixels
    assert {r["group_id"].split("/")[0] for r in records} == {"mvtec"}


def test_cache_is_reused_and_tampering_is_detected(toy, tmp_path):
    cfg = validate_config(toy_raw())
    fetch = toy_fetcher(toy)
    records, man = prepare_dataset(cfg, tmp_path, fetch)
    again, man2 = prepare_dataset(cfg, tmp_path, lambda name: (_ for _ in ()).throw(AssertionError("refetched")))
    assert again == records and man2 == man
    victim = dataset_dir(cfg, tmp_path) / records[0]["image_relpath"]
    victim.write_bytes(victim.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="does not match its SHA256"):
        prepare_dataset(cfg, tmp_path, fetch)


@pytest.mark.parametrize("field", ["annotation_sha256", "archive_sha256"])
def test_wrong_pinned_hash_refuses_the_download(toy, tmp_path, field):
    raw = toy_raw()
    raw["data"][field] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        prepare_dataset(validate_config(raw), tmp_path, toy_fetcher(toy))


def test_txt_captions_are_read_from_the_archive(toy, tmp_path):
    raw = toy_raw()
    raw["data"].update(caption_source="mmad_txt", caption_file=None)
    records, _ = prepare_dataset(validate_config(raw), tmp_path, toy_fetcher(toy))
    r = next(r for r in records if r["defect"] == "hole")
    assert r["caption"].startswith("A widget with a hole defect at the") or r["caption"].startswith("A gadget")
    assert not r["caption"].startswith(" ")  # leading whitespace of the .txt is normalised


def test_missing_caption_row_raises_instead_of_skipping(tmp_path):
    import pandas as pd

    toy = make_toy_mmad(tmp_path / "src")
    members = {}
    with zipfile.ZipFile(toy["archive"]) as zf:
        for n in zf.namelist():
            members[n] = zf.read(n)
    df = pd.read_excel(io.BytesIO(members["DS-MVTec/captions.xlsx"])).iloc[1:]  # drop one defect row
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    members["DS-MVTec/captions.xlsx"] = buf.getvalue()
    with zipfile.ZipFile(toy["archive"], "w") as zf:
        for n, b in members.items():
            zf.writestr(n, b)
    with pytest.raises(KeyError, match="no caption row"):
        prepare_dataset(validate_config(toy_raw()), tmp_path / "cache", toy_fetcher(toy))


# ---------------------------------------------------------------- task samples, letters, images

def test_task_samples_are_deterministic_and_answers_point_at_the_truth(toy_records):
    records, _ = toy_records
    cfg = validate_config(toy_raw())
    space = label_space(records)
    assert space == {"gadget": ["good", "hole", "scratch"], "widget": ["good", "hole", "scratch"]}
    a = build_task_samples(records, ["caption", "classify", "mcq"], ["Anomaly Detection", "Defect Localization"],
                           cfg.prompt, space, seed=0)
    b = build_task_samples(records, ["caption", "classify", "mcq"], ["Anomaly Detection", "Defect Localization"],
                           cfg.prompt, space, seed=0)
    assert a == b
    counts = Counter(s["task"] for s in a)
    assert counts == {"caption": 36, "classify": 36, "mcq": 36 + 24}  # AD for all, DL for defect images only
    for s in a:
        if s["task"] == "classify":
            assert sorted(s["options"].values()) == space[s["category"]]
            assert s["options"][s["answer"]] == s["defect"]
            assert all(f"{k}. {v}" in s["question"] for k, v in s["options"].items())
    orders = {tuple(s["options"].values()) for s in a if s["task"] == "classify"}
    assert len(orders) > 1  # option order is shuffled per image, so the letter does not encode the label


def test_mcq_answer_outside_options_raises(toy_records):
    records, _ = toy_records
    cfg = validate_config(toy_raw())
    bad = [dict(records[0], mcq=[{"type": "Anomaly Detection", "question": "?", "options": {"A": "x"},
                                  "answer": "B"}])]
    with pytest.raises(ValueError, match="not among options"):
        build_task_samples(bad, ["mcq"], ["Anomaly Detection"], cfg.prompt, label_space(records), 0)


def test_letters_must_be_single_tokens():
    class TwoTokenLetters:
        def encode(self, text, add_special_tokens=False):
            return [1, 2]

    with pytest.raises(ValueError, match="is 2 tokens"):
        letter_token_ids(TwoTokenLetters(), "AB")


def test_load_image_normalisation_and_cache_invalidation(tmp_path):
    cfg = validate_config(toy_raw())
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((10, 20, 3), 51, dtype=np.uint8)).save(path)
    x = load_image(path, cfg.vision)
    assert x.shape == (3, 56, 56)  # square resize, no crop
    expected = (51 / 255 - np.array(cfg.vision.image_mean)) / np.array(cfg.vision.image_std)
    torch.testing.assert_close(x.mean(dim=(1, 2)), torch.tensor(expected, dtype=torch.float32), atol=1e-5, rtol=0)
    Image.fromarray(np.full((10, 20, 3), 204, dtype=np.uint8)).save(path)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))  # make sure the mtime moves
    y = load_image(path, cfg.vision)
    assert float(y.mean()) > float(x.mean())  # the rewritten file is decoded again, not served from cache


def test_collate_left_padding_shifts_prompt_len():
    items = [{"input_ids": [5, 6, 7], "labels": [-100, -100, 7], "attention_mask": [1, 1, 1], "prompt_len": 2,
              "pixel_values": torch.zeros(3, 2, 2), "sample": {}},
             {"input_ids": [5], "labels": [5], "attention_mask": [1], "prompt_len": 1,
              "pixel_values": torch.zeros(3, 2, 2), "sample": {}}]
    left = collate(items, pad_token_id=0, padding_side="left")
    assert left["input_ids"].tolist() == [[5, 6, 7], [0, 0, 5]] and left["prompt_len"].tolist() == [2, 3]
    assert left["labels"].tolist()[1] == [-100, -100, 5] and left["attention_mask"].tolist()[1] == [0, 0, 1]
    with pytest.raises(ValueError, match="padding_side"):
        collate(items, 0, "middle")


# ---------------------------------------------------------------- metrics with known answers

def test_bleu4_known_answers():
    assert corpus_bleu4(["the cat sat on the mat"], ["the cat sat on the mat"]) == pytest.approx(1.0)
    assert corpus_bleu4(["a b c d"], ["e f g h"]) == 0.0
    # hyp 5 words vs ref 6: p1=5/5, p2=4/4, p3=3/3, p4=2/2, brevity exp(1-6/5)
    assert corpus_bleu4(["the cat sat on the"], ["the cat sat on the mat"]) == pytest.approx(np.exp(1 - 6 / 5))
    with pytest.raises(ValueError):
        corpus_bleu4([], [])


def test_rouge_l_keywords_and_classification_metrics():
    assert rouge_l_f1("the cat sat", "the cat sat on the mat") == pytest.approx(2 * 1 * 0.5 / 1.5)
    assert rouge_l_f1("", "x") == 0.0
    assert words("Top-Left, SCRATCH!") == ["top", "left", "scratch"]
    hits = keyword_hits(["scratch at the top"], ["a crack at the top left"], ["top", "left", "scratch", "crack"])
    assert hits == {"recall": 1 / 3, "precision": 1 / 2, "n_reference_keywords": 3, "n_generated_keywords": 2}
    with pytest.raises(ValueError, match="single"):
        keyword_hits(["x"], ["y"], ["top left"])
    y_true, y_pred = ["a", "a", "b", "c"], ["a", "b", "b", "b"]
    # F1: a = 2/3, b = 2*1/(2+2+0) = 0.5, c = 0
    assert macro_f1(y_true, y_pred, ["a", "b", "c"]) == pytest.approx((2 / 3 + 0.5 + 0) / 3)
    assert accuracy(y_true, y_pred) == 0.5
    cm = caption_metrics(["the cat"], ["the cat"], None)
    assert set(cm) == {"bleu4", "rouge_l_f1"} and cm["rouge_l_f1"] == 1.0


class ConstantScorer:
    """Always answers 'A' and captions 'scratch at the top'."""

    def letter_scores(self, samples, visual_override=None):
        return {s["sample_id"]: {k: (0.0 if k == "A" else -1.0) for k in s["options"]} for s in samples}

    def generate(self, samples):
        return {s["sample_id"]: "scratch at the top" for s in samples}


def test_evaluate_samples_reports_constant_guess_floors(toy_records):
    records, _ = toy_records
    cfg = validate_config(toy_raw())
    samples = build_task_samples(records, ["caption", "classify", "mcq"], ["Anomaly Detection"], cfg.prompt,
                                 label_space(records), 0)
    metrics, preds = evaluate_samples(ConstantScorer(), samples, cfg.eval)
    assert metrics["n_samples"] == {"caption": 36, "classify": 36, "mcq": 36}
    ad = metrics["mcq"]
    # "A. Yes." is right for the 24 defect images: a constant guesser scores 24/36 and so does this scorer
    assert ad["accuracy"] == pytest.approx(24 / 36) == ad["constant_letter_accuracy_by_type"]["Anomaly Detection"]
    assert ad["constant_text_accuracy_by_type"]["Anomaly Detection"] == pytest.approx(24 / 36)  # always "yes."
    assert ad["n_by_type"] == {"Anomaly Detection": 36}
    assert metrics["classify"]["majority_class_accuracy"] == pytest.approx(6 / 36)
    assert len(preds) == 36 * 3
    summary = summarize_batch(preds, samples, ["top"], ["scratch"], 2)
    assert set(summary) == {"gadget", "widget"} and summary["widget"]["n_images"] == 18
    assert summary["widget"]["top_locations"] == [("top", 18)]
    assert "| widget | 18 |" in summary_markdown(summary)
