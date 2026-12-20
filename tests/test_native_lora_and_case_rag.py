"""Wave 7: native VLM + LoRA trainer (stub model, no 3B download) and the controlled-attribute Case-RAG refusal gate;
Wave 8: the visual-text conflict gate, the visual similarity floor and text_only vs visual_grounded."""
from __future__ import annotations

import copy
import json
import math
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from transformers import BatchFeature

from conftest import CONFIGS, TOY_OVERLAY, raw_config
from src.config import ConfigError, apply_overlay, config_sha256, load_config, read_yaml, validate_config
from src.data.defect_dataset import build_task_samples, label_space
from src.data.split_guard import group_split
from src.engine import case_rag
from src.engine import pipeline as pipeline_mod
from src.engine.case_rag import (STATUS_CONFLICT, STATUS_MATCH, STATUS_NORMAL, STATUS_REFUSE, HistoricalCaseBank,
                                 extract_structured_attributes, image_level_rows, jaccard, run_case_rag)
from src.engine.evaluator import native_messages
from src.engine.native_trainer import (answer_nll, chat_texts, encode_native_sample, native_frozen_digests,
                                       train_native_vlm_lora)
from src.models.lora import LoRALinear, inject_lora, load_lora
from src.models.stitched_vlm import ToyTokenizer
from src.utils.manifest import sha256_file, verify_manifest

NATIVE_LORA = "baseline_native_vlm_lora.yaml"
NATIVE_ZERO = "baseline_native_vlm_zero.yaml"
ZERO_SHA256 = "e05fa8d174cddd1b59d6c56fc90bd9404c966e28f783ea95693724f0e2ab75ef"  # before Wave 7 (commit 04f8e6f)
GIT = {"commit": "7" * 40, "dirty": False, "source": "test"}
N_VISUAL, HIDDEN, LAYERS = 4, 16, 2


def quiet(_msg):
    pass


# ---------------------------------------------------------------- stub native VLM (Qwen2.5-VL module layout)

class StubProcessor:
    """Qwen-style chat template over the character-level ``ToyTokenizer``; one image -> 4 image-token ids and a
    [4, 48] patch tensor (2 x 2 patches of an 8 x 8 RGB resize)."""

    def __init__(self):
        self.tokenizer = ToyTokenizer()
        self.image_token_id = self.tokenizer.vocab_size  # one id past the text vocabulary

    def apply_chat_template(self, messages, add_generation_prompt: bool, tokenize: bool):
        assert tokenize is False
        out = ""
        for m in messages:
            body = "".join("<image>" if c["type"] == "image" else c["text"] for c in m["content"])
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, images, return_tensors):
        (t,), (img,) = text, images
        pre, post = t.split("<image>")
        ids = self.tokenizer.encode(pre) + [self.image_token_id] * N_VISUAL + self.tokenizer.encode(post)
        arr = np.asarray(img.resize((8, 8)), dtype=np.float32) / 255.0
        patches = arr.reshape(2, 4, 2, 4, 3).transpose(0, 2, 1, 3, 4).reshape(N_VISUAL, 48)
        return BatchFeature({"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                             "pixel_values": torch.from_numpy(patches.copy()), "image_grid_thw": torch.tensor([[1, 2, 2]])})


class StubVisual(nn.Module):
    """Vision tower + merger; its own ``q_proj`` must never receive LoRA (only the language model does)."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(48, 16)
        self.q_proj = nn.Linear(16, 16)
        self.merger = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, HIDDEN))

    def forward(self, pixel_values):
        h = self.patch_embed(pixel_values)
        return self.merger(h + self.q_proj(h))


class StubAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj = nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN)
        self.v_proj, self.o_proj = nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN)

    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(HIDDEN)
        causal = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu(1)
        return self.o_proj(att.masked_fill(causal, float("-inf")).softmax(-1) @ v)


class StubBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = StubAttention()
        self.mlp = nn.Sequential(nn.Linear(HIDDEN, 2 * HIDDEN), nn.GELU(), nn.Linear(2 * HIDDEN, HIDDEN))

    def forward(self, x):
        x = x + self.self_attn(x)
        return x + self.mlp(x)


class StubLanguageModel(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, HIDDEN)
        self.layers = nn.ModuleList(StubBlock() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(HIDDEN)
        self.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32))  # a buffer, audited like weights


class StubNativeVLM(nn.Module):
    """``model.visual`` / ``model.language_model`` / tied ``lm_head``, ``forward(**processor_out).logits``, greedy
    ``generate`` and ``generation_config``, like ``Qwen2_5_VLForConditionalGeneration``."""

    def __init__(self, processor: StubProcessor, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        tok = processor.tokenizer
        self.image_token_id = processor.image_token_id
        self.model = nn.Module()
        self.model.visual = StubVisual()
        self.model.language_model = StubLanguageModel(tok.vocab_size + 1)
        self.lm_head = nn.Linear(HIDDEN, tok.vocab_size + 1, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight  # tied, as in Qwen2.5-VL-3B
        self.generation_config = SimpleNamespace(eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None):
        lm = self.model.language_model
        x = lm.embed_tokens(input_ids)
        is_image = input_ids == self.image_token_id
        x = x.masked_scatter(is_image[..., None], self.model.visual(pixel_values).to(x.dtype))
        for block in lm.layers:
            x = block(x)
        return SimpleNamespace(logits=self.lm_head(lm.norm(x)))

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None,
                 generation_config=None, use_model_defaults=None):
        assert use_model_defaults is False
        ids = input_ids
        for _ in range(generation_config.max_new_tokens):
            logits = self.forward(ids, pixel_values=pixel_values).logits[0, -1]
            logits[self.image_token_id] = float("-inf")
            nxt = int(logits.argmax())
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
            if nxt == generation_config.eos_token_id:
                break
        return ids


def native_toy_raw(name: str = NATIVE_LORA) -> dict:
    """A real native config with the toy fixture's data section (not the tiny backend, which native_vlm refuses)."""
    raw, _ = apply_overlay(raw_config(name), {"data": read_yaml(TOY_OVERLAY)["data"]}, "toy_data")
    raw["native_vlm"]["dtype"] = "float32"
    raw["eval"]["caption_max_new_tokens"] = 8
    if "train" in raw:
        raw["train"].update(precision="fp32", log_every=1000)
    return raw


@pytest.fixture(scope="module")
def native_samples(toy_records):
    records, image_root = toy_records
    cfg = validate_config(native_toy_raw())
    splits = group_split(records, cfg.split.ratios.to_dict(), cfg.split.seed)
    space = label_space(records)
    samples = {s: build_task_samples(splits[s], list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt, space,
                                     cfg.split.seed) for s in splits}
    return cfg, samples, image_root


def train_stub(native_samples, on_epoch_best=None, **train):
    cfg, samples, image_root = native_samples
    raw = native_toy_raw()
    raw["train"].update(train)
    cfg = validate_config(raw)
    proc = StubProcessor()
    model = StubNativeVLM(proc)
    result = train_native_vlm_lora(model, proc, samples["train"], samples["val"], image_root, cfg.prompt.system,
                                   cfg.train, cfg.native_vlm.lora, cfg.run.seed, quiet, on_epoch_best=on_epoch_best)
    return model, proc, result, cfg


# ---------------------------------------------------------------- config

def test_native_lora_config_validates_and_differs_from_zero_shot_only_by_lora_and_train():
    cfg = load_config(CONFIGS / NATIVE_LORA)
    lo = cfg.native_vlm.lora
    assert cfg.native_vlm.model_id == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert (lo.rank, lo.alpha, lo.dropout, lo.target_modules, lo.lr) == (8, 16.0, 0.05, ["q_proj", "v_proj"], 1e-4)
    assert (cfg.train.epochs, cfg.train.batch_size * cfg.train.grad_accum, cfg.train.select_by) == (2, 16, "val_loss")
    zero, lora = raw_config(NATIVE_ZERO), raw_config(NATIVE_LORA)
    assert set(lora) - set(zero) == {"train"}
    lora["native_vlm"].pop("lora")
    for sec in zero:
        if sec != "run":
            assert lora[sec] == zero[sec], sec
    assert lora["run"] == {**zero["run"], "name": "baseline_native_vlm_lora"}


def test_zero_shot_native_config_hash_is_unchanged():
    assert config_sha256(load_config(CONFIGS / NATIVE_ZERO)) == ZERO_SHA256
    assert "lora" not in raw_config(NATIVE_ZERO)["native_vlm"] and "train" not in raw_config(NATIVE_ZERO)


def test_native_train_section_matches_the_stitch_budget():
    stitch = raw_config("stitch_dinov2_resampler_2stage_lora.yaml")["train"]
    native = raw_config(NATIVE_LORA)["train"]
    assert {k: v for k, v in native.items() if k != "lr"} == {k: v for k, v in stitch.items() if k != "lr"}
    assert native["lr"] == raw_config(NATIVE_LORA)["native_vlm"]["lora"]["lr"]


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.pop("train"), "native_vlm.lora requires the train section"),
    (lambda r: r["native_vlm"].pop("lora"), "section train needs native_vlm.lora"),
    (lambda r: r["train"].update(precision="bf16"), "does not match native_vlm.dtype"),
    (lambda r: r["train"].update(lr=5e-4), "train.lr must equal native_vlm.lora.lr"),
    (lambda r: r["native_vlm"]["lora"].update(rank=0), "native_vlm.lora.rank must be >= 1"),
    (lambda r: r["native_vlm"]["lora"].update(dropout=1.0), r"native_vlm.lora.dropout must be in \[0, 1\)"),
    (lambda r: r["train"].update(grad_accum=0), "must be >= 1"),
    (lambda r: r["native_vlm"]["lora"].pop("alpha"), r"native_vlm.lora: missing required field.*alpha"),
])
def test_native_lora_cross_checks(mutate, match):
    raw = raw_config(NATIVE_LORA)
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


def test_bf16_overlay_moves_native_dtype_and_precision_together():
    from src.config import load_config_with_overlays

    cfg, (rec,) = load_config_with_overlays(CONFIGS / NATIVE_LORA, [CONFIGS / "overlays" / "bf16.yaml"])
    assert cfg.native_vlm.dtype == "bfloat16" and cfg.train.precision == "bf16"
    assert rec["applied"] == {"train": {"precision": "bf16"}, "native_vlm": {"dtype": "bfloat16"}}


# ---------------------------------------------------------------- trainer pieces

def test_training_prompt_is_the_scoring_prompt_and_the_loss_covers_only_the_answer_turn(native_samples):
    cfg, samples, image_root = native_samples
    proc = StubProcessor()
    s = next(x for x in samples["train"] if x["task"] == "classify")
    prompt, full = chat_texts(proc, cfg.prompt.system, s["question"], s["answer"])
    assert prompt == proc.apply_chat_template(native_messages(cfg.prompt.system, s["question"]),
                                              add_generation_prompt=True, tokenize=False)
    assert full == prompt + f"{s['answer']}<|im_end|>\n"
    inputs, n_prompt = encode_native_sample(proc, image_root, cfg.prompt.system, s, "cpu")
    answer_ids = inputs["input_ids"][0, n_prompt:].tolist()
    assert answer_ids == proc.tokenizer.encode(f"{s['answer']}<|im_end|>\n")
    assert int((inputs["input_ids"][0, :n_prompt] == proc.image_token_id).sum()) == N_VISUAL


def test_answer_nll_known_answer_under_uniform_logits(native_samples):
    cfg, samples, image_root = native_samples
    proc = StubProcessor()
    s = next(x for x in samples["train"] if x["task"] == "caption")
    inputs, n_prompt = encode_native_sample(proc, image_root, cfg.prompt.system, s, "cpu")
    vocab = proc.tokenizer.vocab_size + 1

    class Uniform(nn.Module):
        def forward(self, input_ids, **_):
            return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], vocab))

    nll, count = answer_nll(Uniform(), inputs, n_prompt)
    assert count == len(s["answer"]) + 2  # one id per character, then <|im_end|> and the newline
    assert float(nll) == pytest.approx(count * math.log(vocab), rel=1e-6)


def test_frozen_digests_cover_every_tensor_and_split_vision_from_llm():
    model = StubNativeVLM(StubProcessor())
    inject_lora(model.model.language_model, ["q_proj", "v_proj"], 4, 8.0, 0.0)
    digests = native_frozen_digests(model)
    assert list(digests) == ["vision", "llm"]  # the tied lm_head.weight is hashed once, under llm
    n_tensors = len({id(t) for t in list(model.parameters()) + list(model.buffers())})
    n_lora = 4 * LAYERS
    assert sum(map(len, digests.values())) == n_tensors - n_lora
    assert "model.language_model.inv_freq" in digests["llm"]
    assert "model.visual.q_proj.weight" in digests["vision"]
    assert not any(n.endswith((".lora_A", ".lora_B")) for d in digests.values() for n in d)


def test_train_native_vlm_lora_trains_only_lora_and_audits_every_base_tensor(native_samples):
    model, _, result, cfg = train_stub(native_samples)
    _, samples, _ = native_samples
    n_train = len(samples["train"])
    steps = math.ceil(math.ceil(n_train / cfg.train.batch_size) / cfg.train.grad_accum) * cfg.train.epochs
    assert result["optimizer_steps"] == steps == len(result["step_log"])
    assert result["samples_per_epoch"] == [n_train] * 2
    assert result["val_samples_per_epoch"] == [len(samples["val"])] * 2
    assert all(math.isfinite(s["loss"]) and not s["skipped"] for s in result["step_log"])
    assert [h["epoch"] for h in result["history"]] == [0, 1]
    assert result["best_val_nll"] == min(h["val_nll"] for h in result["history"])
    audit = result["freeze_audit"]
    assert audit["passed"] and audit["parts"] == ["vision", "llm"] and audit["trainable"] == "lora_only"
    assert audit["vision_sha256_before"] == audit["vision_sha256_after"]
    assert audit["llm_sha256_before"] == audit["llm_sha256_after"]
    assert audit["lora"]["n_modules"] == 2 * LAYERS and audit["lora"]["n_tensors"] == 4 * LAYERS
    assert audit["lora"]["n_changed_in_training"] == 4 * LAYERS
    assert sorted(result["lora_modules"]) == sorted(f"layers.{i}.self_attn.{m}" for i in range(LAYERS)
                                                    for m in ("q_proj", "v_proj"))
    assert isinstance(model.model.visual.q_proj, nn.Linear)  # the vision tower never gets adapters
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith((".lora_A", ".lora_B")) for n in trainable)
    assert all(p.grad is None for p in model.parameters())


def test_a_changed_base_weight_fails_the_freeze_audit(native_samples):
    cfg, samples, image_root = native_samples
    proc = StubProcessor()
    model = StubNativeVLM(proc)

    def tamper(epoch, val_nll):
        with torch.no_grad():
            model.model.visual.merger[1].weight.add_(1.0)

    with pytest.raises(AssertionError, match="vision weights changed"):
        train_native_vlm_lora(model, proc, samples["train"], samples["val"], image_root, cfg.prompt.system, cfg.train,
                              cfg.native_vlm.lora, cfg.run.seed, quiet, on_epoch_best=tamper)


def test_a_base_weight_unfrozen_mid_run_stops_the_next_step(native_samples):
    cfg, samples, image_root = native_samples
    proc = StubProcessor()
    model = StubNativeVLM(proc)

    def unfreeze(epoch, val_nll):
        model.model.visual.patch_embed.weight.requires_grad_(True)

    with pytest.raises(AssertionError, match="outside LoRA require grad"):
        train_native_vlm_lora(model, proc, samples["train"], samples["val"], image_root, cfg.prompt.system, cfg.train,
                              cfg.native_vlm.lora, cfg.run.seed, quiet, on_epoch_best=unfreeze)


def test_a_model_that_already_has_lora_or_a_sample_without_answer_is_refused(native_samples):
    cfg, samples, image_root = native_samples
    proc = StubProcessor()
    model = StubNativeVLM(proc)
    inject_lora(model.model.language_model, ["q_proj"], 2, 4.0, 0.0)
    with pytest.raises(ValueError, match="already carries LoRA"):
        train_native_vlm_lora(model, proc, samples["train"], samples["val"], image_root, cfg.prompt.system, cfg.train,
                              cfg.native_vlm.lora, cfg.run.seed, quiet)
    bad = [dict(samples["train"][0], answer=None)]
    with pytest.raises(ValueError, match="no reference answer"):
        train_native_vlm_lora(StubNativeVLM(proc), proc, bad, samples["val"], image_root, cfg.prompt.system,
                              cfg.train, cfg.native_vlm.lora, cfg.run.seed, quiet)


# ---------------------------------------------------------------- end-to-end pipeline run with the stub

@pytest.fixture(scope="module")
def native_lora_run(tmp_path_factory):
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher

    root = tmp_path_factory.mktemp("native_lora")
    toy = make_toy_mmad(root / "toy")
    cfg = validate_config(native_toy_raw())
    built = {}

    def fake_loader(c, device):
        proc = StubProcessor()
        built["model"] = StubNativeVLM(proc).to(device)
        return built["model"], proc, {"model_id": "stub-native-vlm", "revision": None, "commit": None}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline_mod, "load_native_vlm", fake_loader)
        manifest = pipeline_mod.run(cfg, root / "data", root / "out", "cpu", toy_fetcher(toy), GIT)
    return cfg, root, manifest, built["model"]


def test_native_lora_run_completes_and_passes_verify_manifest(native_lora_run):
    cfg, root, m, _ = native_lora_run
    out = root / "out"
    assert m["status"] == "completed" and m["run_kind"] == "native_vlm"
    assert verify_manifest(json.loads((out / "run_manifest.json").read_text(encoding="utf-8")), out) == []
    assert {"lora", "train_steps", "val_classify_logprobs", "predictions", "run_log"} <= set(m["artifacts"])
    assert {"train_epoch0_samples", "train_epoch1_samples", "val_epoch0_samples", "val_epoch1_samples",
            "eval_caption", "eval_classify", "eval_mcq", "val_classify_logprobs"} <= set(m["counts"])
    assert m["freeze_audit"]["trainable"] == "lora_only" and m["freeze_audit"]["lora"]["n_changed_in_training"] > 0
    train = m["metrics"]["train"]
    assert len(train["history"]) == 2 and train["n_lora_modules"] == 2 * LAYERS
    steps = [json.loads(x) for x in (out / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps) == train["optimizer_steps"]
    assert {"caption", "classify", "mcq"} <= set(m["metrics"]["eval"])
    val_rows = (out / "val_classify_logprobs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(val_rows) == m["counts"]["val_classify_logprobs"]["actual"] > 0


def test_native_lora_checkpoint_round_trip_reproduces_the_trained_model(native_lora_run):
    cfg, root, m, trained = native_lora_run
    proc = StubProcessor()
    fresh = StubNativeVLM(proc)
    lo = cfg.native_vlm.lora
    inject_lora(fresh.model.language_model, list(lo.target_modules), lo.rank, lo.alpha, lo.dropout)
    meta = load_lora(fresh, root / "out" / "lora.pt", m["artifacts"]["lora"]["sha256"])
    assert meta["kind"] == "native_vlm_lora" and meta["lora"] == lo.to_dict()
    fresh.eval()
    trained.eval()
    ids = torch.tensor([[5, 9, proc.image_token_id, proc.image_token_id, proc.image_token_id, proc.image_token_id, 7]])
    pix = torch.rand(N_VISUAL, 48)
    with torch.no_grad():
        assert torch.equal(fresh(ids, pixel_values=pix).logits, trained(ids, pixel_values=pix).logits)
    with pytest.raises(ValueError, match="SHA256"):
        load_lora(fresh, root / "out" / "lora.pt", "0" * 64)


@pytest.mark.parametrize("tamper,match", [
    (lambda m: m["artifacts"].pop("lora"), "without the artifacts"),
    (lambda m: m["artifacts"].pop("val_classify_logprobs"), "without the artifacts"),
    (lambda m: m["freeze_audit"].update(passed=False), "freeze audit missing or failed"),
    (lambda m: m["freeze_audit"].update(parts=["llm"]), "not the vision tower"),
    (lambda m: m["freeze_audit"].update(vision_sha256_after="0" * 64), "digests differ"),
    (lambda m: m["freeze_audit"]["lora"].update(n_changed_in_training=0), "never changed"),
    (lambda m: m["freeze_audit"].pop("lora"), "freeze_audit.lora record"),
])
def test_verify_manifest_rejects_an_incomplete_native_lora_run(native_lora_run, tamper, match):
    _, root, m, _ = native_lora_run
    bad = copy.deepcopy(m)
    tamper(bad)
    assert any(match in p for p in verify_manifest(bad, root / "out"))


def test_zero_shot_native_run_is_unchanged_by_wave7(tmp_path, monkeypatch):
    from src.data.toy_mmad import make_toy_mmad, toy_fetcher

    toy = make_toy_mmad(tmp_path / "toy")
    proc = StubProcessor()
    monkeypatch.setattr(pipeline_mod, "load_native_vlm", lambda c, d: (StubNativeVLM(proc), proc, {"model_id": "stub"}))
    m = pipeline_mod.run(validate_config(native_toy_raw(NATIVE_ZERO)), tmp_path / "data", tmp_path / "out", "cpu",
                         toy_fetcher(toy), GIT)
    assert m["status"] == "completed" and verify_manifest(m, tmp_path / "out") == []
    assert set(m["artifacts"]) == {"predictions", "run_log"} and m["freeze_audit"] == {}
    assert set(m["metrics"]) == {"eval"} and not any(k.startswith("train_") for k in m["counts"])
    assert not any(isinstance(mod, LoRALinear) for mod in StubNativeVLM(proc).modules())


# ---------------------------------------------------------------- Case-RAG

KW = {"location": ["upper", "left", "right", "corner", "top"], "morphology": ["crack", "scratch", "hole", "bent"]}


def row(sample_id="cat/x/001", predicted="widget/scratch", conf=0.9, caption="The upper left corner has a scratch.",
        category="widget"):
    return {"sample_id": sample_id, "category": category, "predicted_label": predicted, "confidence": conf,
            "caption": caption}


def case(case_id, label="widget/scratch", loc=("upper", "left"), mor=("scratch",), feature=None):
    return {"case_id": case_id, "category": label.split("/")[0], "label": label, "location_terms": list(loc),
            "morphology_terms": list(mor), "verified_caption": f"history of {case_id}", "feature": feature}


def test_extracted_attributes_use_the_controlled_vocabulary_only():
    attr = extract_structured_attributes(row(caption="The upper left corner has a crack, a blob and a smudge."), KW)
    assert list(attr) == list(case_rag.ATTRIBUTE_KEYS)
    assert attr["location_terms"] == ["corner", "left", "upper"] and attr["morphology_terms"] == ["crack"]
    assert attr["is_anomalous"] and attr["raw_caption"].endswith("smudge.")
    normal = extract_structured_attributes(row(predicted="widget/good", caption=None), KW)
    assert not normal["is_anomalous"] and normal["location_terms"] == [] and normal["raw_caption"] is None
    with pytest.raises(ValueError, match="outside its category"):
        extract_structured_attributes(row(predicted="gadget/hole"), KW)
    with pytest.raises(ValueError, match="not a probability"):
        extract_structured_attributes(row(conf=1.5), KW)
    with pytest.raises(ValueError, match="single"):
        extract_structured_attributes(row(), {"location": ["upper left"], "morphology": ["crack"]})


def test_jaccard_and_score_known_answers():
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert jaccard([], []) == 0.0
    bank = HistoricalCaseBank([case("c1", loc=("upper", "right"), mor=("scratch",))])
    attr = extract_structured_attributes(row(caption="upper left scratch"), KW)
    score, comp = bank.score(attr, bank.cases[0])
    assert comp == {"label": 1.0, "location": pytest.approx(1 / 3), "morphology": 1.0}
    assert score == pytest.approx((1 + 1 / 3 + 1) / 3)
    weighted = HistoricalCaseBank([case("c1", loc=("upper", "right"))], weights={"label": 0.0, "location": 1.0,
                                                                                 "morphology": 1.0})
    assert weighted.score(attr, weighted.cases[0])[0] == pytest.approx((1 / 3 + 1) / 2)


def test_visual_cosine_enters_only_when_both_sides_have_features():
    bank = HistoricalCaseBank([case("c1", feature=[1.0, 0.0]), case("c2", feature=None)])
    attr = extract_structured_attributes(row(), KW)
    s1, comp1 = bank.score(attr, bank.cases[0], feature=[1.0, 1.0])
    # label 1, location J({corner, left, upper}, {upper, left}) = 2/3, morphology 1, visual 1/sqrt(2)
    assert comp1["visual"] == pytest.approx(1 / math.sqrt(2))
    assert s1 == pytest.approx((1 + 2 / 3 + 1 + 1 / math.sqrt(2)) / 4)
    _, comp2 = bank.score(attr, bank.cases[1], feature=[1.0, 1.0])
    assert "visual" not in comp2
    _, comp3 = bank.score(attr, bank.cases[0], feature=[-1.0, 0.0])
    assert comp3["visual"] == 0.0  # negative cosine is no evidence, not counter-evidence
    with pytest.raises(ValueError, match="non-finite or zero"):
        HistoricalCaseBank([case("c3", feature=[0.0, 0.0])])


def test_refusal_gate_statuses():
    bank = HistoricalCaseBank([case("c1"), case("c2", loc=("right",), mor=("hole",), label="widget/hole"),
                               case("c3", label="gadget/scratch")])
    normal = bank.query_with_refusal(extract_structured_attributes(row(predicted="widget/good"), KW))
    assert normal["status"] == STATUS_NORMAL and normal["retrieved_cases"] == [] and normal["n_candidates"] == 0
    other = bank.query_with_refusal(extract_structured_attributes(row(category="toaster", predicted="toaster/dent"), KW))
    assert other["status"] == STATUS_REFUSE and other["retrieved_cases"] == [] and "no historical case" in other["reason"]
    weak = bank.query_with_refusal(extract_structured_attributes(row(predicted="widget/bent", caption="top bent"), KW))
    assert weak["status"] == STATUS_REFUSE and weak["retrieved_cases"] == [] and weak["top_score"] < 0.35
    hit = bank.query_with_refusal(extract_structured_attributes(row(), KW), top_k=3, min_score=0.35)
    assert hit["status"] == STATUS_MATCH and hit["n_candidates"] == 2
    assert [c["case_id"] for c in hit["retrieved_cases"]] == ["c1"]  # c2 scores 0 < min_score and is not shown
    ev = hit["retrieved_cases"][0]["evidence"]
    assert ev == {"label_agrees": True, "shared_location_terms": ["left", "upper"], "shared_morphology_terms": ["scratch"]}
    assert hit["retrieved_cases"][0]["verified_caption"] == "history of c1"


def test_query_orders_ties_by_case_id_caps_at_top_k_and_excludes_self():
    bank = HistoricalCaseBank([case(f"c{i}") for i in (3, 1, 2, 4)])
    attr = extract_structured_attributes(row(), KW)
    hit = bank.query_with_refusal(attr, top_k=2)
    assert [c["case_id"] for c in hit["retrieved_cases"]] == ["c1", "c2"]
    loo = bank.query_with_refusal(attr, top_k=2, exclude_case_ids=["c1"])
    assert [c["case_id"] for c in loo["retrieved_cases"]] == ["c2", "c3"]
    alone = HistoricalCaseBank([case("c1")]).query_with_refusal(attr, exclude_case_ids=["c1"])
    assert alone["status"] == STATUS_REFUSE and alone["retrieved_cases"] == []
    with pytest.raises(ValueError, match="top_k"):
        bank.query_with_refusal(attr, top_k=0)


@pytest.mark.parametrize("cases,weights,match", [
    ([case("c1", label="widget/good")], None, "normal image"),
    ([case("c1"), case("c1")], None, "duplicate case_id"),
    ([{**case("c1"), "category": "gadget"}], None, "outside category"),
    ([case("c1")], {"label": -1.0}, "non-negative"),
    ([case("c1")], {"label": 0.0, "location": 0.0, "morphology": 0.0, "visual": 1.0}, "must be positive"),
])
def test_case_bank_rejects_bad_cases_and_weights(cases, weights, match):
    with pytest.raises(ValueError, match=match):
        HistoricalCaseBank(cases, weights)


def test_case_bank_from_records_skips_normal_images():
    recs = [{"sample_id": "a", "category": "widget", "label": "widget/good", "caption": "fine"},
            {"sample_id": "b", "category": "widget", "label": "widget/scratch", "caption": "upper scratch"}]
    bank = HistoricalCaseBank.from_records(recs, KW)
    assert [c["case_id"] for c in bank.cases] == ["b"] and bank.cases[0]["location_terms"] == ["upper"]


def test_case_rag_cli_on_a_verified_native_lora_run(native_lora_run, tmp_path):
    cfg, root, m, _ = native_lora_run
    out = tmp_path / "rag"
    case_rag.main(["--run-dir", str(root / "out"), "--out-dir", str(out), "--min-score", "0.35"])
    rep = json.loads((out / "case_rag_report.json").read_text(encoding="utf-8"))
    n = m["counts"]["eval_classify"]["actual"]
    assert rep["counts"]["images"] == {"expected": n, "actual": n} and len(rep["results"]) == n
    assert sum(rep["status_counts"].values()) == n
    assert sum(g["n"] for g in rep["groups"].values()) == n
    assert rep["params"]["bank_source"] == "eval_loo" and rep["provenance"]["run_config_sha256"] == m["config_sha256"]
    for r in rep["results"]:
        assert (r["status"] == STATUS_MATCH) == bool(r["retrieved_cases"])
        assert all(c["case_id"] != r["sample_id"] for c in r["retrieved_cases"])  # leave-one-image-out
        assert set(r["attributes"]["location_terms"]) <= set(cfg.eval.keywords.location)
        assert (r["status"] == STATUS_NORMAL) == (not r["attributes"]["is_anomalous"])
    md = (out / "case_rag_report.md").read_text(encoding="utf-8")
    assert "Case-RAG" in md and "拒答" in md
    with pytest.raises(FileExistsError):
        run_case_rag(root / "out", out)


def test_case_rag_train_split_bank_holds_only_training_images(native_lora_run, tmp_path):
    _, root, m, _ = native_lora_run
    rep = run_case_rag(root / "out", tmp_path / "rag", bank_source="train_split", data_dir=root / "data",
                       local_mirror=root / "toy")
    eval_ids = {r["sample_id"] for r in rep["results"]}
    bank_ids = set(rep["bank_case_ids"])
    n_train_defects = sum(not lab.endswith("/good") for lab in m["data"]["split_labels"]["train"])
    assert len(bank_ids) == rep["counts"]["bank_cases"] >= n_train_defects > 0  # >= 1 image per train defect label
    assert not bank_ids & eval_ids and all("/good/" not in i for i in bank_ids)
    retrieved = {c["case_id"] for r in rep["results"] for c in r["retrieved_cases"]}
    assert retrieved <= bank_ids
    with pytest.raises(ValueError, match="needs data_dir and local_mirror"):
        run_case_rag(root / "out", tmp_path / "rag2", bank_source="train_split")


def test_case_rag_refuses_a_run_that_fails_verification_or_contradicts_its_options(native_lora_run, tmp_path):
    _, root, m, _ = native_lora_run
    preds = [json.loads(x) for x in (root / "out" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    cls = next(p for p in preds if p["task"] == "classify")
    wrong = next(k for k in cls["letter_logprobs"] if k != cls["answer"])
    with pytest.raises(ValueError, match="different letter"):
        image_level_rows(m, [dict(cls, answer=wrong)])
    with pytest.raises(ValueError, match="no classify rows"):
        image_level_rows(m, [p for p in preds if p["task"] != "classify"])
    broken = tmp_path / "broken"
    broken.mkdir()
    bad = copy.deepcopy(m)
    bad["status"] = "failed"
    (broken / "run_manifest.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="verify_manifest"):
        run_case_rag(broken, tmp_path / "rag")


# ---------------------------------------------------------------- Wave 8: visual-grounded Case-RAG

def test_visual_text_conflict_refuses_a_self_consistent_wrong_label():
    bank = HistoricalCaseBank([case("c1"), case("c2", loc=("right",), mor=("hole",), label="widget/hole")])
    attr = extract_structured_attributes(row(), KW)  # VLM: widget/scratch, its caption says "upper left ... scratch"
    text = bank.query_with_refusal(attr)
    assert text["status"] == STATUS_MATCH and "visual_check" not in text  # the text gate is convinced
    conflict = bank.query_with_refusal(attr, visual_consensus_label="widget/hole", visual_source="dinov2_probe")
    assert conflict["status"] == STATUS_CONFLICT == "REFUSED_VISUAL_TEXT_CONFLICT"
    assert conflict["retrieved_cases"] == [] and conflict["n_candidates"] == 2
    vc = conflict["visual_check"]
    assert vc["agrees"] is False and vc["visual_consensus_label"] == "widget/hole"
    assert vc["conflict_evidence"] == {"vlm_predicted_label": "widget/scratch", "vlm_confidence": 0.9,
                                       "vlm_location_terms": ["corner", "left", "upper"],
                                       "vlm_morphology_terms": ["scratch"], "visual_consensus_label": "widget/hole",
                                       "visual_source": "dinov2_probe"}
    assert "widget/scratch" in conflict["reason"] and "widget/hole" in conflict["reason"]
    # a normal reading of the image, or a label of another category, is a conflict too
    assert bank.query_with_refusal(attr, visual_consensus_label="widget/good")["status"] == STATUS_CONFLICT
    assert bank.query_with_refusal(attr, visual_consensus_label="gadget/hole")["status"] == STATUS_CONFLICT
    # the conflict wins over "no case of the category": the evidence names both readings
    lone = HistoricalCaseBank([case("g1", label="gadget/hole")]).query_with_refusal(
        attr, visual_consensus_label="widget/hole")
    assert lone["status"] == STATUS_CONFLICT and lone["n_candidates"] == 0
    with pytest.raises(ValueError, match="category/defect"):
        bank.query_with_refusal(attr, visual_consensus_label="hole")


def test_an_agreeing_visual_reading_leaves_the_text_answer_unchanged():
    bank = HistoricalCaseBank([case("c1"), case("c2", label="widget/hole")])
    attr = extract_structured_attributes(row(), KW)
    text = bank.query_with_refusal(attr)
    agree = bank.query_with_refusal(attr, visual_consensus_label="widget/scratch", visual_source="dinov2_probe")
    vc = agree.pop("visual_check")
    assert agree == text and vc["agrees"] is True and "conflict_evidence" not in vc
    # predicted normal: no retrieval and no refusal, the disagreement is only recorded
    normal = bank.query_with_refusal(extract_structured_attributes(row(predicted="widget/good"), KW),
                                     visual_consensus_label="widget/hole")
    assert normal["status"] == STATUS_NORMAL and normal["visual_check"]["agrees"] is False
    # the text gate still refuses weak evidence when the visual reading agrees
    weak = bank.query_with_refusal(extract_structured_attributes(row(predicted="widget/bent", caption="top bent"), KW),
                                   visual_consensus_label="widget/bent")
    assert weak["status"] == STATUS_REFUSE and weak["visual_check"]["agrees"] is True


def test_min_visual_sim_refuses_an_image_unlike_every_case_of_its_predicted_label():
    bank = HistoricalCaseBank([case("c1", feature=[1.0, 0.0]), case("c2", label="widget/hole", feature=[0.0, 1.0]),
                               case("c3", label="widget/bent")])
    attr = extract_structured_attributes(row(), KW)
    q = [0.6, 0.8]  # cosine 0.6 to c1 (the only widget/scratch case), 0.8 to c2 (another label: not counted)
    low = bank.query_with_refusal(attr, feature=q, min_visual_sim=0.7)
    assert low["status"] == STATUS_REFUSE and low["retrieved_cases"] == []
    assert low["visual_check"]["max_same_label_cosine"] == pytest.approx(0.6) and "min_visual_sim 0.7" in low["reason"]
    ok = bank.query_with_refusal(attr, feature=q, min_visual_sim=0.5)
    assert ok["status"] == STATUS_MATCH and ok["visual_check"]["max_same_label_cosine"] == pytest.approx(0.6)
    assert ok["retrieved_cases"][0]["components"]["visual"] == pytest.approx(0.6)
    bent = extract_structured_attributes(row(predicted="widget/bent", caption="top bent"), KW)
    no_feat = bank.query_with_refusal(bent, feature=q, min_visual_sim=0.1)
    assert no_feat["status"] == STATUS_REFUSE and "no feature-bearing case" in no_feat["reason"]
    loo = bank.query_with_refusal(attr, feature=q, min_visual_sim=0.1, exclude_case_ids=["c1"])
    assert loo["status"] == STATUS_REFUSE and loo["visual_check"]["max_same_label_cosine"] is None
    with pytest.raises(ValueError, match="min_visual_sim needs a query feature"):
        bank.query_with_refusal(attr, min_visual_sim=0.5)
    with pytest.raises(ValueError, match="min_visual_sim needs a query feature"):
        bank.query_with_refusal(attr, feature=q, min_visual_sim=1.5)


def test_visual_consensus_is_the_majority_of_the_nearest_cases_of_the_category():
    bank = HistoricalCaseBank([case("c1", feature=[1.0, 0.0]), case("c2", label="widget/hole", feature=[0.9, 0.1]),
                               case("c3", label="widget/hole", feature=[0.8, 0.2]), case("c4", feature=[0.0, 1.0]),
                               case("g1", label="gadget/dent", feature=[1.0, 0.0]), case("c5", label="widget/bent")])
    q = [1.0, 0.0]
    assert bank.visual_consensus(q, "widget", k=1) == "widget/scratch"
    assert bank.visual_consensus(q, "widget", k=3) == "widget/hole"  # 2 votes against 1
    assert bank.visual_consensus(q, "widget", k=2) == "widget/scratch"  # 1 vote each: larger summed cosine
    assert bank.visual_consensus(q, "widget", k=1, exclude_case_ids=["c1"]) == "widget/hole"
    assert bank.visual_consensus(q, "toaster", k=3) is None  # no feature-bearing case of the category
    with pytest.raises(ValueError, match="k >= 1"):
        bank.visual_consensus(q, "widget", k=0)


def _run_with_probe(native_lora_run, dest, flip_first: bool = True):
    """Copy of the stub run with a probe_predictions.jsonl artifact: the probe reads the GT label, except (when
    ``flip_first``) on the first image the VLM calls a defect, where it reads another label of the category."""
    _, root, m, _ = native_lora_run
    shutil.copytree(root / "out", dest)
    preds = [json.loads(x) for x in (dest / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = image_level_rows(m, preds)
    probe, flipped = {}, None
    for r in rows:
        probe[r["sample_id"]] = r["label"]
        if flip_first and flipped is None and not r["predicted_label"].endswith("/good"):
            others = sorted({x["label"] for x in rows if x["category"] == r["category"]} - {r["predicted_label"]})
            probe[r["sample_id"]], flipped = others[0], r["sample_id"]
    lines = [json.dumps({"sample_id": r["sample_id"], "label": r["label"], "predicted": probe[r["sample_id"]]})
             for r in rows]
    _write_probe(dest, lines)
    return rows, probe, flipped


def _write_probe(run, lines):
    """Write probe_predictions.jsonl and register it in the manifest with its SHA256."""
    path = run / "probe_predictions.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    man = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    man["artifacts"]["probe_predictions"] = {"path": path.name, "sha256": sha256_file(path),
                                             "bytes": path.stat().st_size}
    (run / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    assert verify_manifest(man, run) == []


def test_case_rag_cli_compares_text_only_with_visual_grounded(native_lora_run, tmp_path):
    rows, probe, flipped = _run_with_probe(native_lora_run, tmp_path / "run")
    assert flipped is not None
    out = tmp_path / "cmp"
    case_rag.main(["--run-dir", str(tmp_path / "run"), "--out-dir", str(out), "--mode", "compare"])
    text = json.loads((out / "text_only" / "case_rag_report.json").read_text(encoding="utf-8"))
    vis = json.loads((out / "visual_grounded" / "case_rag_report.json").read_text(encoding="utf-8"))
    cmp = json.loads((out / "case_rag_comparison.json").read_text(encoding="utf-8"))
    assert text["params"]["mode"] == "text_only" and vis["params"]["mode"] == "visual_grounded"
    assert vis["params"]["visual_source"] == "probe" and vis["provenance"]["probe_predictions_sha256"]
    assert text["status_counts"][STATUS_CONFLICT] == 0 and all("visual_check" not in r for r in text["results"])
    # text_only is the Wave 7 answer: same statuses as a plain run on the same folder
    plain = run_case_rag(tmp_path / "run", tmp_path / "plain")
    assert [r["status"] for r in plain["results"]] == [r["status"] for r in text["results"]]
    changed = 0
    for t, v in zip(text["results"], vis["results"]):
        disagree = probe[v["sample_id"]] != v["predicted_label"]
        assert v["visual_check"]["visual_source"] == "dinov2_probe"
        assert v["visual_check"]["agrees"] is (not disagree)
        if v["attributes"]["is_anomalous"] and disagree:
            assert v["status"] == STATUS_CONFLICT and v["retrieved_cases"] == []
        else:
            assert v["status"] == t["status"]
        changed += v["status"] != t["status"]
    assert next(r for r in vis["results"] if r["sample_id"] == flipped)["status"] == STATUS_CONFLICT
    # the probe reads the GT, so every wrong defect type and every false positive is refused
    for g in ("wrong_defect_type", "false_positive"):
        if vis["groups"][g]["n"]:
            assert vis["groups"][g]["refusal_rate"] == 1.0
    assert cmp["n_status_changed"] == changed == len(cmp["status_changed"]) >= 1
    for g, rec in cmp["groups"].items():
        assert rec["text_only"]["refusal_rate"] == text["groups"][g]["refusal_rate"]
        assert rec["visual_grounded"]["refusal_rate"] == vis["groups"][g]["refusal_rate"]
    md = (out / "case_rag_comparison.md").read_text(encoding="utf-8")
    assert "text_only" in md and "visual_grounded" in md and "REFUSED_VISUAL_TEXT_CONFLICT" in md
    assert "視覺衝突" in (out / "visual_grounded" / "case_rag_report.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        case_rag.run_case_rag_comparison(tmp_path / "run", out)


def test_case_rag_knn_consensus_and_visual_floor_with_a_feature_file(native_lora_run, tmp_path):
    rows, _, _ = _run_with_probe(native_lora_run, tmp_path / "run", flip_first=False)
    ids = [r["sample_id"] for r in rows]
    feats = np.random.default_rng(0).normal(size=(len(ids), 8))
    np.savez(tmp_path / "feats.npz", sample_id=np.array(ids), feature=feats)
    rep = run_case_rag(tmp_path / "run", tmp_path / "knn", mode="visual_grounded", visual_source="knn",
                       features=tmp_path / "feats.npz", min_visual_sim=-0.99, visual_k=3)
    assert rep["params"]["visual_k"] == 3 and rep["params"]["features"] == "feats.npz"
    assert rep["provenance"]["features_sha256"] == sha256_file(tmp_path / "feats.npz")
    bank = HistoricalCaseBank.from_records(
        [{"sample_id": r["sample_id"], "category": r["category"], "label": r["label"], "caption": r["reference"]}
         for r in rows], native_lora_run[0].eval.keywords, features=dict(zip(ids, feats)))
    for r, feat in zip(rep["results"], feats):
        assert r["visual_check"]["visual_source"] == "knn_top3"
        assert r["visual_check"]["visual_consensus_label"] == bank.visual_consensus(feat, r["category"], 3,
                                                                                    [r["sample_id"]])
        if r["status"] == STATUS_MATCH:
            assert r["visual_check"]["max_same_label_cosine"] >= -0.99
    np.savez(tmp_path / "short.npz", sample_id=np.array(ids[1:]), feature=feats[1:])
    with pytest.raises(AssertionError, match="misses 1"):
        run_case_rag(tmp_path / "run", tmp_path / "short", mode="visual_grounded", visual_source="knn",
                     features=tmp_path / "short.npz")
    np.savez(tmp_path / "bad.npz", sample_id=np.array(ids), feature=feats, extra=feats)
    with pytest.raises(ValueError, match="exactly the arrays"):
        run_case_rag(tmp_path / "run", tmp_path / "bad", mode="visual_grounded", visual_source="knn",
                     features=tmp_path / "bad.npz")


def test_visual_grounded_mode_refuses_missing_or_inconsistent_inputs(native_lora_run, tmp_path):
    _, root, _, _ = native_lora_run
    with pytest.raises(ValueError, match="probe_predictions.jsonl artifact"):
        run_case_rag(root / "out", tmp_path / "a", mode="visual_grounded")  # native runs have no probe
    with pytest.raises(ValueError, match="need features"):
        run_case_rag(root / "out", tmp_path / "b", mode="visual_grounded", visual_source="knn")
    with pytest.raises(ValueError, match="belong to mode=visual_grounded"):
        run_case_rag(root / "out", tmp_path / "c", min_visual_sim=0.5)
    with pytest.raises(ValueError, match="mode must be one of"):
        run_case_rag(root / "out", tmp_path / "d", mode="both")
    rows, _, _ = _run_with_probe(native_lora_run, tmp_path / "run", flip_first=False)
    lines = (tmp_path / "run" / "probe_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    lines[0] = json.dumps({**first, "label": next(r["label"] for r in rows if r["label"] != first["label"])})
    _write_probe(tmp_path / "run", lines)
    with pytest.raises(AssertionError, match="disagrees with predictions.jsonl on the GT"):
        run_case_rag(tmp_path / "run", tmp_path / "e", mode="visual_grounded")
    _write_probe(tmp_path / "run", lines[1:])
    with pytest.raises(AssertionError, match="misses 1 query images"):
        run_case_rag(tmp_path / "run", tmp_path / "f", mode="visual_grounded")
