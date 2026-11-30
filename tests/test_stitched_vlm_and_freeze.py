"""Both-ends freeze, projector-only updates, and <image> splice / -100 label alignment."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from conftest import toy_raw
from src.config import validate_config
from src.data.defect_dataset import (IGNORE_INDEX, IMAGE_TOKEN_ID, DefectDataset, build_task_samples, collate, encode,
                                     label_space)
from src.engine.trainer import train_projector
from src.models.freeze_guard import (assert_no_frozen_grads, assert_optimizer_params, assert_trainable_exact,
                                     assert_unchanged, changed_tensors, fingerprint, tensor_fingerprints)
from src.models.stitched_vlm import VisionTower, build_stitched_vlm, build_tiny_vision, num_visual_tokens


def build(name: str = "stitch_dinov2_mlp_qwen.yaml", **sections):
    raw = toy_raw(name)
    for sec, kv in sections.items():
        raw[sec].update(kv)
    cfg = validate_config(raw)
    model, tok, info = build_stitched_vlm(cfg, "cpu")
    return cfg, model, tok


def samples_for(cfg, records):
    return build_task_samples(records, list(cfg.data.tasks), list(cfg.data.mcq_types), cfg.prompt,
                              label_space(records), cfg.split.seed)


def dataset(cfg, model, tok, samples, root, with_answer=True):
    return DefectDataset(samples, root, tok, cfg.prompt.system, cfg.chat, cfg.vision, model.n_visual, with_answer)


def quiet(_msg):
    pass


# ---------------------------------------------------------------- freeze contract

def test_only_projector_is_trainable_and_frozen_ends_stay_in_eval():
    cfg, model, tok = build()
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == [f"projector.{n}" for n, _ in model.projector.named_parameters()]
    assert assert_trainable_exact(model, "projector.") == trainable
    model.train()
    assert model.projector.training
    assert not any(m.training for m in model.vision.modules())
    assert not any(m.training for m in model.llm.modules())


def test_three_real_steps_change_projector_and_nothing_else(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:12], root)
    vision0, llm0 = tensor_fingerprints(model.vision), tensor_fingerprints(model.llm)
    proj0 = {n: p.detach().clone() for n, p in model.projector.named_parameters()}
    opt = torch.optim.AdamW(model.projector.parameters(), lr=1e-2)
    assert_optimizer_params(opt, model.projector)
    model.train()
    for step in range(3):
        batch = collate([ds[i] for i in range(4 * step, 4 * step + 4)], tok.pad_token_id, "right")
        loss = model.loss(batch)
        assert torch.isfinite(loss)
        loss.backward()
        assert_no_frozen_grads(model.vision, "vision")
        assert_no_frozen_grads(model.llm, "llm")
        assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.projector.parameters())
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert changed_tensors(vision0, tensor_fingerprints(model.vision)) == []
    assert changed_tensors(llm0, tensor_fingerprints(model.llm)) == []
    assert len(vision0) > 10 and len(llm0) > 10  # the audit really covers every tensor of both towers
    for n, p in model.projector.named_parameters():
        assert not torch.equal(p.detach(), proj0[n]), f"projector.{n} did not move"


def test_fingerprint_detects_one_ulp_in_one_tensor():
    _, model, _ = build()
    before = tensor_fingerprints(model.llm)
    w = model.llm.model.layers[0].mlp.down_proj.weight
    with torch.no_grad():
        w[0, 0] = torch.nextafter(w[0, 0], torch.tensor(float("inf")))
    after = tensor_fingerprints(model.llm)
    assert changed_tensors(before, after) == ["model.layers.0.mlp.down_proj.weight"]
    with pytest.raises(AssertionError, match="down_proj"):
        assert_unchanged(before, after, "llm")
    assert fingerprint(None, before) != fingerprint(model.llm)


def test_unfreezing_an_llm_layer_is_caught_before_any_step(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    model.llm.model.layers[0].self_attn.q_proj.weight.requires_grad_(True)
    with pytest.raises(AssertionError, match="outside 'projector.'.*layers.0.self_attn.q_proj"):
        assert_trainable_exact(model, "projector.")
    proj0 = fingerprint(model.projector)
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:8], root)
    with pytest.raises(AssertionError, match="outside 'projector.'"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)
    assert fingerprint(model.projector) == proj0  # no optimizer step was taken


def test_unfreezing_mid_training_stops_at_the_next_step(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    calls = {"n": 0}

    def unfreeze_on_second_forward(module, args, out):
        calls["n"] += 1
        if calls["n"] == 2:
            model.llm.model.norm.weight.requires_grad_(True)

    model.projector.register_forward_hook(unfreeze_on_second_forward)
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:16], root)
    with pytest.raises(AssertionError, match="model.norm.weight"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)


def test_optimizer_may_hold_exactly_the_projector():
    _, model, _ = build()
    stray = torch.optim.AdamW(list(model.projector.parameters()) + [model.llm.model.norm.weight])
    with pytest.raises(AssertionError, match="outside the projector"):
        assert_optimizer_params(stray, model.projector)
    partial = torch.optim.AdamW([next(model.projector.parameters())])
    with pytest.raises(AssertionError, match="does not hold every projector parameter"):
        assert_optimizer_params(partial, model.projector)


def test_in_place_change_of_a_frozen_weight_fails_the_audit(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    w = model.llm.model.norm.weight

    def nudge(module, args):
        with torch.no_grad():
            w.add_(1e-3)

    model.llm.model.register_forward_pre_hook(nudge)
    ds = dataset(cfg, model, tok, samples_for(cfg, records)[:8], root)
    with pytest.raises(AssertionError, match=r"llm weights changed during training.*model\.norm\.weight"):
        train_projector(model, ds, ds, cfg.train, tok.pad_token_id, 0, quiet)


def test_frozen_gradients_are_rejected():
    _, model, _ = build()
    w = model.llm.model.norm.weight
    w.grad = torch.zeros_like(w)
    with pytest.raises(AssertionError, match="accumulated gradients"):
        assert_no_frozen_grads(model.llm, "llm")


# ---------------------------------------------------------------- <image> splice and label alignment

def test_image_tokens_labels_and_attention_mask_align_one_to_one(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    samples = samples_for(cfg, [r for r in records if r["is_anomalous"]][:2])  # caption, classify, 3 MCQs each
    ds = dataset(cfg, model, tok, samples, root)
    items = [ds[i] for i in range(len(samples))]
    assert len({len(it["input_ids"]) for it in items}) > 2  # rows really need padding
    batch = collate(items, tok.pad_token_id, "right")
    ids, labels, am = batch["input_ids"], batch["labels"], batch["attention_mask"]
    n_vis = model.n_visual
    pre = cfg.chat.template.format(system=cfg.prompt.system, question="?").split(cfg.chat.image_placeholder)[0]
    prefix_len = len(tok.encode(pre))
    assert ids.shape == labels.shape == am.shape
    for b, (it, s) in enumerate(zip(items, samples)):
        length, p = len(it["input_ids"]), it["prompt_len"]
        answer_ids = tok.encode(s["answer"] + cfg.chat.answer_suffix)
        img_pos = (ids[b] == IMAGE_TOKEN_ID).nonzero().flatten().tolist()
        assert img_pos == list(range(prefix_len, prefix_len + n_vis))  # one contiguous block after the prefix
        assert p + len(answer_ids) == length
        assert (labels[b, :p] == IGNORE_INDEX).all()  # system, question and every image position
        assert labels[b, p:length].tolist() == answer_ids == ids[b, p:length].tolist()
        assert (labels[b, length:] == IGNORE_INDEX).all()
        assert (am[b, :length] == 1).all() and (am[b, length:] == 0).all()
        assert (ids[b, length:] == tok.pad_token_id).all()

    visual = model.visual_embeds(batch["pixel_values"])
    embeds = model.splice(ids, visual)
    assert embeds.shape == (*ids.shape, model.llm_hidden)
    text = model.llm.get_input_embeddings()(ids.clamp(min=0))
    for b in range(ids.shape[0]):
        img = ids[b] == IMAGE_TOKEN_ID
        assert torch.equal(embeds[b, img], visual[b])  # k-th image slot holds the k-th visual token
        assert torch.equal(embeds[b, ~img], text[b, ~img])


def test_loss_equals_hf_internal_shifted_cross_entropy(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    ds = dataset(cfg, model, tok, samples_for(cfg, records[10:13]), root)
    batch = collate([ds[i] for i in range(len(ds))], tok.pad_token_id, "right")
    ours = model.loss(batch)
    embeds = model.splice(batch["input_ids"], model.visual_embeds(batch["pixel_values"]))
    ref = model.llm(inputs_embeds=embeds, attention_mask=batch["attention_mask"], labels=batch["labels"]).loss
    torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-6)


def test_scores_do_not_depend_on_padding_and_share_the_same_offset(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    samples = samples_for(cfg, [r for r in records if r["is_anomalous"]][:1])
    full = dataset(cfg, model, tok, samples, root, with_answer=True)
    prompt = dataset(cfg, model, tok, samples, root, with_answer=False)
    f_items, p_items = [full[i] for i in range(len(full))], [prompt[i] for i in range(len(prompt))]
    sums, counts = model.answer_nll(collate(f_items, tok.pad_token_id, "right"))
    logp = model.next_token_logprobs(collate(p_items, tok.pad_token_id, "right"))
    hidden = model.hidden_states(collate(f_items, tok.pad_token_id, "right"))
    for b in range(len(samples)):
        s1, c1 = model.answer_nll(collate([f_items[b]], tok.pad_token_id, "right"))
        torch.testing.assert_close(sums[b], s1[0], rtol=1e-5, atol=1e-5)
        assert int(counts[b]) == int(c1[0])
        lp1 = model.next_token_logprobs(collate([p_items[b]], tok.pad_token_id, "right"))
        torch.testing.assert_close(logp[b], lp1[0], rtol=1e-5, atol=1e-5)
        # the prompt-only score of the first answer token equals the teacher-forced one at position prompt_len-1
        first = f_items[b]["input_ids"][f_items[b]["prompt_len"]]
        tf = F.log_softmax(model.llm.get_output_embeddings()(hidden[b, f_items[b]["prompt_len"] - 1]), dim=-1)
        torch.testing.assert_close(logp[b, first], tf[first], rtol=1e-5, atol=1e-5)


def test_splice_rejects_wrong_image_counts_and_shapes():
    _, model, _ = build()
    n = model.n_visual
    ids = torch.tensor([[1, 2] + [IMAGE_TOKEN_ID] * n + [3], [1] + [IMAGE_TOKEN_ID] * (n - 1) + [3, 4, 5]])
    with pytest.raises(ValueError, match="image positions"):
        model.splice(ids, torch.zeros(2, n, model.llm_hidden))
    good = torch.tensor([[1, 2] + [IMAGE_TOKEN_ID] * n + [3]])
    with pytest.raises(ValueError, match="do not match"):
        model.splice(good, torch.zeros(1, n + 1, model.llm_hidden))


def test_zero_override_and_unknown_override():
    _, model, _ = build()
    px = torch.zeros(2, 3, 56, 56)
    z = model.visual_embeds(px, "zero")
    assert z.shape == (2, model.n_visual, model.llm_hidden) and not z.any()
    with pytest.raises(ValueError, match="unknown visual_override"):
        model.visual_embeds(px, "noise")


def test_sequence_longer_than_max_length_raises(toy_records):
    cfg, model, tok = build(chat={"max_length": 40})
    with pytest.raises(ValueError, match="exceeds chat.max_length"):
        encode(tok, cfg.prompt.system, "question", "answer", cfg.chat, model.n_visual)


def test_generation_is_pure_greedy_whatever_the_checkpoint_says(toy_records):
    records, root = toy_records
    cfg, model, tok = build()
    prompt = dataset(cfg, model, tok, samples_for(cfg, records[:2]), root, with_answer=False)
    batch = collate([prompt[i] for i in range(3)], tok.pad_token_id, "left")
    a = model.generate(batch, 10, tok.eos_token_id, tok.pad_token_id)
    model.llm.generation_config.repetition_penalty = 50.0  # what a hub generation_config.json could carry
    b = model.generate(batch, 10, tok.eos_token_id, tok.pad_token_id)
    assert torch.equal(a, b)
    embeds = model.splice(batch["input_ids"], model.visual_embeds(batch["pixel_values"]))
    legacy = model.llm.generate(inputs_embeds=embeds, attention_mask=batch["attention_mask"], max_new_tokens=10,
                                do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    assert not torch.equal(a, legacy)  # without the explicit config the penalty would have leaked in
    with pytest.raises(ValueError, match="left-padded"):
        model.generate(collate([prompt[i] for i in range(3)], tok.pad_token_id, "right"), 4, tok.eos_token_id,
                       tok.pad_token_id)


# ---------------------------------------------------------------- vision tower token layout

def test_vision_tower_splits_cls_registers_patches_and_pools():
    cfg = validate_config(toy_raw())
    vision, patch, regs, _ = build_tiny_vision(cfg)
    vision.eval()
    px = torch.randn(2, 3, 56, 56)
    hidden = vision(pixel_values=px).last_hidden_state  # [2, 1 + 4 + 16, 32]
    tower = VisionTower(vision, patch, regs, keep_cls=True, keep_registers=True, patch_pool=1)
    cls, reg, patches, grid = tower.forward_all(px)
    assert grid == (4, 4) and regs == 4
    assert torch.equal(cls, hidden[:, 0]) and torch.equal(reg, hidden[:, 1:5]) and torch.equal(patches, hidden[:, 5:])
    assert tower(px).shape == (2, 21, 32)
    pooled = VisionTower(vision, patch, regs, False, False, patch_pool=2)(px)
    assert pooled.shape == (2, 4, 32)
    torch.testing.assert_close(pooled[:, 0], patches[:, [0, 1, 4, 5]].mean(dim=1))  # top-left 2x2 block


@pytest.mark.parametrize("args,expected", [((224, 14, 4, False, False, 1), 256), ((224, 14, 4, True, True, 1), 261),
                                           ((224, 14, 4, False, False, 2), 64), ((518, 14, 4, False, False, 1), 1369)])
def test_num_visual_tokens(args, expected):
    assert num_visual_tokens(*args) == expected


def test_num_visual_tokens_rejects_uneven_grids():
    with pytest.raises(ValueError, match="divide evenly"):
        num_visual_tokens(225, 14, 0, False, False, 1)
    with pytest.raises(ValueError, match="divide evenly"):
        num_visual_tokens(518, 14, 0, False, False, 2)  # 37 is odd: patch_pool cannot fold it (pixel shuffle pads)
