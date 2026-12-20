"""Strict config schema, cross-field checks and overlays."""
from __future__ import annotations

import copy

import pytest
import yaml

from conftest import CONFIGS, MAIN as MAIN_NAME, REPO, TOY_OVERLAY, raw_config, toy_raw
from src.config import (ConfigError, apply_overlay, config_sha256, data_signature, load_config,
                        load_config_with_overlays, read_yaml, validate_config)
from src.data.toy_mmad import make_toy_mmad

ALL_CONFIGS = sorted(p.name for p in CONFIGS.glob("*.yaml"))
OVERLAYS = sorted(p.name for p in (CONFIGS / "overlays").glob("*.yaml"))


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_every_committed_config_validates(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.run.name == name[:-5]  # file name == run name, so session folders map back to configs


def test_expected_config_set_exists():
    assert {"stitch_dinov2_mlp_qwen.yaml", "stitch_dinov2_linear_ablation.yaml", "sanity_permuted_captions.yaml",
            "baseline_dinov2_linear_probe.yaml", "baseline_native_vlm_zero.yaml",
            "stitch_dinov2_pixelshuffle_hires.yaml", "stitch_dinov2_mlp_normgate.yaml",
            "stitch_dinov2_resampler.yaml", "stitch_dual_siglip_dinov2_concat.yaml", "stitch_dual_eagle_style_seq.yaml",
            "stitch_dinov2_resampler_2stage.yaml", "stitch_dinov2_resampler_hires518_2stage.yaml",
            "stitch_dual_siglip_dinov2_resampler_2stage.yaml", "stitch_dinov2_resampler_lora.yaml",
            "stitch_dinov2_resampler_2stage_lora.yaml", "unseen_dinov2_resampler_hires518_2stage.yaml",
            "unseen_dinov2_resampler_hires518_2stage_lora.yaml",
            "unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml",
            "fewshot3_dinov2_resampler_hires518_2stage_lora.yaml", "baseline_native_vlm_lora.yaml"} <= set(ALL_CONFIGS)
    assert {"toy_tiny.yaml", "quick_subset.yaml", "bf16.yaml", "toy_unseen.yaml", "toy_unseen_explicit.yaml",
            "seed1.yaml", "seed2.yaml"} <= set(OVERLAYS)


def test_ablation_and_sanity_differ_from_main_only_where_intended():
    main = raw_config()
    for name, allowed in [("stitch_dinov2_linear_ablation.yaml", {"run.name", "projector.kind", "projector.hidden_dim",
                                                                  "projector.activation"}),
                          ("sanity_permuted_captions.yaml", {"run.name", "run.sanity"}),
                          ("stitch_dinov2_mlp_normgate.yaml", {"run.name", "projector.output_norm"}),
                          ("stitch_dinov2_pixelshuffle_hires.yaml", {"run.name", "vision.image_size", "projector.kind",
                                                                     "projector.merge_factor"})]:
        other = raw_config(name)
        diff = {f"{s}.{k}" for s in main for k in main[s] if main[s][k] != other[s][k]}
        assert diff == allowed, name


@pytest.mark.parametrize("name", [n for n in ALL_CONFIGS if "native" not in n])
def test_toy_overlay_applies_to_every_trainable_or_probe_config(name):
    cfg = validate_config(toy_raw(name))
    assert cfg.run.backend == "tiny_random" and cfg.run.name.endswith("__toy_tiny")


def test_toy_overlay_rejects_native_vlm():
    with pytest.raises(ConfigError, match="tiny_random is not available for native_vlm"):
        validate_config(toy_raw("baseline_native_vlm_zero.yaml"))


def test_toy_overlay_pins_the_fixture_annotation_hash(tmp_path):
    toy = make_toy_mmad(tmp_path)
    assert read_yaml(TOY_OVERLAY)["data"]["annotation_sha256"] == toy["annotation_sha256"]
    assert b"\r" not in toy["annotation"].read_bytes()  # LF bytes on Windows too, so the pin holds on Colab


@pytest.mark.parametrize("overlay", ["quick_subset.yaml", "bf16.yaml", "seed1.yaml", "seed2.yaml"])
@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_real_overlays_apply_to_every_config(overlay, name):
    cfg, records = load_config_with_overlays(CONFIGS / name, [CONFIGS / "overlays" / overlay])
    assert cfg.run.name == f"{name[:-5]}__{overlay[:-5]}"
    assert records[0]["sha256"] and records[0]["path"].endswith(overlay)


def test_bf16_overlay_skips_sections_the_base_lacks():
    _, (rec,) = load_config_with_overlays(CONFIGS / "baseline_dinov2_linear_probe.yaml",
                                          [CONFIGS / "overlays" / "bf16.yaml"])
    assert sorted(rec["skipped_sections"]) == ["llm", "native_vlm", "train", "vision_semantic"]
    assert rec["applied"] == {"vision": {"dtype": "bfloat16"}}


@pytest.mark.parametrize("section,field", [("run", "seed"), ("data", "categories"), ("split", "ratios"),
                                           ("vision", "image_size"), ("projector", "merge_factor"), ("llm", "dtype"),
                                           ("train", "lr"), ("eval", "keywords"), ("diagnostics", "thresholds"),
                                           ("probe", "lambdas"), ("chat", "max_length")])
def test_missing_field_raises(section, field):
    raw = raw_config()
    del raw[section][field]
    with pytest.raises(ConfigError, match=f"missing required field.*{field}"):
        validate_config(raw)


def test_missing_section_and_unknown_fields_raise():
    raw = raw_config()
    del raw["probe"]
    with pytest.raises(ConfigError, match="missing section"):
        validate_config(raw)
    raw = raw_config()
    raw["train"]["learning_rate"] = 1e-3
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config(raw)
    raw = raw_config()
    raw["native_vlm"] = raw_config("baseline_native_vlm_zero.yaml")["native_vlm"]
    with pytest.raises(ConfigError, match="not allowed"):
        validate_config(raw)


@pytest.mark.parametrize("path,value", [(("train", "lr"), "fast"), (("train", "epochs"), True),
                                        (("train", "epochs"), 2.5), (("vision", "keep_cls"), 0),
                                        (("projector", "kind"), "qformer"), (("split", "seed"), None),
                                        (("data", "tasks"), ["caption", "vqa"]), (("data", "categories"), "bottle")])
def test_wrong_types_and_enums_raise(path, value):
    raw = raw_config()
    raw[path[0]][path[1]] = value
    with pytest.raises(ConfigError):
        validate_config(raw)


def test_duplicate_list_items_raise_except_numeric_vectors():
    raw = raw_config()
    raw["data"]["categories"] = ["bottle", "bottle"]
    with pytest.raises(ConfigError, match="duplicate"):
        validate_config(raw)
    raw = raw_config()
    raw["vision"]["image_mean"] = [0.5, 0.5, 0.5]  # SigLIP-style normalisation has equal channels
    raw["vision"]["image_std"] = [0.5, 0.5, 0.5]
    assert validate_config(raw).vision.image_std == [0.5, 0.5, 0.5]


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["train"].update(precision="bf16"), "does not match llm.dtype"),
    (lambda r: r["projector"].update(hidden_dim=None), "needs hidden_dim"),
    (lambda r: r["projector"].update(kind="linear"), "linear needs hidden_dim=null"),
    (lambda r: r["projector"].update(merge_factor=2), "merge_factor must be null"),
    (lambda r: r["projector"].update(kind="pixel_shuffle_mlp"), "merge_factor >= 2"),
    (lambda r: (r["projector"].update(kind="pixel_shuffle_mlp", merge_factor=2), r["vision"].update(keep_cls=True)),
     "folds the patch grid only"),
    (lambda r: r["chat"].update(template="{system}{question}"), "image_placeholder exactly once"),
    (lambda r: r["chat"].update(template="<image>{question}"), r"\{system\}"),
    (lambda r: r["split"].update(ratios={"train": 0.7, "val": 0.2, "test": 0.2}), "sum to 1"),
    (lambda r: r["data"].update(max_images_per_label=2), ">= 3"),
    (lambda r: r["data"].update(caption_file=None), "caption_file is required"),
    (lambda r: r["data"].update(tasks=["mcq"], mcq_types=[]), "mcq_types must be non-empty"),
    (lambda r: r["run"].update(deviated_from="configs/x.yaml"), "must have 'deviated'"),
    (lambda r: r.update(tiny={}), r"sections \['tiny'\] are not allowed"),
    (lambda r: r["run"].update(backend="tiny_random"), "section 'tiny' must be present exactly"),
    (lambda r: r["prompt"].update(classify_question="Which defect?"), r"\{options\}"),
    (lambda r: r["diagnostics"]["thresholds"].update(norm_ratio_low=20.0), "norm_ratio_low < norm_ratio_high"),
    (lambda r: r["probe"].update(lambdas=[0.0, 1.0]), "positive"),
])
def test_cross_field_checks(mutate, match):
    raw = raw_config()
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        validate_config(raw)


def test_optional_llm_lora_is_absent_from_every_pre_wave5_config():
    for name in ALL_CONFIGS:
        raw = raw_config(name)
        if "llm" in raw:
            # Wave 13-15 configs repeat an older name with a _vl3b suffix (VL-3B decoder), so the suffix is dropped first
            assert ("lora" in raw["llm"]) == name.removesuffix(".yaml").removesuffix("_vl3b").endswith("_lora"), name


# Wave 6 (2) and Wave 6.5 (explicit logical-unseen, 3-shot onboarding): the only configs with a held-out split
HOLDOUT_CONFIGS = ["fewshot3_dinov2_resampler_hires518_2stage_lora.yaml", "unseen_dinov2_resampler_hires518_2stage.yaml",
                   "unseen_dinov2_resampler_hires518_2stage_lora.yaml",
                   "unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml",
                   # Wave 14: the same four hold-out runs on the VL-3B decoder
                   "fewshot3_dinov2_resampler_hires518_2stage_lora_vl3b.yaml",
                   "unseen_dinov2_resampler_hires518_2stage_vl3b.yaml",
                   "unseen_dinov2_resampler_hires518_2stage_lora_vl3b.yaml",
                   "unseen_logical_dinov2_resampler_hires518_2stage_lora_vl3b.yaml"]


def test_holdout_defects_only_in_the_wave6_configs():
    # 21 up to Wave 7 (+ baseline_native_vlm_lora), 12 more in Waves 13-14, 1 in Wave 15 (two-stage MLP)
    assert set(HOLDOUT_CONFIGS) <= set(ALL_CONFIGS) and len(ALL_CONFIGS) == 34
    for name in ALL_CONFIGS:  # the 17 other configs have no such field, so their config hashes are unchanged
        raw = raw_config(name)
        assert ("holdout_defects" in raw["split"]) == (name in HOLDOUT_CONFIGS), name
        assert ("unseen_eval" in raw) == (name in HOLDOUT_CONFIGS), name


@pytest.mark.parametrize("name", HOLDOUT_CONFIGS)
def test_wave6_configs_take_their_toy_unseen_overlay(name):
    from colab.colab_runner import overlays_for

    toy = TOY_OVERLAY.relative_to(REPO).as_posix()
    overlays = overlays_for(REPO, f"configs/{name}", [toy], toy=True)
    cfg, records = load_config_with_overlays(CONFIGS / name, [REPO / o for o in overlays])
    h = cfg.split.holdout_defects
    tag = overlays[-1].rsplit("/", 1)[1][:-5]
    assert cfg.run.backend == "tiny_random" and cfg.run.name == f"{name[:-5]}__toy_tiny__{tag}"
    assert h.logical_labels == ["widget/hole"]
    if h.mode == "explicit":  # the fixture has no cable / capsule / pill / transistor labels
        assert tag == "toy_unseen_explicit" and h.explicit == ["widget/hole"] and h.min_defects_in_category is None
        with pytest.raises(ConfigError, match="min_defects_in_category null"):
            load_config_with_overlays(CONFIGS / name, [TOY_OVERLAY, CONFIGS / "overlays" / "toy_unseen.yaml"])
    else:
        assert tag == "toy_unseen" and h.mode == "one_per_category" and h.min_defects_in_category == 2
        assert records[1]["applied"]["split"] == {"holdout_defects": {"min_defects_in_category": 2,
                                                                      "logical_labels": ["widget/hole"]}}


def test_toy_unseen_overlay_cannot_apply_to_a_config_without_holdout():
    with pytest.raises(ConfigError, match="unknown field split.holdout_defects"):
        load_config_with_overlays(CONFIGS / MAIN_NAME, [CONFIGS / "overlays" / "toy_unseen.yaml"])


def test_seed_overlays_only_change_run_seed():
    for s in (1, 2):
        cfg, (rec,) = load_config_with_overlays(CONFIGS / HOLDOUT_CONFIGS[0], [CONFIGS / "overlays" / f"seed{s}.yaml"])
        assert rec["applied"] == {"run": {"seed": s}} and cfg.run.name.endswith(f"__seed{s}")
        base = load_config(CONFIGS / HOLDOUT_CONFIGS[0]).to_dict()
        merged = cfg.to_dict()
        for d in (base, merged):
            d["run"].pop("seed"), d["run"].pop("name")
        assert merged == base  # split.seed and the held-out block stay locked across the 3 seeds


def test_colab_runner_adds_toy_unseen_only_to_holdout_configs():
    from colab.colab_runner import TOY_UNSEEN_EXPLICIT_OVERLAY, TOY_UNSEEN_OVERLAY, overlays_for

    base = ["configs/overlays/toy_tiny.yaml"]
    assert overlays_for(REPO, f"configs/{HOLDOUT_CONFIGS[0]}", base, toy=True) == base + [TOY_UNSEEN_OVERLAY]
    logical = "configs/unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml"
    assert overlays_for(REPO, logical, base, toy=True) == base + [TOY_UNSEEN_EXPLICIT_OVERLAY]
    assert overlays_for(REPO, f"configs/{MAIN_NAME}", base, toy=True) == base
    assert overlays_for(REPO, f"configs/{HOLDOUT_CONFIGS[0]}", base, toy=False) == base


def test_native_vlm_lora_only_in_the_wave7_config():
    """Wave 7: the optional native_vlm.lora field (and with it the train section) appears in exactly one config."""
    natives = [n for n in ALL_CONFIGS if raw_config(n)["run"]["kind"] == "native_vlm"]
    assert natives == ["baseline_native_vlm_lora.yaml", "baseline_native_vlm_zero.yaml"]
    for name in natives:
        raw = raw_config(name)
        assert ("lora" in raw["native_vlm"]) == ("train" in raw) == (name == "baseline_native_vlm_lora.yaml"), name


def test_llm_lora_must_be_complete_when_present():
    raw = raw_config("stitch_dinov2_resampler_lora.yaml")
    del raw["llm"]["lora"]["alpha"]
    with pytest.raises(ConfigError, match=r"llm.lora: missing required field.*alpha"):
        validate_config(raw)
    raw = raw_config()
    raw["llm"]["lora"] = {"rank": 8}
    with pytest.raises(ConfigError, match="missing required field"):
        validate_config(raw)


def test_4bit_llm_requires_hf_backend():
    raw = toy_raw()
    raw["llm"]["load_in_4bit"] = True
    with pytest.raises(ConfigError, match="load_in_4bit is only available with run.backend=hf"):
        validate_config(raw)


def test_sanity_run_requires_stitch_kind():
    raw = raw_config("baseline_dinov2_linear_probe.yaml")
    raw["run"]["sanity"] = "permuted_captions"
    with pytest.raises(ConfigError, match="requires run.kind=stitch"):
        validate_config(raw)


def test_overlay_cannot_add_fields_or_rename_runs():
    with pytest.raises(ConfigError, match="unknown field train.learning_rate"):
        apply_overlay(raw_config(), {"train": {"learning_rate": 1.0}}, "bad")
    with pytest.raises(ConfigError, match="run.name cannot be overlaid"):
        apply_overlay(raw_config(), {"run": {"name": "other"}}, "bad")
    with pytest.raises(ConfigError, match="must be a mapping"):
        apply_overlay(raw_config(), {"train": 3}, "bad")


def test_overlay_merges_nested_sections_and_leaves_base_untouched():
    base = raw_config()
    before = copy.deepcopy(base)
    merged, rec = apply_overlay(base, {"diagnostics": {"thresholds": {"collapse_cosine": 0.5}}}, "loose")
    assert base == before
    assert merged["diagnostics"]["thresholds"]["collapse_cosine"] == 0.5
    assert merged["diagnostics"]["thresholds"]["norm_ratio_high"] == before["diagnostics"]["thresholds"]["norm_ratio_high"]
    assert merged["run"]["name"] == "stitch_dinov2_mlp_qwen__loose" and rec["skipped_sections"] == []


def test_overlay_file_record_has_sha256(tmp_path):
    ov = tmp_path / "short.yaml"
    ov.write_text(yaml.safe_dump({"train": {"epochs": 1}}), encoding="utf-8")
    cfg, (rec,) = load_config_with_overlays(CONFIGS / "stitch_dinov2_mlp_qwen.yaml", [ov])
    assert cfg.train.epochs == 1 and cfg.run.name.endswith("__short")
    assert len(rec["sha256"]) == 64 and rec["applied"] == {"train": {"epochs": 1}}


def test_config_hash_and_data_signature():
    a = validate_config(raw_config())
    shuffled = {k: dict(reversed(list(v.items()))) if isinstance(v, dict) else v
                for k, v in reversed(list(raw_config().items()))}
    assert config_sha256(a) == config_sha256(validate_config(shuffled))  # key order does not matter
    raw = raw_config()
    raw["train"]["lr"] = 1e-4
    b = validate_config(raw)
    assert config_sha256(a) != config_sha256(b)
    assert data_signature(a) == data_signature(b)  # training knobs do not touch the data cache key
    raw["data"]["categories"] = ["bottle"]
    assert data_signature(validate_config(raw)) != data_signature(a)


def test_cfg_is_read_only_and_strict():
    cfg = validate_config(raw_config())
    with pytest.raises(AttributeError, match="read-only"):
        cfg.train.lr = 1.0
    with pytest.raises(AttributeError, match="no field"):
        _ = cfg.train.momentum
    d = cfg.to_dict()
    d["train"]["lr"] = 123.0
    assert cfg.train.lr != 123.0  # to_dict returns a copy
