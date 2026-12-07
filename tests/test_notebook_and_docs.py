"""The Colab notebook is valid nbformat v4 and only references files that exist; docs keep the writing rules."""
from __future__ import annotations

import ast
import re

import nbformat
import pytest

from conftest import REPO

NB = REPO / "colab" / "run_colab_gpu.ipynb"


def code_cells():
    nb = nbformat.read(NB, as_version=4)
    return nb, [c.source for c in nb.cells if c.cell_type == "code"]


def test_notebook_is_valid_nbformat_v4_with_parseable_code():
    nb, codes = code_cells()
    nbformat.validate(nb)
    assert nb.nbformat == 4 and nb.metadata["accelerator"] == "GPU"
    for src in codes:
        ast.parse(src)  # no shell magics: every cell is plain Python


def test_notebook_references_existing_configs_and_scripts():
    _, codes = code_cells()
    text = "\n".join(codes)
    paths = set(re.findall(r"'((?:configs|colab)/[\w/.-]+\.(?:yaml|py))'", text))
    assert paths, "no file references found"
    for rel in paths:
        assert (REPO / rel).exists(), rel


def test_notebook_runs_the_brief_order_and_picks_precision_by_capability():
    _, codes = code_cells()
    text = "\n".join(codes)
    order = ["baseline_dinov2_linear_probe", "stitch_dinov2_mlp_qwen", "stitch_dinov2_linear_ablation",
             "sanity_permuted_captions"]
    run_cell = next(c for c in codes if c.startswith("SESSION ="))
    positions = [run_cell.index(name) for name in order]
    assert positions == sorted(positions)
    assert "USE_BF16 = props.major >= 8" in text and "configs/overlays/bf16.yaml" in text
    assert "configs/overlays/quick_subset.yaml" in text and "'--toy'" in text


def test_notebook_has_the_wave6_switch_and_preflight():
    _, codes = code_cells()
    text = "\n".join(codes)
    assert "RUN_WAVE6 = False" in text
    preflight = next(c for c in codes if c.startswith("PREFLIGHT = []"))
    for name in ("unseen_dinov2_resampler_hires518_2stage.yaml", "unseen_dinov2_resampler_hires518_2stage_lora.yaml"):
        assert f"configs/{name}" in preflight
    assert "configs/overlays/seed1.yaml" in text and "configs/overlays/seed2.yaml" in text
    assert "src.engine.unseen_eval" in text and "aggregate" in text


def test_notebook_has_the_wave6_5_switch_and_preflight():
    _, codes = code_cells()
    text = "\n".join(codes)
    assert "RUN_WAVE6_5 = False" in text
    preflight = next(c for c in codes if c.startswith("PREFLIGHT = []"))
    run_cell = next(c for c in codes if c.startswith("SESSION ="))
    for name in ("unseen_logical_dinov2_resampler_hires518_2stage_lora.yaml",
                 "fewshot3_dinov2_resampler_hires518_2stage_lora.yaml"):
        assert f"configs/{name}" in preflight and f"configs/{name}" in run_cell
    assert "*HELD_OUT_CONFIGS" in run_cell  # the seed 1 / 2 sessions repeat Wave 6.5 too
    assert "rep['calibration']" in text and "rep['fewshot']" in text


def test_notebook_has_the_wave7_switch_outside_the_toy_preflight():
    _, codes = code_cells()
    text = "\n".join(codes)
    assert "RUN_WAVE7 = False" in text
    preflight = next(c for c in codes if c.startswith("PREFLIGHT = []"))
    run_cell = next(c for c in codes if c.startswith("SESSION ="))
    assert "configs/baseline_native_vlm_lora.yaml" in run_cell
    assert "baseline_native_vlm_lora" not in preflight  # native_vlm has no tiny backend
    assert "assert PREFLIGHT or RUN_WAVE7" in preflight and "if PREFLIGHT:" in preflight


CN = r"[\u4e00-\u9fff]"


DOCS = ["docs/literature_review.md", "docs/research_brief.md", "docs/wave3_results_analysis.md",
        "docs/wave6_unseen_protocol.md", "docs/tsmc_vlm_debate_report.md", "docs/executive_summary_tsmc.md", "README.md"]


@pytest.mark.parametrize("doc", DOCS)
def test_docs_have_no_space_between_chinese_and_latin(doc):
    """Prose only: code fences are skipped, and headings keep the "5.1 標題" numbering style."""
    offenders, in_code = [], False
    for ln in (REPO / doc).read_text(encoding="utf-8").splitlines():
        if ln.startswith("```"):
            in_code = not in_code
            continue
        if in_code or ln.startswith("#"):
            continue
        if re.search(rf"{CN} +[A-Za-z0-9`]|[A-Za-z0-9`] +{CN}", ln):
            offenders.append(ln)
    assert offenders == []


@pytest.mark.parametrize("doc", DOCS)
def test_docs_avoid_the_banned_vocabulary(doc):
    text = (REPO / doc).read_text(encoding="utf-8").lower()
    banned = ["delve", "leverage", "pivotal", "crucial", "seamless", "paradigm shift", "moreover", "furthermore",
              "cutting-edge", "groundbreaking", "holistic", "值得注意的是", "至關重要", "無縫"]
    assert [w for w in banned if w in text] == []
