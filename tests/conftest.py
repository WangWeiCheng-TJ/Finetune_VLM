"""Shared fixtures: the synthetic MMAD fixture and tiny-random configs built from the real config files.

Every tiny config is a real ``configs/*.yaml`` merged with ``configs/overlays/toy_tiny.yaml`` (the same
overlay ``colab_runner.py --toy`` uses), so the tests exercise the production schema and code path.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # conda MKL + torch OpenMP on Windows

from src.config import apply_overlay, read_yaml, validate_config  # noqa: E402
from src.data.toy_mmad import make_toy_mmad, toy_fetcher  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
TOY_OVERLAY = CONFIGS / "overlays" / "toy_tiny.yaml"
MAIN = "stitch_dinov2_mlp_qwen.yaml"


def raw_config(name: str = MAIN) -> dict:
    return read_yaml(CONFIGS / name)


def toy_raw(name: str = MAIN) -> dict:
    """A real config + the toy overlay (fresh deep copy on every call)."""
    merged, _ = apply_overlay(raw_config(name), read_yaml(TOY_OVERLAY), "toy_tiny")
    return merged


@pytest.fixture(scope="session")
def toy(tmp_path_factory) -> dict:
    return make_toy_mmad(tmp_path_factory.mktemp("toy_mmad"))


@pytest.fixture
def tiny_raw(toy) -> dict:
    return toy_raw()


@pytest.fixture
def tiny_cfg(tiny_raw):
    return validate_config(tiny_raw)


@pytest.fixture
def fetch(toy):
    return toy_fetcher(toy)


@pytest.fixture(scope="session")
def toy_records(toy, tmp_path_factory):
    """(records, data_dir) of the toy fixture prepared once through the real downloader."""
    from src.data.download_mmad import dataset_dir, prepare_dataset

    cfg = validate_config(toy_raw())
    data_dir = tmp_path_factory.mktemp("toy_data")
    records, _ = prepare_dataset(cfg, data_dir, toy_fetcher(toy))
    return records, dataset_dir(cfg, data_dir)
