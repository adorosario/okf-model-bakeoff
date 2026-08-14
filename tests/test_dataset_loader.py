"""Tests for bench dataset loading."""
from __future__ import annotations

from pathlib import Path

import pytest

from customgpt_indexer.bench.dataset import GoldSpec, load_dataset

DATASET_ROOT = Path("/app/bench/dataset")


@pytest.mark.skipif(not DATASET_ROOT.exists(), reason="dataset not seeded")
def test_dataset_root_loads() -> None:
    items = load_dataset(DATASET_ROOT)
    assert len(items) >= 1
    for item in items:
        assert item.payload.full_text  # non-empty
        assert item.doc_id == item.payload.document_id or item.doc_id  # at least set


@pytest.mark.skipif(not DATASET_ROOT.exists(), reason="dataset not seeded")
def test_every_item_has_gold_spec() -> None:
    items = load_dataset(DATASET_ROOT)
    for item in items:
        assert isinstance(item.gold, GoldSpec)
        assert item.gold.doc_id


@pytest.mark.skipif(not DATASET_ROOT.exists(), reason="dataset not seeded")
def test_every_item_has_must_cover_points() -> None:
    """A dataset item without must-cover-points contributes nothing to coverage scoring,
    so we require at least 1 per item to keep the suite signal-rich."""
    items = load_dataset(DATASET_ROOT)
    weak = [i.doc_id for i in items if not i.gold.must_cover_points]
    assert not weak, f"items missing must_cover_points: {weak}"


@pytest.mark.skipif(not DATASET_ROOT.exists(), reason="dataset not seeded")
def test_every_item_has_anti_hallucination_check() -> None:
    """must_not_contain assertions prevent silent quality drift."""
    items = load_dataset(DATASET_ROOT)
    weak = [i.doc_id for i in items if not i.gold.must_not_contain]
    # Soft requirement — warn if any item lacks anti-hallucination checks.
    # Currently a hard assert to keep the bar high.
    assert not weak, f"items missing must_not_contain (anti-hallucination): {weak}"
