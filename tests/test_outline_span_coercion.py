"""Tests for OutlineItem.span auto-coercion.

Critic finding #10: extract LLM drift can return a 3-item span like
[start, end, length]. Previously this failed validation hard, even after
the repair branch in run_loop. Now we coerce defensively.
"""
from __future__ import annotations

from customgpt_indexer.models import OutlineItem


def test_two_item_span_passes_through() -> None:
    item = OutlineItem(level=1, heading="x", span=[10, 20])
    assert item.span == [10, 20]


def test_three_item_span_truncated_to_first_two() -> None:
    """LLM drift: returns [start, end, length] — keep first two."""
    item = OutlineItem(level=1, heading="x", span=[10, 20, 10])
    assert item.span == [10, 20]


def test_four_item_span_truncated_to_first_two() -> None:
    item = OutlineItem(level=1, heading="x", span=[10, 20, 30, 40])
    assert item.span == [10, 20]


def test_single_item_span_becomes_none() -> None:
    item = OutlineItem(level=1, heading="x", span=[10])
    assert item.span is None


def test_empty_span_becomes_none() -> None:
    item = OutlineItem(level=1, heading="x", span=[])
    assert item.span is None


def test_null_span_stays_none() -> None:
    item = OutlineItem(level=1, heading="x", span=None)
    assert item.span is None


def test_no_span_field_stays_none() -> None:
    item = OutlineItem(level=1, heading="x")
    assert item.span is None
