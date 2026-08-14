"""Property-based tests on the schema using Hypothesis.

These guard against silent contract regressions: round-trip JSON
serialization must always succeed, and the schema must reject obviously
malformed inputs.
"""
from __future__ import annotations

from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from customgpt_indexer.models import (
    DocumentMetadata,
    OutlineItem,
)

# Strategy: a minimally-valid metadata dict.
_min_kwargs = dict(
    document_id="01HXTEST00000000000000",
    project_id=1,
    page_id=1,
    pipeline_version="test",
    source_type="pdf",
    source_uri="s3://x/y",
    source_mimetype="application/pdf",
    source_bytes=10,
    file_sha256="0" * 64,
    extraction_tool="t",
    original_format="application/pdf",
    ingest_timestamp=datetime.now(tz=UTC),
    title="t",
    abstract="ab",
    summary_short="ss",
    summary_long="sl",
    document_type="report",
    domain="general",
)


@given(st.text(min_size=1, max_size=200))
def test_title_round_trips(title: str) -> None:
    m = DocumentMetadata(**{**_min_kwargs, "title": title})
    j = m.model_dump_json()
    m2 = DocumentMetadata.model_validate_json(j)
    assert m2.title == title


@given(st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=8))
def test_topics_within_max_length(topics: list[str]) -> None:
    m = DocumentMetadata(**{**_min_kwargs, "topics": topics})
    assert m.topics == topics


@given(st.lists(st.text(min_size=1, max_size=20), min_size=9, max_size=15))
def test_topics_over_max_rejected(topics: list[str]) -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DocumentMetadata(**{**_min_kwargs, "topics": topics})


@given(
    st.lists(
        st.fixed_dictionaries({
            "type": st.sampled_from(["person", "org", "product", "location"]),
            "name": st.text(min_size=1, max_size=80),
            "mentions": st.integers(min_value=1, max_value=500),
        }),
        min_size=0, max_size=20,
    )
)
@settings(max_examples=25)
def test_entities_round_trip(entities: list[dict]) -> None:
    m = DocumentMetadata(**{**_min_kwargs, "entities": entities})
    j = m.model_dump_json()
    m2 = DocumentMetadata.model_validate_json(j)
    assert len(m2.entities) == len(entities)


@given(
    level=st.integers(min_value=1, max_value=6),
    heading=st.text(min_size=1, max_size=100),
)
def test_outline_item_levels(level: int, heading: str) -> None:
    item = OutlineItem(level=level, heading=heading)
    assert item.level == level
    assert item.heading == heading


@given(
    st.integers().filter(lambda x: x < 1 or x > 6),
)
def test_outline_item_rejects_invalid_levels(bad_level: int) -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        OutlineItem(level=bad_level, heading="x")
