"""Metadata-contract tests added by the /optimize-artefacts council pass.

The Critic agent observed: "437 tests pass while the artefact has six
visible defects per file — testing the implementation, not the contract."

These tests assert the SHAPE the schema is supposed to guarantee, not how
any single function happens to be wired today. They lock down the council's
P0 fixes so a future refactor can't silently regress them.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from customgpt_indexer.models import DocumentMetadata, GenerateResult

# ---- Removed fields: must not exist on DocumentMetadata -------------------


@pytest.mark.parametrize("field_name", [
    # These were removed by the council pass — they were guaranteed wrong in
    # YAML frontmatter because metadata is built BEFORE init.md exists. They
    # live on GenerateResult.init_md_token_count and GenerationStats.cost_usd
    # respectively, where they're populated AT THE RIGHT TIME.
    "init_md_token_count",
    "cost_to_generate_usd",
    # recommended_tools was a category-error magnet (LLM listed the document's
    # PRODUCTS as "tools"). Replaced with derived bools that mirror has_*.
    "recommended_tools",
    # Output Pass 1 — acid-test removals (always null/empty/duplicate in
    # 5/5 sample artefacts):
    "subtitle",       # always null in samples
    "sentiment",      # null in 4/5; only meaningful for support_ticket / news
    "boost_terms",    # always a literal subset of keywords[:8]
    "tags",           # always a subset of topics + keywords
    "key_sections",   # always a subset of outline[].heading
    # Graph fields with no populating pipeline today (always empty):
    "parent_document_id",
    "sibling_document_ids",
    "related_document_ids",
    "cited_by_documents",
    "entity_links",
])
def test_field_removed_from_document_metadata(field_name: str) -> None:
    """Council Fix #2/#4: these fields must NOT be on DocumentMetadata.

    extra='forbid' on the model means accepting them would have failed
    validation, but the test asserts the field name is also not in the
    declared schema (so a careless re-add doesn't slip past).
    """
    assert field_name not in DocumentMetadata.model_fields, (
        f"{field_name!r} should have been removed by the council pass — "
        f"it was guaranteed-wrong-by-construction in YAML frontmatter."
    )


# ---- New derived bool fields must exist -----------------------------------


@pytest.mark.parametrize("field_name", [
    "requires_math_tool",
    "requires_code_exec",
    "requires_table_extraction",
])
def test_derived_tool_bool_present(field_name: str) -> None:
    """Council Fix #4: replace recommended_tools with these derived bools."""
    assert field_name in DocumentMetadata.model_fields
    field = DocumentMetadata.model_fields[field_name]
    assert field.annotation is bool


def test_authors_capped_at_10() -> None:
    """Council Fix #3: 200-author papers no longer splat their entire list
    into YAML. Cap is 10 primary authors; total is on authors_count."""
    field = DocumentMetadata.model_fields["authors"]
    # Pydantic stores list-length constraints in `metadata` (post-2.0).
    metas = field.metadata or []
    max_lengths = [m.max_length for m in metas if hasattr(m, "max_length")]
    assert 10 in max_lengths, (
        f"authors field should have max_length=10; got metadata: {metas!r}"
    )


def test_authors_count_field_exists() -> None:
    """Council Fix #3: authors_count surfaces the original total when authors
    is capped at 10."""
    assert "authors_count" in DocumentMetadata.model_fields


# ---- The actual contract: 200 authors → cap at 10 + count ---------------


def test_authors_overflow_rejected_by_pydantic() -> None:
    """If a future refactor accidentally wires 200 names into authors,
    Pydantic must reject — not silently truncate, not silently accept."""
    payload = _minimal_metadata_payload()
    payload["authors"] = [f"Author {i}" for i in range(200)]
    payload["authors_count"] = 200
    # Stage 0: B017 — pinned to ValidationError. Bare Exception would have gone
    # green even if `_minimal_metadata_payload()` itself started raising.
    with pytest.raises(ValidationError):
        DocumentMetadata.model_validate(payload)


def test_authors_count_independent_of_authors_length() -> None:
    """authors_count is the ORIGINAL total, not len(authors)."""
    payload = _minimal_metadata_payload()
    payload["authors"] = [f"Author {i}" for i in range(10)]
    payload["authors_count"] = 187
    md = DocumentMetadata.model_validate(payload)
    assert len(md.authors) == 10
    assert md.authors_count == 187


# ---- StringConstraints cap respected on every cap field -----------------


@pytest.mark.parametrize("field_name,cap", [
    ("abstract", 280),
    ("summary_short", 600),
    ("summary_long", 2000),
])
def test_string_field_caps_enforced(field_name: str, cap: int) -> None:
    """If the LLM ignores the soft budget AND _smart_truncate is bypassed,
    Pydantic must still reject overflows. Defense-in-depth."""
    payload = _minimal_metadata_payload()
    payload[field_name] = "x" * (cap + 1)
    # Stage 0: B017 — pinned to ValidationError. Critically, a bare Exception
    # here would also pass on a KeyError from a typo'd `field_name` param,
    # making the whole parametrised cap check vacuous.
    with pytest.raises(ValidationError):
        DocumentMetadata.model_validate(payload)


# ---- GenerateResult still carries the moved fields ----------------------


def test_generate_result_has_init_md_token_count() -> None:
    """The token count moved from metadata → GenerateResult, where it's
    actually known (after compose runs)."""
    assert "init_md_token_count" in GenerateResult.model_fields


def test_generation_stats_has_cost() -> None:
    """The cost moved from metadata → GenerationStats."""
    from customgpt_indexer.models import GenerationStats
    assert "cost_usd" in GenerationStats.model_fields


# ---- Helpers --------------------------------------------------------------


def _minimal_metadata_payload() -> dict:
    """A schema-valid DocumentMetadata payload with placeholder strings."""
    return {
        "document_id": "doc",
        "project_id": 1,
        "page_id": 1,
        "schema_version": "v1.0.0",
        "pipeline_version": "test",
        "source_type": "txt",
        "source_uri": "test.txt",
        "source_filename": "test.txt",
        "source_mimetype": "text/plain",
        "source_bytes": 100,
        "file_sha256": "0" * 64,
        "extraction_tool": "test",
        "extraction_confidence": 1.0,
        "original_format": "text/plain",
        "ingest_timestamp": "2026-04-28T00:00:00Z",
        "freshness_horizon": "evergreen",
        "title": "Test doc",
        "abstract": "An abstract.",
        "summary_short": "A short summary.",
        "summary_long": "A long summary.",
        "document_type": "other",
        "domain": "general",
        "audience": "general_public",
        "intent": "inform",
    }
