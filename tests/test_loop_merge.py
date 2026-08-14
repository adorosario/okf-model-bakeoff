"""Unit tests for the deterministic merge step in loop.run_loop.

We don't hit the LLM here — we patch the two LLM calls and verify that the
merge logic correctly composes deterministic + LLM + relations into a valid
DocumentMetadata, including handling of None values from the model.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from customgpt_indexer.agent import loop as loop_module
from customgpt_indexer.models import (
    ExtractionMetadata,
    GenerateRequest,
    SourceDescriptor,
)


def _request() -> GenerateRequest:
    return GenerateRequest(
        document_id="01HXTEST00000000000000",
        project_id=1,
        page_id=1,
        source=SourceDescriptor(
            type="md",
            filename="x.md",
            mimetype="text/markdown",
            bytes=12,
            sha256="0" * 64,
        ),
        full_text=(
            "# Heading\n\nThis is a short test document with some content.\n\n"
            "## Section 1\n\nMore body text. Acme Corp is mentioned here.\n"
        ),
        existing_labels=["seed-label"],
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
    )


def _llm_extract_payload(**overrides):
    base = {
        "title": "Heading",
        "language": "en",
        "abstract": "A tiny test document.",
        "summary_short": "A two-sentence summary.",
        "summary_long": "A paragraph-length summary.",
        "document_type": "blog_post",
        "domain": "general",
        "topics": ["test", "demo"],
        "keywords": ["test", "demo", "Acme"],
        "entities": [{"type": "org", "name": "Acme Corp", "mentions": 1}],
        "audience": "general_public",
        "intent": "inform",
        "freshness_horizon": "evergreen",
        "outline": [{"level": 1, "heading": "Heading"}, {"level": 2, "heading": "Section 1"}],
        "quality_tier": "high",
        "completeness": 0.95,
        "reasoning_complexity": "simple",
        "do_not_chunk": False,
        "noise_signals": [],
        "safety_flags": [],
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_run_loop_happy_path() -> None:
    req = _request()
    extract_payload = _llm_extract_payload()

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(extract_payload, {"tokens_in": 100, "tokens_out": 50})),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=("---\ndocument_id: x\n---\n# H\n\n## TL;DR\nshort\n", {"tokens_in": 200, "tokens_out": 100}, "gpt-5.5-mock")),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass",
            new=AsyncMock(return_value=None),
        ),
    ):
        result = await loop_module.run_loop(req)

    assert result.document_id == req.document_id
    assert result.metadata.document_type == "blog_post"
    assert result.metadata.title == "Heading"
    assert result.metadata.word_count > 0
    assert result.metadata.token_count > 0
    assert result.metadata.chunk_count == 0
    assert result.init_md_token_count > 0
    # cost_to_generate_usd was removed from DocumentMetadata in the council
    # pass — it lives on GenerationStats now (where it can be populated AFTER
    # the LLM calls actually happen). Same story for init_md_token_count
    # which is on GenerateResult, not metadata.
    assert result.generation.cost_usd >= 0
    # New derived bools — must reflect deterministic survey, not LLM output.
    assert isinstance(result.metadata.requires_math_tool, bool)
    assert isinstance(result.metadata.requires_code_exec, bool)
    assert isinstance(result.metadata.requires_table_extraction, bool)
    # Authors capped at 10 per Council Fix #3.
    assert len(result.metadata.authors) <= 10
    assert result.metadata.authors_count >= 0


@pytest.mark.asyncio
async def test_run_loop_handles_null_llm_strings() -> None:
    """LLM returns null for required string fields — merge must coerce to ''."""
    req = _request()
    payload = _llm_extract_payload(abstract=None, summary_short=None, summary_long=None)

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(payload, {"tokens_in": 0, "tokens_out": 0})),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=("---\nx: 1\n---\n# t\n", {"tokens_in": 0, "tokens_out": 0}, "gpt-5.5-mock")),
        ),
    ):
        result = await loop_module.run_loop(req)

    assert result.metadata.abstract == ""
    assert result.metadata.summary_short == ""
    assert result.metadata.summary_long == ""


@pytest.mark.asyncio
async def test_run_loop_handles_null_lists() -> None:
    """LLM returns null for list fields — merge must coerce to []."""
    req = _request()
    payload = _llm_extract_payload(topics=None, keywords=None, entities=None)

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(payload, {"tokens_in": 0, "tokens_out": 0})),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=("---\n---\n# t\n", {"tokens_in": 0, "tokens_out": 0}, "gpt-5.5-mock")),
        ),
    ):
        result = await loop_module.run_loop(req)

    # topics gets the existing_labels[:8] fallback when LLM returns None.
    assert result.metadata.topics == ["seed-label"]
    assert result.metadata.keywords == []
    assert result.metadata.entities == []


@pytest.mark.asyncio
async def test_run_loop_truncates_oversized_init_md() -> None:
    """If compose returns >cap tokens, truncate."""
    from customgpt_indexer.agent.tools import count_tokens
    from customgpt_indexer.settings import settings

    req = _request()
    payload = _llm_extract_payload()

    big = "word " * 30_000  # comfortably > 8K tokens
    assert count_tokens(big) > settings.init_md_token_cap

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(payload, {"tokens_in": 0, "tokens_out": 0})),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=(big, {"tokens_in": 0, "tokens_out": 0}, "gpt-5.5-mock")),
        ),
    ):
        result = await loop_module.run_loop(req)

    assert result.init_md_token_count <= settings.init_md_token_cap
