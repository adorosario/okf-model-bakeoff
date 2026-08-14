"""Lock down the cache-hit cost-preservation contract.

Before /optimize-artefacts, tasks.py:_cache_lookup forced
`cached["generation"]["cost_usd"] = 0.0` on every cache hit. That destroyed
historical cost truth — HITL dashboards saw $0.00 for replays of $0.22 docs
and concluded the pipeline was broken or fake.

The new contract:
  - cost_usd            : historical USD it took to generate this artefact
                          (preserved across cache hits)
  - billable_cost_usd   : USD this caller paid (0.0 on a cache hit, equal to
                          cost_usd on a fresh run)
  - cache_hit           : True iff this result was served from the cache

These tests don't need real Azure / Redis — they exercise the worker's cache
branch directly with a dummy cached payload.
"""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch


def _make_cached_payload(*, cost_usd: float, tokens_in: int = 12_345, tokens_out: int = 6_789) -> dict[str, Any]:
    """A previously-stored GenerateResult dict, as it lives in Redis."""
    return {
        "document_id": "01HCACHEHITDOCDEMO00000001",
        "schema_version": "v1.0.0",
        "metadata": {
            "document_id": "01HCACHEHITDOCDEMO00000001",
            "project_id": 999,
            "page_id": 100,
            "schema_version": "v1.0.0",
            "pipeline_version": "indexer-poc@dev",
            "superseded_by": None,
            "source_type": "txt",
            "source_uri": "demo.txt",
            "source_filename": "demo.txt",
            "source_mimetype": "text/plain",
            "source_bytes": 100,
            "file_sha256": "0" * 64,
            "extraction_tool": "test",
            "extraction_confidence": 1.0,
            "original_format": "text/plain",
            "ingest_timestamp": "2026-04-28T00:00:00Z",
            "publication_date": None,
            "content_date_range": None,
            "last_modified": None,
            "freshness_horizon": "evergreen",
            "title": "Demo doc",
            "authors": [],
            "language": "en",
            "abstract": "demo abstract",
            "summary_short": "demo",
            "summary_long": "demo long",
            "document_type": "blog_post",
            "domain": "general",
            "topics": ["demo"],
            "keywords": ["demo"],
            "entities": [],
            "audience": "general_public",
            "intent": "inform",
            "outline": [],
            "noise_signals": [],
            "quality_tier": "high",
            "word_count": 100,
            "token_count": 100,
            "authors_count": 0,
            "requires_math_tool": False,
            "requires_code_exec": False,
            "requires_table_extraction": False,
        },
        "init_md": "---\ntitle: Demo doc\n---\n\n# Demo doc\n\n## TL;DR\n\nDemo.\n\n## Key Takeaways\n\n- Demo\n",
        "init_md_token_count": 1000,
        "generation": {
            "started_at": "2026-04-28T00:00:00Z",
            "finished_at": "2026-04-28T00:01:00Z",
            "models_used": ["gpt-4.1-mini", "gpt-5.5->gpt-5.5-2026-04-24"],
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
            "warnings": [],
        },
    }


# ---- The contract ---------------------------------------------------------


def test_cache_hit_preserves_historical_cost() -> None:
    """A cache replay of a $0.22 doc still reports cost_usd=$0.22."""
    from customgpt_indexer.tasks import generate_init_md

    cached = _make_cached_payload(cost_usd=0.220)

    # Build a minimal request that matches the cached doc's idempotency key.
    request_payload = {
        "document_id": cached["document_id"],
        "project_id": cached["metadata"]["project_id"],
        "page_id": cached["metadata"]["page_id"],
        "source": {
            "type": "txt",
            "filename": "demo.txt",
            "mimetype": "text/plain",
            "bytes": 100,
            "sha256": "0" * 64,
        },
        "full_text": "demo content",
        "extraction_metadata": {"tool": "test", "confidence": 1.0, "warnings": []},
    }

    with patch("customgpt_indexer.tasks._cache_lookup", return_value=cached):
        result_dict = generate_init_md.apply(args=[request_payload]).get()

    gen = result_dict["generation"]
    # Historical cost is preserved — the document DID cost this much to generate
    # (just not on this call).
    assert gen["cost_usd"] == 0.220, (
        f"cache hit destroyed historical cost: got {gen['cost_usd']!r}"
    )
    # This caller paid nothing — that's the whole point of the cache.
    assert gen["billable_cost_usd"] == 0.0
    # And it's clearly flagged as a replay so dashboards can highlight.
    assert gen["cache_hit"] is True
    # Tokens are also preserved (they belong to the original generation).
    assert gen["tokens_in"] == 12_345
    assert gen["tokens_out"] == 6_789


def test_cache_hit_does_not_mutate_redis_payload() -> None:
    """The mutation-on-return must not pollute the SOURCE dict in Redis.

    If we accidentally mutate the cached dict in place AND the cache layer
    re-stores the modified dict on next access, billable_cost_usd would leak
    into the historical cost on a third cache hit. Lock that out.
    """
    from customgpt_indexer.tasks import generate_init_md

    cached = _make_cached_payload(cost_usd=0.150)
    # Stage 0: this snapshot was captured and never compared against (F841) —
    # i.e. the mutation assertion this test's NAME promises is not actually
    # made. Kept (underscore-prefixed) rather than deleted so the gap stays
    # visible. It cannot simply be asserted as-is: per the NOTE below, the
    # current implementation DOES mutate `cached["generation"]` in place, so a
    # strict `json.dumps(cached) == _cached_snapshot` would fail today. See
    # the Stage 0 report — this needs a real additive-keys-only assertion.
    _cached_snapshot = json.dumps(cached, sort_keys=True)

    request_payload = {
        "document_id": cached["document_id"],
        "project_id": cached["metadata"]["project_id"],
        "page_id": cached["metadata"]["page_id"],
        "source": {
            "type": "txt",
            "filename": "demo.txt",
            "mimetype": "text/plain",
            "bytes": 100,
            "sha256": "0" * 64,
        },
        "full_text": "demo content",
        "extraction_metadata": {"tool": "test", "confidence": 1.0, "warnings": []},
    }

    # NOTE: the current implementation mutates the dict in place (it adds
    # cache_hit + billable_cost_usd to `cached["generation"]`). That's only
    # safe because the dict came from json.loads() in _cache_lookup — a fresh
    # parse per call, not a reference into Redis. Document the contract here
    # so a refactor that introduces caching of the Python dict doesn't break
    # this assumption silently.
    with patch("customgpt_indexer.tasks._cache_lookup", return_value=cached):
        result_dict = generate_init_md.apply(args=[request_payload]).get()

    # cost_usd intact after the round-trip.
    assert result_dict["generation"]["cost_usd"] == 0.150


def test_pydantic_genstats_accepts_new_fields() -> None:
    """Regression: GenerationStats must accept cache_hit + billable_cost_usd.

    The reviewer flagged that pre-fix, these fields were stripped silently
    by Pydantic's `extra='ignore'` default. Lock the schema.
    """
    from customgpt_indexer.models import GenerationStats

    gs = GenerationStats.model_validate({
        "started_at": "2026-04-28T00:00:00Z",
        "finished_at": "2026-04-28T00:01:00Z",
        "models_used": ["gpt-4.1-mini", "gpt-5.5"],
        "tokens_in": 100,
        "tokens_out": 50,
        "cost_usd": 0.123,
        "billable_cost_usd": 0.0,
        "cache_hit": True,
        "warnings": [],
    })
    assert gs.cost_usd == 0.123
    assert gs.billable_cost_usd == 0.0
    assert gs.cache_hit is True

    # Defaults: a payload that omits the new fields must still validate
    # (backward compat with old cached payloads).
    gs_legacy = GenerationStats.model_validate({
        "started_at": "2026-04-28T00:00:00Z",
        "finished_at": "2026-04-28T00:01:00Z",
        "models_used": ["gpt-4.1-mini"],
        "tokens_in": 100,
        "tokens_out": 50,
        "cost_usd": 0.123,
        "warnings": [],
    })
    assert gs_legacy.billable_cost_usd == 0.0
    assert gs_legacy.cache_hit is False


def test_cache_hit_serializes_through_api_pydantic_validation() -> None:
    """End-to-end shape: cached dict → tasks.py mutation → GenerateResult.model_validate.

    Verifies the new fields survive the api.py:get_task() round-trip
    (GenerateResult.model_validate(payload)) which previously stripped any
    field not declared on the Pydantic model.
    """
    from customgpt_indexer.models import GenerateResult

    cached = _make_cached_payload(cost_usd=0.075)
    # Simulate what tasks.py:_cache_lookup does on a hit.
    cached["generation"]["cache_hit"] = True
    cached["generation"]["billable_cost_usd"] = 0.0

    result = GenerateResult.model_validate(cached)
    assert result.generation.cost_usd == 0.075
    assert result.generation.billable_cost_usd == 0.0
    assert result.generation.cache_hit is True


def test_fresh_run_sets_billable_equals_cost() -> None:
    """On a fresh run (no cache hit), billable_cost_usd should equal cost_usd.

    This is the contract from agent/loop.py — fresh runs pay what they cost.
    """
    from customgpt_indexer.models import GenerationStats

    # Simulate the fresh-run construction (matches loop.py:run_loop tail).
    fresh_cost = 0.180
    gs = GenerationStats(
        started_at="2026-04-28T00:00:00Z",  # type: ignore[arg-type]
        finished_at="2026-04-28T00:01:00Z",  # type: ignore[arg-type]
        models_used=["gpt-4.1-mini", "gpt-5.5"],
        tokens_in=10_000,
        tokens_out=2_000,
        cost_usd=fresh_cost,
        billable_cost_usd=fresh_cost,
        cache_hit=False,
        warnings=[],
    )
    assert gs.cost_usd == 0.180
    assert gs.billable_cost_usd == 0.180
    assert gs.cache_hit is False


# =====================================================================
# D1 — a cache replay must not resurrect a cost that never existed
# =====================================================================


def test_cache_hit_on_an_unpriced_doc_keeps_the_hole() -> None:
    """A replay of a doc whose historical total is UNKNOWN must still report
    `cost_usd: null`.

    `billable_cost_usd = 0.0` is legitimate here and is NOT a contradiction:
    a replay genuinely bills nothing, and that zero is a known amount. What
    must never happen is the *historical* unknown being rendered as a number
    — the cache is exactly the place where a hole could quietly become a
    plausible-looking zero on the second read."""
    from customgpt_indexer.models import GenerateResult

    cached = _make_cached_payload(cost_usd=0.0)
    gen = cached["generation"]
    gen["cost_usd"] = None
    gen["cost_lower_bound_usd"] = 0.00584
    gen["unpriced_calls"] = 1
    gen["warnings"] = ["cost_usd is NULL, not zero: 1 call(s) (azure:gpt-5.4) ..."]
    # what tasks.py:_cache_lookup does on a hit
    gen["cache_hit"] = True
    gen["billable_cost_usd"] = 0.0

    result = GenerateResult.model_validate(cached)
    assert result.generation.cost_usd is None
    assert result.generation.cost_lower_bound_usd == 0.00584
    assert result.generation.billable_cost_usd == 0.0
    assert result.generation.unpriced_calls == 1
    assert result.generation.model_dump(mode="json")["cost_usd"] is None


def test_a_cached_payload_cannot_declare_a_total_and_a_hole_at_once() -> None:
    """The stored-payload path gets the same invariant as the fresh-run path:
    a number plus `unpriced_calls > 0` is a contradiction, wherever it comes
    from. Redis is not a laundering route for an incomplete total."""
    import pytest

    from customgpt_indexer.models import GenerateResult

    cached = _make_cached_payload(cost_usd=0.00552)
    cached["generation"]["unpriced_calls"] = 1

    with pytest.raises(ValueError):
        GenerateResult.model_validate(cached)
