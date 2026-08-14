"""Tests for the typed `claims[]` field added in Output Pass 4.

Council acid-test: Karpathy + Benchmark-author both flagged the lack of a
typed claims structure as the single highest-value gap. Without it, the
README's headline use-case ("show all contracts expiring in Q3") is
impossible at scale. With it, a downstream agent can SQL-filter facts
across a 10K-doc KB instead of grep-ing prose.

These tests lock down the contract:
  - Claim sub-model accepts the documented shape.
  - DocumentMetadata.claims is bounded (max 50).
  - Common LLM-emit shapes round-trip cleanly.
  - The `claim_type` enum is the documented set.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from customgpt_indexer.models import Claim, ClaimType, DocumentMetadata


def _minimal_metadata_payload(**overrides: object) -> dict:
    base = {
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
        "abstract": "Abstract.",
        "summary_short": "Summary.",
        "summary_long": "Long summary.",
        "document_type": "other",
        "domain": "general",
        "audience": "general_public",
        "intent": "inform",
    }
    base.update(overrides)
    return base


# ---- Claim sub-model ------------------------------------------------------


def test_claim_minimal_shape() -> None:
    """Bare-minimum required fields: subject, predicate, value."""
    c = Claim(subject="revenue", predicate="amount", value="$5M")
    assert c.subject == "revenue"
    assert c.predicate == "amount"
    assert c.value == "$5M"
    assert c.unit is None
    assert c.period is None
    assert c.source_section is None
    assert c.claim_type == ClaimType.fact
    assert c.confidence == 1.0


def test_claim_full_shape_benchmark() -> None:
    """The DeepSeek-R1 AIME benchmark example from the prompt."""
    c = Claim(
        subject="DeepSeek-R1",
        predicate="pass_at_1",
        value="79.8",
        unit="%",
        period="AIME 2024",
        source_section="4. Experiment",
        claim_type=ClaimType.benchmark,
        confidence=1.0,
    )
    assert c.claim_type == ClaimType.benchmark
    # Round-trip via dump/parse must be lossless.
    assert Claim.model_validate(c.model_dump()).model_dump() == c.model_dump()


def test_claim_full_shape_forward_looking() -> None:
    """Q2 outlook example from the prompt."""
    c = Claim(
        subject="outlook",
        predicate="tone",
        value="flat",
        period="Q2 2026",
        source_section="Quarterly Sales Memo",
        claim_type=ClaimType.forward_looking,
        confidence=0.9,
    )
    assert c.claim_type == ClaimType.forward_looking
    assert c.unit is None  # tone has no unit


def test_claim_type_enum_complete() -> None:
    """Lock the exact filterable set of claim_type values."""
    assert {ct.value for ct in ClaimType} == {
        "fact", "benchmark", "opinion", "forward_looking", "definition",
    }


def test_claim_invalid_type_rejected() -> None:
    """Off-enum claim_type values must fail (not silently coerce)."""
    # Stage 0: B017 — bare Exception would also pass if `Claim` stopped
    # existing or the kwargs were misspelled. Pin to pydantic's rejection.
    with pytest.raises(ValidationError):
        Claim(
            subject="x", predicate="y", value="z",
            claim_type="speculation",  # type: ignore[arg-type]
        )


def test_claim_confidence_bounds() -> None:
    """Confidence is bounded [0.0, 1.0] — outside-range fails."""
    # Stage 0: B017 — pinned to ValidationError on both bounds.
    with pytest.raises(ValidationError):
        Claim(subject="x", predicate="y", value="z", confidence=1.5)
    with pytest.raises(ValidationError):
        Claim(subject="x", predicate="y", value="z", confidence=-0.1)


# ---- DocumentMetadata.claims ---------------------------------------------


def test_metadata_accepts_empty_claims_default() -> None:
    """Backward compat: docs without claims (e.g., trivial sources) still validate."""
    md = DocumentMetadata.model_validate(_minimal_metadata_payload())
    assert md.claims == []


def test_metadata_accepts_populated_claims() -> None:
    payload = _minimal_metadata_payload(
        claims=[
            {"subject": "revenue", "predicate": "amount", "value": "$5M",
             "unit": "USD", "period": "Q1 2026"},
            {"subject": "outlook", "predicate": "tone", "value": "flat",
             "period": "Q2 2026", "claim_type": "forward_looking"},
        ],
    )
    md = DocumentMetadata.model_validate(payload)
    assert len(md.claims) == 2
    assert md.claims[0].subject == "revenue"
    assert md.claims[1].claim_type == ClaimType.forward_looking


def test_metadata_claims_capped_at_50() -> None:
    """Defense in depth: even if the LLM emits 200 claims, Pydantic rejects."""
    payload = _minimal_metadata_payload(
        claims=[
            {"subject": f"s{i}", "predicate": "p", "value": str(i)}
            for i in range(60)
        ],
    )
    # Stage 0: B017 — pinned; a bare Exception here would also be satisfied by
    # a malformed `payload` helper, which is exactly the false-green we are
    # trying to remove from this instrument.
    with pytest.raises(ValidationError):
        DocumentMetadata.model_validate(payload)


def test_claims_field_is_present_on_schema() -> None:
    """Lock the field's existence so a careless refactor can't drop it."""
    assert "claims" in DocumentMetadata.model_fields
    field = DocumentMetadata.model_fields["claims"]
    metas = field.metadata or []
    max_lengths = [m.max_length for m in metas if hasattr(m, "max_length")]
    assert 50 in max_lengths, (
        f"claims field should have max_length=50; got metadata: {metas!r}"
    )


# ---- LLM-emit shapes that should round-trip ------------------------------


@pytest.mark.parametrize("emitted", [
    # Real LLM-emitted claim shapes the prompt teaches.
    {"subject": "revenue", "predicate": "amount", "value": "$5M",
     "unit": "USD", "period": "Q1 2026",
     "source_section": "Quarterly Sales Memo",
     "claim_type": "fact", "confidence": 1.0},
    {"subject": "DeepSeek-R1", "predicate": "pass_at_1",
     "value": "79.8", "unit": "%", "period": "AIME 2024",
     "source_section": "4. Experiment",
     "claim_type": "benchmark", "confidence": 1.0},
    {"subject": "GRPO", "predicate": "is_defined_as",
     "value": "Group Relative Policy Optimization — replaces PPO's value model with group-relative advantage estimation",
     "source_section": "2.1. Group Relative Policy Optimization",
     "claim_type": "definition", "confidence": 1.0},
    # Sales-memo Q2 outlook (forward_looking).
    {"subject": "outlook", "predicate": "tone", "value": "flat",
     "period": "Q2 2026",
     "source_section": "Quarterly Sales Memo",
     "claim_type": "forward_looking", "confidence": 0.9},
    # Headcount (no time period — current state).
    {"subject": "sales_team", "predicate": "headcount",
     "value": "18", "unit": "people",
     "source_section": "Quarterly Sales Memo",
     "claim_type": "fact", "confidence": 1.0},
])
def test_llm_emitted_claim_round_trips(emitted: dict) -> None:
    """Every shape the prompt teaches must validate without coercion."""
    c = Claim.model_validate(emitted)
    redumped = c.model_dump()
    # Re-validate to confirm round-trip is stable.
    Claim.model_validate(redumped)
