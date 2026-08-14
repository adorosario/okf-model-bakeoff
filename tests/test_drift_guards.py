"""Drift guards — these tests fail the moment a refactor silently breaks an
invariant we depend on. Catches regressions critic + reviewer flagged.
"""
from __future__ import annotations

import pytest

from customgpt_indexer.agent.loop import LLM_FIELDS
from customgpt_indexer.agent.tools import detect_pii
from customgpt_indexer.models import DocumentMetadata

# ---------- LLM_FIELDS vs DocumentMetadata ----------


def test_llm_fields_subset_of_schema() -> None:
    """If a field is renamed in models.py and someone forgets to update
    LLM_FIELDS, _llm_field_schema silently drops it from the prompt and the
    model stops being asked for it. This guard catches that."""
    schema_fields = set(DocumentMetadata.model_fields.keys())
    llm_set = set(LLM_FIELDS)
    extra = llm_set - schema_fields
    assert not extra, f"LLM_FIELDS contains names not in DocumentMetadata: {extra}"


def test_llm_fields_no_overlap_with_strictly_deterministic() -> None:
    """Identity / provenance / structure-counts come from the request, not the
    LLM. Asking the LLM to fill them is wasted tokens at best, contradicting
    deterministic data at worst."""
    forbidden = {
        "document_id", "project_id", "page_id", "schema_version",
        "pipeline_version", "source_type", "source_uri", "source_filename",
        "source_mimetype", "source_bytes", "file_sha256", "extraction_tool",
        "extraction_confidence", "original_format", "ingest_timestamp",
        "word_count", "token_count", "chunk_count", "extraction_warnings",
        "pii_flags", "init_md_token_count", "time_to_read_minutes",
        "cost_to_generate_usd", "status",
    }
    overlap = forbidden & set(LLM_FIELDS)
    assert not overlap, f"LLM_FIELDS asks for deterministic-only fields: {overlap}"


# ---------- credit-card PII ----------


@pytest.mark.parametrize("phone", [
    "415-555-0100",
    "+1 (415) 555-0100",
    "1-800-555-0199",
    "415.555.0100",
])
def test_phone_does_not_false_flag_credit_card(phone: str) -> None:
    flags = detect_pii(f"Call us at {phone}")
    assert "credit_card" not in flags, f"phone {phone!r} false-flagged as credit_card"


@pytest.mark.parametrize("number", [
    "9780262538459",  # ISBN-13
    "0123456789012345",  # 16-digit Luhn-invalid
    "1234567890123",  # 13-digit Luhn-invalid
])
def test_random_long_numbers_do_not_false_flag(number: str) -> None:
    flags = detect_pii(f"Reference: {number}")
    assert "credit_card" not in flags, f"{number!r} false-flagged as credit_card"


@pytest.mark.parametrize("card", [
    "4111111111111111",        # Visa test
    "4111-1111-1111-1111",     # Visa with separators
    "5555555555554444",        # Mastercard test
    "378282246310005",         # Amex test
])
def test_real_card_numbers_flag_correctly(card: str) -> None:
    flags = detect_pii(f"Pay with {card}")
    assert "credit_card" in flags, f"{card!r} should flag as credit_card"


# F9 — reviewer flagged that the old `("5", (16,))` Mastercard entry was too
# permissive. 50xxx and 56xxx are NOT real Mastercards. Pin that they fail.
@pytest.mark.parametrize("non_card", [
    "5012345678901230",  # 50xx — invalid Mastercard prefix (was over-permissive)
    "5612345678901237",  # 56xx — invalid Mastercard prefix
])
def test_invalid_mastercard_prefixes_dont_flag(non_card: str) -> None:
    flags = detect_pii(f"Reference: {non_card}")
    assert "credit_card" not in flags, (
        f"{non_card!r} is not a valid Mastercard (50xx/56xx aren't real); "
        f"must not flag"
    )


# F8 — Luhn validator must not crash on Unicode-decimal digits where int(ch)
# raises (superscript ²) or accept partial-ASCII shenanigans.
def test_unicode_digits_dont_crash_pii_detection() -> None:
    # Superscript digits (²) are Unicode-decimal-other; old `str.isdigit()`
    # accepted them and `int(ch)` raised. Our pin to `isascii() and isdigit()`
    # rejects them at the Luhn entry point.
    # Stage 0: the non-ASCII digits here ARE the test payload — RUF001 is a
    # false positive on a homoglyph fixture, so it is suppressed on this line
    # only. Do NOT "fix" these to ASCII: that would delete the test.
    text = "²² fullwidth ０１２ Bengali ০১২"  # noqa: RUF001
    # Should not raise.
    flags = detect_pii(text)
    assert "credit_card" not in flags  # not a card; just shouldn't crash
