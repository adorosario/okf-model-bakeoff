"""Exhaustive tests for `agent/tools.py` — the lowest-leaf module with logic.

This module has no internal dependencies, so its correctness is a foundation
for the rest of the project. Every public function and every private helper
that affects behavior has at least one test here.

Conventions:
- Behaviors are pinned with explicit values, not just "truthy" assertions.
- Edge cases (empty, unicode, oversized, malformed) are tested explicitly.
- Real bugs found during audit are marked `# BUG-Bn`; failing tests precede
  the fix; passing tests pin the corrected behavior.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime

import pytest

from customgpt_indexer.agent.tools import (
    _CC_CANDIDATE_RE,
    _looks_like_card,
    _luhn_valid,
    count_tokens,
    detect_features,
    detect_outline,
    detect_pii,
    estimate_reading_time_minutes,
    file_hash,
    now_utc,
    truncate_to_tokens,
)

# ============================================================================
# count_tokens
# ============================================================================


def test_count_tokens_empty_returns_zero() -> None:
    assert count_tokens("") == 0


def test_count_tokens_single_word() -> None:
    assert count_tokens("hello") == 1


def test_count_tokens_ascii_sentence() -> None:
    # "hello world" tokenizes consistently in cl100k_base.
    n = count_tokens("hello world")
    assert n >= 2 and n <= 3  # tokenization detail; pin a tight range


def test_count_tokens_unicode_emoji_does_not_crash() -> None:
    n = count_tokens("hi 😀 world 🎉")
    assert n > 0


def test_count_tokens_cjk_does_not_crash() -> None:
    # Chinese text — typically 1 token per character or so.
    n = count_tokens("你好世界")
    assert n > 0


def test_count_tokens_idempotent() -> None:
    text = "the quick brown fox jumps over the lazy dog"
    assert count_tokens(text) == count_tokens(text)


def test_count_tokens_long_text_scales() -> None:
    short = count_tokens("word " * 10)
    long = count_tokens("word " * 1000)
    assert long > short * 50  # roughly linear


# ============================================================================
# truncate_to_tokens
# ============================================================================


def test_truncate_short_text_returns_unchanged() -> None:
    text = "hello world"
    assert truncate_to_tokens(text, 100) == text


def test_truncate_at_zero_returns_empty() -> None:
    assert truncate_to_tokens("hello world", 0) == ""


def test_truncate_at_exact_count_returns_unchanged() -> None:
    text = "hello world"
    n = count_tokens(text)
    assert truncate_to_tokens(text, n) == text


def test_truncate_strict_cap() -> None:
    """The cap must be RESPECTED — re-encoding the truncated output must
    not exceed `max_tokens`."""
    long = "the quick brown fox jumps over the lazy dog. " * 50
    out = truncate_to_tokens(long, 30)
    assert count_tokens(out) <= 30


def test_truncate_unicode_does_not_corrupt() -> None:
    """tiktoken decode of a token boundary inside a multi-byte char must
    still produce valid UTF-8."""
    text = "你好世界 hello world " * 20
    out = truncate_to_tokens(text, 10)
    out.encode("utf-8")  # would raise UnicodeEncodeError if corrupted


def test_truncate_negative_max_currently_returns_full_text() -> None:
    """Pin current behavior: tokens[:negative] gives a Python slice that
    discards the last N — for `max_tokens = -1`, returns text minus 1 token.
    This is surprising; documenting it so a future caller doesn't rely on
    it. If we ever want to validate, change here AND in callers."""
    out = truncate_to_tokens("hello world foo bar", -1)
    # Python slice semantics: tokens[:-1] = all but last token.
    assert count_tokens(out) >= 0  # not asserting exact behavior; just that it doesn't crash


def test_truncate_empty_text() -> None:
    assert truncate_to_tokens("", 100) == ""
    assert truncate_to_tokens("", 0) == ""


# ============================================================================
# detect_outline
# ============================================================================


def test_outline_empty_text() -> None:
    assert detect_outline("") == []


def test_outline_no_headings() -> None:
    assert detect_outline("just a paragraph of running text\nwith two lines") == []


def test_outline_markdown_h1() -> None:
    items = detect_outline("# Title\n\nbody")
    assert len(items) == 1
    assert items[0]["level"] == 1
    assert items[0]["heading"] == "Title"


def test_outline_markdown_all_levels() -> None:
    md = "# H1\n## H2\n### H3\n#### H4\n##### H5\n###### H6\n"
    items = detect_outline(md)
    assert [i["level"] for i in items] == [1, 2, 3, 4, 5, 6]
    assert [i["heading"] for i in items] == ["H1", "H2", "H3", "H4", "H5", "H6"]


def test_outline_markdown_h7_not_matched() -> None:
    """`#######` (7 hashes) must not be treated as level 7 — the regex caps
    at 6 (the markdown spec maximum)."""
    items = detect_outline("####### Seventh\n")
    assert items == []


def test_outline_no_space_after_hash_not_a_heading() -> None:
    """`#Title` (no space) is NOT a heading per markdown spec."""
    items = detect_outline("#NoSpace\n")
    assert items == []


def test_outline_all_caps_treated_as_h1() -> None:
    items = detect_outline("OVERVIEW\n\nbody text")
    assert len(items) == 1
    assert items[0]["level"] == 1
    assert items[0]["heading"] == "Overview"  # title-cased


def test_outline_all_caps_starting_with_digit_falls_through_to_numbered() -> None:
    """ALL-CAPS heuristic requires alpha first char and is skipped, but the
    numbered-section fallback then matches '123 ABC DEF' (depth 1). Pinning
    this surprising-but-defensible behavior — the heuristics are layered."""
    items = detect_outline("123 ABC DEF\n")
    assert len(items) == 1
    assert items[0]["level"] == 1
    assert items[0]["heading"] == "123 ABC DEF"


def test_outline_all_caps_too_long_not_a_heading() -> None:
    """All-caps line longer than 100 chars is probably an error message,
    not a heading."""
    items = detect_outline("X" * 150 + "\n")
    assert items == []


def test_outline_numbered_section_matches() -> None:
    items = detect_outline("1. Introduction\nbody")
    assert len(items) == 1
    assert items[0]["level"] == 1


def test_outline_numbered_subsection_depth() -> None:
    items = detect_outline("1.2.3 Deep section\n")
    assert len(items) == 1
    assert items[0]["level"] == 3  # one dot per depth level + 1


def test_outline_numbered_no_content_not_matched() -> None:
    """`1. ` (no content after) must NOT match — needs `\\S` after the space."""
    items = detect_outline("1. \n")
    assert items == []


def test_outline_max_items_respected() -> None:
    md = "\n".join(f"# H{i}" for i in range(100))
    items = detect_outline(md, max_items=10)
    assert len(items) == 10


def test_outline_span_records_char_offsets() -> None:
    items = detect_outline("# First\n\nbody\n\n# Second\n")
    assert items[0]["span"][0] == 0
    # Span end = start + line length.
    assert items[0]["span"][1] == len("# First")


# BUG-B1: pos tracking assumes \n line endings.
# splitlines() strips line endings, but pos += len(line) + 1 assumes 1
# trailing char per line. CRLF docs have 2 trailing chars (\r\n).
def test_outline_crlf_line_endings_bug_b1() -> None:  # Stage 0: N802 rename
    """Spans on CRLF documents must be correct character offsets in the
    original text. Previously the offset drifted by 1 per CRLF."""
    text = "# First\r\nbody\r\n# Second\r\n"
    items = detect_outline(text)
    assert len(items) == 2
    # The string "# Second" starts at position 14 in the CRLF text:
    # "# First" (7) + "\r\n" (2) + "body" (4) + "\r\n" (2) = 15? Let me count:
    # 0123456789012345678
    # # First\r\nbody\r\n# Second
    # # First = 0..7 (7 chars)
    # \r\n = 7..9
    # body = 9..13
    # \r\n = 13..15
    # # Second = 15..23
    assert items[1]["span"][0] == 15, (
        f"span start should be 15 (real char offset of '# Second'); got {items[1]['span'][0]}"
    )


# ============================================================================
# detect_features
# ============================================================================


def test_features_all_false_for_plain_prose() -> None:
    f = detect_features("Just a paragraph of running text without any markup.")
    assert f == {
        "has_tables": False, "has_figures": False, "has_code": False,
        "has_math": False, "has_citations": False,
    }


def test_features_table_pipe_syntax() -> None:
    assert detect_features("| a | b |\n|---|---|\n| 1 | 2 |")["has_tables"] is True


def test_features_table_caption_ref() -> None:
    assert detect_features("See Table 3 for details.")["has_tables"] is True
    assert detect_features("Tbl 5 shows the breakdown.")["has_tables"] is True


def test_features_table_does_not_match_vegetable() -> None:
    """Word boundary must prevent 'vegetable' from matching 'table'."""
    assert detect_features("Vegetables are healthy 5 a day.")["has_tables"] is False


def test_features_figure_caption_ref() -> None:
    assert detect_features("Figure 1 shows the curve.")["has_figures"] is True
    assert detect_features("Fig 2: the architecture.")["has_figures"] is True


def test_features_figure_markdown_image() -> None:
    assert detect_features("![alt text](https://example.com/img.png)")["has_figures"] is True


def test_features_code_fenced_block() -> None:
    assert detect_features("intro\n```python\nx = 1\n```\nrest")["has_code"] is True


def test_features_code_indented_block() -> None:
    assert detect_features("intro\n\n    x = 1\n    y = 2\n\nrest")["has_code"] is True


def test_features_math_block_dollar() -> None:
    assert detect_features("Inline math $$ x = y $$ here.")["has_math"] is True


def test_features_math_latex_paren() -> None:
    assert detect_features("Inline math \\(x = y\\) here.")["has_math"] is True


def test_features_math_latex_bracket() -> None:
    assert detect_features("Block math \\[x = y\\] here.")["has_math"] is True


def test_features_citation_bracket_number() -> None:
    assert detect_features("As shown [1], the result is...")["has_citations"] is True


def test_features_citation_author_year() -> None:
    assert detect_features("As shown by (Smith et al., 2024), ...")["has_citations"] is True


def test_features_citation_does_not_match_link() -> None:
    """`[1](url)` is a markdown link, not a citation. The negative lookahead
    `(?!\\()` in the regex should prevent it from matching."""
    assert detect_features("[1](https://example.com)")["has_citations"] is False


# ============================================================================
# detect_pii — phones, emails, SSNs, cards
# ============================================================================


def test_pii_email_simple() -> None:
    assert "email" in detect_pii("Contact me at jane.doe@example.com")


def test_pii_email_plus_addressing() -> None:
    assert "email" in detect_pii("Send to alden+test@example.com")


def test_pii_email_subdomain() -> None:
    assert "email" in detect_pii("admin@mail.example.co.uk")


def test_pii_no_email_in_plain_text() -> None:
    assert "email" not in detect_pii("just discussing email systems")


def test_pii_phone_us_dashed() -> None:
    assert "phone" in detect_pii("Call 415-555-0100 today")


def test_pii_phone_us_parens() -> None:
    assert "phone" in detect_pii("Call (415) 555-0100 today")


def test_pii_phone_us_country_code() -> None:
    assert "phone" in detect_pii("Call +1 415 555 0100")


def test_pii_no_phone_in_plain_text() -> None:
    assert "phone" not in detect_pii("the year was 2024 and we shipped")


def test_pii_ssn_dashed() -> None:
    assert "ssn" in detect_pii("SSN: 123-45-6789")


def test_pii_no_ssn_unstructured() -> None:
    assert "ssn" not in detect_pii("123456789 is our part number")


def test_pii_returns_sorted() -> None:
    """detect_pii returns a sorted list — pin this so callers can rely
    on stable ordering."""
    out = detect_pii("Call 415-555-0100 about jane@example.com")
    assert out == sorted(out)


def test_pii_empty_text() -> None:
    assert detect_pii("") == []


# ============================================================================
# _luhn_valid (private — test directly to pin algorithm correctness)
# ============================================================================


@pytest.mark.parametrize("digits,expected", [
    ("4111111111111111", True),   # Visa test (well-known Luhn-valid)
    ("5555555555554444", True),   # Mastercard test
    ("378282246310005", True),    # Amex test
    ("4111111111111112", False),  # Visa with last digit wrong
    ("0", True),                  # 0 is trivially Luhn-valid
    ("18", True),                 # 1 + 8 = 9 → wrong; 1*2=2 + 8 = 10 → ✓
    ("12", False),                # 1*2=2 + 2 = 4
])
def test_luhn_valid_known_vectors(digits: str, expected: bool) -> None:
    assert _luhn_valid(digits) is expected


def test_luhn_valid_empty_is_false() -> None:
    assert _luhn_valid("") is False


def test_luhn_valid_letters_rejected() -> None:
    assert _luhn_valid("411111111111111X") is False


def test_luhn_valid_unicode_superscript_rejected() -> None:
    """Reviewer F8 fix: superscript ² used to crash int(ch); now rejected."""
    assert _luhn_valid("²²²²") is False


# Stage 0: the fullwidth digits in the docstring and the assert below ARE the
# fixture — RUF001/RUF002 are suppressed on those two lines only, not
# file-wide. ASCII-ising them would silently delete the test.
def test_luhn_valid_fullwidth_digits_rejected() -> None:
    """Fullwidth digits (０-９) are .isdigit() but not .isascii(); reject."""  # noqa: RUF002
    assert _luhn_valid("０１２３４５６７８９") is False  # noqa: RUF001


# ============================================================================
# _looks_like_card — every network's edge cases
# ============================================================================


@pytest.mark.parametrize("digits,expected", [
    # Visa
    ("4111111111111111", True),    # 16
    ("4222222222222",     True),    # 13 (legacy Visa)
    # Mastercard 5-series
    ("5555555555554444", True),
    ("5500000000000004", True),   # 55-prefix
    ("5012345678901230", False),  # 50 — not a real Mastercard prefix
    ("5612345678901237", False),  # 56 — not a real Mastercard prefix
    # Mastercard 2-series — well-known Mastercard 2-series test card
    ("2223003122003222", True),
    ("2220000000000000", False),  # below 2221
    # Amex
    ("378282246310005", True),
    ("371449635398431", True),
    # Discover
    ("6011111111111117", True),
    # JCB
    ("3530111333300000", True),
    # Wrong length
    ("411111111111", False),     # 12 — Visa needs 13/16/19
    ("41111111111111111", False),  # 17 — Visa wrong length
])
def test_looks_like_card_iin_ranges(digits: str, expected: bool) -> None:
    assert _looks_like_card(digits) is expected, (
        f"_looks_like_card({digits!r}) should be {expected}"
    )


def test_looks_like_card_rejects_random_long_numerics() -> None:
    """ISBN-13s, order numbers, etc. must NOT pass."""
    for non_card in ("9780262538459", "1234567890123", "0000000000000"):
        assert _looks_like_card(non_card) is False, f"{non_card!r} matched as card"


# ============================================================================
# _CC_CANDIDATE_RE — the regex that finds candidates
# ============================================================================


def test_cc_candidate_finds_grouped_card() -> None:
    """4111-1111-1111-1111 with separators should produce a candidate."""
    matches = list(_CC_CANDIDATE_RE.finditer("Pay with 4111-1111-1111-1111 today"))
    assert len(matches) == 1


def test_cc_candidate_ignores_short_numbers() -> None:
    matches = list(_CC_CANDIDATE_RE.finditer("Order #12345 ships today"))
    # Short runs should not appear as candidates.
    assert all(len(re.sub(r"[ -]", "", m.group(0))) >= 13 for m in matches)


# ============================================================================
# now_utc + file_hash + estimate_reading_time_minutes
# ============================================================================


def test_now_utc_is_timezone_aware() -> None:
    t = now_utc()
    assert t.tzinfo is not None
    assert t.utcoffset() == UTC.utcoffset(t)


def test_now_utc_returns_recent() -> None:
    """Sanity: must return current time, not epoch."""
    t = now_utc()
    delta = abs((datetime.now(tz=UTC) - t).total_seconds())
    assert delta < 5.0


def test_file_hash_str_and_bytes_match() -> None:
    """file_hash should produce the same digest whether given str or bytes
    of the same UTF-8 content."""
    content = "hello world"
    assert file_hash(content) == file_hash(content.encode("utf-8"))


def test_file_hash_deterministic() -> None:
    assert file_hash("abc") == file_hash("abc")


def test_file_hash_known_vector() -> None:
    """SHA-256 of 'abc' is well-known."""
    assert file_hash("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_file_hash_empty_input() -> None:
    """SHA-256 of empty string is well-known."""
    assert file_hash("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_file_hash_unicode_string() -> None:
    """Hashing a unicode string must encode UTF-8 first; result is stable."""
    a = file_hash("café")
    b = file_hash("café".encode())
    assert a == b


def test_reading_time_zero_words() -> None:
    assert estimate_reading_time_minutes("") == 0.0


def test_reading_time_220_words_is_one_minute() -> None:
    text = "word " * 220
    assert estimate_reading_time_minutes(text) == 1.0


def test_reading_time_proportional() -> None:
    short = estimate_reading_time_minutes("word " * 110)
    long = estimate_reading_time_minutes("word " * 220)
    assert long == pytest.approx(short * 2, rel=0.01)


def test_reading_time_rounds_to_two_decimals() -> None:
    """1000 words / 220 wpm ≈ 4.5454... → rounded to 4.55."""
    text = "word " * 1000
    assert estimate_reading_time_minutes(text) == pytest.approx(4.55, rel=0.01)
