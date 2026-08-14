"""Lock down the boundary-aware truncation contract.

Council pass found that abstract and summary_short fields were ending
mid-word ("...self-reflection and verifica") because we were doing a blunt
`s[:N]` slice. The fix is `_smart_truncate` in agent/loop.py which backs off
to sentence > word > hard-cut + ellipsis.

These tests are the "contract" the Critic agent said was missing — every
behaviour we want from this helper should be locked in here, so a future
refactor can't silently regress the user-visible truncation.
"""
from __future__ import annotations

from customgpt_indexer.agent.loop import _smart_truncate

# ---- Pass-through cases ---------------------------------------------------


def test_short_string_unchanged() -> None:
    """Below the cap → no change, no ellipsis."""
    s = "Short abstract that fits."
    assert _smart_truncate(s, 280) == s


def test_exact_cap_unchanged() -> None:
    """Exactly at the cap → unchanged (no ellipsis added unnecessarily)."""
    s = "x" * 280
    assert _smart_truncate(s, 280) == s


def test_empty_string_unchanged() -> None:
    assert _smart_truncate("", 280) == ""


# ---- Sentence-boundary preference -----------------------------------------


def test_prefers_sentence_end() -> None:
    """If a sentence ends in the last 30% of the budget, truncate there.

    Algorithm uses look_from=70% of cap. With cap=200, that's char 140.
    Place a sentence boundary AT char ~165 so it lands inside the window.
    """
    # Algorithm: with cap=200, look_from = 0.7*200 = 140; we need the
    # period to land in [140, 200]. 145 chars of warm-up + period at ~165.
    intro = "x " * 73  # 146 chars
    sentence_end = "this sentence ends right here. "  # period at intro+30=176
    tail = "this is a much longer second clause that runs past the cap" * 3
    s = intro + sentence_end + tail
    out = _smart_truncate(s, 200)
    # Must end on a "." (or "?" or "!"), not "…" — sentence boundary preferred.
    assert out.rstrip()[-1] in ".!?", f"trailing chars: {out[-10:]!r}"
    assert len(out) <= 200
    # Specifically: should have used the sentence_end boundary.
    assert "ends right here." in out


def test_sentence_end_with_quote() -> None:
    """A `."` ending should still be detected as a sentence boundary."""
    s = 'He said "hello." ' * 30
    out = _smart_truncate(s, 100)
    # Should end on `."` not mid-word.
    assert out.rstrip()[-2:] in ('."', '" ', '."'), f"ending: {out[-5:]!r}"
    assert len(out) <= 100


# ---- Word-boundary fallback -----------------------------------------------


def test_falls_back_to_word_boundary() -> None:
    """No sentence boundary in window → cut at last whitespace + ellipsis."""
    # No periods anywhere. 800 chars of running text.
    s = "the quick brown fox jumps over the lazy dog " * 30
    out = _smart_truncate(s, 100)
    assert len(out) <= 100
    # Should end with ellipsis since no sentence boundary.
    assert out.endswith("…")
    # The character right before "…" must NOT be a partial word —
    # i.e., the previous-non-ellipsis-char should be at a word boundary
    # in the source.
    truncated_body = out[:-1].rstrip()
    # The truncated body should be a prefix of `s` ending at a space-boundary
    # in the original.
    assert s.startswith(truncated_body), "must be a prefix of input"
    # Next char in source after the truncated body must be a space (or end).
    rest = s[len(truncated_body):]
    if rest:
        assert rest[0] == " ", (
            f"truncated mid-word: ...{truncated_body[-15:]!r} | next={rest[:5]!r}"
        )


def test_word_boundary_under_cap() -> None:
    """Word-boundary truncation must respect max_len even with appended …"""
    s = "x " * 500  # 1000 chars of "x x x ..."
    out = _smart_truncate(s, 50)
    assert len(out) <= 50, f"got {len(out)} chars: {out!r}"


# ---- Pathological single-token case ---------------------------------------


def test_single_long_token_hard_cut_with_ellipsis() -> None:
    """A single 500-char token with no spaces → hard cut + ellipsis."""
    s = "a" * 500
    out = _smart_truncate(s, 100)
    assert len(out) <= 100
    assert out.endswith("…")


# ---- The actual user-reported failure mode --------------------------------


def test_no_mid_word_truncation_user_reported_case() -> None:
    """The literal abstract from the DeepSeek-R1 council artefact.

    Before fix: `[:280]` produced "...self-reflection and verifica".
    After fix: must NOT end mid-word.
    """
    s = (
        "DeepSeek-R1 introduces a reinforcement learning framework to "
        "incentivize reasoning capabilities in large language models (LLMs) "
        "without relying on human-labeled reasoning trajectories. The "
        "approach enables emergent advanced reasoning behaviors such as "
        "self-reflection and verification."
    )
    out = _smart_truncate(s, 280)
    assert len(out) <= 280
    # Must NOT end with the literal partial word the council flagged.
    assert not out.endswith("verifica"), (
        f"regressed to mid-word truncation: {out[-30:]!r}"
    )
    # Must end on a punctuation mark or word boundary (with ellipsis).
    assert out.rstrip()[-1] in ".!?…", f"bad ending: {out[-5:]!r}"


def test_summary_short_real_failure() -> None:
    """The literal summary_short from the same artefact (capped at 600)."""
    s = (
        "DeepSeek-R1 is a large language model trained using a novel "
        "reinforcement learning approach that encourages the emergence of "
        "advanced reasoning capabilities without human-labeled data. It "
        "surpasses previous models on complex reasoning benchmarks in "
        "mathematics, coding, and STEM domains. The training pipeline "
        "includes multi-stage learning with rule-based and model-based "
        "rewards, addressing challenges like language mixing and "
        "readability. The model demonstrates adaptive reasoning strategies, "
        "improved instruction-following, and strong safety measures, with "
        "distilled smaller models also showing competitive performance."
    )
    out = _smart_truncate(s, 600)
    assert len(out) <= 600
    # Must NOT end on the partial word that user spotted.
    assert not out.endswith("co"), f"regressed: {out[-20:]!r}"
    assert out.rstrip()[-1] in ".!?…", f"bad ending: {out[-5:]!r}"


# ---- Fixed-cap semantics (Pydantic still validates) -----------------------


def test_truncated_value_passes_pydantic_cap() -> None:
    """The whole point: the value AFTER smart_truncate must satisfy Pydantic.

    If _smart_truncate returns a string longer than max_len, Pydantic's
    StringConstraints will raise on metadata validation, defeating the
    purpose. This test is the safety-net.
    """
    from customgpt_indexer.models import DocumentMetadata

    # Build a minimal-valid metadata fixture and try the truncated abstract.
    s = "Word " * 200  # 1000 chars
    truncated = _smart_truncate(s, 280)
    assert len(truncated) <= 280, (
        f"smart_truncate returned len={len(truncated)}, exceeds cap"
    )

    # Inline-instantiate the model to confirm Pydantic accepts the truncated
    # value. Use string-only fields we care about.
    payload = {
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
        "title": "T",
        "abstract": truncated,
        "summary_short": _smart_truncate(s, 600),
        "summary_long": _smart_truncate(s + s, 2000),
        "document_type": "other",
        "domain": "general",
        "audience": "general_public",
        "intent": "inform",
    }
    DocumentMetadata.model_validate(payload)  # must not raise
