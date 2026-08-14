"""Tests that the previously-dead must_not_contain assertions are now
enforced by a real scorer. The critic flagged these as 'theatre' because
they were declared in gold.yaml but never read by any scorer."""
from __future__ import annotations

from datetime import UTC, datetime

from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec
from customgpt_indexer.bench.scorers.deterministic import score_anti_hallucination
from customgpt_indexer.models import (
    DocumentMetadata,
    ExtractionMetadata,
    GenerateRequest,
    GenerateResult,
    GenerationStats,
    SourceDescriptor,
)


def _make(*, init_md: str, summary_short: str = "ss", summary_long: str = "sl",
          forbidden: list[str] | None = None) -> tuple[DatasetItem, GenerateResult]:
    now = datetime.now(tz=UTC)
    payload = GenerateRequest(
        document_id="01HXAH00000000000000",
        project_id=1, page_id=1,
        source=SourceDescriptor(type="md", filename="x.md", mimetype="text/markdown",
                                bytes=10, sha256="0" * 64),
        full_text="body",
        extraction_metadata=ExtractionMetadata(tool="t"),
    )
    md = DocumentMetadata(
        document_id="01HXAH00000000000000",
        project_id=1, page_id=1,
        pipeline_version="t",
        source_type="md", source_uri="x", source_mimetype="text/markdown",
        source_bytes=10, file_sha256="0" * 64,
        extraction_tool="t", original_format="text/markdown",
        ingest_timestamp=now,
        title="t", abstract="ab",
        summary_short=summary_short, summary_long=summary_long,
        document_type="report", domain="general",
    )
    res = GenerateResult(
        document_id="01HXAH00000000000000",
        metadata=md, init_md=init_md, init_md_token_count=10,
        generation=GenerationStats(
            started_at=now, finished_at=now,
            models_used=[], tokens_in=0, tokens_out=0, cost_usd=0.0,
        ),
    )
    item = DatasetItem(
        doc_id="t", payload=payload,
        gold=GoldSpec(doc_id="t", must_not_contain=forbidden or []),
    )
    return item, res


def test_no_forbidden_means_pass() -> None:
    item, res = _make(init_md="some clean output", forbidden=[])
    c = score_anti_hallucination(item, res)
    assert c.score == 1.0


def test_forbidden_in_init_md_fails() -> None:
    item, res = _make(
        init_md="We accept Bitcoin as payment.",
        forbidden=["We accept Bitcoin"],
    )
    c = score_anti_hallucination(item, res)
    assert c.score == 0.0
    assert c.notes.startswith("FAILED")
    assert any(v["forbidden"] == "We accept Bitcoin" for v in c.details["violations"])


def test_forbidden_in_summary_field_fails() -> None:
    """Detection covers metadata text fields, not just init.md."""
    item, res = _make(
        init_md="clean",
        summary_short="The company will accept Bitcoin payments soon.",
        forbidden=["accept Bitcoin"],
    )
    c = score_anti_hallucination(item, res)
    assert c.score == 0.0
    assert c.details["violations"][0]["found_in"] == "summary_short"


def test_case_insensitive_match() -> None:
    item, res = _make(
        init_md="ANTHROPIC WAS ACQUIRED last week.",
        forbidden=["Anthropic was acquired"],
    )
    c = score_anti_hallucination(item, res)
    assert c.score == 0.0


def test_multiple_violations_all_reported() -> None:
    item, res = _make(
        init_md="we accept Bitcoin and Anthropic was acquired",
        forbidden=["accept Bitcoin", "Anthropic was acquired"],
    )
    c = score_anti_hallucination(item, res)
    assert c.score == 0.0
    assert len(c.details["violations"]) == 2


# Substring-creep guards — single-token forbidden values must NOT match if
# they only appear as a substring inside a larger word. Critic flagged this
# as a P0 regression: "Bitcoin" was matching inside "bitcoinish-style ETFs".
def test_single_token_forbidden_does_not_match_substring() -> None:
    """Critic's regression case: 'Bitcoin' inside 'bitcoinish' (no separator)
    must NOT match. Note that 'Anthropic' inside 'anthropic-principle' WOULD
    match because hyphens are valid word boundaries — that is expected."""
    item, res = _make(
        init_md="Discussion of bitcoinish ETFs and antarctic principles in physics",
        forbidden=["Bitcoin", "Anthropic"],
    )
    c = score_anti_hallucination(item, res)
    assert c.score == 1.0, (
        f"single-token forbidden must not match inside larger words; got violations: "
        f"{c.details.get('violations')}"
    )


def test_single_token_forbidden_matches_whole_token() -> None:
    """Symmetric guard: when the forbidden token DOES appear as a whole
    token, the scorer must still fire."""
    item, res = _make(
        init_md="The company accepts Bitcoin payments now",
        forbidden=["Bitcoin"],
    )
    c = score_anti_hallucination(item, res)
    assert c.score == 0.0
    assert any(v["forbidden"] == "Bitcoin" for v in c.details["violations"])


def test_forbidden_with_punctuation_boundary() -> None:
    """'Anthropic.' (period after) is still a violation — period is a word-boundary."""
    item, res = _make(
        init_md="They mentioned Anthropic. The conversation ended.",
        forbidden=["Anthropic"],
    )
    c = score_anti_hallucination(item, res)
    assert c.score == 0.0


def test_forbidden_negated_context_still_fires() -> None:
    """'not affiliated with Anthropic' still mentions Anthropic. Conservative
    scorer: any whole-token mention is a violation. Documents this trade-off."""
    item, res = _make(
        init_md="We are not affiliated with Anthropic in any way",
        forbidden=["Anthropic"],
    )
    c = score_anti_hallucination(item, res)
    # Conservative: violation. The fix is to author gold specs that target
    # CLAIMS rather than mere mentions, not to make the scorer less strict.
    assert c.score == 0.0
