"""Unit tests for the deterministic scorers.

We construct synthetic GenerateResult fixtures and verify each scorer
returns the expected score. Critical: prevents silent scorer drift.
"""
from __future__ import annotations

from datetime import UTC, datetime

from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec
from customgpt_indexer.bench.scorers.deterministic import (
    score_citation_validity,
    score_format_compliance,
    score_metadata_accuracy,
    score_token_efficiency,
)
from customgpt_indexer.models import (
    DocumentMetadata,
    ExtractionMetadata,
    GenerateRequest,
    GenerateResult,
    GenerationStats,
    OutlineItem,
    SourceDescriptor,
)

#: What loop.py::run_loop writes into GenerationStats.models_used on the
#: normal (Compose ran) path: the extract deployment, then
#: "<compose deployment>-><actual model>". No `(skipped: ...)` marker.
COMPOSE_MODELS = ["gpt-4.1-mini", "gpt-5.5->gpt-5.5-2026-04-24"]


def _make_result(
    *,
    init_md: str,
    init_md_token_count: int = 1500,
    document_type: str = "blog_post",
    domain: str = "general",
    topics: list[str] | None = None,
    publication_date: str | None = None,
    outline: list[OutlineItem] | None = None,
    entities: list[dict] | None = None,
    full_text: str = "body content",
    # Stage 0: the conditional-section contract is evaluated against these
    # metadata fields, and the generation path is read off models_used.
    claims: list[dict] | None = None,
    noise_signals: list[str] | None = None,
    extraction_warnings: list[str] | None = None,
    mentions_documents: list[str] | None = None,
    models_used: list[str] | None = None,
) -> tuple[DatasetItem, GenerateResult]:
    now = datetime.now(tz=UTC)
    payload = GenerateRequest(
        document_id="01HXTEST00000000000000",
        project_id=1,
        page_id=1,
        source=SourceDescriptor(
            type="md", filename="x.md", mimetype="text/markdown", bytes=10, sha256="0" * 64,
        ),
        full_text=full_text,
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
    )
    md = DocumentMetadata(
        document_id="01HXTEST00000000000000",
        project_id=1,
        page_id=1,
        pipeline_version="t",
        source_type="md",
        source_uri="x",
        source_mimetype="text/markdown",
        source_bytes=10,
        file_sha256="0" * 64,
        extraction_tool="t",
        original_format="text/markdown",
        ingest_timestamp=now,
        title="t",
        abstract="ab",
        summary_short="ss",
        summary_long="sl",
        document_type=document_type,
        domain=domain,
        topics=topics or [],
        outline=outline or [],
        entities=entities or [],
        claims=claims or [],
        noise_signals=noise_signals or [],
        extraction_warnings=extraction_warnings or [],
        mentions_documents=mentions_documents or [],
        publication_date=publication_date,
    )
    res = GenerateResult(
        document_id="01HXTEST00000000000000",
        metadata=md,
        init_md=init_md,
        init_md_token_count=init_md_token_count,
        generation=GenerationStats(
            started_at=now, finished_at=now,
            # Stage 0 D1: `models_used` is AUTHORITATIVE when non-empty, so
            # the default here must look like a real compose run (loop.py
            # writes `[extract_dep, "<compose_dep>-><actual>"]` on every
            # branch). Defaulting to `[]` made every fixture in this file
            # exercise the no-evidence fallback instead of the path the
            # scorer actually takes in production.
            models_used=COMPOSE_MODELS if models_used is None else models_used,
            tokens_in=0, tokens_out=0, cost_usd=0.0,
        ),
    )
    item = DatasetItem(
        doc_id="t", payload=payload,
        gold=GoldSpec(doc_id="t"),
    )
    return item, res


# Stage 0: a COMPOSE-path artefact for a document whose metadata carries no
# entities, no claims, no warnings and no refs — so all four conditional
# sections are correctly OMITTED, and none of the three acid-test-forbidden
# sections (`Outline`, `What This Document Is`, `Agent Notes`) appear. This is
# what prompts.py::COMPOSE_SYSTEM actually asks for post-903e7dd; the old
# fixture asserted the pre-acid-test ten-section shape and would now be
# scored as three forbidden headings plus four dead ones.
GOOD_MD = """\
---
document_id: x
title: x
---

# Title

## TL;DR
short

## Key Takeaways
- a
- b

## Per-Section Summaries
### heading
words [§ heading]
"""


def test_format_compliance_full_score_on_good_md() -> None:
    item, res = _make_result(init_md=GOOD_MD)
    c = score_format_compliance(item, res)
    assert c.score == 1.0
    assert c.passed


def test_format_compliance_penalized_on_missing_required_section() -> None:
    bad = GOOD_MD.replace("## Key Takeaways", "## Friends-Takeaways")
    item, res = _make_result(init_md=bad)
    c = score_format_compliance(item, res)
    assert c.score < 1.0
    assert not c.passed


def test_token_efficiency_within_budget() -> None:
    item, res = _make_result(init_md=GOOD_MD, init_md_token_count=3000)
    c = score_token_efficiency(item, res)
    assert c.score == 1.0


def test_token_efficiency_over_budget() -> None:
    item, res = _make_result(init_md=GOOD_MD, init_md_token_count=12_000)
    c = score_token_efficiency(item, res)
    assert c.score < 1.0


def test_token_efficiency_too_short() -> None:
    item, res = _make_result(init_md=GOOD_MD, init_md_token_count=100)
    c = score_token_efficiency(item, res)
    assert 0.0 < c.score < 1.0


def test_citation_validity_resolves_via_outline() -> None:
    item, res = _make_result(
        init_md=GOOD_MD,
        outline=[OutlineItem(level=1, heading="heading")],
    )
    c = score_citation_validity(item, res)
    assert c.score == 1.0


def test_citation_validity_unresolved() -> None:
    item, res = _make_result(
        init_md=GOOD_MD.replace("[§ heading]", "[§ nonexistent]"),
        outline=[OutlineItem(level=1, heading="heading")],
        full_text="totally unrelated body",
    )
    c = score_citation_validity(item, res)
    assert c.score == 0.0


def test_metadata_accuracy_perfect_match() -> None:
    item, res = _make_result(
        init_md=GOOD_MD,
        document_type="blog_post",
        domain="engineering",
        publication_date="2026-04-26",
        topics=["RAG", "fine-tuning"],
    )
    item.gold = GoldSpec(
        doc_id="t",
        expected_document_type="blog_post",
        expected_domain="engineering",
        expected_publication_date="2026-04-26",
        must_include_topics=["RAG"],
    )
    c = score_metadata_accuracy(item, res)
    assert c.score == 1.0


def test_metadata_accuracy_partial() -> None:
    item, res = _make_result(
        init_md=GOOD_MD,
        document_type="blog_post",
        domain="engineering",
        publication_date="2026-04-26",
    )
    item.gold = GoldSpec(
        doc_id="t",
        expected_document_type="blog_post",
        expected_domain="finance",  # mismatch
        expected_publication_date="2026-04-26",
    )
    c = score_metadata_accuracy(item, res)
    assert 0.0 < c.score < 1.0


# ---------------------------------------------------------------------------
# Bake-off: the HHEM scorer must NOT have leaked into the weighted path.
#
# `bench/scorers/hhem.py` adds a criterion to the bench. It lands at weight
# 0.0 so that Stage 1's baseline aggregates stay comparable (see
# `rubric.DIAGNOSTIC_CRITERIA`). These two tests are the guard on that
# decision from the deterministic-scorer side: if a later change quietly
# folds HHEM into `all_deterministic`, every aggregate silently changes its
# units and the regression detection this bench exists for starts reporting
# on the rubric instead of on the models.
# ---------------------------------------------------------------------------


def test_all_deterministic_does_not_include_hhem() -> None:
    from customgpt_indexer.bench.scorers.deterministic import all_deterministic
    from customgpt_indexer.bench.scorers.hhem import CRITERION_NAME

    item, res = _make_result(init_md=GOOD_MD)
    names = [c.name for c in all_deterministic(item, res)]
    assert CRITERION_NAME not in names, (
        "HHEM costs seconds per document and needs a ~1 GB ML runtime; it must "
        "stay opt-in via bench.scorers.hhem.all_hhem, not ride along on the "
        "fast deterministic path"
    )


def test_all_deterministic_weights_still_sum_to_the_weighted_rubric() -> None:
    """Every criterion `all_deterministic` returns is a WEIGHTED one, and its
    weight is the rubric's. A zero-weight entry appearing here would mean a
    diagnostic had been mistaken for a graded criterion."""
    from customgpt_indexer.bench.rubric import WEIGHTS
    from customgpt_indexer.bench.scorers.deterministic import all_deterministic

    item, res = _make_result(init_md=GOOD_MD)
    for c in all_deterministic(item, res):
        assert c.name in WEIGHTS, f"{c.name} is not a weighted rubric criterion"
        assert c.weight == WEIGHTS[c.name]
