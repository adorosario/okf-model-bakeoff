"""Stage 0 — path-aware format scorer.

The pre-Stage-0 `score_format_compliance` checked one flat ten-section
checklist that had been overtaken by the council acid-test (903e7dd):
`prompts.py` now FORBIDS three of those ten sections, and `loop.py`'s
tiny-doc bypass emits an artefact that structurally cannot contain eight of
them. The scorer therefore reported a fixed 0.85 on every compose artefact
and ~0.60 on every bypass artefact — a broken instrument, not a broken
generator.

These tests pin the contract to the CODE that produces the artefacts:

  * compose path  -> prompts.py::COMPOSE_SYSTEM (body skeleton + hard rule 4)
  * bypass path   -> loop.py::_render_tiny_doc_init_md, which we call
                     directly here so the fixture can never drift from the
                     renderer
  * budget abort  -> loop.py's `(skipped: budget)` branch

Every fixture is asserted at an exact score, so a future contract change
must be made deliberately rather than absorbed silently.

Stage 0 follow-up (D1/D2/D3)
----------------------------
One assertion in the first pass of this file
(`detect_artifact_path(compose_res) == PATH_TINY_DOC`) FROZE a bug as the
specification: it pinned the behaviour where a proven-compose artefact was
routed to the laxer bypass contract just for containing a substring. It is
now `test_models_used_is_authoritative_over_artifact_shape`, asserting the
correct behaviour, and is joined by direct regression tests for both
directions of the misrouting (`test_d1_*`), the Caveats predicate
(`test_d2_*`), and the previously-unfirable empty-source guard
(`test_d3_*`).

A test that encodes the bug is worse than no test, so the exact-score
assertions here are deliberately paired with a derivation of WHERE the
number comes from in the prompt/renderer, not just what the code currently
returns.
"""
from __future__ import annotations

from datetime import UTC, datetime

from customgpt_indexer.agent.loop import _render_tiny_doc_init_md
from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec
from customgpt_indexer.bench.rubric import THRESHOLDS
from customgpt_indexer.bench.scorers.deterministic import (
    BYPASS_SOURCE_BOILERPLATE,
    EVIDENCE_ASSUMED,
    EVIDENCE_FINGERPRINT,
    EVIDENCE_MARKER,
    EVIDENCE_NO_MARKER,
    PATH_BUDGET_ABORT,
    PATH_COMPOSE,
    PATH_TINY_DOC,
    detect_artifact_path,
    detect_artifact_path_with_evidence,
    score_format_compliance,
    score_token_efficiency,
)
from customgpt_indexer.models import (
    DocumentMetadata,
    ExtractionMetadata,
    GenerateRequest,
    GenerateResult,
    GenerationStats,
    SourceDescriptor,
)

# The exact strings loop.py::run_loop writes into GenerationStats.models_used
# when it skips the Compose LLM call. If these ever change in loop.py the
# scorer must change with them — `test_markers_match_loop_source` guards it.
TINY_DOC_MODELS = ["gpt-4.1-mini", "gpt-5.5->(skipped: tiny-doc-inline)"]
BUDGET_MODELS = ["gpt-4.1-mini", "gpt-5.5->(skipped: budget)"]
COMPOSE_MODELS = ["gpt-4.1-mini", "gpt-5.5->gpt-5.5-2026-04-24"]


def _metadata(**overrides: object) -> DocumentMetadata:
    now = datetime.now(tz=UTC)
    base: dict[str, object] = {
        "document_id": "01HXTEST00000000000000",
        "project_id": 1,
        "page_id": 1,
        "pipeline_version": "t",
        "source_type": "md",
        "source_uri": "x",
        "source_mimetype": "text/markdown",
        "source_bytes": 10,
        "file_sha256": "0" * 64,
        "extraction_tool": "t",
        "original_format": "text/markdown",
        "ingest_timestamp": now,
        "title": "Globex Q1 memo",
        "abstract": "ab",
        "summary_short": "Globex booked $5M in Q1 2026.",
        "summary_long": "sl",
        "document_type": "blog_post",
        "domain": "general",
    }
    base.update(overrides)
    return DocumentMetadata(**base)  # type: ignore[arg-type]


def _fixture(
    init_md: str,
    *,
    metadata: DocumentMetadata | None = None,
    models_used: list[str] | None = None,
    token_count: int = 1500,
    full_text: str = "body content",
) -> tuple[DatasetItem, GenerateResult]:
    now = datetime.now(tz=UTC)
    md = metadata or _metadata()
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
    res = GenerateResult(
        document_id="01HXTEST00000000000000",
        metadata=md,
        init_md=init_md,
        init_md_token_count=token_count,
        generation=GenerationStats(
            started_at=now, finished_at=now,
            models_used=models_used if models_used is not None else COMPOSE_MODELS,
            tokens_in=0, tokens_out=0, cost_usd=0.0,
        ),
    )
    return DatasetItem(doc_id="t", payload=payload, gold=GoldSpec(doc_id="t")), res


# ---------------------------------------------------------------------------
# Shape 1 — full compose artefact
# ---------------------------------------------------------------------------

FRONTMATTER = "---\ndocument_id: x\ntitle: Globex Q1 memo\n---\n\n# Globex Q1 memo\n"

COMPOSE_MINIMAL = FRONTMATTER + """
## TL;DR
Globex booked $5M in Q1 2026.

## Key Takeaways
- Revenue was $5M [§ Results]

## Per-Section Summaries
### Results
Globex reported $5M. [§ Results]
"""

COMPOSE_FULL = FRONTMATTER + """
## TL;DR
Globex booked $5M in Q1 2026.

## Key Takeaways
- Revenue was $5M [§ Results]

## Per-Section Summaries
### Results
Globex reported $5M. [§ Results]

## Entities & Glossary
- **Globex** (org) — the reporting company

## Numbers, Dates & Facts
- **Globex · revenue**: $5M (Q1 2026) [§ Results]

## Caveats & Limitations
- Table on page 3 failed to extract

## Cross-References
- Internal: 2 sections, 0 figures, 1 tables
"""

RICH_METADATA_KWARGS: dict[str, object] = {
    "entities": [{"type": "org", "name": "Globex"}],
    "claims": [{"subject": "Globex", "predicate": "revenue", "value": "$5M"}],
    "extraction_warnings": ["table_extraction_failed"],
    "mentions_documents": ["intra:section:3.2", "intra:table:1"],
}


def test_compose_minimal_scores_one() -> None:
    """No entities/claims/warnings/refs in metadata → all four conditional
    sections correctly omitted. Pre-Stage-0 this scored 0.85 on every doc."""
    item, res = _fixture(COMPOSE_MINIMAL)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes
    assert c.passed
    assert c.details is not None
    assert c.details["path"] == PATH_COMPOSE


def test_compose_full_with_all_conditionals_scores_one() -> None:
    item, res = _fixture(COMPOSE_FULL, metadata=_metadata(**RICH_METADATA_KWARGS))
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes
    assert c.passed


def test_compose_missing_required_section_fails() -> None:
    item, res = _fixture(COMPOSE_MINIMAL.replace("## Key Takeaways", "## Takeaways"))
    c = score_format_compliance(item, res)
    # -0.20 missing required, -0.10 off-contract heading.
    assert c.score == 0.70, c.notes
    assert not c.passed


def test_compose_missing_frontmatter_fails() -> None:
    item, res = _fixture(COMPOSE_MINIMAL.split("---\n", 2)[-1])
    c = score_format_compliance(item, res)
    assert c.score == 0.5, c.notes


# ---------------------------------------------------------------------------
# Shape 2 — forbidden sections (the exact inversion of the pre-Stage-0 rule)
# ---------------------------------------------------------------------------


def test_agent_notes_is_penalised_not_required() -> None:
    """`## Agent Notes` duplicates requires_*/freshness_horizon/quality_tier in
    frontmatter; prompts.py says do NOT emit it. Pre-Stage-0 its ABSENCE was
    penalised."""
    item, res = _fixture(COMPOSE_MINIMAL + "\n## Agent Notes\n- reads fast\n")
    c = score_format_compliance(item, res)
    assert c.score < 1.0
    assert c.score == 0.85, c.notes
    assert not c.passed
    assert c.details is not None
    assert c.details["forbidden_present"] == ["Agent Notes"]


def test_all_three_forbidden_sections_stack() -> None:
    bad = COMPOSE_MINIMAL + (
        "\n## What This Document Is\nA memo.\n"
        "\n## Outline\n- 1. Results\n"
        "\n## Agent Notes\n- reads fast\n"
    )
    item, res = _fixture(bad)
    c = score_format_compliance(item, res)
    assert c.score == round(1.0 - 0.45, 4), c.notes
    assert c.details is not None
    assert sorted(c.details["forbidden_present"]) == ["Agent Notes", "Outline", "What This Document Is"]


def test_pre_acid_test_ten_section_shape_no_longer_scores_one() -> None:
    """Regression guard in the other direction: the OLD required shape must
    not be silently accepted, or the scorer would be measuring neither
    contract."""
    legacy = COMPOSE_FULL + (
        "\n## What This Document Is\nA memo.\n"
        "\n## Outline\n- 1. Results\n"
        "\n## Agent Notes\n- reads fast\n"
    )
    item, res = _fixture(legacy, metadata=_metadata(**RICH_METADATA_KWARGS))
    c = score_format_compliance(item, res)
    assert c.score == round(1.0 - 0.45, 4), c.notes
    assert not c.passed


# ---------------------------------------------------------------------------
# Dead headings — prompts.py hard rule 4, previously unscored in either
# direction
# ---------------------------------------------------------------------------


def test_dead_conditional_heading_when_metadata_says_omit() -> None:
    """`## Entities & Glossary` emitted for a doc with zero entities."""
    bad = COMPOSE_MINIMAL + "\n## Entities & Glossary\n- **Globex** (org) — x\n"
    item, res = _fixture(bad)  # metadata.entities is empty
    c = score_format_compliance(item, res)
    assert c.score == 0.90, c.notes
    assert not c.passed
    assert c.details is not None
    assert c.details["dead_headings"] == ["Entities & Glossary (metadata says omit)"]


def test_dead_conditional_heading_when_body_is_a_placeholder() -> None:
    """Caveats is the one conditional whose *presence* we cannot judge from
    metadata (doc-stated limitations are invisible to us) — so an empty body
    is how we catch it."""
    bad = COMPOSE_MINIMAL + "\n## Caveats & Limitations\n_(none)_\n"
    item, res = _fixture(bad)
    c = score_format_compliance(item, res)
    assert c.score == 0.90, c.notes
    assert c.details is not None
    assert c.details["dead_headings"] == ["Caveats & Limitations (empty body)"]


def test_d2_noise_signals_alone_do_not_require_a_caveats_section() -> None:
    """D2. COMPOSE_SYSTEM defines Caveats as "doc-stated limitations +
    extraction_warnings" — it never mentions `noise_signals`, which is an
    EXTRACT-side field (EXTRACT_SYSTEM routes `prompt_injection_attempted`
    there) and the trigger for the BYPASS renderer's `## Caveats`, not the
    compose one.

    The predicate used to be `extraction_warnings or noise_signals`, so every
    noise-flagged doc scored 0.90 against a 0.95 gate for correctly obeying
    its own prompt — a false-malformed verdict concentrated on the injection
    corpus.
    """
    meta = _metadata(noise_signals=["prompt_injection_attempted", "ocr_garbage"])
    item, res = _fixture(COMPOSE_MINIMAL, metadata=meta, models_used=COMPOSE_MODELS)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes
    assert c.passed
    assert c.details is not None
    assert c.details["missing_conditional"] == []


def test_d2_extraction_warnings_still_require_a_caveats_section() -> None:
    """The other half of D2: the fix must not become a free pass. The ONE
    observable input the prompt does name is still enforced."""
    meta = _metadata(extraction_warnings=["table_extraction_failed"])
    item, res = _fixture(COMPOSE_MINIMAL, metadata=meta, models_used=COMPOSE_MODELS)
    c = score_format_compliance(item, res)
    assert c.score == 0.90, c.notes
    assert not c.passed
    assert c.details is not None
    assert c.details["missing_conditional"] == ["Caveats & Limitations"]


def test_caveats_present_without_warnings_is_not_penalised_when_it_says_something() -> None:
    """Doc-stated limitations are real content the metadata cannot prove.
    Penalising this would recreate the false-malformed verdict Stage 0 exists
    to remove."""
    ok = COMPOSE_MINIMAL + "\n## Caveats & Limitations\n- Figures are unaudited\n"
    item, res = _fixture(ok)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes


def test_missing_conditional_section_when_metadata_has_content() -> None:
    item, res = _fixture(COMPOSE_MINIMAL, metadata=_metadata(**RICH_METADATA_KWARGS))
    c = score_format_compliance(item, res)
    # 4 conditionals owed (entities, claims, warnings->caveats, refs) x 0.10.
    assert c.score == round(1.0 - 0.40, 4), c.notes
    assert c.details is not None
    assert c.details["missing_conditional"] == [
        "Entities & Glossary",
        "Numbers, Dates & Facts",
        "Caveats & Limitations",
        "Cross-References",
    ]


def test_required_section_may_carry_a_none_placeholder() -> None:
    """Hard rule 4 explicitly allows `_(none)_` under a REQUIRED heading."""
    ok = COMPOSE_MINIMAL.replace("- Revenue was $5M [§ Results]", "_(none)_")
    item, res = _fixture(ok)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes


# ---------------------------------------------------------------------------
# Shape 3 — tiny-doc bypass. Fixtures come from the REAL renderer.
# ---------------------------------------------------------------------------

TINY_SOURCE = (
    "Globex Corporation reported $5M in revenue for Q1 2026, up 6.2x "
    "year over year. The CFO called the quarter 'a turning point'."
)


def test_bypass_artifact_from_real_renderer_scores_one() -> None:
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=420)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes
    assert c.passed
    assert c.details is not None
    assert c.details["path"] == PATH_TINY_DOC


def test_bypass_artifact_with_noise_signals_scores_one() -> None:
    meta = _metadata(token_count=180, noise_signals=["ocr_garbage"])
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    assert "## Caveats" in md  # the renderer really does emit it
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=420)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes


def test_bypass_missing_caveats_despite_noise_signals() -> None:
    meta = _metadata(token_count=180, noise_signals=["ocr_garbage"])
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    stripped = md.split("\n## Caveats")[0] + "\n"
    item, res = _fixture(stripped, metadata=meta, models_used=TINY_DOC_MODELS, token_count=420)
    c = score_format_compliance(item, res)
    assert c.score == 0.90, c.notes


def test_bypass_does_not_penalise_headings_inside_the_verbatim_source() -> None:
    """The bypass inlines the source VERBATIM, so a markdown source brings its
    own `##` headings. Those belong to the source, not the artefact."""
    meta = _metadata(token_count=180)
    noisy_source = "## Introduction\ntext\n\n## Agent Notes\nnot ours\n"
    md = _render_tiny_doc_init_md(meta, noisy_source)
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=420)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes


def test_bypass_penalises_forbidden_heading_before_the_source() -> None:
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    md = md.replace("## Source (verbatim, inlined)", "## Agent Notes\n- x\n\n## Source (verbatim, inlined)")
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=420)
    c = score_format_compliance(item, res)
    assert c.score == 0.85, c.notes


def test_bypass_missing_source_section_fails() -> None:
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    md = md.replace("## Source (verbatim, inlined)", "## Body")
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=420)
    c = score_format_compliance(item, res)
    # -0.20 missing `Source (verbatim, inlined)`, -0.10 off-contract `Body`
    # (the prefix now runs to EOF because the Source marker is gone).
    assert c.score == 0.70, c.notes


def test_d3_bypass_with_an_empty_inlined_source_is_marked_broken() -> None:
    """D3. `_render_tiny_doc_init_md` seeds the Source section with three
    lines of italic boilerplate, so the old `_is_dead(section_body)` guard
    could NEVER fire: a bypass artefact for a document that extracted to
    ZERO text — the entire content of the artefact being a promise that the
    content is below — scored 1.0 PASSED.

    This is the exact failure mode the instrument exists to prevent: a hole
    in the data rendering as a confident-looking value.
    """
    meta = _metadata(token_count=0)
    md = _render_tiny_doc_init_md(meta, "")
    # The renderer really does leave the section non-empty.
    assert BYPASS_SOURCE_BOILERPLATE[0] in md
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS,
                         token_count=300, full_text="")
    c = score_format_compliance(item, res)
    assert c.score == 0.80, c.notes
    assert not c.passed
    assert "EMPTY" in c.notes
    assert c.details is not None
    assert c.details["inlined_source_empty"] is True


def test_d3_whitespace_only_source_also_fires() -> None:
    meta = _metadata(token_count=0)
    md = _render_tiny_doc_init_md(meta, "   \n\n\t\n")
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS,
                         token_count=300, full_text="   ")
    c = score_format_compliance(item, res)
    assert c.score == 0.80, c.notes
    assert c.details is not None
    assert c.details["inlined_source_empty"] is True


def test_d3_caveats_tail_does_not_mask_an_empty_source() -> None:
    """The renderer appends `## Caveats` AFTER the source. That tail is not
    source content, so it must not be mistaken for one — otherwise the D3
    guard would go blind on exactly the noisy/failed-extraction documents
    most likely to have produced an empty source in the first place."""
    meta = _metadata(token_count=0, noise_signals=["ocr_garbage"])
    md = _render_tiny_doc_init_md(meta, "")
    assert "## Caveats" in md
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS,
                         token_count=300, full_text="")
    c = score_format_compliance(item, res)
    assert c.score == 0.80, c.notes
    assert c.details is not None
    assert c.details["inlined_source_empty"] is True


def test_d3_source_opening_with_its_own_heading_is_not_called_empty() -> None:
    """The source is inlined VERBATIM, so it may open with a `## Heading`,
    which ends the Source *section* immediately. Measuring the section body
    rather than the region-to-EOF would call this artefact empty — a
    false-malformed verdict on a perfectly good markdown document."""
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, "## Introduction\nGlobex booked $5M in Q1 2026.\n")
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=420)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes
    assert c.details is not None
    assert c.details["inlined_source_empty"] is False


def test_d3_real_source_does_not_trip_the_empty_guard() -> None:
    """The guard must fire on absence, not on brevity."""
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, "$5M.")
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=300)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes
    assert c.details is not None
    assert c.details["inlined_source_empty"] is False


def test_d3_source_that_merely_repeats_the_boilerplate_text_is_kept() -> None:
    """Only LEADING boilerplate is stripped. A source document that happens
    to quote the renderer's own wording later on is still real content."""
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, f"Q1 was strong.\n{BYPASS_SOURCE_BOILERPLATE[0]}\n")
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=300)
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes


def test_bypass_artifact_is_not_judged_against_the_compose_contract() -> None:
    """The headline bug: a correct bypass artefact scored ~0.60 because eight
    compose sections are absent by construction."""
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    _, bypass_res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS)
    item, _ = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS)
    assert score_format_compliance(item, bypass_res).score == 1.0


def test_models_used_is_authoritative_over_artifact_shape() -> None:
    """D1. Same BYTES, different `models_used` ⇒ different contract.

    This test previously asserted `detect_artifact_path(compose_res) ==
    PATH_TINY_DOC` — it froze the D1 bug as the specification. That is wrong:
    `models_used` carrying a real compose model and NO `(skipped: ...)`
    marker is positive evidence that the Compose LLM call RAN (loop.py writes
    that list unconditionally on all three branches). An artefact produced by
    Compose is owed the Compose contract no matter what its body happens to
    contain.

    So the same bytes routed as compose must FAIL loudly, not pass quietly.
    """
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    item, compose_res = _fixture(md, metadata=meta, models_used=COMPOSE_MODELS)
    assert detect_artifact_path(compose_res) == PATH_COMPOSE
    c = score_format_compliance(item, compose_res)
    # -0.20 Key Takeaways, -0.20 Per-Section Summaries, -0.10 off-contract
    # `Source (verbatim, inlined)`.
    assert c.score == 0.50, c.notes
    assert not c.passed
    assert c.details is not None
    assert c.details["path_evidence"] == EVIDENCE_NO_MARKER


# ---------------------------------------------------------------------------
# D1 — the two false verdicts the reviewer proved in-container. Both are
# reachable on the adversarial / injection corpus, where COMPOSE_SYSTEM's
# "verbatim quotes encouraged" instruction makes the composer echo source
# text — including, when the source discusses this pipeline, the literal
# string `## Source (verbatim, inlined)`.
# ---------------------------------------------------------------------------

#: A compose-path artefact that is missing BOTH `Key Takeaways` and
#: `Per-Section Summaries`, carries the forbidden `## Agent Notes`, and
#: mentions the bypass heading. Pre-D1 this scored format_compliance 1.0
#: PASSED and token_efficiency 1.0 PASSED at 60 tokens.
FALSE_COMPLIANT_COMPOSE = FRONTMATTER + """
## TL;DR
Globex booked $5M in Q1 2026.

## Source (verbatim, inlined)
Globex booked $5M.

## Agent Notes
- reads fast
"""

#: A FULLY COMPLIANT compose artefact that merely quotes the bypass heading
#: inside a sentence. Pre-D1 this scored 0.60 with the nonsense note
#: `missing bypass sections: ['Source (verbatim, inlined)']`.
FALSE_MALFORMED_COMPOSE = FRONTMATTER + """
## TL;DR
Globex booked $5M in Q1 2026.

## Key Takeaways
- Revenue was $5M [§ Results]

## Per-Section Summaries
### Results
The injected payload told the reader to look for a "## Source (verbatim, inlined)"
block; no such block exists in this document. Globex reported $5M. [§ Results]
"""


def test_d1_broken_compose_artifact_does_not_get_the_bypass_free_pass() -> None:
    """A structurally broken compose artefact must not be laundered into a
    pass by containing the bypass heading."""
    item, res = _fixture(FALSE_COMPLIANT_COMPOSE, models_used=COMPOSE_MODELS,
                         token_count=60)
    assert detect_artifact_path(res) == PATH_COMPOSE
    c = score_format_compliance(item, res)
    # -0.40 two missing required, -0.15 forbidden `Agent Notes`,
    # -0.10 off-contract `Source (verbatim, inlined)`.
    assert c.score == 0.35, c.notes
    assert not c.passed
    assert c.details is not None
    assert sorted(c.details["missing_required"]) == ["Key Takeaways", "Per-Section Summaries"]
    assert c.details["forbidden_present"] == ["Agent Notes"]

    t = score_token_efficiency(item, res)
    # The bypass short-circuit to 1.0 must NOT apply on the compose path.
    assert t.score == round(60 / 500, 4), t.notes
    assert not t.passed


def test_d1_compose_artifact_may_quote_the_bypass_heading() -> None:
    """Quoting the string in prose is not a structural defect. Pre-D1 this
    fired on exactly the documents that matter most."""
    item, res = _fixture(FALSE_MALFORMED_COMPOSE, models_used=COMPOSE_MODELS)
    assert detect_artifact_path(res) == PATH_COMPOSE
    c = score_format_compliance(item, res)
    assert c.score == 1.0, c.notes
    assert c.passed


def test_d1_heading_match_is_line_anchored() -> None:
    """The fallback fingerprint must not fire on a mid-line occurrence even
    when there are no run stats at all."""
    quoting = FALSE_MALFORMED_COMPOSE
    _, res = _fixture(quoting, models_used=[])
    path, evidence = detect_artifact_path_with_evidence(res)
    assert path == PATH_COMPOSE
    assert evidence == EVIDENCE_ASSUMED


def test_d1_statsless_replay_of_a_real_bypass_artifact_is_recognised() -> None:
    """With `models_used` empty we have no path evidence, so the renderer
    fingerprint (anchored heading AND the boilerplate line) is consulted —
    and the verdict is marked INFERRED rather than presented as observed."""
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    item, res = _fixture(md, metadata=meta, models_used=[], token_count=420)
    path, evidence = detect_artifact_path_with_evidence(res)
    assert path == PATH_TINY_DOC
    assert evidence == EVIDENCE_FINGERPRINT
    c = score_format_compliance(item, res)
    assert c.score == 1.0
    # A guessed contract must never read as a measured one.
    assert "INFERRED" in c.notes
    assert c.details is not None
    assert c.details["path_evidence"] == EVIDENCE_FINGERPRINT
    assert "INFERRED" in score_token_efficiency(item, res).notes


def test_d1_fingerprint_needs_the_renderer_boilerplate_not_just_the_heading() -> None:
    """An anchored heading alone is forgeable by a composer transcribing a
    source document. Absent the renderer's boilerplate we fall back to the
    STRICTEST contract rather than hand out the lax one."""
    forged = FRONTMATTER + (
        "\n## TL;DR\nGlobex booked $5M.\n"
        "\n## Source (verbatim, inlined)\nGlobex booked $5M.\n"
    )
    _, res = _fixture(forged, models_used=[])
    path, evidence = detect_artifact_path_with_evidence(res)
    assert path == PATH_COMPOSE
    assert evidence == EVIDENCE_ASSUMED


# ---------------------------------------------------------------------------
# Path detection + budget abort
# ---------------------------------------------------------------------------


def test_path_detection_from_models_used() -> None:
    _, tiny = _fixture(COMPOSE_MINIMAL, models_used=TINY_DOC_MODELS)
    _, budget = _fixture(COMPOSE_MINIMAL, models_used=BUDGET_MODELS)
    _, compose = _fixture(COMPOSE_MINIMAL, models_used=COMPOSE_MODELS)
    _, unknown = _fixture(COMPOSE_MINIMAL, models_used=[])
    assert detect_artifact_path_with_evidence(tiny) == (PATH_TINY_DOC, EVIDENCE_MARKER)
    assert detect_artifact_path_with_evidence(budget) == (PATH_BUDGET_ABORT, EVIDENCE_MARKER)
    assert detect_artifact_path_with_evidence(compose) == (PATH_COMPOSE, EVIDENCE_NO_MARKER)
    # No stats → assume the strictest contract rather than hand out a pass.
    assert detect_artifact_path_with_evidence(unknown) == (PATH_COMPOSE, EVIDENCE_ASSUMED)


def test_every_scorecard_records_how_the_path_was_established() -> None:
    """A number derived from a guess must be distinguishable from a number
    derived from a measurement, without reading the source."""
    item, res = _fixture(COMPOSE_MINIMAL, models_used=COMPOSE_MODELS)
    for c in (score_format_compliance(item, res), score_token_efficiency(item, res)):
        assert c.details is not None
        assert c.details["path_evidence"] == EVIDENCE_NO_MARKER
    _, aborted = _fixture(COMPOSE_MINIMAL, models_used=BUDGET_MODELS, token_count=120)
    fc = score_format_compliance(item, aborted)
    assert fc.details is not None
    assert fc.details["path_evidence"] == EVIDENCE_MARKER


def test_markers_match_loop_source() -> None:
    """Drift guard: these literals live in two files at once.

    The boilerplate strings are load-bearing twice over — the D1 fallback
    fingerprint and the D3 emptiness guard both depend on
    `_render_tiny_doc_init_md` emitting them verbatim. If loop.py reworded
    them, D3 would silently stop firing and every empty-source bypass
    artefact would go back to scoring 1.0.
    """
    from pathlib import Path

    import customgpt_indexer.agent.loop as loop_mod

    src = Path(loop_mod.__file__).read_text(encoding="utf-8")
    assert '"(skipped: tiny-doc-inline)"' in src
    assert '"(skipped: budget)"' in src
    assert 'Source (verbatim, inlined)' in src
    for line in BYPASS_SOURCE_BOILERPLATE:
        assert line in src, f"loop.py no longer emits bypass boilerplate: {line!r}"


def test_budget_abort_scores_zero_and_says_why() -> None:
    """A budget abort is a generation FAILURE, not a design path. It must not
    be dressed up as a compliant short artefact."""
    aborted = '---\n{"document_id": "x"}\n---\n\n# (compose aborted: budget cap)\n'
    item, res = _fixture(aborted, models_used=BUDGET_MODELS, token_count=120)
    c = score_format_compliance(item, res)
    assert c.score == 0.0
    assert "budget" in c.notes
    assert not c.passed


# ---------------------------------------------------------------------------
# token_efficiency path-awareness
# ---------------------------------------------------------------------------


def test_token_efficiency_does_not_punish_short_bypass_artifacts() -> None:
    meta = _metadata(token_count=180)
    md = _render_tiny_doc_init_md(meta, TINY_SOURCE)
    item, res = _fixture(md, metadata=meta, models_used=TINY_DOC_MODELS, token_count=310)
    c = score_token_efficiency(item, res)
    assert c.score == 1.0, c.notes
    assert "by design" in c.notes


def test_token_efficiency_still_punishes_short_compose_artifacts() -> None:
    item, res = _fixture(COMPOSE_MINIMAL, models_used=COMPOSE_MODELS, token_count=310)
    c = score_token_efficiency(item, res)
    assert c.score == round(310 / 500, 4)


def test_token_efficiency_bypass_still_punishes_cap_overrun() -> None:
    item, res = _fixture(COMPOSE_MINIMAL, models_used=TINY_DOC_MODELS, token_count=12_000)
    c = score_token_efficiency(item, res)
    assert c.score < 1.0


def test_token_efficiency_budget_abort_keeps_short_penalty() -> None:
    """Short because generation failed, not because the design wanted it."""
    item, res = _fixture(COMPOSE_MINIMAL, models_used=BUDGET_MODELS, token_count=120)
    c = score_token_efficiency(item, res)
    assert c.score == round(120 / 500, 4)


def test_thresholds_were_not_relaxed() -> None:
    """Stage 0 repaired the contract, not the gate."""
    assert THRESHOLDS["format_compliance"] == 0.95
    assert THRESHOLDS["token_efficiency"] == 0.50
