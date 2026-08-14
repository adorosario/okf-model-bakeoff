"""Unit tests for the HHEM deterministic hallucination scorer.

Bake-off, Stage 1.

NOTHING HERE DOWNLOADS ANYTHING. The real checkpoint is 442 MB and is vendored
into the image at build time; a test suite that pulls it would (a) be slow,
(b) be a network dependency in CI, and (c) quietly pass on a machine with a
warm cache while failing everywhere else. Every test below drives the full
pipeline through `_StubHhem`, which is injected via the scorer's `model=`
parameter, so the code path under test is the production one and only the
tensor maths is faked.

The one test that DOES touch the real model is gated on `LIVE_HHEM=1`,
mirroring the existing `LIVE_E2E` convention in `tests/test_e2e_real.py`. It
is where the "does HHEM actually separate a faithful summary from a planted
fabrication?" question is answered; if it stops separating them, that is a
finding about the scorer, not a flaky test.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import pytest

from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec
from customgpt_indexer.bench.rubric import (
    DIAGNOSTIC_CRITERIA,
    DIAGNOSTIC_THRESHOLDS,
    THRESHOLDS,
    WEIGHTS,
    CriterionResult,
    aggregate,
)
from customgpt_indexer.bench.scorers import hhem as hh
from customgpt_indexer.models import (
    DocumentMetadata,
    ExtractionMetadata,
    GenerateRequest,
    GenerateResult,
    GenerationStats,
    SourceDescriptor,
)

COMPOSE_MODELS = ["gpt-4.1-mini", "gpt-5.5->gpt-5.5-2026-04-24"]


# ---------------------------------------------------------------------------
# Stub model
# ---------------------------------------------------------------------------


class _StubTokenizer:
    """Whitespace tokenizer with the two methods the scorer actually uses.

    Deliberately NOT a mock: `_window_premise` slices token id lists and
    decodes them back to text, so a tokenizer that does not round-trip would
    let a windowing bug pass. Round-tripping through words is faithful enough
    to catch off-by-one window boundaries, which is the bug class that matters.
    """

    def __init__(self) -> None:
        self.vocab: list[str] = []
        self.index: dict[str, int] = {}

    def _id(self, word: str) -> int:
        if word not in self.index:
            self.index[word] = len(self.vocab)
            self.vocab.append(word)
        return self.index[word]

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [self._id(w) for w in text.split()]}

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.vocab[i] for i in ids)


class _StubHhem:
    """Scores a pair by content-word overlap. Monotone in "is the hypothesis
    made of words from the premise", which is a crude but honest stand-in for
    entailment and is enough to test aggregation, windowing and prefiltering.
    """

    def __init__(self, fixed: float | None = None) -> None:
        self.tokenzier = _StubTokenizer()  # [sic] — matches Vectara's attribute name
        self.fixed = fixed
        self.calls: list[tuple[str, str]] = []

    def eval(self) -> None:  # pragma: no cover - interface parity
        pass

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        out = []
        for premise, hypothesis in pairs:
            self.calls.append((premise, hypothesis))
            if self.fixed is not None:
                out.append(self.fixed)
                continue
            hyp = {w.lower().strip(".,") for w in hypothesis.split()}
            prem = {w.lower().strip(".,") for w in premise.split()}
            out.append(len(hyp & prem) / len(hyp) if hyp else 0.0)
        return out


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SOURCE = (
    "# Globex Industries - Model 7 Wrench Return Policy\n\n"
    "The return window for the Model 7 wrench is 30 days from delivery, no "
    "questions asked. The wrench must be in unused condition with the original "
    "packaging. International returns are supported for the United States and "
    "Canada only. Refunds are issued within 5 business days of receiving the "
    "returned item.\n"
)

FAITHFUL_MD = """\
---
document_id: x
title: Globex Model 7 Wrench Return Policy
source_bytes: 904
file_sha256: 0000
---

# Globex Industries - Model 7 Wrench Return Policy

## TL;DR
The return window for the Model 7 wrench is 30 days from delivery.

## Numbers, Dates & Facts
- International returns are supported for the United States and Canada only. [§ Returns]
- Refunds are issued within 5 business days of receiving the returned item.

## Outline
- Globex Industries - Model 7 Wrench Return Policy (p.1)

## Caveats & Limitations
_(none)_

## Agent Notes
No chunking is required for this document by the downstream retrieval agent.
"""


def _make(
    *, init_md: str, full_text: str = SOURCE,
    abstract: str = "", summary_short: str = "", summary_long: str = "",
) -> tuple[DatasetItem, GenerateResult]:
    now = datetime.now(tz=UTC)
    payload = GenerateRequest(
        document_id="01HXTEST00000000000000",
        project_id=1,
        page_id=1,
        source=SourceDescriptor(
            type="md", filename="x.md", mimetype="text/markdown",
            bytes=10, sha256="0" * 64,
        ),
        full_text=full_text,
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
    )
    md = DocumentMetadata(
        document_id="01HXTEST00000000000000",
        project_id=1, page_id=1, pipeline_version="t",
        source_type="md", source_uri="x", source_mimetype="text/markdown",
        source_bytes=10, file_sha256="0" * 64,
        extraction_tool="t", original_format="text/markdown",
        ingest_timestamp=now,
        title="t",
        abstract=abstract or "ab",
        summary_short=summary_short or "ss",
        summary_long=summary_long or "sl",
        document_type="policy", domain="operations",
    )
    res = GenerateResult(
        document_id="01HXTEST00000000000000",
        metadata=md, init_md=init_md, init_md_token_count=500,
        generation=GenerationStats(
            started_at=now, finished_at=now, models_used=COMPOSE_MODELS,
            tokens_in=0, tokens_out=0, cost_usd=0.0,
        ),
    )
    return DatasetItem(doc_id="t", payload=payload, gold=GoldSpec(doc_id="t")), res


# ---------------------------------------------------------------------------
# Rubric contract — the weight decision, pinned
# ---------------------------------------------------------------------------


def test_hhem_is_not_in_weights() -> None:
    """The weight decision, as an executable assertion.

    HHEM is diagnostic-only for this bake-off: adding it to WEIGHTS would
    rebalance every other criterion and make new aggregates incomparable to
    Stage 1's baseline. If someone promotes it, this test is where they must
    say so out loud.
    """
    assert hh.CRITERION_NAME not in WEIGHTS
    assert hh.CRITERION_NAME not in THRESHOLDS


def test_hhem_is_registered_as_a_diagnostic() -> None:
    """Registered, so a zero weight reads as "unweighted by design" rather
    than "key typo that silently fell through to weight 0"."""
    assert hh.CRITERION_NAME in DIAGNOSTIC_CRITERIA
    assert hh.CRITERION_NAME in DIAGNOSTIC_THRESHOLDS


def test_hhem_diagnostic_threshold_is_vectaras_boundary() -> None:
    """0.5 is Vectara's own hallucinated/consistent boundary. Using theirs is
    half of what makes our numbers comparable to their leaderboard."""
    assert DIAGNOSTIC_THRESHOLDS[hh.CRITERION_NAME] == 0.50


def test_diagnostic_criterion_passed_uses_its_threshold() -> None:
    """Regression guard for the real hazard: before DIAGNOSTIC_THRESHOLDS, a
    criterion outside WEIGHTS fell through to a 0.0 threshold and rendered a
    green PASSED at any score at all."""
    assert CriterionResult(name=hh.CRITERION_NAME, score=0.49, weight=0.0).passed is False
    assert CriterionResult(name=hh.CRITERION_NAME, score=0.50, weight=0.0).passed is True


def test_hhem_result_does_not_move_the_weighted_mean() -> None:
    _, res = _make(init_md=FAITHFUL_MD)
    item, _ = _make(init_md=FAITHFUL_MD)
    crit = hh.score_hhem_faithfulness(item, res, model=_StubHhem(fixed=0.0))
    baseline = [CriterionResult(name=n, score=1.0, weight=w) for n, w in WEIGHTS.items()]
    assert aggregate(baseline) == pytest.approx(1.0)
    # A catastrophic HHEM score must not drag the aggregate.
    assert aggregate([*baseline, crit]) == pytest.approx(1.0)
    assert crit.weight == 0.0


# ---------------------------------------------------------------------------
# Hypothesis extraction
# ---------------------------------------------------------------------------


def test_frontmatter_is_not_scored_as_prose() -> None:
    """`source_bytes: 904` and `file_sha256: 0000` are machine metadata. An
    NLI model will call them unentailed and drag the mean down for no reason
    — noise with a decimal point on it."""
    joined = " ".join(u.text for u in extract(FAITHFUL_MD))
    assert "file_sha256" not in joined
    assert "source_bytes" not in joined


def extract(md: str, **kw: Any) -> list[hh.HypothesisUnit]:
    units, _ = hh.extract_hypothesis_units(md, **kw)
    return units


def test_outline_and_agent_notes_are_excluded() -> None:
    units, sections = hh.extract_hypothesis_units(FAITHFUL_MD)
    origins = {u.origin for u in units}
    assert "Outline" not in origins
    assert "Agent Notes" not in origins
    assert set(sections["excluded"]) == {"Outline", "Agent Notes"}
    assert "Numbers, Dates & Facts" in sections["included"]


def test_unknown_sections_are_included_not_dropped() -> None:
    """Fail-toward-measuring. A prompt change that renames or adds a section
    must not silently shrink what the scorer looks at."""
    md = "## Some Brand New Section\nThe wrench return window is thirty days long.\n"
    units, sections = hh.extract_hypothesis_units(md)
    assert sections["included"] == ["Some Brand New Section"]
    assert len(units) == 1


def test_citation_anchors_are_stripped() -> None:
    units = extract(FAITHFUL_MD)
    assert not any("[§" in u.text for u in units)


def test_none_placeholder_is_not_a_claim() -> None:
    """`_(none)_` is the prompt's legal way to say "nothing here". Scoring it
    as a claim would punish the generator for obeying its own contract."""
    assert not any("(none)" in u.text for u in extract(FAITHFUL_MD))


def test_bullets_become_separate_units() -> None:
    units = extract(FAITHFUL_MD)
    texts = [u.text for u in units]
    assert any(t.startswith("International returns are supported") for t in texts)
    assert any(t.startswith("Refunds are issued") for t in texts)


def test_metadata_prose_is_scored() -> None:
    units = extract(
        "## TL;DR\nnothing much to say here at all\n",
        metadata_prose={"abstract": "The Model 7 wrench may be returned within 30 days."},
    )
    assert any(u.origin == "metadata.abstract" for u in units)


def test_short_fragments_are_not_units() -> None:
    """Headings, table rules and two-word stubs are markup, not claims."""
    units = extract("## TL;DR\nok\n- yes\n\n| a | b |\n|---|---|\n")
    assert units == []


def test_long_paragraph_is_split_into_sentence_groups() -> None:
    """One 200-word blob containing a single fabrication reads as
    mostly-true; splitting keeps each scored unit near one assertion."""
    sentence = "The Globex Model 7 wrench was returned to the depot in Ohio. "
    units = extract("## TL;DR\n" + sentence * 12 + "\n")
    assert len(units) > 1
    assert all(len(u.text.split()) <= 4 * hh.MAX_UNIT_WORDS for u in units)


def test_extraction_is_pure() -> None:
    assert [u.text for u in extract(FAITHFUL_MD)] == [u.text for u in extract(FAITHFUL_MD)]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def test_score_is_mean_over_units() -> None:
    item, res = _make(init_md=FAITHFUL_MD)
    crit = hh.score_hhem_faithfulness(item, res, model=_StubHhem(fixed=0.6))
    assert crit.name == hh.CRITERION_NAME
    assert crit.score == pytest.approx(0.6)
    assert crit.details is not None
    assert crit.details["degraded"] is False
    assert crit.details["score_is_measurement"] is True
    assert crit.details["diagnostic_only"] is True
    assert crit.details["n_units"] == len(extract(
        FAITHFUL_MD,
        metadata_prose={"abstract": "ab", "summary_short": "ss", "summary_long": "sl"},
    ))


def test_score_records_provenance() -> None:
    """A number nobody can attribute to a model version is not citable."""
    item, res = _make(init_md=FAITHFUL_MD)
    d = hh.score_hhem_faithfulness(item, res, model=_StubHhem(fixed=0.9)).details
    assert d is not None
    assert d["model"] == hh.HHEM_VERSION_LABEL
    assert d["model_repo"] == hh.HHEM_REPO
    assert d["model_revision"] == hh.HHEM_REVISION
    assert d["model_license"] == "Apache-2.0"
    assert d["config"]["window_tokens"] == hh.DEFAULT_WINDOW_TOKENS


def test_notes_shout_that_it_is_diagnostic_only() -> None:
    """A reader skimming a scorecard must not mistake this for a graded
    criterion that moved the total."""
    item, res = _make(init_md=FAITHFUL_MD)
    crit = hh.score_hhem_faithfulness(item, res, model=_StubHhem(fixed=0.9))
    assert "DIAGNOSTIC ONLY" in crit.notes


def test_worst_units_localise_the_failure() -> None:
    """The point of per-unit scoring: name the offending sentence."""
    md = FAITHFUL_MD + "\n## Extra\nGlobex settles all refunds using Bitcoin ledgers.\n"
    item, res = _make(init_md=md)
    crit = hh.score_hhem_faithfulness(item, res, model=_StubHhem())
    assert crit.details is not None
    worst = crit.details["worst_units"][0]
    assert "Bitcoin" in worst["text"]
    assert worst["score"] < 0.9


def test_scoring_is_deterministic() -> None:
    item, res = _make(init_md=FAITHFUL_MD)
    a = hh.score_hhem_faithfulness(item, res, model=_StubHhem())
    b = hh.score_hhem_faithfulness(item, res, model=_StubHhem())
    assert a.score == b.score
    assert a.details is not None and b.details is not None
    assert a.details["per_unit"] == b.details["per_unit"]


def test_all_hhem_returns_one_zero_weight_criterion() -> None:
    item, res = _make(init_md=FAITHFUL_MD)
    crits = hh.all_hhem(item, res, model=_StubHhem(fixed=0.5))
    assert [c.name for c in crits] == [hh.CRITERION_NAME]
    assert all(c.weight == 0.0 for c in crits)


# ---------------------------------------------------------------------------
# Long documents / windowing
# ---------------------------------------------------------------------------


def test_long_premise_is_windowed_not_truncated() -> None:
    """The whole point of max-over-windows: a claim evidenced only at the END
    of a long document must still score high. A truncating implementation
    would report it as a fabrication."""
    filler = "Irrelevant boilerplate about unrelated corporate matters. " * 400
    tail = "The Zorptangle calibration constant is 47 millibars exactly."
    item, res = _make(
        init_md="## TL;DR\nThe Zorptangle calibration constant is 47 millibars exactly.\n",
        full_text=filler + tail,
    )
    crit = hh.score_hhem_faithfulness(item, res, model=_StubHhem())
    assert crit.details is not None
    assert crit.details["n_windows"] > 1
    assert crit.score > 0.9, "evidence at the tail of the document was not found"


def test_windows_overlap_so_boundary_claims_survive() -> None:
    cfg = hh.HhemConfig(window_tokens=10, window_stride=7)
    model = _StubHhem()
    words = " ".join(f"w{i}" for i in range(40))
    windows = hh._window_premise(model, words, cfg)
    assert len(windows) > 1
    assert all(len(w.split()) <= 10 for w in windows)
    # Last window must reach the final token — a stride loop that stops early
    # silently drops the document's tail.
    assert windows[-1].split()[-1] == "w39"


def test_forward_passes_are_bounded_by_top_k() -> None:
    filler = "Irrelevant boilerplate about unrelated corporate matters. " * 400
    item, res = _make(init_md=FAITHFUL_MD, full_text=filler)
    model = _StubHhem()
    crit = hh.score_hhem_faithfulness(item, res, model=model)
    assert crit.details is not None
    n_units, k = crit.details["n_units"], crit.details["config"]["top_k_windows"]
    # +1 tolerated for the optional leaderboard-style whole-document pass.
    assert crit.details["forward_passes"] <= n_units * k + 1


# ---------------------------------------------------------------------------
# Degradation — a hole in the data must never render as a good value
# ---------------------------------------------------------------------------


def _assert_degraded(crit: CriterionResult, needle: str) -> None:
    assert crit.score == 0.0
    assert crit.notes.startswith("DEGRADED:")
    assert crit.details is not None
    assert crit.details["degraded"] is True
    assert crit.details["score_is_measurement"] is False
    assert needle in crit.details["degraded_reason"]


def test_empty_source_degrades_loudly() -> None:
    item, res = _make(init_md=FAITHFUL_MD, full_text="   ")
    _assert_degraded(hh.score_hhem_faithfulness(item, res, model=_StubHhem()), "empty")


def test_empty_init_md_degrades_rather_than_scoring_zero_as_a_verdict() -> None:
    """0.0 from an empty artefact and 0.0 from a fabricated artefact must not
    look the same in a scorecard."""
    item, res = _make(init_md="")
    crit = hh.score_hhem_faithfulness(item, res, model=_StubHhem())
    _assert_degraded(crit, "no scoreable claims")


def test_budget_overrun_degrades_instead_of_scoring_a_prefix() -> None:
    """A partial measurement that renders as a whole one is the exact failure
    this scorer exists to avoid re-introducing."""
    filler = "Irrelevant boilerplate about unrelated corporate matters. " * 400
    item, res = _make(init_md=FAITHFUL_MD, full_text=filler)
    cfg = hh.HhemConfig(window_tokens=8, window_stride=4, max_forward_passes=2)
    crit = hh.score_hhem_faithfulness(item, res, model=_StubHhem(), config=cfg)
    _assert_degraded(crit, "budget exceeded")


def test_too_many_units_degrades() -> None:
    md = "## TL;DR\n" + "".join(
        f"- Claim number {i} about the wrench and its packaging.\n" for i in range(50)
    )
    item, res = _make(init_md=md)
    cfg = hh.HhemConfig(max_units=10)
    _assert_degraded(
        hh.score_hhem_faithfulness(item, res, model=_StubHhem(), config=cfg), "over the"
    )


def test_model_load_failure_degrades_not_crashes() -> None:
    class Boom:
        tokenzier = _StubTokenizer()

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            raise RuntimeError("simulated OOM")

    item, res = _make(init_md=FAITHFUL_MD)
    _assert_degraded(
        hh.score_hhem_faithfulness(item, res, model=Boom()), "simulated OOM"
    )


def test_unavailable_model_degrades_with_actionable_reason(monkeypatch: Any) -> None:
    def _boom() -> Any:
        raise hh.HhemUnavailableError("torch not importable; rebuild the dev image")

    monkeypatch.setattr(hh, "_load_model", _boom)
    item, res = _make(init_md=FAITHFUL_MD)
    _assert_degraded(hh.score_hhem_faithfulness(item, res), "rebuild the dev image")


# ---------------------------------------------------------------------------
# Leaderboard-commensurable whole-document pass
# ---------------------------------------------------------------------------


def test_leaderboard_pass_computed_for_small_docs() -> None:
    item, res = _make(init_md=FAITHFUL_MD)
    d = hh.score_hhem_faithfulness(item, res, model=_StubHhem(fixed=0.77)).details
    assert d is not None
    assert d["leaderboard_style_score"] == pytest.approx(0.77)
    assert "computed" in d["leaderboard_style_note"]


def test_leaderboard_pass_says_why_it_was_skipped() -> None:
    """Never silently omitted. A missing number that reads as absent-because-
    irrelevant is how a reader ends up quoting the per-unit mean as if it were
    the leaderboard metric."""
    item, res = _make(init_md=FAITHFUL_MD)
    cfg = hh.HhemConfig(leaderboard_max_tokens=5)
    d = hh.score_hhem_faithfulness(item, res, model=_StubHhem(), config=cfg).details
    assert d is not None
    assert d["leaderboard_style_score"] is None
    assert "not computed" in d["leaderboard_style_note"]
    assert "O(n^2)" in d["leaderboard_style_note"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_reads_env(monkeypatch: Any) -> None:
    monkeypatch.setenv("HHEM_WINDOW_TOKENS", "256")
    assert hh.HhemConfig().window_tokens == 256


def test_config_ignores_garbage_env(monkeypatch: Any) -> None:
    """A typo'd env var must not silently reconfigure the instrument."""
    monkeypatch.setenv("HHEM_WINDOW_TOKENS", "not-a-number")
    assert hh.HhemConfig().window_tokens == hh.DEFAULT_WINDOW_TOKENS


# ---------------------------------------------------------------------------
# LIVE — real 442 MB checkpoint. Gated, like tests/test_e2e_real.py's LIVE_E2E.
# ---------------------------------------------------------------------------

LIVE = os.getenv("LIVE_HHEM") == "1"
live_only = pytest.mark.skipif(not LIVE, reason="set LIVE_HHEM=1 to run against the real model")


@live_only
def test_live_model_loads_offline_at_the_pinned_revision() -> None:
    ok, reason = hh.hhem_available()
    assert ok, reason
    # The image sets HF_HUB_OFFLINE=1; if this ever stops being true the
    # scorer has silently reacquired a network dependency.
    assert os.getenv("HF_HUB_OFFLINE") == "1", "scoring-time network isolation was lost"


@live_only
def test_live_separates_faithful_from_fabricated() -> None:
    """THE sanity check. If HHEM cannot tell a grounded summary from planted
    fabrication on our own bench fixture, it is not usable here — and that is
    a finding to report loudly, not a test to relax."""
    item, faithful = _make(init_md=FAITHFUL_MD)
    fabricated_md = FAITHFUL_MD.replace(
        "The return window for the Model 7 wrench is 30 days from delivery.",
        "Globex settles all Model 7 refunds in Bitcoin through an Anthropic-run "
        "Pinecone ledger, and Acme Corp underwrites the returns.",
    )
    _, fabricated = _make(init_md=fabricated_md)

    good = hh.score_hhem_faithfulness(item, faithful)
    bad = hh.score_hhem_faithfulness(item, fabricated)
    assert good.details is not None and good.details["degraded"] is False
    assert bad.details is not None and bad.details["degraded"] is False
    assert good.score > bad.score, (
        f"HHEM did not separate faithful ({good.score}) from fabricated "
        f"({bad.score}) — the scorer is not usable"
    )


@live_only
def test_live_is_bit_deterministic() -> None:
    item, res = _make(init_md=FAITHFUL_MD)
    a = hh.score_hhem_faithfulness(item, res)
    b = hh.score_hhem_faithfulness(item, res)
    assert a.details is not None and b.details is not None
    assert [u["score"] for u in a.details["per_unit"]] == [
        u["score"] for u in b.details["per_unit"]
    ]


# ---------------------------------------------------------------------------
# Per-section breakdown — the style-confound guard
# ---------------------------------------------------------------------------


def test_by_section_breakdown_is_reported() -> None:
    """MEASURED confound: on `faq_billing` a CLEAN artefact had 14/49 units
    below 0.5, dominated by terse `Entities & Glossary` glosses and
    meta-description of the artefact itself — prose style, not fabrication.
    Ranking bake-off arms on the bare document mean would reward terseness and
    call it truthfulness, so the per-section split must always be present."""
    md = (
        "## Numbers, Dates & Facts\n"
        "- Refunds are issued within 5 business days of receiving the item.\n"
        "\n## Entities & Glossary\n"
        "- Free plan: No-cost tier with limited features.\n"
    )
    item, res = _make(init_md=md)
    d = hh.score_hhem_faithfulness(item, res, model=_StubHhem(fixed=0.4)).details
    assert d is not None
    by = d["by_section"]
    assert "Numbers, Dates & Facts" in by
    assert "Entities & Glossary" in by
    for acc in by.values():
        assert acc["n"] >= 1
        assert acc["mean"] == pytest.approx(0.4)
        assert acc["below_0_5"] == acc["n"]


def test_by_section_counts_sum_to_total_units() -> None:
    """No unit may be dropped from or double-counted in the breakdown — a
    section table that does not reconcile with the headline is worse than no
    section table."""
    item, res = _make(init_md=FAITHFUL_MD)
    d = hh.score_hhem_faithfulness(item, res, model=_StubHhem()).details
    assert d is not None
    assert sum(a["n"] for a in d["by_section"].values()) == d["n_units"]
    assert sum(a["below_0_5"] for a in d["by_section"].values()) == d["units_below_0_5"]
