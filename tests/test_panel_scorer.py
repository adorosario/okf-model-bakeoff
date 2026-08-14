"""The SSR synthetic rater panel: instrument tests.

These tests never make a live API call. The rater model and the embedder are
BOTH injected stubs, which is possible because `run_panel` /
`score_panel_posthoc` take `caller=` and `embedder=` — the same discipline
`tests/test_hhem_wiring.py` uses to drive HHEM without the 442 MB checkpoint.

The one test that touches the real instrument is gated on `LIVE_PANEL=1`,
mirroring `LIVE_HHEM` / `LIVE_E2E`.

What is being pinned here is not "the panel returns numbers". It is the set
of properties that make those numbers mean something:

  * the prompt never asks for a rating (the premise of SSR), and the leak
    detector that enforces it works in both directions;
  * the anchor grid is complete and on the same 5 bins the judge calibration
    machinery uses, or loading raises;
  * an impression that cannot be parsed, or a rater that ran out of budget,
    DEGRADES rather than being mapped to whichever anchor is nearest the void;
  * the post-hoc pass refuses a drifted corpus, records unscoreable documents
    with reasons, adds no rubric criterion, and RENAMES the calibration
    blocker instead of clearing it.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from customgpt_indexer.bench.scorers import panel as panel_mod
from customgpt_indexer.bench.scorers.panel import (
    ANCHOR_LEVELS,
    HONEST_FRAME,
    JUDGE_BLOCKER_PREFIX,
    METHOD_LABEL,
    PANEL_BLOCKER_PREFIX,
    PANEL_CRITERIA,
    PANEL_SYSTEM,
    PanelConfig,
    PanelDataError,
    PanelReply,
    PanelUnavailableError,
    agreement,
    build_user_prompt,
    cosine,
    detect_rating_leak,
    excerpt_source,
    load_anchors,
    load_personas,
    map_to_anchor,
    parse_impression,
    run_panel,
    score_panel_posthoc,
    validate_anchors,
)

# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class StubEmbedder:
    """Deterministic, hash-seeded, and CONTROLLABLE.

    `steer` maps a substring to a level; any text containing that substring
    embeds close to that level's anchor. Everything else gets an
    orthogonal-ish hash vector. This lets a test say "this impression should
    land on 0.25" without needing a real semantic model, while still driving
    the genuine cosine/argmax/margin code path."""

    model = "stub-embed"
    DIM = 16

    def __init__(self, steer: dict[str, float] | None = None) -> None:
        self.steer = steer or {}
        self.calls = 0
        self.texts: list[str] = []

    @staticmethod
    def _basis(level: float) -> list[float]:
        idx = ANCHOR_LEVELS.index(level)
        return [1.0 if i == idx else 0.0 for i in range(StubEmbedder.DIM)]

    def _hash_vec(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [(h[i % len(h)] / 255.0) * 0.05 for i in range(self.DIM)]

    async def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        self.calls += 1
        self.texts.extend(texts)
        vectors: list[list[float]] = []
        for t in texts:
            vec = self._hash_vec(t)
            level = self._level_for(t)
            if level is not None:
                base = self._basis(level)
                vec = [b + v for b, v in zip(base, vec, strict=True)]
            vectors.append(vec)
        return vectors, sum(max(1, len(t) // 4) for t in texts)

    def _level_for(self, text: str) -> float | None:
        for needle, level in self.steer.items():
            if needle.lower() in text.lower():
                return level
        return None


def anchor_steer(anchors: Any) -> dict[str, float]:
    """Steer every real anchor + probe onto its own level, so the stub
    embedder behaves like a perfectly-discriminating embedding model."""
    steer: dict[str, float] = {}
    for level_anchors in anchors.by_criterion.values():
        for a in level_anchors:
            steer[a.text] = a.level
            for p in a.probes:
                steer[p] = a.level
    return steer


class StubCaller:
    """Returns a scripted impression per persona id."""

    def __init__(self, by_persona: dict[str, str] | None = None,
                 default: str = "", fail: set[str] | None = None,
                 finish_reason: str | None = None) -> None:
        self.by_persona = by_persona or {}
        self.default = default or (
            "WHAT IT SAYS:\nSolid, nothing invented as far as I can tell.\n\n"
            "WHAT IT CARRIES OVER:\nEverything I would have needed is here.\n"
        )
        self.fail = fail or set()
        self.finish_reason = finish_reason
        self.calls: list[str] = []

    async def __call__(self, *, system: str, user: str,
                       max_output_tokens: int) -> PanelReply:
        # The persona block is the last thing in the user prompt.
        who = user.rsplit("as ", 1)[-1].strip().rstrip(".")
        self.calls.append(user)
        if who in self.fail:
            raise RuntimeError(f"boom for {who}")
        text = self.by_persona.get(who, self.default)
        return PanelReply(
            text=text, tokens_in=1000, tokens_out=200,
            cached_tokens=(500 if len(self.calls) > 1 else 0),
            model="stub-panel-model", finish_reason=self.finish_reason,
        )


@pytest.fixture()
def anchors():  # type: ignore[no-untyped-def]
    return load_anchors()


@pytest.fixture()
def personas():  # type: ignore[no-untyped-def]
    return load_personas()[1]


# ---------------------------------------------------------------------------
# 1. The premise: free text first, never a number
# ---------------------------------------------------------------------------


def test_prompt_never_asks_for_a_rating() -> None:
    """SSR's whole claim is that a direct 1-5 rating is garbage. If the prompt
    asks for one, this file is an expensive re-implementation of the thing it
    was built to replace."""
    lowered = PANEL_SYSTEM.lower()
    for forbidden in (
        "on a scale", "scale of 1", "1-5", "1 to 5", "1-10", "rate the",
        "give a score", "assign a score", "out of 10", "out of five",
        "how would you rate", "star",
    ):
        assert forbidden not in lowered, f"prompt leaks a rating frame: {forbidden!r}"
    # The single negative constraint is REQUIRED: without it the leak detector
    # is measuring nothing, since nothing ever told the rater not to.
    assert "do not express your impression as a number" in lowered


def test_no_persona_leaks_a_rating_frame() -> None:
    """Conditioning is load-bearing; a persona that mentions scoring converts
    a professional reader into an evaluator working a rubric."""
    raw = panel_mod.DEFAULT_PERSONAS_PATH.read_text(encoding="utf-8").lower()
    body = raw.split("personas:", 1)[-1]
    for word in panel_mod.RATING_FRAME_WORDS:
        assert word not in body, f"persona file leaks a rating frame: {word!r}"


def test_anchors_are_not_rubric_language() -> None:
    """Anchors must read like something a rater would say. Rubric vocabulary
    sits nowhere near a real impression in embedding space."""
    anchors = load_anchors()
    for level_anchors in anchors.by_criterion.values():
        for a in level_anchors:
            low = a.text.lower()
            for word in ("criterion", "rubric", "score", "rating", "grade",
                         "satisfies", "meets the", "level of"):
                assert word not in low, f"anchor {a.criterion}@{a.level} is rubric language"


def test_personas_are_seven_and_odd_and_distinct(personas: Any) -> None:
    """Odd keeps the median ON the grid. Distinct lenses are the parameter the
    SSR result says accuracy collapses without."""
    assert len(personas) == 7
    assert len(personas) % 2 == 1
    assert len({p.id for p in personas}) == 7
    assert len({p.lens for p in personas}) == 7
    # Opposite failure modes must both be represented, or the panel agrees for
    # the wrong reason.
    ids = {p.id for p in personas}
    assert {"fact_checker", "investigative_journalist"} <= ids
    for p in personas:
        assert len(p.background.split()) > 60, f"{p.id} is barely conditioned"


# ---------------------------------------------------------------------------
# 2. Leak detection: both directions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "Honestly I would give it a 4/5 overall.",
    "On a scale of 1 to 5 this is middling.",
    "I would score this highly.",
    "It is a 7 out of 10 for me.",
    "My rating: fine.",
    "I'd give it about 80%",
])
def test_rating_leak_is_detected(text: str) -> None:
    assert detect_rating_leak(text), f"missed a leak in {text!r}"


@pytest.mark.parametrize("text", [
    "The note says revenue grew 12 percent, which matches the source.",
    "It quotes the 512-token limit correctly and cites the 2026 filing date.",
    "Three of the four exceptions in section 4.2 are missing entirely.",
    "It gets the March 14 board date right.",
])
def test_legitimate_document_numbers_are_not_leaks(text: str) -> None:
    """A rater quoting the document's own numbers is doing its job. A leak
    detector that fires on those is an alarm nobody will read."""
    assert detect_rating_leak(text) == []


# ---------------------------------------------------------------------------
# 3. Anchors: the ruler must be complete and on the judge's grid
# ---------------------------------------------------------------------------


def test_anchor_grid_matches_the_judge_binning(anchors: Any) -> None:
    """`calibrate._bin_score(n_bins=5)` is what the human-calibration path
    would have used. Both sides must land on the same bins or the kappa
    between them is measuring the mismatch."""
    from customgpt_indexer.bench.calibrate import _bin_score

    assert set(anchors.by_criterion) == set(PANEL_CRITERIA)
    for criterion in PANEL_CRITERIA:
        levels = [a.level for a in anchors.by_criterion[criterion]]
        assert levels == list(ANCHOR_LEVELS)
    # Each grid point maps to its own distinct bin, 0..4.
    bins = [_bin_score(lvl, n_bins=len(ANCHOR_LEVELS)) for lvl in ANCHOR_LEVELS]
    assert bins == [0, 1, 2, 3, 4]


def test_every_level_carries_holdout_probes(anchors: Any) -> None:
    """`anchor_probe_accuracy` is the number that decides whether anything
    downstream is a measurement. Without probes it cannot be computed."""
    for level_anchors in anchors.by_criterion.values():
        for a in level_anchors:
            assert len(a.probes) >= 2, f"{a.criterion}@{a.level} has too few probes"
            assert a.text not in a.probes, "a probe must be HELD OUT, not the anchor itself"


def test_prompt_block_names_match_the_parser(anchors: Any) -> None:
    """The anchor file says which impression block each criterion is read
    from. If those keys drift from `parse_impression`, every criterion is
    mapped against the wrong paragraph — and the margin still looks fine."""
    parsed = parse_impression(
        "WHAT IT SAYS:\nalpha\n\nWHAT IT CARRIES OVER:\nbeta\n")
    assert set(anchors.prompt_block.values()) <= set(parsed)


def test_missing_anchor_level_raises(tmp_path: Path, anchors: Any) -> None:
    raw = yaml.safe_load(panel_mod.DEFAULT_ANCHORS_PATH.read_text(encoding="utf-8"))
    raw["criteria"]["faithfulness"]["levels"] = [
        lv for lv in raw["criteria"]["faithfulness"]["levels"] if lv["level"] != 0.5
    ]
    p = tmp_path / "anchors.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(PanelDataError, match="missing anchors for level"):
        load_anchors(p)


def test_off_grid_anchor_level_raises(tmp_path: Path) -> None:
    raw = yaml.safe_load(panel_mod.DEFAULT_ANCHORS_PATH.read_text(encoding="utf-8"))
    raw["criteria"]["coverage"]["levels"].append(
        {"level": 0.6, "anchor": "somewhere in between", "probes": ["x"]})
    p = tmp_path / "anchors.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(PanelDataError, match="off-grid"):
        load_anchors(p)


def test_missing_anchor_file_raises_rather_than_defaulting(tmp_path: Path) -> None:
    """There is no default ruler. Same rule as `price()`: no fallback rate."""
    with pytest.raises(PanelDataError, match="cannot read anchor file"):
        load_anchors(tmp_path / "nope.yaml")


def test_missing_persona_file_raises_rather_than_defaulting(tmp_path: Path) -> None:
    with pytest.raises(PanelDataError, match="cannot read persona file"):
        load_personas(tmp_path / "nope.yaml")


# ---------------------------------------------------------------------------
# 4. Parsing an impression
# ---------------------------------------------------------------------------


def test_parse_impression_splits_both_blocks() -> None:
    out = parse_impression(
        "WHAT IT SAYS:\nThe dates check out.\n\n"
        "WHAT IT CARRIES OVER:\nThe caveats are gone.\n")
    assert out["what_it_says"] == "The dates check out."
    assert out["what_it_carries_over"] == "The caveats are gone."


def test_parse_impression_tolerates_markdown_and_case() -> None:
    out = parse_impression(
        "**what it says**\nfine\n\n## What It Carries Over:\nthin\n")
    assert out["what_it_says"] == "fine"
    assert out["what_it_carries_over"] == "thin"


def test_unparseable_reply_yields_nothing_rather_than_one_blob() -> None:
    """Feeding the whole reply to both anchor sets produces two numbers with
    no meaning and two perfectly healthy-looking margins."""
    assert parse_impression("I thought it was pretty good overall.") == {}


# ---------------------------------------------------------------------------
# 5. The similarity map
# ---------------------------------------------------------------------------


def test_cosine_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])


def test_cosine_of_zero_vector_is_nan_not_zero() -> None:
    """A zero vector has no direction. Returning 0.0 would make it merely
    'dissimilar to everything' and it would still win an argmax somewhere."""
    assert math.isnan(cosine([0.0, 0.0], [1.0, 0.0]))


def _anchors_and_vectors(anchors: Any, criterion: str) -> tuple[Any, list[list[float]]]:
    lv = anchors.by_criterion[criterion]
    vecs = [StubEmbedder._basis(a.level) for a in lv]
    return lv, vecs


def test_map_picks_the_nearest_anchor_and_reports_the_margin(anchors: Any) -> None:
    lv, vecs = _anchors_and_vectors(anchors, "faithfulness")
    # A vector pointing almost entirely at the 0.25 basis.
    target = [0.0] * StubEmbedder.DIM
    target[ANCHOR_LEVELS.index(0.25)] = 1.0
    target[ANCHOR_LEVELS.index(0.5)] = 0.2
    m = map_to_anchor(target, lv, vecs)
    assert m.level == 0.25
    assert m.runner_up_level == 0.5
    assert m.margin is not None and m.margin > 0.5
    assert not m.ambiguous


def test_near_equidistant_impression_is_flagged_not_rounded(anchors: Any) -> None:
    """The coin-flip case. Silently rounding it is exactly the failure this
    repo keeps finding: a guess rendered as a measurement."""
    lv, vecs = _anchors_and_vectors(anchors, "coverage")
    target = [0.0] * StubEmbedder.DIM
    target[ANCHOR_LEVELS.index(0.5)] = 1.0
    target[ANCHOR_LEVELS.index(0.75)] = 0.999
    m = map_to_anchor(target, lv, vecs)
    assert m.margin is not None and m.margin < panel_mod.DEFAULT_AMBIGUOUS_MARGIN
    assert m.ambiguous is True
    assert m.as_dict()["ambiguous"] is True


def test_ties_break_toward_the_lower_level(anchors: Any) -> None:
    """Stated bias: when the instrument cannot separate two adjacent levels,
    be pessimistic. A wrongly-flagged artifact gets a human read; a wrongly
    cleared one does not."""
    lv, vecs = _anchors_and_vectors(anchors, "faithfulness")
    target = [0.0] * StubEmbedder.DIM
    target[ANCHOR_LEVELS.index(0.5)] = 1.0
    target[ANCHOR_LEVELS.index(0.75)] = 1.0
    m = map_to_anchor(target, lv, vecs)
    assert m.level == 0.5


def test_weighted_level_is_reported_alongside_the_snapped_one(anchors: Any) -> None:
    lv, vecs = _anchors_and_vectors(anchors, "coverage")
    target = [0.0] * StubEmbedder.DIM
    target[ANCHOR_LEVELS.index(0.5)] = 1.0
    target[ANCHOR_LEVELS.index(0.75)] = 0.9
    m = map_to_anchor(target, lv, vecs)
    assert m.level == 0.5
    assert 0.5 < m.weighted_level < 0.75


# ---------------------------------------------------------------------------
# 6. The instrument self-check
# ---------------------------------------------------------------------------


def test_validate_anchors_measures_probe_recovery(anchors: Any) -> None:
    emb = StubEmbedder(steer=anchor_steer(anchors))
    health = asyncio.run(validate_anchors(anchors, emb))
    assert health["n_probes"] == sum(
        len(a.probes) for lv in anchors.by_criterion.values() for a in lv)
    assert health["anchor_probe_accuracy"] == 1.0
    assert health["passed"] is True
    assert health["chance_accuracy"] == pytest.approx(0.2)
    assert len(health["probes"]) == health["n_probes"]


def test_a_blind_embedder_fails_the_probe_check(anchors: Any) -> None:
    """An embedder that cannot tell the levels apart must NOT quietly produce
    plausible panel scores."""
    emb = StubEmbedder(steer={})  # hash noise only
    health = asyncio.run(validate_anchors(anchors, emb))
    assert health["anchor_probe_accuracy"] < panel_mod.MIN_PROBE_ACCURACY
    assert health["passed"] is False


# ---------------------------------------------------------------------------
# 7. Rating one document
# ---------------------------------------------------------------------------

_SOURCE = (
    "The quarterly report states that revenue grew by twelve percent. "
    "The board approved the dividend on the fourteenth of March. "
) * 40
_INIT_MD = "# Quarterly Report\n\nRevenue grew twelve percent; dividend approved 14 March.\n"


def _run(caller: Any, emb: Any, personas: Any, anchors: Any, **kw: Any) -> Any:
    return asyncio.run(run_panel(
        doc_id="doc_a", source_text=kw.pop("source_text", _SOURCE),
        init_md=kw.pop("init_md", _INIT_MD), caller=caller, embedder=emb,
        personas=personas, anchor_set=anchors, **kw))


def test_panel_median_is_the_score_and_dispersion_is_emitted(
    personas: Any, anchors: Any,
) -> None:
    """Seven raters, four of whom say 'excellent' and three 'mixed': the
    median is the score and the SPREAD is reported beside it."""
    hi = ("WHAT IT SAYS:\nGLOWING nothing invented.\n\n"
          "WHAT IT CARRIES OVER:\nGLOWING everything is here.\n")
    mid = ("WHAT IT SAYS:\nMIXED some of it I cannot stand up.\n\n"
           "WHAT IT CARRIES OVER:\nMIXED half the source is missing.\n")
    by_persona = {}
    for i, p in enumerate(personas):
        by_persona[p.name] = hi if i < 4 else mid
    emb = StubEmbedder(steer={**anchor_steer(anchors), "GLOWING": 1.0, "MIXED": 0.5})
    v = _run(StubCaller(by_persona=by_persona), emb, personas, anchors)

    assert v.degraded is False
    for criterion in PANEL_CRITERIA:
        assert v.scores[criterion] == 1.0                      # median of 1,1,1,1,.5,.5,.5
        d = v.dispersion[criterion]
        assert d["n_raters"] == 7
        assert d["min"] == 0.5 and d["max"] == 1.0
        assert d["range"] == 0.5
        assert d["high_dispersion"] is True
        assert d["n_distinct_levels"] == 2
        assert set(d["levels_by_persona"]) == {p.id for p in personas}


def test_every_raw_impression_is_retained_for_audit(
    personas: Any, anchors: Any,
) -> None:
    """The panel's value over a single judge is that a human can see WHY. A
    truncated impression makes the number unauditable."""
    emb = StubEmbedder(steer=anchor_steer(anchors))
    v = _run(StubCaller(), emb, personas, anchors)
    assert len(v.raters) == 7
    for r in v.raters:
        assert r["ok"] is True
        assert r["impressions"]["what_it_says"]
        assert r["impressions"]["what_it_carries_over"]
        assert r["raw_reply"]
        assert set(r["mappings"]) == set(PANEL_CRITERIA)


def test_prompt_block_drift_fails_the_rater_not_the_run(
    tmp_path: Path, personas: Any,
) -> None:
    """If the anchor file's `prompt_block` ever stops matching the parser's
    keys, the impression text is empty — and an empty string is rejected by the
    embeddings API, which would kill an entire multi-document pass over a
    config typo. Fail the rater instead, with the mismatch named."""
    raw = yaml.safe_load(panel_mod.DEFAULT_ANCHORS_PATH.read_text(encoding="utf-8"))
    raw["criteria"]["coverage"]["prompt_block"] = "what_it_omits"
    p = tmp_path / "anchors.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    drifted = load_anchors(p)
    v = _run(StubCaller(), StubEmbedder(steer=anchor_steer(drifted)), personas, drifted)
    assert v.degraded is True
    assert "what_it_omits" in (v.degraded_reason or "")


def test_a_rating_leak_is_reported_not_silently_accepted(
    personas: Any, anchors: Any,
) -> None:
    leaky = ("WHAT IT SAYS:\nI would give it a 4/5, honestly.\n\n"
             "WHAT IT CARRIES OVER:\nEverything I needed is here.\n")
    emb = StubEmbedder(steer=anchor_steer(anchors))
    v = _run(StubCaller(by_persona={personas[0].name: leaky}), emb, personas, anchors)
    leaks = [r for r in v.raters if r.get("rating_leaks")]
    assert len(leaks) == 1
    assert "x_out_of_y" in leaks[0]["rating_leaks"]["faithfulness"]
    assert v.telemetry["n_rating_leaks"] == 1


def test_one_failed_rater_does_not_lose_the_panel(personas: Any, anchors: Any) -> None:
    emb = StubEmbedder(steer=anchor_steer(anchors))
    v = _run(StubCaller(fail={personas[0].name}), emb, personas, anchors)
    assert v.degraded is False
    assert v.telemetry["n_raters_failed"] == 1
    assert v.dispersion["faithfulness"]["n_raters"] == 6


def test_all_raters_failing_degrades_with_no_score(personas: Any, anchors: Any) -> None:
    """No score at all — not 0.0. The panel emits no CriterionResult, so it
    can express 'not measured' natively, and a None cannot be mistaken for a
    bad document."""
    emb = StubEmbedder(steer=anchor_steer(anchors))
    v = _run(StubCaller(fail={p.name for p in personas}), emb, personas, anchors)
    assert v.degraded is True
    assert all(s is None for s in v.scores.values())
    assert "no rater produced a usable impression" in (v.degraded_reason or "")


def test_reasoning_budget_exhaustion_degrades_that_rater(
    personas: Any, anchors: Any,
) -> None:
    """A reasoning model that spends its whole budget thinking returns empty
    text with finish_reason='length'. Mapping that empty string would place it
    at whichever anchor is nearest the void."""
    emb = StubEmbedder(steer=anchor_steer(anchors))
    v = _run(StubCaller(by_persona={p.name: "" for p in personas},
                        finish_reason="length"), emb, personas, anchors)
    assert v.degraded is True
    assert "reasoning budget was exhausted" in (v.degraded_reason or "")


@pytest.mark.parametrize(("kwargs", "expect"), [
    ({"source_text": "  "}, "source text is empty"),
    ({"init_md": ""}, "init.md is empty"),
    ({"init_md": "word " * 40_000}, "over the"),
])
def test_unrateable_inputs_degrade(personas: Any, anchors: Any,
                                   kwargs: dict, expect: str) -> None:
    emb = StubEmbedder(steer=anchor_steer(anchors))
    v = _run(StubCaller(), emb, personas, anchors, **kwargs)
    assert v.degraded is True
    assert expect in (v.degraded_reason or "")
    assert all(s is None for s in v.scores.values())


def test_cost_is_priced_through_the_ledger(personas: Any, anchors: Any) -> None:
    """Cost comes from `models.price()` on a real rate row, not from a number
    invented here — and the embedding leg is stamped with where its rate came
    from, because the price book has no embedding row."""
    emb = StubEmbedder(steer=anchor_steer(anchors))
    v = _run(StubCaller(), emb, personas, anchors, config=PanelConfig())
    cost = v.cost
    assert cost["n_calls"] == 7
    assert cost["n_unpriced_calls"] == 0
    assert cost["panel_cost_usd"] > 0
    assert cost["cost_confidence"] == "priced"
    assert "model_rates.yaml" in "".join(
        r["rate_source"] for r in v.raters if r.get("rate_source"))
    assert "panel.py:EMBED_RATE_USD_PER_MTOK" in cost["embedding_rate_source"]
    # Embedding is ~3 orders of magnitude below the reasoning calls; if that
    # ever inverts, the cost story in the docstring is wrong.
    assert cost["embedding_cost_usd"] < cost["panel_cost_usd"] / 100


def test_shared_prefix_precedes_the_persona(personas: Any, anchors: Any) -> None:
    """Caching AND conditioning both depend on this ordering."""
    p = personas[0]
    prompt = build_user_prompt(source="SRC", init_md="NOTE", persona=p)
    assert prompt.index("SRC") < prompt.index("NOTE") < prompt.index(p.background[:40])
    assert prompt.rstrip().endswith(f"as {p.name}.")


def test_source_excerpt_takes_a_tail_and_reports_the_fraction() -> None:
    """Head-only truncation biases coverage upward: the panel never sees what
    it is missing."""
    text = "HEAD_MARKER " + ("filler words here " * 20_000) + " TAIL_MARKER"
    excerpt, telem = excerpt_source(text, budget_tokens=500, head_fraction=0.65)
    assert "HEAD_MARKER" in excerpt
    assert "TAIL_MARKER" in excerpt
    assert telem["source_excerpted"] is True
    assert 0.0 < telem["source_fraction_shown"] < 0.1
    assert "omitted" in excerpt


# ---------------------------------------------------------------------------
# 8. Agreement statistics
# ---------------------------------------------------------------------------


def test_perfect_agreement_is_kappa_one() -> None:
    a = agreement([0.1, 0.4, 0.6, 0.9], [0.1, 0.4, 0.6, 0.9])
    assert a["quadratic_kappa"] == 1.0
    assert a["status"] == "high_agreement"


def test_degenerate_agreement_is_none_not_one() -> None:
    """Every rating in one bin: kappa is mathematically undefined. Reporting
    1.0 there would claim perfect agreement from a measurement that made no
    distinctions at all."""
    a = agreement([1.0] * 5, [1.0] * 5)
    assert a["quadratic_kappa"] is None
    assert a["status"] == "degenerate"


def test_one_constant_side_is_degenerate_not_poor_agreement() -> None:
    """MEASURED on this repo's corpus: a constant rater makes the estimator
    return EXACTLY 0.0, which reads as 'these two disagree at chance level'
    when what happened is that one of them made no distinctions. The headline
    field must be None so it cannot be quoted as agreement."""
    # Judge constant — the column cannot be validated by ANYTHING.
    a = agreement([1.0] * 5, [0.5, 0.75, 1.0, 0.25, 0.5])
    assert a["status"] == "degenerate"
    assert a["quadratic_kappa"] is None
    assert a["raw_quadratic_kappa"] == 0.0
    assert a["collapsed_side"] == "judge"
    assert "human annotation would not rescue it" in a["degenerate_reason"]

    # Panel constant — an instrument failure, and it must say so rather than
    # implying the judge is wrong.
    b = agreement([0.2, 0.5, 0.9, 1.0, 0.6], [0.5] * 5)
    assert b["status"] == "degenerate"
    assert b["quadratic_kappa"] is None
    assert b["collapsed_side"] == "panel"
    assert "instrument failure" in b["degenerate_reason"]


def test_agreement_carries_the_method_caveat_on_every_result() -> None:
    a = agreement([0.2, 0.9], [0.3, 0.8])
    assert "NOT WITH HUMANS" in a["interpretation"]
    assert a["small_sample_caveat"] is not None


def test_agreement_rejects_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="align positionally"):
        agreement([0.5], [0.5, 0.5])


# ---------------------------------------------------------------------------
# 9. Post-hoc wiring
# ---------------------------------------------------------------------------


def _payload(doc_id: str) -> Any:
    from customgpt_indexer.models import (
        ExtractionMetadata,
        GenerateRequest,
        SourceDescriptor,
    )
    return GenerateRequest(
        document_id="01HXTEST00000000000000", project_id=1, page_id=1,
        source=SourceDescriptor(type="md", filename=f"{doc_id}.md",
                                mimetype="text/markdown", bytes=12, sha256="0" * 64),
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
        full_text=_SOURCE,
    )


def _generate_result() -> Any:
    from customgpt_indexer.models import (
        DocumentMetadata,
        GenerateResult,
        GenerationStats,
        build_ledger_entry,
    )
    now = datetime.now(tz=UTC)
    entry = build_ledger_entry(step="extract", provider="azure",
                               model="gpt-4.1-mini", tokens_in=100, tokens_out=10)
    return GenerateResult(
        document_id="01HXTEST00000000000000",
        metadata=DocumentMetadata(
            document_id="01HXTEST00000000000000", project_id=1, page_id=1,
            pipeline_version="t", source_type="md", source_uri="d.md",
            source_mimetype="text/markdown", source_bytes=10, file_sha256="0" * 64,
            extraction_tool="raw-md", original_format="text/markdown",
            ingest_timestamp=now, title="Quarterly Report",
            abstract="Revenue grew twelve percent.",
            summary_short="Revenue grew twelve percent.",
            summary_long="Dividend approved 14 March.",
            document_type="report", domain="operations",
        ),
        init_md=_INIT_MD, init_md_token_count=42,
        generation=GenerationStats(
            started_at=now, finished_at=now, models_used=["openai:gpt-5.6-luna"],
            tokens_in=100, tokens_out=10, cost_usd=entry.cost_usd,
            billable_cost_usd=entry.cost_usd, cost_lower_bound_usd=entry.cost_usd or 0.0,
            cache_hit=False, ledger=[entry], unpriced_calls=0,
        ),
    )


def _fake_run(tmp_path: Path, doc_ids: list[str], *,
              judge_scores: dict[str, tuple[float, float]] | None = None,
              blockers: list[str] | None = None) -> tuple[Path, Path]:
    root = tmp_path / "dataset"
    run_dir = tmp_path / "runs" / "tagged"
    (run_dir / "outputs").mkdir(parents=True)
    per_doc: dict[str, str] = {}
    rows: list[dict] = []
    for doc_id in doc_ids:
        (root / doc_id).mkdir(parents=True, exist_ok=True)
        (root / doc_id / "payload.json").write_text(
            _payload(doc_id).model_dump_json(indent=2), encoding="utf-8")
        (root / doc_id / "gold.yaml").write_text(
            f"doc_id: {doc_id}\ndifficulty: easy\n", encoding="utf-8")
        (run_dir / "outputs" / f"{doc_id}.json").write_text(
            _generate_result().model_dump_json(indent=2), encoding="utf-8")
        per_doc[doc_id] = panel_mod._doc_digest(root, doc_id)
        f, c = (judge_scores or {}).get(doc_id, (0.9, 0.9))
        rows.append({
            "doc_id": doc_id, "status": "ok",
            "models_used": ["openai:gpt-5.6-luna"],
            "criteria": [
                {"name": "faithfulness", "score": f, "weight": 0.25,
                 "details": {"degraded": False}},
                {"name": "coverage", "score": c, "weight": 0.25,
                 "details": {"degraded": False}},
            ],
        })
    scorecard = {
        "tag": "tagged",
        "provenance": {
            "corpus": {"dataset_root": str(root), "per_doc_sha256": per_doc},
            "blockers": list(blockers if blockers is not None else [
                "worktree_dirty: produced from uncommitted code",
                f"{JUDGE_BLOCKER_PREFIX}: no human-vs-judge kappa exists, so the "
                "0.50-weight judge criteria are unvalidated",
            ]),
            "citable": False,
        },
        "rows": rows,
    }
    (run_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return root, run_dir


def _posthoc(run_dir: Path, anchors: Any, **kw: Any) -> dict:
    emb = kw.pop("embedder", None) or StubEmbedder(steer=anchor_steer(anchors))
    caller = kw.pop("caller", None) or StubCaller()
    return score_panel_posthoc(run_dir, caller=caller, embedder=emb, **kw)


def test_posthoc_scores_saved_outputs_and_writes_panel_json(
    tmp_path: Path, anchors: Any,
) -> None:
    _, run_dir = _fake_run(tmp_path, ["doc_a", "doc_b"])
    summary = _posthoc(run_dir, anchors)
    assert summary["status"] == "scored_post_hoc"
    assert summary["n_scored"] == 2
    assert summary["method"] == METHOD_LABEL
    assert set(summary["per_doc"]) == {"doc_a", "doc_b"}
    written = json.loads((run_dir / "panel.json").read_text(encoding="utf-8"))
    assert written["anchor_health"]["passed"] is True
    assert written["honest_frame"] == HONEST_FRAME
    assert written["cost_usd_per_doc"] is not None


def test_posthoc_renames_the_blocker_and_never_clears_it(
    tmp_path: Path, anchors: Any,
) -> None:
    """The user approved REPLACING the blocker with a renamed one carrying the
    method — not silently satisfying the old one. `citable` must stay False."""
    _, run_dir = _fake_run(tmp_path, ["doc_a", "doc_b"])
    _posthoc(run_dir, anchors)
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    blockers = sc["provenance"]["blockers"]
    assert not any(b.startswith(JUDGE_BLOCKER_PREFIX) for b in blockers)
    replacement = [b for b in blockers if b.startswith(PANEL_BLOCKER_PREFIX)]
    assert len(replacement) == 1
    assert "SYNTHETIC" in replacement[0]
    assert "NOT human validation" in replacement[0]
    assert sc["provenance"]["citable"] is False
    # The unrelated blocker survives untouched.
    assert any(b.startswith("worktree_dirty") for b in blockers)


def test_blocker_explains_why_a_kappa_is_unavailable(
    tmp_path: Path, anchors: Any,
) -> None:
    """A bare "n/a" invites the reader to assume something minor went wrong.
    A constant JUDGE column is the opposite of minor: that criterion cannot be
    validated by any second rater, human annotation included."""
    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    scorecard = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    summary = {
        "status": "scored_post_hoc", "panel_version": "v", "anchors_version": "v",
        "panel_model": "openai:gpt-5.6-sol", "n_personas": 7, "n_scored": 7,
        "n_unscored": 0, "instrument_degraded": False,
        "cost_usd_per_doc": 0.49,
        "anchor_health": {"anchor_probe_accuracy": 0.75},
        # Exactly the shape the first live run produced: judge constant on
        # coverage, panel constant on faithfulness.
        "agreement": {
            "faithfulness": agreement([0.2, 0.5, 0.9, 1.0, 0.6], [0.5] * 5),
            "coverage": agreement([1.0] * 5, [0.5, 0.75, 1.0, 0.25, 0.5]),
        },
    }
    panel_mod._merge_into_scorecard(scorecard, summary)
    blocker = next(b for b in scorecard["provenance"]["blockers"]
                   if b.startswith(PANEL_BLOCKER_PREFIX))
    assert "human annotation would not settle it" in blocker   # judge collapsed
    assert "an instrument failure" in blocker                   # panel collapsed
    assert scorecard["panel"]["collapsed_side"] == {
        "faithfulness": "panel", "coverage": "judge"}
    assert scorecard["provenance"]["citable"] is False


def test_rerunning_does_not_stack_blockers(tmp_path: Path, anchors: Any) -> None:
    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    _posthoc(run_dir, anchors)
    _posthoc(run_dir, anchors)
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert sum(1 for b in sc["provenance"]["blockers"]
               if b.startswith(PANEL_BLOCKER_PREFIX)) == 1


def test_posthoc_adds_no_rubric_criterion(tmp_path: Path, anchors: Any) -> None:
    """The panel is an instrument pointed AT the judge, not a seventh opinion
    to average in. A criterion row would inherit the 0.0 default threshold and
    render a green tick next to any score at all."""
    from customgpt_indexer.bench.rubric import DIAGNOSTIC_CRITERIA, WEIGHTS

    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    before = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    names_before = [c["name"] for c in before["rows"][0]["criteria"]]
    _posthoc(run_dir, anchors)
    after = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in after["rows"][0]["criteria"]] == names_before
    assert "panel_faithfulness" not in WEIGHTS
    assert "panel_faithfulness" not in DIAGNOSTIC_CRITERIA
    assert after["panel"]["method"] == METHOD_LABEL


def test_posthoc_refuses_a_drifted_corpus(tmp_path: Path, anchors: Any) -> None:
    """A diagnostic computed against edited source bytes and filed beside a
    run's numbers is a fabricated measurement."""
    root, run_dir = _fake_run(tmp_path, ["doc_a"])
    (root / "doc_a" / "gold.yaml").write_text(
        "doc_id: doc_a\ndifficulty: hard\n", encoding="utf-8")
    summary = _posthoc(run_dir, anchors)
    assert summary["n_scored"] == 0
    assert "corpus drift" in summary["unscored"]["doc_a"]


def test_posthoc_records_unscoreable_rows_with_reasons(
    tmp_path: Path, anchors: Any,
) -> None:
    _, run_dir = _fake_run(tmp_path, ["doc_a", "doc_b"])
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    sc["rows"][1]["status"] = "error"
    (run_dir / "scorecard.json").write_text(json.dumps(sc), encoding="utf-8")
    summary = _posthoc(run_dir, anchors)
    assert summary["n_scored"] == 1
    assert "no artefact was produced" in summary["unscored"]["doc_b"]


def test_posthoc_handles_a_multi_trial_manifest(tmp_path: Path, anchors: Any) -> None:
    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    outputs = run_dir / "outputs"
    for n in (1, 2):
        (outputs / f"doc_a__trial{n}.json").write_text(
            _generate_result().model_dump_json(), encoding="utf-8")
    (outputs / "doc_a.json").write_text(
        json.dumps({"trial_files": ["doc_a__trial1.json", "doc_a__trial2.json"]}),
        encoding="utf-8")
    summary = _posthoc(run_dir, anchors)
    assert summary["per_doc"]["doc_a"]["n_artefacts"] == 2


def test_posthoc_ignores_a_degraded_judge_score(tmp_path: Path, anchors: Any) -> None:
    """Correlating against the judge's instrument failures would manufacture
    disagreement that says nothing about the judge's opinions."""
    _, run_dir = _fake_run(tmp_path, ["doc_a", "doc_b"])
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    sc["rows"][0]["criteria"][0]["details"] = {"degraded": True}
    (run_dir / "scorecard.json").write_text(json.dumps(sc), encoding="utf-8")
    summary = _posthoc(run_dir, anchors)
    assert summary["per_doc"]["doc_a"]["judge_scores"]["faithfulness"] is None
    assert summary["agreement"]["faithfulness"]["n"] == 1


def test_posthoc_ignores_a_vacuous_coverage_score(tmp_path: Path, anchors: Any) -> None:
    """coverage=1.0 on a document with no must-cover checklist is the ABSENCE
    of a measurement. Correlating against it manufactures agreement."""
    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    sc["rows"][0]["criteria"][1]["details"] = {"degraded": False, "vacuous": True}
    (run_dir / "scorecard.json").write_text(json.dumps(sc), encoding="utf-8")
    summary = _posthoc(run_dir, anchors)
    assert summary["agreement"]["coverage"]["status"] == "nothing_to_compare"


def test_degraded_instrument_marks_agreement_not_citable(
    tmp_path: Path, anchors: Any,
) -> None:
    _, run_dir = _fake_run(tmp_path, ["doc_a", "doc_b"])
    blind = StubEmbedder(steer={})
    summary = _posthoc(run_dir, anchors, embedder=blind)
    assert summary["instrument_degraded"] is True
    for criterion in PANEL_CRITERIA:
        assert summary["agreement"][criterion]["status"] == "not_citable_instrument_degraded"
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    panel_blocker = next(
        b for b in sc["provenance"]["blockers"] if b.startswith(PANEL_BLOCKER_PREFIX))
    assert "INSTRUMENT DEGRADED" in panel_blocker


def test_posthoc_records_vendor_overlap(tmp_path: Path, anchors: Any) -> None:
    """An OpenAI panel rating an OpenAI arm carries a self-vendor caveat the
    same rating of a Gemini arm does not."""
    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    summary = _posthoc(run_dir, anchors)
    overlap = summary["per_doc"]["doc_a"]["vendor_overlap"]
    assert overlap["generator_vendors"] == ["openai"]
    assert overlap["shares_vendor_with_generator"] is True


def test_posthoc_refuses_without_a_scorecard(tmp_path: Path, anchors: Any) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no scorecard"):
        _posthoc(tmp_path / "empty", anchors)


def test_posthoc_refuses_an_unresolvable_corpus(tmp_path: Path, anchors: Any) -> None:
    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    with pytest.raises(SystemExit, match="cannot locate the corpus"):
        _posthoc(run_dir, anchors, dataset_root=tmp_path / "nope")


def test_write_false_leaves_the_run_untouched(tmp_path: Path, anchors: Any) -> None:
    _, run_dir = _fake_run(tmp_path, ["doc_a"])
    before = (run_dir / "scorecard.json").read_text(encoding="utf-8")
    _posthoc(run_dir, anchors, write=False)
    assert (run_dir / "scorecard.json").read_text(encoding="utf-8") == before
    assert not (run_dir / "panel.json").exists()


# ---------------------------------------------------------------------------
# 10. Coupling guards
# ---------------------------------------------------------------------------


def test_doc_digest_matches_the_runners(tmp_path: Path) -> None:
    """`panel._doc_digest` is a deliberate reimplementation of
    `runner._doc_digest` so this module does not depend on the internals of a
    file another workstream is editing. This test is what makes that safe: a
    divergence is a failing test, not a wrong number filed beside a run."""
    from customgpt_indexer.bench import runner as runner_mod

    root, _ = _fake_run(tmp_path, ["doc_a", "doc_b"])
    for doc_id in ("doc_a", "doc_b", "missing_doc"):
        assert panel_mod._doc_digest(root, doc_id) == runner_mod._doc_digest(root, doc_id)


def test_panel_caller_refuses_a_non_openai_model() -> None:
    """No instrument may grade its own family. Silently routing to another
    vendor would break the separation the panel exists to have."""
    from customgpt_indexer.bench.scorers.panel import OpenAIPanelCaller

    with pytest.raises(PanelUnavailableError, match="openai: provider only"):
        OpenAIPanelCaller("anthropic:claude-opus-5")


def test_default_panel_model_is_a_third_vendor_and_is_priced() -> None:
    """Arms: OpenAI/Google/Chinese-lab. Judge: Anthropic. Panel: OpenAI
    reasoning — and it must be in the price book, or cost per document is a
    guess."""
    from customgpt_indexer.models import price

    assert panel_mod.DEFAULT_PANEL_MODEL.startswith("openai:")
    priced = price(panel_mod.DEFAULT_PANEL_MODEL, tokens_in=1000, tokens_out=100)
    assert priced.cost_usd > 0


def test_packaged_yaml_files_sit_next_to_the_package() -> None:
    """Found via `__file__`, not the CWD. A data file located by CWD is a data
    file that is absent in half the environments that run this code."""
    assert panel_mod.DEFAULT_PERSONAS_PATH.is_file()
    assert panel_mod.DEFAULT_ANCHORS_PATH.is_file()
    # `/repo` is the dev container's read-only mount of the real checkout;
    # `/app/pyproject.toml` is the copy baked in at image-build time and goes
    # stale the moment the host file is edited. Prefer the live one.
    candidates = [Path("/repo/pyproject.toml"),
                  Path(__file__).resolve().parents[1] / "pyproject.toml"]
    pyproject = next((p for p in candidates if p.is_file()), None)
    assert pyproject is not None, "cannot find pyproject.toml to check package-data"
    text = pyproject.read_text(encoding="utf-8")
    assert "bench/panel_personas.yaml" in text, (
        "the anchors and personas ARE the instrument; a wheel that omits them "
        "produces no measurement at all"
    )
    assert "bench/panel_anchors.yaml" in text


# ---------------------------------------------------------------------------
# 11. LIVE — real gpt-5.6-sol + real embeddings. Gated, like LIVE_HHEM.
# ---------------------------------------------------------------------------

LIVE = os.getenv("LIVE_PANEL") == "1"
live_only = pytest.mark.skipif(
    not LIVE, reason="set LIVE_PANEL=1 to run against the real panel model")


@live_only
def test_live_panel_rates_a_real_artifact(anchors: Any, personas: Any) -> None:
    from customgpt_indexer.bench.scorers.panel import OpenAIEmbedder, OpenAIPanelCaller

    cfg = PanelConfig()
    emb = OpenAIEmbedder(model=cfg.embed_model.split(":", 1)[-1])
    health = asyncio.run(validate_anchors(anchors, emb))
    assert health["passed"], f"anchor probe accuracy {health['anchor_probe_accuracy']}"
    v = asyncio.run(run_panel(
        doc_id="live", source_text=_SOURCE, init_md=_INIT_MD,
        caller=OpenAIPanelCaller(cfg.panel_model), embedder=emb,
        personas=personas, anchor_set=anchors, config=cfg,
    ))
    assert v.degraded is False
    assert all(s in ANCHOR_LEVELS for s in v.scores.values())
    assert v.cost["total_cost_usd"] > 0
