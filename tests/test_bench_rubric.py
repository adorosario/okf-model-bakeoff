"""Direct tests for `bench/rubric.py` — the foundational scoring contract.

Every scorer relies on WEIGHTS / THRESHOLDS / CriterionResult / aggregate;
a silent change here corrupts the entire bench. These tests pin the contract.
"""
from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from customgpt_indexer.bench.rubric import (
    DOC_GATE,
    SUITE_MEAN_GATE,
    THRESHOLDS,
    WEIGHTS,
    CriterionResult,
    aggregate,
)

# ---------- WEIGHTS ----------


def test_weights_sum_to_one() -> None:
    """Module-level assertion already enforces this; pinning as a test so a
    refactor that removes the assertion still fails CI."""
    assert math.isclose(sum(WEIGHTS.values()), 1.0, abs_tol=1e-9)


def test_weights_keys_match_thresholds_keys() -> None:
    """Every weighted criterion must have a pass threshold (and vice versa).
    A drift here means a scorer reports `passed` against the default 0.0
    threshold instead of the intended one — silent quality regression."""
    assert set(WEIGHTS) == set(THRESHOLDS), (
        f"WEIGHTS vs THRESHOLDS drift; "
        f"WEIGHTS-only={set(WEIGHTS)-set(THRESHOLDS)}, "
        f"THRESHOLDS-only={set(THRESHOLDS)-set(WEIGHTS)}"
    )


def test_weights_all_positive() -> None:
    assert all(w > 0 for w in WEIGHTS.values())


def test_thresholds_in_unit_range() -> None:
    """Every threshold is a normalized 0..1 score gate."""
    for name, t in THRESHOLDS.items():
        assert 0.0 <= t <= 1.0, f"{name} threshold {t} not in [0,1]"


def test_weights_no_silent_typo_keys() -> None:
    """Pin the canonical key set so a typo (e.g. 'anti_halucination') would
    fail loudly here rather than silently fall through to default weight 0
    in scorers."""
    expected = {
        "faithfulness", "coverage", "metadata_accuracy", "anti_hallucination",
        "format_compliance", "citation_validity", "token_efficiency",
    }
    assert set(WEIGHTS) == expected


# ---------- DOC_GATE / SUITE_MEAN_GATE ----------


def test_gates_in_unit_range() -> None:
    assert 0.0 < DOC_GATE < 1.0
    assert 0.0 < SUITE_MEAN_GATE < 1.0


def test_suite_gate_higher_than_doc_gate_does_not_apply() -> None:
    """Doc gate is per-document floor; suite gate is suite-mean floor.
    The suite mean is typically higher than any individual doc, so suite
    >= doc is reasonable. Pinning the relationship."""
    assert SUITE_MEAN_GATE >= DOC_GATE


# ---------- CriterionResult ----------


def test_criterion_result_passed_at_threshold() -> None:
    """Score exactly at threshold should pass (>=, not >)."""
    c = CriterionResult(
        name="faithfulness", score=THRESHOLDS["faithfulness"],
        weight=WEIGHTS["faithfulness"],
    )
    assert c.passed is True


def test_criterion_result_below_threshold_fails() -> None:
    c = CriterionResult(
        name="faithfulness", score=THRESHOLDS["faithfulness"] - 0.01,
        weight=WEIGHTS["faithfulness"],
    )
    assert c.passed is False


def test_criterion_result_unknown_name_uses_zero_threshold() -> None:
    """Unknown criterion name passes with any non-negative score (default 0)."""
    c = CriterionResult(name="unregistered", score=0.0, weight=0.5)
    assert c.passed is True


def test_criterion_result_weighted_property() -> None:
    c = CriterionResult(name="faithfulness", score=0.8, weight=0.25)
    assert c.weighted == pytest.approx(0.20)


def test_criterion_result_zero_score_zero_weighted() -> None:
    c = CriterionResult(name="faithfulness", score=0.0, weight=0.25)
    assert c.weighted == 0.0


def test_criterion_result_is_frozen_dataclass() -> None:
    """frozen=True prevents post-construction mutation; protects scorecards
    from accidental mutation in pipelines."""
    c = CriterionResult(name="x", score=1.0, weight=0.1)
    # Stage 0: B017 — the inline comment already named the real type; pinned it
    # so a future non-frozen refactor that raises something else (or nothing at
    # all) can no longer pass this test by accident.
    with pytest.raises(FrozenInstanceError):
        c.score = 0.0  # type: ignore[misc]


# ---------- aggregate ----------


def test_aggregate_empty_returns_zero() -> None:
    assert aggregate([]) == 0.0


def test_aggregate_single_criterion() -> None:
    c = CriterionResult(name="faithfulness", score=1.0, weight=0.25)
    assert aggregate([c]) == pytest.approx(0.25)


def test_aggregate_full_rubric_perfect_score() -> None:
    """A criterion at 1.0 across the whole rubric must aggregate to exactly 1.0."""
    crits = [
        CriterionResult(name=name, score=1.0, weight=w)
        for name, w in WEIGHTS.items()
    ]
    assert aggregate(crits) == pytest.approx(1.0)


def test_aggregate_full_rubric_zero_score() -> None:
    crits = [
        CriterionResult(name=name, score=0.0, weight=w)
        for name, w in WEIGHTS.items()
    ]
    assert aggregate(crits) == 0.0


def test_aggregate_partial_score() -> None:
    """0.5 across the rubric should aggregate to 0.5 exactly (sum of weighted halves)."""
    crits = [
        CriterionResult(name=name, score=0.5, weight=w)
        for name, w in WEIGHTS.items()
    ]
    assert aggregate(crits) == pytest.approx(0.5)


def test_aggregate_rounded_to_four_decimals() -> None:
    """aggregate() rounds to 4 decimals to keep scorecard JSON tidy."""
    c = CriterionResult(name="x", score=1.0 / 3, weight=1.0)
    out = aggregate([c])
    # Should be 0.3333 exactly, not a long float trail.
    assert out == 0.3333


def test_aggregate_handles_zero_weight_criteria() -> None:
    """Zero-weight criteria (e.g. diagnostic-only schema_validity) must
    contribute 0 to the aggregate, regardless of score."""
    crits = [
        CriterionResult(name="faithfulness", score=1.0, weight=0.25),
        CriterionResult(name="schema_validity", score=1.0, weight=0.0),  # diag only
    ]
    assert aggregate(crits) == pytest.approx(0.25)
