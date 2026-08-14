"""Tests for multi-trial averaging in `bench/runner.py`."""
from __future__ import annotations

from customgpt_indexer.bench.rubric import CriterionResult
from customgpt_indexer.bench.runner import _aggregate_trials


def _crit(name: str, score: float, weight: float = 0.1) -> CriterionResult:
    return CriterionResult(name=name, score=score, weight=weight,
                           notes=f"{score:.2f}", details={"trial": "x"})


def test_aggregate_single_trial_passthrough() -> None:
    trials = [[_crit("faithfulness", 0.8), _crit("coverage", 0.6)]]
    aggregated, stats = _aggregate_trials(trials)
    assert len(aggregated) == 2
    assert aggregated[0].score == 0.8
    assert stats["faithfulness"]["n"] == 1
    assert stats["faithfulness"]["std"] == 0.0


def test_aggregate_three_trials_mean_and_std() -> None:
    trials = [
        [_crit("faithfulness", 0.7)],
        [_crit("faithfulness", 0.8)],
        [_crit("faithfulness", 0.9)],
    ]
    aggregated, stats = _aggregate_trials(trials)
    assert len(aggregated) == 1
    assert aggregated[0].score == 0.8  # mean
    assert stats["faithfulness"]["mean"] == 0.8
    assert stats["faithfulness"]["std"] > 0
    assert stats["faithfulness"]["min"] == 0.7
    assert stats["faithfulness"]["max"] == 0.9
    assert stats["faithfulness"]["n"] == 3


def test_aggregate_preserves_weight() -> None:
    trials = [
        [_crit("coverage", 1.0, weight=0.25)],
        [_crit("coverage", 0.5, weight=0.25)],
    ]
    aggregated, _ = _aggregate_trials(trials)
    assert aggregated[0].weight == 0.25


def test_aggregate_empty_returns_empty() -> None:
    aggregated, stats = _aggregate_trials([])
    assert aggregated == []
    assert stats == {}


def test_aggregate_carries_per_trial_scores() -> None:
    trials = [[_crit("x", 0.4)], [_crit("x", 0.5)]]
    aggregated, _ = _aggregate_trials(trials)
    assert aggregated[0].details["trial_scores"] == [0.4, 0.5]


def test_aggregate_groups_by_name_across_trials() -> None:
    trials = [
        [_crit("faithfulness", 0.9), _crit("coverage", 0.5)],
        [_crit("faithfulness", 0.8), _crit("coverage", 0.6)],
    ]
    aggregated, stats = _aggregate_trials(trials)
    by_name = {c.name: c for c in aggregated}
    assert abs(by_name["faithfulness"].score - 0.85) < 1e-6
    assert abs(by_name["coverage"].score - 0.55) < 1e-6
    assert stats["faithfulness"]["n"] == 2
    assert stats["coverage"]["n"] == 2
