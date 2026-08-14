"""Direct tests for `meta_eval/rubrics.py`.

The 7 rubrics are validated at module-import time (Rubric.__post_init__
asserts weights sum to 1.0). These tests pin the behavior so a refactor
that removes the validator still has CI coverage, AND verify the
RUBRICS dict structure that runner.py / cli.py rely on.
"""
from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from customgpt_indexer.meta_eval.rubrics import (
    AGENT_LOOP,
    API,
    BENCH_FRAMEWORK,
    DATASET_GOLD,
    PLAN_SPEC,
    RUBRICS,
    SCHEMA,
    TESTS,
    Rubric,
    RubricCriterion,
    _levels,
)

# ---------- _levels helper ----------


def test_levels_five_pairs_required() -> None:
    """The helper takes exactly 5 strings (one per score 1-5)."""
    out = _levels("a", "b", "c", "d", "e")
    assert out == {1: "a", 2: "b", 3: "c", 4: "d", 5: "e"}


def test_levels_too_few_raises() -> None:
    with pytest.raises(AssertionError):
        _levels("a", "b", "c")  # type: ignore[call-arg]


def test_levels_too_many_raises() -> None:
    with pytest.raises(AssertionError):
        _levels("a", "b", "c", "d", "e", "f")  # type: ignore[call-arg]


# ---------- Rubric construction ----------


def test_rubric_weights_must_sum_to_one() -> None:
    """Module-load enforces this on the 7 declared rubrics; pin it for the
    Rubric class itself in case someone defines a new one inline."""
    bad_criteria = [
        RubricCriterion("a", "x", 0.5, {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}),
        RubricCriterion("b", "y", 0.3, {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}),
    ]
    with pytest.raises(ValueError, match="weights sum to"):
        Rubric(artifact_type="bad", description="", criteria=bad_criteria)


def test_rubric_weights_correct_sum_succeeds() -> None:
    crits = [
        RubricCriterion("a", "x", 0.5, {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}),
        RubricCriterion("b", "y", 0.5, {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}),
    ]
    r = Rubric(artifact_type="ok", description="", criteria=crits)
    assert r.artifact_type == "ok"


def test_rubric_default_thresholds() -> None:
    r = Rubric(
        artifact_type="x", description="",
        criteria=[
            RubricCriterion("a", "x", 1.0, {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}),
        ],
    )
    assert r.passing_aggregate == 0.80
    assert r.minimum_criterion == 3


def test_rubric_is_frozen() -> None:
    r = Rubric(
        artifact_type="x", description="",
        criteria=[
            RubricCriterion("a", "x", 1.0, {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}),
        ],
    )
    # Stage 0: B017 — frozen dataclasses raise FrozenInstanceError; pin it so a
    # silently-unfrozen Rubric can no longer pass this test.
    with pytest.raises(FrozenInstanceError):
        r.passing_aggregate = 0.5  # type: ignore[misc]


def test_rubric_criterion_is_frozen() -> None:
    c = RubricCriterion("a", "x", 0.5, {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"})
    # Stage 0: B017 — see above.
    with pytest.raises(FrozenInstanceError):
        c.weight = 0.0  # type: ignore[misc]


# ---------- Module-level rubrics ----------


@pytest.mark.parametrize("rubric", [
    PLAN_SPEC, SCHEMA, AGENT_LOOP, API, BENCH_FRAMEWORK, TESTS, DATASET_GOLD,
])
def test_each_rubric_weights_sum_to_one(rubric: Rubric) -> None:
    s = sum(c.weight for c in rubric.criteria)
    assert math.isclose(s, 1.0, abs_tol=1e-6), (
        f"{rubric.artifact_type} weights sum to {s}"
    )


@pytest.mark.parametrize("rubric", [
    PLAN_SPEC, SCHEMA, AGENT_LOOP, API, BENCH_FRAMEWORK, TESTS, DATASET_GOLD,
])
def test_each_rubric_has_at_least_three_criteria(rubric: Rubric) -> None:
    """A rubric with <3 criteria is too coarse to grade meaningfully."""
    assert len(rubric.criteria) >= 3


@pytest.mark.parametrize("rubric", [
    PLAN_SPEC, SCHEMA, AGENT_LOOP, API, BENCH_FRAMEWORK, TESTS, DATASET_GOLD,
])
def test_each_rubric_levels_complete(rubric: Rubric) -> None:
    """Every criterion must declare all 5 scoring levels."""
    for c in rubric.criteria:
        assert set(c.rubric.keys()) == {1, 2, 3, 4, 5}, (
            f"{rubric.artifact_type}/{c.name} missing levels: {set(c.rubric)}"
        )


@pytest.mark.parametrize("rubric", [
    PLAN_SPEC, SCHEMA, AGENT_LOOP, API, BENCH_FRAMEWORK, TESTS, DATASET_GOLD,
])
def test_each_rubric_criterion_names_unique(rubric: Rubric) -> None:
    """Duplicate criterion names within a rubric would cause the judge's
    response merging to silently drop one. Pin uniqueness."""
    names = [c.name for c in rubric.criteria]
    assert len(names) == len(set(names)), f"{rubric.artifact_type} has duplicate names: {names}"


@pytest.mark.parametrize("rubric", [
    PLAN_SPEC, SCHEMA, AGENT_LOOP, API, BENCH_FRAMEWORK, TESTS, DATASET_GOLD,
])
def test_each_rubric_criterion_weights_positive(rubric: Rubric) -> None:
    for c in rubric.criteria:
        assert c.weight > 0, f"{rubric.artifact_type}/{c.name} weight is {c.weight}"


# ---------- RUBRICS registry ----------


def test_rubrics_dict_contains_all_seven() -> None:
    expected = {
        "plan_spec", "schema", "agent_loop", "api",
        "bench_framework", "tests", "dataset_gold",
    }
    assert set(RUBRICS.keys()) == expected


def test_rubrics_dict_keys_match_artifact_type() -> None:
    """The dict key must equal `Rubric.artifact_type` so the runner can
    look up by manifest entry."""
    for key, rubric in RUBRICS.items():
        assert rubric.artifact_type == key


def test_rubrics_dict_values_are_rubric_instances() -> None:
    for r in RUBRICS.values():
        assert isinstance(r, Rubric)


# ---------- Realistic-judge sanity ----------


def test_default_minimum_criterion_is_meaningful() -> None:
    """min_criterion=3 means a 1-or-2 score on ANY criterion fails the
    artefact even if weighted aggregate passes. Pin this — relaxing it
    silently devalues the rubric."""
    for r in RUBRICS.values():
        assert r.minimum_criterion >= 3
