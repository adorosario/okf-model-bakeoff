"""Tests for judge-calibration kappa math + boundaries."""
from __future__ import annotations

from pathlib import Path

import pytest

from customgpt_indexer.bench.calibrate import (
    KAPPA_GATE_PUBLISHABLE,
    CalibrationItem,
    _bin_score,
    _quadratic_weighted_kappa,
    calibrate,
    load_calibration_set,
    render_calibration_report,
    write_calibration_template,
)

# ---------- _bin_score ----------


@pytest.mark.parametrize("score,expected_bin", [
    (0.00, 0),
    (0.19, 0),
    (0.20, 1),
    (0.40, 2),
    (0.50, 2),
    (0.60, 3),
    (0.79, 3),
    (0.80, 4),
    (1.00, 4),
])
def test_bin_score_buckets(score: float, expected_bin: int) -> None:
    assert _bin_score(score, n_bins=5) == expected_bin


def test_bin_score_clamps_out_of_range() -> None:
    assert _bin_score(-0.5, n_bins=5) == 0
    assert _bin_score(1.5, n_bins=5) == 4


# ---------- kappa boundaries ----------


def test_kappa_perfect_agreement_is_one() -> None:
    bins = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    assert _quadratic_weighted_kappa(bins, bins) == 1.0


def test_kappa_completely_random_is_near_zero() -> None:
    """Reversed orderings should give negative-or-near-zero kappa."""
    a = [0, 1, 2, 3, 4]
    b = [4, 3, 2, 1, 0]
    k = _quadratic_weighted_kappa(a, b)
    assert k < -0.5  # strong disagreement


def test_kappa_substantial_agreement_clears_publishable_gate() -> None:
    """Mostly-agree case should clear the 0.60 gate."""
    human = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    judge = [0, 1, 2, 3, 4, 1, 1, 2, 4, 4]  # 2 small mistakes
    k = _quadratic_weighted_kappa(human, judge)
    assert k >= KAPPA_GATE_PUBLISHABLE


def test_kappa_empty_lists_returns_zero() -> None:
    assert _quadratic_weighted_kappa([], []) == 0.0


def test_kappa_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        _quadratic_weighted_kappa([1, 2], [1])


# ---------- calibrate orchestrator ----------


def test_calibrate_perfect_judge() -> None:
    items = [
        CalibrationItem(artifact_path="a", human_score=0.9),
        CalibrationItem(artifact_path="b", human_score=0.5),
        CalibrationItem(artifact_path="c", human_score=0.2),
    ]
    judge_scores = [0.9, 0.5, 0.2]  # judge agrees exactly
    result = calibrate(
        criterion="faithfulness",
        items=items,
        judge_scores=judge_scores,
        judge_model="test:perfect",
        judge_prompt_version="v1",
        annotator="alden",
    )
    assert result.quadratic_kappa == 1.0
    assert result.mean_abs_error == 0.0
    assert result.n_disagreements == 0
    assert result.gate_authoritative


def test_calibrate_broken_judge() -> None:
    items = [
        CalibrationItem(artifact_path="a", human_score=0.9),
        CalibrationItem(artifact_path="b", human_score=0.8),
        CalibrationItem(artifact_path="c", human_score=0.7),
    ]
    judge_scores = [0.1, 0.2, 0.0]  # judge inverts everything
    result = calibrate(
        criterion="faithfulness", items=items, judge_scores=judge_scores,
        judge_model="test:broken", judge_prompt_version="v0", annotator="x",
    )
    assert not result.gate_publishable
    assert result.mean_abs_error > 0.5


def test_calibrate_length_mismatch_raises() -> None:
    items = [CalibrationItem(artifact_path="a", human_score=0.5)]
    with pytest.raises(ValueError):
        calibrate(
            criterion="x", items=items, judge_scores=[0.5, 0.6],
            judge_model="t", judge_prompt_version="v1", annotator="y",
        )


def test_calibrate_empty_returns_zero() -> None:
    result = calibrate(
        criterion="x", items=[], judge_scores=[],
        judge_model="t", judge_prompt_version="v1", annotator="y",
    )
    assert result.n_items == 0
    assert result.quadratic_kappa == 0.0


# ---------- render + IO ----------


def test_render_calibration_report_includes_verdict() -> None:
    # F13: use varied scores so num_e ≠ 0 and kappa is well-defined.
    # A degenerate-bin case (all 0.5) is now reported as DEGENERATE.
    items = [
        CalibrationItem("a", 0.9),
        CalibrationItem("b", 0.5),
        CalibrationItem("c", 0.2),
    ]
    result = calibrate(
        criterion="faithfulness", items=items, judge_scores=[0.9, 0.5, 0.2],
        judge_model="t", judge_prompt_version="v1", annotator="y",
    )
    report = render_calibration_report(result)
    assert "AUTHORITATIVE" in report or "PUBLISHABLE" in report
    assert "faithfulness" in report


def test_render_calibration_report_degenerate_when_kappa_undefined() -> None:
    """F13: when all calibration items collapse to one bin, kappa is
    mathematically undefined (zero expected disagreement). The report
    must surface this as DEGENERATE rather than silently passing as 1.0."""
    items = [CalibrationItem("a", 0.5), CalibrationItem("b", 0.5)]
    result = calibrate(
        criterion="faithfulness", items=items, judge_scores=[0.5, 0.5],
        judge_model="t", judge_prompt_version="v1", annotator="y",
    )
    import math
    assert math.isnan(result.quadratic_kappa)
    assert not result.gate_publishable
    assert not result.gate_authoritative
    report = render_calibration_report(result)
    assert "DEGENERATE" in report
    assert "nan" in report.lower()


def test_load_calibration_set(tmp_path: Path) -> None:
    p = tmp_path / "faithfulness.yaml"
    p.write_text("""
judge_model: test:judge
judge_prompt_version: v2
annotator: alden
items:
  - artifact_path: a.json
    human_score: 0.9
    notes: very good
  - artifact_path: b.json
    human_score: 0.4
""", encoding="utf-8")
    model, version, annotator, items = load_calibration_set(p)
    assert model == "test:judge"
    assert version == "v2"
    assert annotator == "alden"
    assert len(items) == 2
    assert items[0].human_score == 0.9
    assert items[0].notes == "very good"


def test_write_calibration_template(tmp_path: Path) -> None:
    p = tmp_path / "tmpl.yaml"
    write_calibration_template(criterion="faithfulness", out_path=p)
    body = p.read_text(encoding="utf-8")
    assert "criterion: faithfulness" in body
    assert "human_score: 0.0" in body
    assert "perfect" in body and "broken" in body  # rubric labels survive YAML reflow
    # The hand-rating format is human-only and says so, so a record produced
    # from it is never ambiguous about its method.
    assert "calibration_method: human" in body


def test_template_roundtrips_through_the_loader(tmp_path: Path) -> None:
    p = tmp_path / "tmpl.yaml"
    write_calibration_template(criterion="faithfulness", out_path=p)
    model, version, annotator, items = load_calibration_set(p)
    assert model and version and annotator
    assert len(items) == 1


# ---------- method on the hand-rated path ----------


def test_hand_rated_calibration_is_stamped_human() -> None:
    """The legacy call signature still works and produces a record that names
    its method — `human` is asserted, not inferred by a later reader."""
    result = calibrate(
        criterion="faithfulness",
        items=[CalibrationItem("a", 0.9), CalibrationItem("b", 0.5),
               CalibrationItem("c", 0.2)],
        judge_scores=[0.9, 0.5, 0.2], judge_model="t",
        judge_prompt_version="v1", annotator="alden",
    )
    assert result.calibration_method == "human"
    assert result.gate == KAPPA_GATE_PUBLISHABLE
    assert result.panel is None
    assert result.method_failures == []
    assert result.label == "calibration_method=human, agreement=1.00"
    assert "calibration_method:    human" in render_calibration_report(result)


def test_empty_calibration_still_names_its_method_and_fails() -> None:
    result = calibrate(
        criterion="x", items=[], judge_scores=[], judge_model="t",
        judge_prompt_version="v1", annotator="y",
    )
    assert result.calibration_method == "human"
    assert not result.gate_publishable
