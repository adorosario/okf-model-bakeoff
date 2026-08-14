"""Calibration METHOD contract: a record must say how it was produced.

The thing under test is not the kappa maths (that lives in
`test_calibrate.py`) but the warrant: `human`, `expert_single_rater` and
`synthetic_panel` are different claims, they carry different gates, and a
synthetic panel must never be readable as human validation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from customgpt_indexer.bench.calibrate import (
    ADVERSARIAL_MIN_DETECTION_RATE,
    GATES,
    KAPPA_GATE_PUBLISHABLE,
    PANEL_MIN_PERSONAS,
    PANEL_SCORING_SSR,
    AdversarialValidation,
    CalibrationItem,
    CalibrationMethod,
    InvalidCalibrationRecordError,
    PanelDispersion,
    SyntheticPanelEvidence,
    calibrate,
    calibrate_synthetic_panel,
    calibration_label,
    calibration_record,
    gate_for_method,
    load_calibration_set,
    model_family,
    parse_calibration_method,
    render_calibration_report,
    summarize_calibration,
    summarize_panel_dispersion,
    validate_calibration_record,
)

REQUIRED = ("faithfulness", "coverage")


# ---------- helpers ----------


def _adversarial(*, n_probes: int = 20, n_detected: int = 19) -> AdversarialValidation:
    return AdversarialValidation(
        n_probes=n_probes, n_detected=n_detected,
        probe_set_id="probes-v1", validated_at="2026-08-07",
    )


def _dispersion(*, mean: float = 0.12, degenerate: int = 2,
                n_items: int = 40) -> PanelDispersion:
    return PanelDispersion(
        mean_within_item_std=mean, median_within_item_std=mean,
        max_within_item_std=mean + 0.1, n_degenerate_items=degenerate,
        n_items=n_items,
    )


def _panel(**over: Any) -> SyntheticPanelEvidence:
    kwargs: dict[str, Any] = {
        "n_personas": 12,
        "panel_model": "openai:gpt-5.5",
        "persona_conditioning": True,
        "scoring_method": PANEL_SCORING_SSR,
        "embedding_model": "openai:text-embedding-3-large",
        "anchor_set_id": "anchors-v1",
        "dispersion": _dispersion(),
        "adversarial": _adversarial(),
    }
    kwargs.update(over)
    return SyntheticPanelEvidence(**kwargs)


def _panel_result(*, agreement_pairs: tuple[list[float], list[float]] | None = None,
                  panel: SyntheticPanelEvidence | None = None,
                  judge_model: str = "anthropic:claude-sonnet-4-5",
                  n: int = 40):
    """A panel calibration whose judge agrees near-perfectly (kappa 1.0)."""
    if agreement_pairs is None:
        cycle = [0.05, 0.25, 0.45, 0.65, 0.95]
        ref = [cycle[i % 5] for i in range(n)]
        judge = list(ref)
    else:
        ref, judge = agreement_pairs
    return calibrate_synthetic_panel(
        criterion="faithfulness",
        artifact_paths=[f"doc_{i}.json" for i in range(len(ref))],
        panel_scores=ref,
        judge_scores=judge,
        judge_model=judge_model,
        judge_prompt_version="v1.0",
        panel=panel or _panel(),
    )


# ---------- method is required, never defaulted ----------


def test_method_enum_values() -> None:
    assert {m.value for m in CalibrationMethod} == {
        "human", "expert_single_rater", "synthetic_panel"}


@pytest.mark.parametrize("raw", [None, "", "   ", "panel", "HUMAN-ish", 3, {}])
def test_parse_method_rejects_missing_and_unknown(raw: Any) -> None:
    with pytest.raises(InvalidCalibrationRecordError):
        parse_calibration_method(raw)


def test_parse_method_accepts_enum_and_string() -> None:
    assert parse_calibration_method("synthetic_panel") is CalibrationMethod.SYNTHETIC_PANEL
    assert parse_calibration_method(CalibrationMethod.HUMAN) is CalibrationMethod.HUMAN


def test_record_without_method_is_invalid_not_defaulted_to_human() -> None:
    """The whole point: a v1 record carrying only a kappa must NOT be read as
    human validation just because human used to be the only method."""
    legacy = {"criterion": "faithfulness", "kappa": 0.91, "n_items": 50,
              "judge_model": "anthropic:claude-x"}
    verdict = validate_calibration_record(legacy, path="legacy.json")
    assert verdict.calibration_method is None
    assert not verdict.valid
    assert not verdict.passes_gate
    assert any("calibration_method_invalid" in r for r in verdict.reasons)
    assert "undeclared" in verdict.label


def test_result_always_carries_method_in_record() -> None:
    result = calibrate(
        criterion="faithfulness",
        items=[CalibrationItem("a", 0.9), CalibrationItem("b", 0.4)],
        judge_scores=[0.85, 0.45], judge_model="anthropic:claude-x",
        judge_prompt_version="v1", annotator="alden",
    )
    rec = calibration_record(result)
    assert rec["calibration_method"] == "human"
    # strict JSON: no bare NaN anywhere
    json.dumps(rec, allow_nan=False)


# ---------- method-specific gates ----------


def test_gate_ordering_weaker_warrant_demands_higher_number() -> None:
    human = gate_for_method("human")
    expert = gate_for_method("expert_single_rater")
    panel = gate_for_method("synthetic_panel")
    assert human == KAPPA_GATE_PUBLISHABLE == 0.60
    assert expert == 0.70
    assert panel == 0.75
    assert human < expert < panel
    for method in GATES:
        assert gate_for_method(method) < gate_for_method(method, tier="authoritative")


def test_panel_gate_reuses_attenuation_floor() -> None:
    """0.60 human-equivalent through a proxy that tracks humans at ~0.90
    requires >= 0.667 before any common-mode-bias margin."""
    assert gate_for_method("synthetic_panel") >= 0.60 / 0.90


def test_gate_for_unknown_method_raises() -> None:
    with pytest.raises(InvalidCalibrationRecordError):
        gate_for_method("vibes")


def test_panel_agreement_that_would_pass_human_gate_fails_panel_gate() -> None:
    """0.68 is 'substantial agreement' for a human set and NOT enough for a
    panel. Same number, different warrant, different verdict."""
    ref = [0.1, 0.3, 0.5, 0.7, 0.9] * 8
    judge = list(ref)
    for i in range(5):  # five flipped items -> kappa ~0.68
        idx = i * 3
        judge[idx] = 0.9 if ref[idx] < 0.5 else 0.1
    result = _panel_result(agreement_pairs=(ref, judge))
    k = result.quadratic_kappa
    assert 0.60 <= k < 0.75, f"fixture must sit between the gates, got {k}"
    assert not result.gate_publishable
    rec = calibration_record(result)
    summary = summarize_calibration(
        [("f.json", rec)], required_criteria=("faithfulness",),
        judge_model="anthropic:claude-sonnet-4-5")
    assert summary.status == "agreement_below_gate"
    assert not summary.calibrated
    assert any("below_gate" in b and "synthetic_panel" in b
               for b in summary.blockers)


# ---------- panel structural requirements ----------


def test_panel_without_adversarial_validation_satisfies_no_gate() -> None:
    result = _panel_result(panel=_panel(adversarial=None))
    assert result.quadratic_kappa == 1.0  # perfect agreement...
    assert not result.gate_publishable    # ...and still no pass
    assert not result.gate_authoritative
    assert "panel_never_adversarially_validated" in result.method_failures


def test_panel_failing_adversarial_detection_rate_satisfies_no_gate() -> None:
    weak = _adversarial(n_probes=20, n_detected=14)  # 0.70 < 0.90
    result = _panel_result(panel=_panel(adversarial=weak))
    assert result.quadratic_kappa == 1.0
    assert not result.gate_publishable
    assert any(f.startswith("adversarial_detection_rate")
               for f in result.method_failures)


def test_adversarial_declared_pass_is_not_trusted_over_counts() -> None:
    lying = AdversarialValidation(n_probes=20, n_detected=2, passed_declared=True)
    assert not lying.passed
    assert lying.detection_rate == pytest.approx(0.10)
    assert ADVERSARIAL_MIN_DETECTION_RATE == 0.90


def test_adversarial_too_few_probes_fails() -> None:
    assert not AdversarialValidation(n_probes=4, n_detected=4).passed


def test_panel_below_persona_floor_fails() -> None:
    result = _panel_result(panel=_panel(n_personas=PANEL_MIN_PERSONAS - 1))
    assert not result.gate_publishable
    assert any(f.startswith("panel_too_few_personas") for f in result.method_failures)


def test_unconditioned_panel_fails_because_conditioning_is_load_bearing() -> None:
    """SSR: removing demographic conditioning collapsed accuracy. An
    unconditioned panel is a known-invalid instrument."""
    result = _panel_result(panel=_panel(persona_conditioning=False))
    assert not result.gate_publishable
    assert "panel_unconditioned_personas" in result.method_failures


def test_direct_rating_panel_fails_ssr_requirement() -> None:
    result = _panel_result(panel=_panel(scoring_method="direct_rating_1_5"))
    assert not result.gate_publishable
    assert any("panel_scoring_method_not_ssr" in f for f in result.method_failures)


def test_collapsed_panel_is_one_rater_in_n_hats() -> None:
    flat = _dispersion(mean=0.001, degenerate=38, n_items=40)
    result = _panel_result(panel=_panel(dispersion=flat))
    assert not result.gate_publishable
    assert any(f.startswith("panel_collapsed") for f in result.method_failures)


def test_panel_same_model_family_as_judge_fails() -> None:
    result = _panel_result(panel=_panel(panel_model="azure:gpt-5.5-nano"),
                           judge_model="openai:gpt-5.5")
    assert not result.gate_publishable
    assert any("panel_same_model_family_as_judge" in f
               for f in result.method_failures)


def test_panel_too_few_items_fails() -> None:
    result = _panel_result(n=10)
    assert any(f.startswith("panel_too_few_items") for f in result.method_failures)
    assert not result.gate_publishable


def test_fully_valid_panel_clears_its_own_gate() -> None:
    result = _panel_result()
    assert result.method_failures == []
    assert result.gate_publishable
    assert result.gate_authoritative
    assert result.calibration_method == "synthetic_panel"


@pytest.mark.parametrize("a,b,same", [
    ("azure:gpt-5.5", "openai:gpt-5-nano", True),
    ("anthropic:claude-sonnet-4-5", "openrouter:claude-opus", True),
    ("openai:gpt-5.5", "anthropic:claude-sonnet-4-5", False),
    ("google:gemini-2.5-pro", "openai:gpt-5.5", False),
])
def test_model_family_detects_common_mode_pairings(a: str, b: str, same: bool) -> None:
    assert (model_family(a) == model_family(b)) is same


# ---------- dispersion ----------


def test_summarize_panel_dispersion_flags_degenerate_items() -> None:
    disp = summarize_panel_dispersion([
        [0.5, 0.5, 0.5],     # degenerate
        [0.2, 0.6, 1.0],     # spread
        [0.4, 0.4, 0.4],     # degenerate
    ])
    assert disp.n_items == 3
    assert disp.n_degenerate_items == 2
    assert disp.frac_degenerate_items == pytest.approx(2 / 3)
    assert disp.failures  # > 50% degenerate


def test_summarize_panel_dispersion_requires_two_personas() -> None:
    with pytest.raises(ValueError):
        summarize_panel_dispersion([[0.5]])
    with pytest.raises(ValueError):
        summarize_panel_dispersion([])


def test_panel_scores_derived_from_persona_scores_cannot_be_overstated() -> None:
    rows = [[0.2, 0.4, 0.6, 0.8, 0.5, 0.3, 0.7, 0.9, 0.5, 0.6, 0.4, 0.5]
            for _ in range(30)]
    result = calibrate_synthetic_panel(
        criterion="coverage",
        artifact_paths=[f"d{i}.json" for i in range(30)],
        per_item_persona_scores=rows,
        judge_scores=[0.55] * 30,
        judge_model="anthropic:claude-sonnet-4-5",
        judge_prompt_version="v1",
        panel=_panel(dispersion=_dispersion(mean=99.0)),  # bogus claim
    )
    # dispersion recomputed from the raw persona scores, not taken on trust
    assert result.panel is not None
    assert result.panel.dispersion.mean_within_item_std < 1.0
    assert result.panel.dispersion.n_items == 30


def test_conflicting_panel_scores_and_persona_scores_raise() -> None:
    with pytest.raises(ValueError):
        calibrate_synthetic_panel(
            criterion="coverage", artifact_paths=["a.json"],
            per_item_persona_scores=[[0.2, 0.8]], panel_scores=[0.9],
            judge_scores=[0.5], judge_model="anthropic:claude-x",
            judge_prompt_version="v1", panel=_panel(),
        )


def test_persona_count_must_match_score_rows() -> None:
    with pytest.raises(ValueError):
        calibrate_synthetic_panel(
            criterion="coverage", artifact_paths=["a.json"],
            per_item_persona_scores=[[0.2, 0.8]],
            judge_scores=[0.5], judge_model="anthropic:claude-x",
            judge_prompt_version="v1", panel=_panel(n_personas=12),
        )


# ---------- no laundering a panel through the human entry point ----------


def test_calibrate_refuses_panel_method_without_evidence() -> None:
    with pytest.raises(InvalidCalibrationRecordError):
        calibrate(
            criterion="faithfulness", items=[CalibrationItem("a", 0.5)],
            judge_scores=[0.5], judge_model="m", judge_prompt_version="v1",
            annotator="alden", calibration_method="synthetic_panel",
        )


def test_calibrate_refuses_panel_evidence_on_human_method() -> None:
    with pytest.raises(InvalidCalibrationRecordError):
        calibrate(
            criterion="faithfulness", items=[CalibrationItem("a", 0.5)],
            judge_scores=[0.5], judge_model="m", judge_prompt_version="v1",
            annotator="alden", calibration_method="human", panel=_panel(),
        )


def test_panel_record_annotator_is_never_a_person() -> None:
    result = _panel_result()
    assert result.annotator.startswith("synthetic_panel:")
    assert "n=12" in result.annotator


def test_hand_rating_yaml_cannot_declare_a_panel(tmp_path: Path) -> None:
    p = tmp_path / "faithfulness.yaml"
    p.write_text(
        "calibration_method: synthetic_panel\njudge_model: m\nitems: []\n",
        encoding="utf-8")
    with pytest.raises(InvalidCalibrationRecordError):
        load_calibration_set(p)


def test_hand_rating_yaml_accepts_explicit_human(tmp_path: Path) -> None:
    p = tmp_path / "faithfulness.yaml"
    p.write_text(
        "calibration_method: human\njudge_model: m\njudge_prompt_version: v1\n"
        "annotator: alden\nitems:\n  - artifact_path: a.json\n    human_score: 0.8\n",
        encoding="utf-8")
    model, version, annotator, items = load_calibration_set(p)
    assert (model, version, annotator) == ("m", "v1", "alden")
    assert len(items) == 1
    assert items[0].reference_score == 0.8


# ---------- runner handoff: summarize_calibration ----------


def _rec(criterion: str, **over: Any) -> dict[str, Any]:
    ref = [0.05, 0.25, 0.45, 0.65, 0.95] * 8
    result = calibrate(
        criterion=criterion,
        items=[CalibrationItem(f"d{i}.json", s) for i, s in enumerate(ref)],
        judge_scores=list(ref), judge_model="anthropic:claude-sonnet-4-5",
        judge_prompt_version="v1", annotator="alden",
    )
    rec = calibration_record(result)
    rec.update(over)
    return rec


def test_no_records_still_blocks_with_named_blocker() -> None:
    summary = summarize_calibration([], required_criteria=REQUIRED,
                                    judge_weight=0.5)
    assert not summary.calibrated
    assert summary.status == "never_calibrated"
    assert summary.blockers and summary.blockers[0].startswith("judge_never_calibrated")
    assert "UNCALIBRATED" in summary.label
    assert summary.agreement is None


def test_record_for_one_criterion_does_not_clear_another() -> None:
    summary = summarize_calibration(
        [("f.json", _rec("faithfulness"))], required_criteria=REQUIRED)
    assert not summary.calibrated
    assert summary.status == "missing_criteria"
    assert summary.criteria_missing == ["coverage"]
    assert any("missing_criteria" in b for b in summary.blockers)


def test_nan_agreement_never_passes_and_is_never_a_number() -> None:
    degenerate = calibrate(
        criterion="faithfulness",
        items=[CalibrationItem("a", 0.5), CalibrationItem("b", 0.5)],
        judge_scores=[0.5, 0.5], judge_model="m", judge_prompt_version="v1",
        annotator="alden",
    )
    assert math.isnan(degenerate.quadratic_kappa)
    rec = calibration_record(degenerate)
    assert rec["agreement"] is None and rec["agreement_is_nan"] is True
    json.dumps(rec, allow_nan=False)  # strict-JSON safe
    summary = summarize_calibration([("f.json", rec), ("c.json", _rec("coverage"))],
                                    required_criteria=REQUIRED)
    assert not summary.calibrated
    assert summary.status == "agreement_not_a_number"


def test_undeclared_method_blocks_even_with_perfect_agreement() -> None:
    rec = _rec("faithfulness")
    del rec["calibration_method"]
    summary = summarize_calibration(
        [("f.json", rec), ("c.json", _rec("coverage"))],
        required_criteria=REQUIRED)
    assert not summary.calibrated
    assert summary.status == "method_undeclared"
    assert any("judge_calibration_method_undeclared" in b for b in summary.blockers)


def test_panel_unvalidated_blocks_with_its_own_status() -> None:
    bad = calibration_record(_panel_result(panel=_panel(adversarial=None)))
    summary = summarize_calibration(
        [("f.json", bad), ("c.json", _rec("coverage"))],
        required_criteria=REQUIRED, judge_model="anthropic:claude-sonnet-4-5")
    assert not summary.calibrated
    assert summary.status == "panel_unvalidated"
    assert any("judge_calibration_panel_unvalidated" in b for b in summary.blockers)
    assert any("adversarial" in b for b in summary.blockers)


def test_calibrated_panel_run_surfaces_method_and_agreement() -> None:
    """Requirement 4: no bare `judge_never_calibrated`; a calibrated run reads
    `calibration_method=synthetic_panel, agreement=1.00`."""
    faith = calibration_record(_panel_result())
    cov = calibration_record(
        calibrate_synthetic_panel(
            criterion="coverage",
            artifact_paths=[f"d{i}.json" for i in range(40)],
            panel_scores=[0.05, 0.25, 0.45, 0.65, 0.95] * 8,
            judge_scores=[0.05, 0.25, 0.45, 0.65, 0.95] * 8,
            judge_model="anthropic:claude-sonnet-4-5",
            judge_prompt_version="v1.0", panel=_panel()))
    summary = summarize_calibration(
        [("f.json", faith), ("c.json", cov)], required_criteria=REQUIRED,
        judge_model="anthropic:claude-sonnet-4-5")
    assert summary.calibrated
    assert summary.status == "calibrated"
    assert summary.method == "synthetic_panel"
    assert summary.label == "calibration_method=synthetic_panel, agreement=1.00"
    assert summary.blockers == []
    # ... and the weaker warrant is never silent
    assert any(w.startswith("judge_calibrated_by_synthetic_panel")
               for w in summary.warnings)
    assert any("ASSUMPTION" in w for w in summary.warnings)
    assert summary.to_dict()["calibration_method"] == "synthetic_panel"


def test_mixed_methods_report_the_weakest_warrant() -> None:
    faith = calibration_record(_panel_result())
    summary = summarize_calibration(
        [("f.json", faith), ("c.json", _rec("coverage"))],
        required_criteria=REQUIRED, judge_model="anthropic:claude-sonnet-4-5")
    assert summary.calibrated
    assert summary.methods_by_criterion == {
        "coverage": "human", "faithfulness": "synthetic_panel"}
    assert summary.method == "synthetic_panel"  # weakest, not the flattering one
    assert any("mixed_methods" in w for w in summary.warnings)


def test_failing_duplicate_record_is_not_masked_by_a_passing_one() -> None:
    good = _rec("faithfulness")
    bad = _rec("faithfulness", agreement=0.10, kappa=0.10, gate_publishable=False)
    summary = summarize_calibration(
        [("ok.json", good), ("bad.FAILED.json", bad), ("c.json", _rec("coverage"))],
        required_criteria=REQUIRED)
    assert not summary.calibrated
    assert summary.status == "agreement_below_gate"


def test_summary_records_are_json_serializable() -> None:
    summary = summarize_calibration(
        [("f.json", calibration_record(_panel_result())),
         ("c.json", _rec("coverage"))],
        required_criteria=REQUIRED, judge_model="anthropic:claude-sonnet-4-5")
    json.dumps(summary.to_dict(), allow_nan=False)


# ---------- report always names the method ----------


def test_panel_report_never_claims_human_kappa() -> None:
    report = render_calibration_report(_panel_result())
    assert "calibration_method:    synthetic_panel" in report
    assert "NOT human kappa" in report
    assert "adversarial:" in report
    assert "calibration_method=synthetic_panel" in report


def test_unvalidated_panel_report_says_it_satisfies_no_gate() -> None:
    report = render_calibration_report(_panel_result(panel=_panel(adversarial=None)))
    assert "NEVER RUN" in report
    assert "satisfies NO gate" in report


def test_label_formats_method_and_agreement() -> None:
    assert calibration_label("synthetic_panel", 0.784) == \
        "calibration_method=synthetic_panel, agreement=0.78"
    assert calibration_label(None, None) == \
        "calibration_method=undeclared, agreement=none"
    assert calibration_label("human", float("nan")) == \
        "calibration_method=human, agreement=none"
