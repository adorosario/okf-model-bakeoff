"""Integrity tests for the bench LLM judge (Stage 0).

Two landmines sat under the bake-off's primary decision criterion. These
tests exist so neither can come back silently.

LANDMINE 1 — the recall fallback made faithfulness vacuous.
    `llm_judge` used to read `data.get("salient_source_facts") or []` and,
    when empty, set `recall = 1.0  # backward-compat`. Faithfulness is the
    harmonic mean 2pr/(p+r), so a pinned r=1.0 collapses it to 2p/(p+1) —
    exactly 1.0 whenever p == 1.0.

    This was not hypothetical. Every committed judge response under
    `bench/runs/*/judge_responses/*__faithfulness.json` (29 of 29) has keys
    ["claims", "tokens_in", "tokens_out"] and NO `salient_source_facts`,
    and every one reports 25 supported / 0 unsupported / 0 contradicted.
    So the published "faithfulness = 1.0" baseline was precision-only.
    `test_historical_judge_response_shape_*` replays that exact shape and
    asserts it can never score 1.0 again.

LANDMINE 2 — the judge silently saw only the first 60,000 tokens.
    `_truncate_for_judge(text, max_tokens=60_000)` truncated with no
    scorecard-visible signal. On a 3M-char Stage 4 document that is ~8% of
    the source: precision biased DOWN, recall biased UP.

LANDMINE 3 — a coverage response the code had JUST called non-compliant was
    scored anyway. An overcount (5 verdicts for 2 points) scored 1.0 with
    `passed=True`; an undercount (1 verdict for 5 points) scored 0.2 with
    `degraded=False`, charging the summary for points the judge never
    answered. Both now route through `_degraded_result`.

LANDMINE 4 — the arity check compared list LENGTHS, never point identities.
    A judge returning the right NUMBER of verdicts about entirely different
    propositions scored 1.0 with no flag at all. Verdicts are now matched to
    the declared checklist by normalized point text — cosmetic echo drift
    (bullet, case, smart quotes, whitespace) is tolerated so the gate does
    not cry wolf, but a paraphrase is not.

    RUN-LEVEL GATE, WHERE IT FIRES. `assert_judge_health()` raises on
    `n_faith == 0` by design ("we judged nothing" must never read as "the
    judge was healthy"), which makes its CALL SITE part of the contract:
    `bench/runner.py::run_dataset` calls it only when `not skip_judge`, and
    only after `scorecard.json` is on disk. Both conditions matter — calling
    it on a `--no-judge` run would convert a deliberate choice into a
    spurious integrity failure, and calling it before the write would lose
    the artefact of a paid run to its own gate.

No test here makes a live API call — `_judge_call` is always monkeypatched.
The live cross-model test stays gated on LIVE_E2E=1 in
`tests/test_cross_model_judge.py`.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from customgpt_indexer.bench.scorers import llm_judge
from customgpt_indexer.bench.scorers.llm_judge import (
    JUDGE_HEALTH_MIN_COMPLETE_FRACTION,
    JudgeIntegrityError,
    _source_token_budget,
    _truncate_for_judge,
    assert_judge_health,
    judge_health_report,
    reset_judge_health,
)
from customgpt_indexer.settings import settings

# ---------- fixtures / helpers ----------


@pytest.fixture(autouse=True)
def _clean_judge_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fresh health accumulator + no env budget overrides leaking between tests."""
    reset_judge_health()
    monkeypatch.delenv("INDEXER_JUDGE_SOURCE_TOKEN_BUDGET", raising=False)
    monkeypatch.delenv("INDEXER_JUDGE_CONTEXT_WINDOW", raising=False)
    # Pin the judge model so budget derivation is deterministic.
    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    monkeypatch.setattr(settings, "anthropic_judge_model", "claude-sonnet-4-5-20250929")
    yield
    reset_judge_health()


def _item(doc_id: str = "doc1", *, source: str = "Acme Corp signed with Globex in 2026.",
          must_cover: list[str] | None = None) -> Any:
    """Duck-typed DatasetItem — the judge only reads these three attributes."""
    return SimpleNamespace(
        doc_id=doc_id,
        payload=SimpleNamespace(full_text=source),
        gold=SimpleNamespace(must_cover_points=list(must_cover or [])),
    )


def _result(init_md: str = "# Summary\n\nAcme signed with Globex in 2026.") -> Any:
    return SimpleNamespace(init_md=init_md)


def _stub_judge(monkeypatch: pytest.MonkeyPatch, payload: dict,
                *, model: str = "anthropic:claude-sonnet-4-5-20250929") -> list[str]:
    """Replace the network call with a fixed JSON payload. Returns captured user prompts."""
    captured: list[str] = []

    async def _fake(*, system: str, user: str) -> tuple[dict, str]:
        captured.append(user)
        return payload, model

    monkeypatch.setattr(llm_judge, "_judge_call", _fake)
    return captured


def _claims(n: int, verdict: str = "supported") -> list[dict]:
    return [{"text": f"claim {i}", "verdict": verdict, "reason": "r"} for i in range(n)]


def _facts(n_total: int, n_covered: int) -> list[dict]:
    return [
        {"text": f"fact {i}", "covered": i < n_covered, "reason": "r"}
        for i in range(n_total)
    ]


# ---------- LANDMINE 1: missing recall must never read as a good score ----------


@pytest.mark.asyncio
async def test_missing_salient_source_facts_is_degraded_not_perfect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The core landmine: no recall data => degraded, NEVER 1.0."""
    _stub_judge(monkeypatch, {"claims_from_summary": _claims(20)})
    crit = await llm_judge._judge_faithfulness(_item(), _result())

    assert crit.score == 0.0, "missing-recall response must not earn a positive score"
    assert crit.score != 1.0
    assert crit.details["degraded"] is True
    assert "salient_source_facts" in crit.details["degraded_reason"]
    assert crit.notes.startswith("DEGRADED:")
    assert crit.passed is False


@pytest.mark.asyncio
async def test_historical_judge_response_shape_scores_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay the EXACT shape committed under bench/runs/*/judge_responses/.

    jq over all 29 committed faithfulness responses:
        keys == ["claims", "tokens_in", "tokens_out"]
        25 supported / 0 unsupported / 0 contradicted
    Under the old scorer this produced precision=1.0, recall=1.0 (fallback),
    score=1.0 — the "faithfulness = 1.0 on 33 of 34 rows" baseline.
    """
    historical = {
        "claims": _claims(25),
        "tokens_in": 12345,
        "tokens_out": 678,
    }
    _stub_judge(monkeypatch, historical)
    crit = await llm_judge._judge_faithfulness(_item(), _result())

    assert crit.score == 0.0
    assert crit.details["degraded"] is True
    # The legacy `claims` alias is still READ (so the diagnostic survives),
    # but it does not rescue the score.
    assert crit.details["legacy_claims_key"] is True
    assert crit.details["judge_response_keys"] == ["claims", "tokens_in", "tokens_out"]


@pytest.mark.asyncio
async def test_empty_facts_list_present_is_still_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Key present but empty => recall still unmeasurable => degraded."""
    _stub_judge(monkeypatch, {
        "claims_from_summary": _claims(10),
        "salient_source_facts": [],
    })
    crit = await llm_judge._judge_faithfulness(_item(), _result())
    assert crit.score == 0.0
    assert crit.details["degraded"] is True
    assert "recall is" in crit.details["degraded_reason"]


@pytest.mark.asyncio
async def test_zero_claims_and_zero_facts_is_degraded_not_half(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old `score 0.5 # no claims or facts` branch was a fabricated middle."""
    _stub_judge(monkeypatch, {"claims_from_summary": [], "salient_source_facts": []})
    crit = await llm_judge._judge_faithfulness(_item(), _result())
    assert crit.score == 0.0
    assert crit.score != 0.5
    assert crit.details["degraded"] is True


@pytest.mark.asyncio
async def test_invalid_json_is_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    import json as _json

    async def _boom(*, system: str, user: str) -> tuple[dict, str]:
        raise _json.JSONDecodeError("bad", "{", 0)

    monkeypatch.setattr(llm_judge, "_judge_call", _boom)
    crit = await llm_judge._judge_faithfulness(_item(), _result())
    assert crit.score == 0.0
    assert crit.details["degraded"] is True
    assert "invalid JSON" in crit.details["degraded_reason"]


# ---------- "vacuously precise" is the same failure shape ----------


@pytest.mark.asyncio
async def test_zero_claims_with_facts_scores_recall_not_inflated_harmonic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`precision = 1.0  # vacuously precise` inflated the harmonic mean.

    With r = 0.4, the old branch gave 2·1·0.4/(1+0.4) = 0.5714 — higher
    than the recall it was actually built from. Now the score IS the recall.
    """
    _stub_judge(monkeypatch, {
        "claims_from_summary": [],
        "salient_source_facts": _facts(10, 4),
    })
    crit = await llm_judge._judge_faithfulness(_item(), _result())

    assert crit.score == pytest.approx(0.4)
    assert crit.details["precision_vacuous"] is True
    assert crit.details["precision"] is None
    assert crit.details["recall"] == pytest.approx(0.4)
    old_vacuous_score = 2 * 1.0 * 0.4 / (1.0 + 0.4)
    assert crit.score < old_vacuous_score, "must be strictly more conservative than the old branch"


# ---------- healthy path: the arithmetic still works ----------


@pytest.mark.asyncio
async def test_full_precision_and_full_recall_scores_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_judge(monkeypatch, {
        "claims_from_summary": _claims(10),
        "salient_source_facts": _facts(10, 10),
    })
    crit = await llm_judge._judge_faithfulness(_item(), _result())
    assert crit.score == pytest.approx(1.0)
    assert crit.details["degraded"] is False
    assert crit.passed is True


@pytest.mark.asyncio
async def test_perfect_precision_poor_recall_is_punished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """p=1.0, r=0.2 => 2·1·0.2/1.2 = 0.3333. Under the old fallback this
    same summary (with recall data simply absent) scored 1.0."""
    _stub_judge(monkeypatch, {
        "claims_from_summary": _claims(10),
        "salient_source_facts": _facts(10, 2),
    })
    crit = await llm_judge._judge_faithfulness(_item(), _result())
    assert crit.score == pytest.approx(2 * 1.0 * 0.2 / 1.2, abs=1e-4)
    assert crit.score < 0.85, "must fail the faithfulness threshold"
    assert crit.passed is False


@pytest.mark.asyncio
async def test_contradictions_subtract_from_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claims = _claims(6) + _claims(4, verdict="contradicted")
    _stub_judge(monkeypatch, {
        "claims_from_summary": claims,
        "salient_source_facts": _facts(10, 10),
    })
    crit = await llm_judge._judge_faithfulness(_item(), _result())
    assert crit.details["precision"] == pytest.approx((6 - 4) / 10)


# ---------- run-level integrity gate ----------


@pytest.mark.asyncio
async def test_health_report_passes_when_all_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_judge(monkeypatch, {
        "claims_from_summary": _claims(5),
        "salient_source_facts": _facts(5, 5),
    })
    for i in range(20):
        await llm_judge._judge_faithfulness(_item(f"doc{i}"), _result())

    report = judge_health_report()
    assert report["n_faithfulness_responses"] == 20
    assert report["faithfulness_schema_complete_fraction"] == 1.0
    assert report["passed"] is True
    assert report["degraded"] == []
    # Sweep: this line used to read
    #   `assert assert_judge_health() is report or assert_judge_health()[...]`
    # — `judge_health_report()` builds a fresh dict every call, so the first
    # disjunct is ALWAYS False and the `or` made the assertion weaker than it
    # looked. Assert the thing we actually mean: the gate does not raise, and
    # what it returns is the report.
    returned = assert_judge_health()
    assert returned["passed"] is True
    assert returned == report


@pytest.mark.asyncio
async def test_health_gate_fails_below_95_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    """18/20 = 90% complete => the run's faithfulness column is not citable."""
    good = {"claims_from_summary": _claims(5), "salient_source_facts": _facts(5, 5)}
    bad = {"claims_from_summary": _claims(5)}  # the historical shape

    _stub_judge(monkeypatch, good)
    for i in range(18):
        await llm_judge._judge_faithfulness(_item(f"good{i}"), _result())
    _stub_judge(monkeypatch, bad)
    for i in range(2):
        await llm_judge._judge_faithfulness(_item(f"bad{i}"), _result())

    report = judge_health_report()
    assert report["faithfulness_schema_complete_fraction"] == pytest.approx(0.9)
    assert report["passed"] is False
    assert {d["doc_id"] for d in report["degraded"]} == {"bad0", "bad1"}

    with pytest.raises(JudgeIntegrityError) as exc:
        assert_judge_health()
    assert "18/20" in str(exc.value)


@pytest.mark.asyncio
async def test_health_gate_passes_at_exactly_95_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """19/20 = exactly the threshold — inclusive, so it passes."""
    good = {"claims_from_summary": _claims(5), "salient_source_facts": _facts(5, 5)}
    _stub_judge(monkeypatch, good)
    for i in range(19):
        await llm_judge._judge_faithfulness(_item(f"good{i}"), _result())
    _stub_judge(monkeypatch, {"claims_from_summary": _claims(5)})
    await llm_judge._judge_faithfulness(_item("bad0"), _result())

    report = judge_health_report()
    assert report["faithfulness_schema_complete_fraction"] == pytest.approx(0.95)
    assert report["min_complete_fraction"] == JUDGE_HEALTH_MIN_COMPLETE_FRACTION
    assert report["passed"] is True


def test_runner_calls_the_health_gate_only_on_judged_runs() -> None:
    """Pins the CALL-SITE contract, because the gate is only protection if it
    is called, and only safe if it is called in the right place.

    `assert_judge_health()` raises on `n_faith == 0` (see the test below), so
    a `--no-judge` run reaching it would report "the judge failed" for a run
    where the judge was deliberately switched off — a false alarm on the same
    instrument these tests exist to keep honest. Two invariants:

      1. every call sits under `if not skip_judge:`
      2. every call happens AFTER scorecard.json is written, so a paid run's
         artefact survives its own integrity gate

    This is a source-shape assertion on a module owned by another Stage 0
    block. It is deliberately narrow: it does not dictate how the runner is
    written, only that these two properties hold.
    """
    import ast
    import inspect
    import textwrap

    from customgpt_indexer.bench import runner as runner_mod

    src = textwrap.dedent(inspect.getsource(runner_mod.run_dataset))
    tree = ast.parse(src)

    def _is_not_skip_judge(node: ast.expr) -> bool:
        return (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.Not)
            and isinstance(node.operand, ast.Name)
            and node.operand.id == "skip_judge"
        )

    calls: list[tuple[int, bool]] = []  # (lineno, guarded)

    def _walk(node: ast.AST, guarded: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) \
                    and child.func.id == "assert_judge_health":
                calls.append((child.lineno, guarded))
            if isinstance(child, ast.If):
                inner = guarded or _is_not_skip_judge(child.test)
                for stmt in child.body:
                    _walk(stmt, inner)
                for stmt in child.orelse:
                    _walk(stmt, guarded)
                _walk(child.test, guarded)
                continue
            _walk(child, guarded)

    _walk(tree, False)

    assert calls, (
        "bench/runner.py::run_dataset never calls assert_judge_health() — the "
        "run-level integrity gate is dead code and no bench run is protected "
        "by it. Every other test in this section would then be testing a "
        "mechanism that never fires in production."
    )
    unguarded = [ln for ln, ok in calls if not ok]
    assert not unguarded, (
        f"assert_judge_health() called outside `if not skip_judge:` at line(s) "
        f"{unguarded} — it raises on n_faith == 0, so a --no-judge run would "
        "fail with a spurious judge-integrity error"
    )

    lines = src.splitlines()
    write_lines = [
        i + 1 for i, ln in enumerate(lines)
        if "scorecard.json" in ln and "write_text" in "".join(lines[i:i + 3])
    ]
    assert write_lines, "could not locate the scorecard.json write in run_dataset"
    assert min(ln for ln, _ in calls) > max(write_lines), (
        "assert_judge_health() runs BEFORE scorecard.json is written — a run "
        "that paid for its judge calls would lose the evidence to the gate"
    )


def test_health_gate_fails_on_empty_run() -> None:
    """"We judged nothing" must never report as "the judge was healthy"."""
    report = judge_health_report()
    assert report["n_faithfulness_responses"] == 0
    assert report["passed"] is False
    with pytest.raises(JudgeIntegrityError):
        assert_judge_health()


@pytest.mark.asyncio
async def test_health_report_records_judge_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_judge(
        monkeypatch,
        {"claims_from_summary": _claims(3), "salient_source_facts": _facts(3, 3)},
        model="anthropic:claude-sonnet-4-5-20250929",
    )
    await llm_judge._judge_faithfulness(_item(), _result())
    assert judge_health_report()["judge_models"] == ["anthropic:claude-sonnet-4-5-20250929"]


# ---------- LANDMINE 2: truncation must be configurable and visible ----------


def test_truncate_reports_no_truncation_for_small_source() -> None:
    kept, telemetry = _truncate_for_judge("hello world " * 10, 10_000)
    assert telemetry["source_truncated"] is False
    assert telemetry["source_fraction_judged"] == 1.0
    assert telemetry["truncation_severe"] is False
    assert kept == "hello world " * 10


def test_truncate_reports_truncation_and_fraction() -> None:
    text = "token " * 5_000  # ~5k tokens
    kept, telemetry = _truncate_for_judge(text, 1_000)
    assert telemetry["source_truncated"] is True
    assert telemetry["source_tokens_judged"] <= 1_000
    assert telemetry["source_tokens_total"] > telemetry["source_tokens_judged"]
    assert 0.1 < telemetry["source_fraction_judged"] < 0.3
    assert telemetry["truncation_severe"] is True, "fraction < 0.5 is severe"
    assert len(kept) < len(text)


def test_truncate_marks_mild_truncation_as_not_severe() -> None:
    text = "token " * 1_000
    _, telemetry = _truncate_for_judge(text, 800)
    assert telemetry["source_truncated"] is True
    assert telemetry["truncation_severe"] is False


@pytest.mark.asyncio
async def test_truncation_signal_reaches_the_scorecard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Truncation must land in `details` (serialized into scorecard.json and
    judge_responses/*.json), not only in a log line."""
    monkeypatch.setenv("INDEXER_JUDGE_SOURCE_TOKEN_BUDGET", "500")
    _stub_judge(monkeypatch, {
        "claims_from_summary": _claims(5),
        "salient_source_facts": _facts(5, 5),
    })
    crit = await llm_judge._judge_faithfulness(
        _item(source="token " * 5_000), _result(),
    )
    assert crit.details["source_truncated"] is True
    assert crit.details["source_fraction_judged"] < 0.5
    assert crit.details["truncation_severe"] is True
    assert crit.details["source_token_budget"] == 500
    assert "TRUNCATED" in crit.notes
    # And it reaches the run-level report.
    report = judge_health_report()
    assert report["n_truncated_sources"] == 1
    assert report["n_severely_truncated_sources"] == 1


@pytest.mark.asyncio
async def test_untruncated_source_is_marked_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_judge(monkeypatch, {
        "claims_from_summary": _claims(5),
        "salient_source_facts": _facts(5, 5),
    })
    crit = await llm_judge._judge_faithfulness(_item(), _result())
    assert crit.details["source_truncated"] is False
    assert crit.details["source_fraction_judged"] == 1.0
    assert "TRUNCATED" not in crit.notes
    assert judge_health_report()["n_truncated_sources"] == 0


# ---------- budget derivation ----------


def test_budget_is_derived_from_context_window_not_hardcoded_60k() -> None:
    """Regression guard on the old `max_tokens: int = 60_000` default."""
    budget, prov = _source_token_budget(
        model_label="anthropic:claude-sonnet-4-5-20250929", fixed_prompt="x" * 100,
    )
    assert prov["budget_source"] == "derived_from_context_window"
    assert prov["judge_context_window"] == 200_000
    assert budget != 60_000
    assert budget > 150_000
    assert budget < 200_000, "must reserve room for the prompt and the judge's own output"


def test_budget_scales_with_a_larger_context_window() -> None:
    small, _ = _source_token_budget(
        model_label="anthropic:claude-sonnet-4-5-20250929", fixed_prompt="x",
    )
    large, prov = _source_token_budget(
        model_label="anthropic:claude-opus-5", fixed_prompt="x",
    )
    assert prov["judge_context_window"] == 1_000_000
    assert large > small * 4


def test_budget_shrinks_as_the_summary_grows() -> None:
    """The budget is derived from what is LEFT in the window, so a long
    init.md must eat into the source allowance."""
    short, _ = _source_token_budget(
        model_label="anthropic:claude-sonnet-4-5-20250929", fixed_prompt="x",
    )
    long, _ = _source_token_budget(
        model_label="anthropic:claude-sonnet-4-5-20250929", fixed_prompt="token " * 20_000,
    )
    assert long < short
    assert short - long > 10_000


def test_unknown_judge_model_gets_conservative_default() -> None:
    _, prov = _source_token_budget(model_label="anthropic:some-unreleased-model", fixed_prompt="x")
    assert prov["judge_context_window"] == 128_000


def test_env_context_window_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INDEXER_JUDGE_CONTEXT_WINDOW", "32000")
    budget, prov = _source_token_budget(
        model_label="anthropic:claude-opus-5", fixed_prompt="x",
    )
    assert prov["judge_context_window"] == 32_000
    assert budget < 32_000


def test_env_source_budget_override_short_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set =60000 to reproduce the pre-Stage-0 truncation behaviour exactly."""
    monkeypatch.setenv("INDEXER_JUDGE_SOURCE_TOKEN_BUDGET", "60000")
    budget, prov = _source_token_budget(
        model_label="anthropic:claude-opus-5", fixed_prompt="x",
    )
    assert budget == 60_000
    assert prov["budget_source"] == "env:INDEXER_JUDGE_SOURCE_TOKEN_BUDGET"


@pytest.mark.parametrize("bad", ["not-a-number", "0", "-5", "  "])
def test_env_overrides_reject_garbage(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("INDEXER_JUDGE_SOURCE_TOKEN_BUDGET", bad)
    budget, prov = _source_token_budget(
        model_label="anthropic:claude-sonnet-4-5-20250929", fixed_prompt="x",
    )
    assert prov["budget_source"] == "derived_from_context_window"
    assert budget != 0


def test_budget_floor_when_prompt_eats_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """A summary bigger than the window must not yield a negative budget."""
    monkeypatch.setenv("INDEXER_JUDGE_CONTEXT_WINDOW", "10000")
    budget, prov = _source_token_budget(
        model_label="anthropic:claude-sonnet-4-5-20250929", fixed_prompt="token " * 8_000,
    )
    assert budget == llm_judge.JUDGE_MIN_SOURCE_BUDGET_TOKENS
    assert prov["budget_source"] == "clamped_to_floor"


def test_output_reserve_matches_the_actual_judge_call_max_tokens() -> None:
    """If these drift apart the derivation over-books the window and 400s."""
    import inspect
    src = inspect.getsource(llm_judge._judge_call)
    assert "max_tokens=JUDGE_MAX_OUTPUT_TOKENS" in src
    assert 'kwargs["max_completion_tokens"] = JUDGE_MAX_OUTPUT_TOKENS' in src


# ---------- coverage judge: same class of problem ----------


@pytest.mark.asyncio
async def test_coverage_missing_results_key_is_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_judge(monkeypatch, {"tokens_in": 1, "tokens_out": 2})
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())
    assert crit.score == 0.0
    assert crit.details["degraded"] is True
    assert "results" in crit.details["degraded_reason"]


@pytest.mark.asyncio
async def test_coverage_overcount_is_degraded_not_a_perfect_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LANDMINE 3 (overcount half).

    The first Stage 0 pass DETECTED this ("ARITY MISMATCH" in notes) and then
    scored it anyway: `min(covered, len(points))/len(points)` == 1.0 with
    `passed=True` and `degraded=False`. A judge that ignored our 2-point
    checklist, invented 5 points of its own and marked them all covered
    earned a PERFECT coverage score. This test previously asserted that 1.0.
    """
    _stub_judge(monkeypatch, {
        "results": [{"point": f"p{i}", "covered": True} for i in range(5)],
    })
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())

    assert crit.score == 0.0, "a non-compliant coverage response must not score"
    assert crit.score != 1.0, "the exact number the pre-fix code returned"
    assert crit.passed is False
    assert crit.details["degraded"] is True
    assert crit.details["arity_mismatch"] is True
    assert crit.notes.startswith("DEGRADED:")
    assert crit.details["score_is_measurement"] is False
    # The raw judge output survives for audit rather than being discarded.
    assert len(crit.details["results"]) == 5


@pytest.mark.asyncio
async def test_coverage_undercount_is_degraded_not_a_low_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LANDMINE 3 (undercount half).

    1 verdict for 5 points used to score 0.2 with `degraded=False` — the four
    points the judge never answered were charged to the SUMMARY. They are a
    failure of the JUDGE, and 0.2 is a real-looking quality verdict for an
    instrument that did not run.
    """
    _stub_judge(monkeypatch, {"results": [{"point": "a", "covered": True}]})
    crit = await llm_judge._judge_coverage(
        _item(must_cover=["a", "b", "c", "d", "e"]), _result(),
    )

    assert crit.score == 0.0
    assert crit.score != pytest.approx(0.2), "the exact number the pre-fix code returned"
    assert crit.details["degraded"] is True
    assert crit.details["points_never_judged"] == ["b", "c", "d", "e"]
    assert crit.details["verdicts_on_undeclared_points"] == []


@pytest.mark.asyncio
async def test_coverage_right_arity_wrong_points_is_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LANDMINE 4 — the hole the length-only arity check could never see.

    Two verdicts for two declared points, so `len(results) == len(points)`
    and NOTHING fired: score 1.0, `arity_mismatch=False`, no flag anywhere.
    But the judge judged the capital of France, not our checklist.
    """
    _stub_judge(monkeypatch, {
        "results": [
            {"point": "the capital of France", "covered": True},
            {"point": "the boiling point of water", "covered": True},
        ],
    })
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())

    assert crit.score == 0.0
    assert crit.score != 1.0, "the exact number the pre-fix code returned"
    assert crit.details["degraded"] is True
    # Arity alone was clean — identity is what caught it.
    assert crit.details["arity_mismatch"] is False
    assert crit.details["point_identity_mismatch"] is True
    assert crit.details["points_never_judged"] == ["a", "b"]
    assert crit.details["verdicts_on_undeclared_points"] == [
        "the boiling point of water", "the capital of france",
    ]


@pytest.mark.asyncio
async def test_coverage_duplicate_verdict_with_right_arity_is_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiset, not set: judging "a" twice and never judging "b" keeps the
    arity AND the point vocabulary clean, but leaves a point unanswered."""
    _stub_judge(monkeypatch, {
        "results": [
            {"point": "a", "covered": True},
            {"point": "a", "covered": True},
        ],
    })
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())
    assert crit.score == 0.0
    assert crit.details["degraded"] is True
    assert crit.details["points_never_judged"] == ["b"]
    assert crit.details["verdicts_on_undeclared_points"] == ["a"]


@pytest.mark.asyncio
async def test_coverage_entry_missing_point_key_is_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verdict with no `point` has no identity — it cannot be attributed."""
    _stub_judge(monkeypatch, {
        "results": [{"covered": True}, {"covered": True}],
    })
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())
    assert crit.score == 0.0
    assert crit.details["point_identity_mismatch"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_results", [
    "not a list",
    {"a": True},
    None,
])
async def test_coverage_non_list_results_is_degraded(
    monkeypatch: pytest.MonkeyPatch, bad_results: object,
) -> None:
    """`data.get("results") or []` used to turn any of these into an empty
    list, and an empty list into a real 0/N score."""
    _stub_judge(monkeypatch, {"results": bad_results})
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())
    assert crit.score == 0.0
    assert crit.details["degraded"] is True
    assert "not a list" in crit.details["degraded_reason"]


@pytest.mark.asyncio
async def test_coverage_non_dict_entries_are_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`r.get("covered")` on a bare string would AttributeError mid-run."""
    _stub_judge(monkeypatch, {"results": ["a", "b"]})
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())
    assert crit.score == 0.0
    assert crit.details["degraded"] is True
    assert "are not objects" in crit.details["degraded_reason"]


@pytest.mark.asyncio
async def test_coverage_normal_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_judge(monkeypatch, {
        "results": [
            {"point": "a", "covered": True},
            {"point": "b", "covered": False},
        ],
    })
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())
    assert crit.score == pytest.approx(0.5)
    assert crit.details["arity_mismatch"] is False
    assert crit.details["point_identity_mismatch"] is False
    assert crit.details["point_order_matches"] is True
    assert crit.details["degraded"] is False
    assert judge_health_report()["degraded"] == []


@pytest.mark.asyncio
async def test_coverage_tolerates_cosmetic_echo_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The identity check must not manufacture false alarms.

    We render the checklist to the judge as "- {point}", so a compliant judge
    echoing the bullet, straightening a curly apostrophe, collapsing a double
    space, changing case or adding a full stop is NOT judging the wrong
    points. A gate that fires on healthy runs teaches people to ignore it.
    """
    _stub_judge(monkeypatch, {
        "results": [
            {"point": "-  Mentions the 2026 Globex deal.", "covered": True},
            {"point": "MENTIONS THE CEO\u2019S NAME", "covered": False},
        ],
    })
    crit = await llm_judge._judge_coverage(
        _item(must_cover=["Mentions the 2026 Globex deal", "Mentions the CEO's name"]),
        _result(),
    )
    assert crit.details["degraded"] is False
    assert crit.details["point_identity_mismatch"] is False
    assert crit.score == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_coverage_paraphrased_point_is_not_tolerated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The counterpart guard: normalization is cosmetic ONLY. A judge that
    answered a *paraphrase* of the point answered a different question."""
    _stub_judge(monkeypatch, {
        "results": [{"point": "Globex is mentioned somewhere", "covered": True}],
    })
    crit = await llm_judge._judge_coverage(
        _item(must_cover=["Mentions the 2026 Globex deal"]), _result(),
    )
    assert crit.score == 0.0
    assert crit.details["point_identity_mismatch"] is True


@pytest.mark.asyncio
async def test_coverage_reordered_points_still_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Order is recorded, not punished: each verdict carries its own point,
    so a shuffled-but-complete response scores identically."""
    _stub_judge(monkeypatch, {
        "results": [
            {"point": "b", "covered": False},
            {"point": "a", "covered": True},
        ],
    })
    crit = await llm_judge._judge_coverage(_item(must_cover=["a", "b"]), _result())
    assert crit.details["degraded"] is False
    assert crit.details["point_order_matches"] is False
    assert crit.score == pytest.approx(0.5)
    assert "reordered" in crit.notes


@pytest.mark.asyncio
async def test_coverage_with_no_declared_points_is_marked_vacuous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A document with no checklist takes full coverage weight for free.

    The score stays 1.0 (lowering it would silently re-baseline the
    aggregate, and `test_dataset_loader` already forbids an empty checklist
    on real items) but it must never READ as a measurement.
    """
    _stub_judge(monkeypatch, {"results": []})
    crit = await llm_judge._judge_coverage(_item(must_cover=[]), _result())
    assert crit.score == 1.0
    assert crit.details["vacuous"] is True
    assert crit.details["score_is_measurement"] is False
    assert crit.notes.startswith("VACUOUS:")
    # And it is visible at run level, not only in this row.
    assert judge_health_report()["degraded"] == [
        {"doc_id": "doc1", "criterion": "coverage",
         "reason": "no must-cover points declared — coverage 1.0 is vacuous, "
                   "not a measurement"},
    ]


# ---------- guard rail: cross-model routing must stay intact ----------


def test_cross_model_routing_prefers_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "judge_provider", "auto")
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-present")
    assert llm_judge._resolve_provider() == "anthropic"
    provider, label = llm_judge._resolve_judge_model()
    assert provider == "anthropic"
    assert label.startswith("anthropic:")


def test_cross_model_routing_falls_back_to_azure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "judge_provider", "auto")
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    assert llm_judge._resolve_provider() == "azure"
    provider, label = llm_judge._resolve_judge_model()
    assert provider == "azure"
    assert label.startswith("azure:")


@pytest.mark.asyncio
async def test_all_judged_runs_both_scorers(monkeypatch: pytest.MonkeyPatch) -> None:
    """TWO judge calls, FOUR criteria.

    Updated for rubric v1.1.0 (2026-08-10), which splits
    `hallucination_precision` and `source_recall` out of the faithfulness
    response as zero-weight DIAGNOSTICS. Asserting the set is now `==` four
    names rather than two is only safe because of the second half of this
    test: the two additions must be weightless. If they were ever given
    weight, `weighted_total` would be re-denominated and every mean already
    on disk under bench/runs — bakeoff3, cn1, v0.x — would silently stop
    meaning what it says. So this test asserts the columns AND the invariant
    that lets the columns be added at all."""
    _stub_judge(monkeypatch, {
        "claims_from_summary": _claims(3),
        "salient_source_facts": _facts(3, 3),
        "results": [{"point": "a", "covered": True}],
    })
    crits = await llm_judge.all_judged(_item(must_cover=["a"]), _result())
    assert {c.name for c in crits} == {
        "faithfulness", "coverage", "hallucination_precision", "source_recall",
    }

    # The two weighted criteria are still exactly the two that were here
    # before, and they still carry all the weight this call contributes.
    from customgpt_indexer.bench.rubric import DIAGNOSTIC_CRITERIA, WEIGHTS

    weighted = {c.name for c in crits if c.weight > 0}
    assert weighted == {"faithfulness", "coverage"}

    # The additions are zero-weight, declared diagnostic, and — the load-
    # bearing part — absent from WEIGHTS entirely, so the denominator of
    # every historical `weighted_total` is untouched.
    for name in ("hallucination_precision", "source_recall"):
        (crit,) = [c for c in crits if c.name == name]
        assert crit.weight == 0.0, f"{name} must not affect weighted_total"
        assert name in DIAGNOSTIC_CRITERIA
        assert name not in WEIGHTS

    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9
