"""Tests for the Anthropic cross-model judge wiring.

Solves the circular-eval P0 (gpt-4.1 judging gpt-4.1 output) flagged by both
the critic and Karpathy gap audits. When ANTHROPIC_API_KEY is set, the judge
routes to Claude — a different model family — breaking the self-evaluation
loop that was producing 126/126 "supported" verdicts in the baseline.
"""
from __future__ import annotations

import os

import pytest

from customgpt_indexer.meta_eval.judge import (
    _ANTHROPIC_RATES_PER_M,
    _estimate_anthropic_cost_usd,
    _resolve_judge_provider,
)
from customgpt_indexer.settings import settings

# ---------- provider resolution ----------


def test_resolve_provider_explicit_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    monkeypatch.setattr(settings, "anthropic_api_key", "")  # even without key, explicit wins
    assert _resolve_judge_provider() == "anthropic"


def test_resolve_provider_explicit_azure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "judge_provider", "azure")
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-fake")
    assert _resolve_judge_provider() == "azure"


def test_resolve_provider_auto_with_anthropic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "judge_provider", "auto")
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-not-empty")
    assert _resolve_judge_provider() == "anthropic"


def test_resolve_provider_auto_without_anthropic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "judge_provider", "auto")
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    assert _resolve_judge_provider() == "azure"


def test_resolve_provider_unknown_value_defaults_to_auto_logic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Documents CURRENT behaviour, and it is not behaviour I would choose.

    An unrecognised `judge_provider` silently falls through to the auto
    branch. With a key present that lands on Anthropic (harmless). WITHOUT a
    key it lands on Azure — so an operator who typos `judge_provider=anthropc`
    intending to force the cross-model judge gets gpt judging gpt instead,
    with nothing in the config or the scorecard saying the override was never
    honoured. That is the self-evaluation P0 reappearing through a typo.

    The fix belongs in `meta_eval/judge.py::_resolve_judge_provider` (reject
    unknown values loudly, or at minimum record `judge_provider_requested`
    alongside the resolved one). That module is outside this Stage 0
    ownership block; this docstring is the handoff, not an endorsement.
    """
    monkeypatch.setattr(settings, "judge_provider", "weird-value")
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-yes")
    assert _resolve_judge_provider() == "anthropic"

    # The bad half: same typo, no key, silent self-judging.
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    assert _resolve_judge_provider() == "azure", (
        "a typo'd judge_provider silently disables the cross-model judge"
    )


# ---------- cost rates ----------


def test_anthropic_rates_cover_expected_models() -> None:
    """The default judge model and a few siblings must have rates declared."""
    expected = {
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5-20251001",
    }
    for m in expected:
        assert m in _ANTHROPIC_RATES_PER_M, f"missing Anthropic rate for {m}"


@pytest.mark.parametrize("model,tin,tout,expected", [
    ("claude-sonnet-4-5-20250929", 1_000_000, 1_000_000, 3.00 + 15.00),
    ("claude-haiku-4-5-20251001", 1_000_000, 1_000_000, 1.00 + 5.00),
])
def test_anthropic_cost_estimate(model: str, tin: int, tout: int, expected: float) -> None:
    cost = _estimate_anthropic_cost_usd(model, tin, tout)
    assert cost == pytest.approx(expected, rel=1e-9)


def test_anthropic_unknown_model_uses_sonnet_fallback() -> None:
    """Documents CURRENT behaviour. Flagged, not endorsed.

    An unpriced model silently returns a sonnet-rate number that is
    indistinguishable in the scorecard from a real price. "We do not know
    what this cost" is being rendered as a dollar figure. The honest shape is
    a cost with an `is_estimated_from_fallback_rate` marker attached, which
    belongs to the cost-ledger owner (`meta_eval/judge.py` + the Stage 0.4
    ledger), not to this block.
    """
    cost = _estimate_anthropic_cost_usd("imaginary-claude-99", 1_000_000, 1_000_000)
    assert cost == pytest.approx(3.00 + 15.00)


# ---------- live integration (real Anthropic API call) ----------

LIVE_ENABLED = os.environ.get("LIVE_E2E") == "1"


@pytest.mark.skipif(not LIVE_ENABLED, reason="set LIVE_E2E=1 for live cross-model judge")
@pytest.mark.asyncio
async def test_live_anthropic_judge_returns_structured_score() -> None:
    """Real Anthropic call — verify we can parse a Claude judge response.

    Uses a tiny in-memory artifact + the smallest rubric to keep cost low."""
    if not settings.anthropic_api_key:
        pytest.skip("ANTHROPIC_API_KEY not set in test environment")

    from customgpt_indexer.meta_eval.judge import judge_artifact
    from customgpt_indexer.meta_eval.rubrics import RUBRICS

    rubric = RUBRICS["plan_spec"]
    # Tiny well-formed plan-spec artifact.
    artifact = (
        "# Spec: Add User Login\n\n"
        "## Context\n"
        "Users need to authenticate to access their data. Currently "
        "anonymous access only — security gap flagged by SOC2 audit.\n\n"
        "## Plan\n"
        "1. Add `/login` endpoint accepting email + password.\n"
        "2. Hash passwords with bcrypt.\n"
        "3. Issue JWT with 24h expiry.\n\n"
        "## Risks\n"
        "- Password reuse: out of scope; we use HIBP later.\n"
        "- Token theft: short expiry, refresh flow in v2.\n\n"
        "## Verification\n"
        "- pytest tests/test_login.py — must show 4xx on bad password.\n"
        "- Manual curl smoke test with valid creds — must return 200 + JWT.\n"
    )
    # Force Anthropic provider for this test.
    import customgpt_indexer.meta_eval.judge as judge_mod
    original = judge_mod._resolve_judge_provider
    judge_mod._resolve_judge_provider = lambda: "anthropic"
    try:
        card = await judge_artifact(
            artifact_path="test_artifact.md",
            artifact_text=artifact,
            rubric=rubric,
        )
    finally:
        judge_mod._resolve_judge_provider = original

    # Real LLM round-trip happened; assertions on the shape, not exact scores.
    assert card.judge_model.startswith("anthropic:claude")
    assert card.tokens_in > 100
    assert card.tokens_out > 50
    assert card.cost_usd > 0
    assert 0.0 <= card.weighted_score <= 1.0
    assert all(1 <= c.score <= 5 for c in card.criteria)
    # Each criterion should have evidence + reasoning populated.
    populated = sum(1 for c in card.criteria if len(c.evidence) > 5)
    assert populated >= len(card.criteria) // 2, (
        f"only {populated}/{len(card.criteria)} criteria had real evidence"
    )
