"""Tests for the D2 cost-tier model resolver."""
from __future__ import annotations

import pytest

from customgpt_indexer.agent.loop import COST_TIER_MODELS, _resolve_deployments
from customgpt_indexer.models import CostTier
from customgpt_indexer.settings import settings


def test_all_tiers_in_map() -> None:
    """Every CostTier enum value must be in the deployment map."""
    for tier in CostTier:
        assert tier.value in COST_TIER_MODELS, f"missing tier in map: {tier.value}"


@pytest.mark.parametrize("tier,extract,compose", [
    ("low",       "gpt-5-nano",   "gpt-5-nano"),
    ("medium",    "gpt-4.1-mini", "gpt-5-nano"),
    ("high",      "gpt-4.1-mini", "gpt-5.4"),
    ("xhigh",     "gpt-4.1-mini", "gpt-5.5"),
    ("ultrahigh", "gpt-5.5",      "gpt-5.5"),
])
def test_resolve_explicit_tier(tier: str, extract: str, compose: str) -> None:
    e, c = _resolve_deployments(tier)
    assert e == extract
    assert c == compose


def test_resolve_none_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """When request specifies no tier, settings.default_cost_tier is used."""
    monkeypatch.setattr(settings, "default_cost_tier", "low")
    e, c = _resolve_deployments(None)
    assert e == "gpt-5-nano"
    assert c == "gpt-5-nano"


def test_resolve_unknown_tier_logs_warning_and_falls_back(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown tier falls back to .env defaults — never raises."""
    import logging
    monkeypatch.setattr(settings, "azure_openai_deployment_extract", "gpt-test-extract")
    monkeypatch.setattr(settings, "azure_openai_deployment_compose", "gpt-test-compose")

    with caplog.at_level(logging.WARNING, logger="customgpt_indexer.agent.loop"):
        e, c = _resolve_deployments("nonsense-tier")

    assert e == "gpt-test-extract"
    assert c == "gpt-test-compose"
    assert any("Unknown cost_tier" in r.message for r in caplog.records)


def test_resolve_case_insensitive() -> None:
    e, c = _resolve_deployments("ULTRAHIGH")
    assert (e, c) == ("gpt-5.5", "gpt-5.5")


def test_tier_ordering_makes_economic_sense() -> None:
    """Sanity: tiers are ordered such that low ≤ medium ≤ high ≤ xhigh ≤
    ultrahigh in compute power. We don't have published list prices for
    gpt-5.x yet, so this is a coarse 'is the compose model at least as
    capable' check by deployment-name suffix."""
    # nano < mini < no-suffix < .4 < .5 (rough ordering)
    rank = {"nano": 1, "mini": 2, "5.4": 3, "5.5": 4}
    def score(name: str) -> int:
        for k, v in rank.items():
            if name.endswith(k):
                return v
        return 5
    prev = 0
    for tier in ("low", "medium", "high", "xhigh", "ultrahigh"):
        _, compose = COST_TIER_MODELS[tier]
        s = score(compose)
        assert s >= prev, f"tier {tier!r} compose model {compose!r} regresses below previous"
        prev = s
