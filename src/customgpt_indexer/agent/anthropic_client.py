"""Anthropic Claude client — used as a CROSS-MODEL JUDGE.

Why this exists: the bench/meta_eval LLM-judge previously used the same
Azure deployment that GENERATED the output (`azure_openai_deployment_compose`).
Both critic and Karpathy gap-audit flagged this as a P0 — same model judging
its own work produces inflated faithfulness scores (126/126 "supported"
across all docs in the v0.1.0 baseline).

Pulling Claude as a SEPARATE judge breaks the circularity. The
ANTHROPIC_API_KEY was harvested from `customgpt-v3-benchmark/.env`.
"""
from __future__ import annotations

from functools import lru_cache

from anthropic import AsyncAnthropic

from customgpt_indexer.settings import settings


@lru_cache(maxsize=1)
def anthropic_client() -> AsyncAnthropic:
    if not settings.anthropic_api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is empty. The Anthropic judge requires this "
            "key — pull from a sister repo's .env or set explicitly."
        )
    return AsyncAnthropic(api_key=settings.anthropic_api_key)
