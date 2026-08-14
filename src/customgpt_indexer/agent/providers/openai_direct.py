"""`OpenAIProvider` — OpenAI direct (api.openai.com), for the bake-off.

Exists so the bake-off can put `openai:gpt-5.6-luna` (1M ctx, $0.20/$1.20, GA
2026-07-09) head to head against `azure:gpt-4o-mini` and the Gemini flash-lite
SKUs on OUR documents. Today's finding is that gpt-4o-mini is the worst of the
cheap tier and gpt-5.6-luna is cheaper than gemini-3.1-flash-lite; quality on
our corpus is unmeasured for all of them, and this module is what makes the
measurement runnable rather than argued.

Module name is `openai_direct`, not `openai`, on purpose: a module called
`openai` inside this package would be a coin-flip away from shadowing the SDK
for anyone who ever adds a relative import.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from customgpt_indexer.agent.providers.base import (
    LLMResponse,
    ProviderNotConfiguredError,
)
from customgpt_indexer.agent.providers.openai_compat import chat_complete


@lru_cache(maxsize=1)
def openai_client() -> Any:
    """The one AsyncOpenAI handle, built on first use.

    Mirrors `azure_client()`: raises at CALL time, not import time, with a
    message that names the exact env var and where to get it."""
    from openai import AsyncOpenAI  # local import keeps import-time clean

    from customgpt_indexer.settings import settings

    if not settings.openai_api_key:
        raise ProviderNotConfiguredError(
            "OPENAI_API_KEY is empty, so no `openai:*` model can be called. "
            "Add it to .env (gitignored). This is a hard failure on purpose: a "
            "provider that silently falls back to a different vendor would make "
            "the bake-off compare two things while claiming to compare two "
            "others."
        )
    kwargs: dict[str, Any] = {"api_key": settings.openai_api_key}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    if settings.llm_request_timeout_s:
        kwargs["timeout"] = float(settings.llm_request_timeout_s)
    return AsyncOpenAI(**kwargs)


class OpenAIProvider:
    """OpenAI direct. Same dialect as Azure, different client construction."""

    name = "openai"

    #: CONSERVATIVE FLOOR — see `AzureOpenAIProvider.max_input_tokens`. The
    #: one window verified live for this provider is
    #: `openai:gpt-5.6-luna` -> 922,000 in / 128,000 out (2026-08-06), which
    #: lives in `base.VERIFIED_CONTEXT_WINDOWS` rather than being smeared
    #: across the whole provider as if every model had it.
    max_input_tokens = 128_000

    def __init__(self, *, client_factory: Callable[[], Any] | None = None) -> None:
        self._client_factory = client_factory or openai_client

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        return await chat_complete(
            self._client_factory(),
            provider_name=self.name,
            model=model,
            system=system,
            user=user,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            json_mode=json_mode,
        )
