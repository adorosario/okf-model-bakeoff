"""Provider registry: namespaced model id in, provider + bare model out.

Bake-off (Stage 2). Public surface:

    parse_model_id("openai:gpt-5.6-luna")   -> ("openai", "gpt-5.6-luna")
    resolve_provider("openai:gpt-5.6-luna") -> (OpenAIProvider(), "gpt-5.6-luna")
    get_provider("gemini")                  -> GeminiProvider()

`resolve_provider` is what call sites use, because it is the one function that
guarantees the string used to CHOOSE the client and the string used to PRICE
the call are derived from the same namespaced id. That is the invariant; the
registry is just plumbing under it.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

from customgpt_indexer.agent.providers.azure import AzureOpenAIProvider
from customgpt_indexer.agent.providers.base import (
    KNOWN_PROVIDERS,
    TRUNCATION_FINISH_REASONS,
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderNotConfiguredError,
    UnknownProviderError,
    is_reasoning_model,
    namespaced,
    parse_model_id,
    verified_context_window,
)
from customgpt_indexer.agent.providers.gemini import GeminiProvider
from customgpt_indexer.agent.providers.openai_direct import OpenAIProvider
from customgpt_indexer.agent.providers.openrouter import (
    PINNED_ROUTES,
    OpenRouterProvider,
    RouteMismatchError,
    UnpinnedRouteError,
    reported_upstream_cost,
    served_provider,
)

__all__ = [
    "KNOWN_PROVIDERS",
    "PINNED_ROUTES",
    "TRUNCATION_FINISH_REASONS",
    "AzureOpenAIProvider",
    "GeminiProvider",
    "LLMProvider",
    "LLMResponse",
    "OpenAIProvider",
    "OpenRouterProvider",
    "ProviderError",
    "ProviderNotConfiguredError",
    "RouteMismatchError",
    "UnknownProviderError",
    "UnpinnedRouteError",
    "get_provider",
    "is_reasoning_model",
    "namespaced",
    "parse_model_id",
    "reported_upstream_cost",
    "resolve_provider",
    "served_provider",
    "verified_context_window",
]

#: Providers this module can actually construct. `anthropic` is in
#: `KNOWN_PROVIDERS` (it is a valid price-book namespace and `classify.py`
#: can route to it) but it is NOT here: it still goes through
#: `agent/anthropic_client.py` and its own message-shaped API, and pretending
#: otherwise would mean writing an adapter this change has no test budget to
#: prove. Asking for it raises a message that says exactly that.
_IMPLEMENTED: dict[str, type] = {
    "azure": AzureOpenAIProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    # OpenAI-API-compatible broker; same AsyncOpenAI client, different
    # base_url + two etiquette headers + a pinned upstream route. Model ids
    # are `openrouter:<vendor>/<model>`, so the slash rides in the model half.
    "openrouter": OpenRouterProvider,
}


@cache
def _cached_provider(name: str) -> LLMProvider:
    return _IMPLEMENTED[name]()  # type: ignore[return-value]


def get_provider(name: str) -> LLMProvider:
    """Return the shared provider instance for `name`.

    Cached because the underlying clients (AsyncAzureOpenAI, AsyncOpenAI) hold
    connection pools; Gemini builds a fresh `httpx.AsyncClient` per call so its
    instance is stateless and safe to share.
    """
    key = (name or "").strip().lower()
    impl = _IMPLEMENTED.get(key)
    if impl is None:
        if key in KNOWN_PROVIDERS:
            raise UnknownProviderError(
                f"provider {key!r} is a valid price-book namespace but has no "
                "LLMProvider implementation in agent/providers. "
                f"Implemented: {sorted(_IMPLEMENTED)}."
            )
        raise UnknownProviderError(
            f"unknown provider {key!r}; implemented: {sorted(_IMPLEMENTED)}"
        )
    return _cached_provider(key)


def resolve_provider(
    model_id: str,
    *,
    default_provider: str | None = None,
    azure_client_factory: Callable[[], Any] | None = None,
) -> tuple[LLMProvider, str]:
    """`"<provider>:<model>"` -> `(provider_instance, bare_model)`.

    `azure_client_factory` exists so a module that already imports
    `azure_client` into its own namespace (`loop.py`, `classify.py`) keeps
    that name as its seam — their existing tests monkeypatch exactly that
    attribute, and a refactor that silently moves a test seam has changed
    behaviour in the one place nobody looks.
    """
    provider_name, model = parse_model_id(model_id, default_provider=default_provider)
    if provider_name == "azure" and azure_client_factory is not None:
        return AzureOpenAIProvider(client_factory=azure_client_factory), model
    return get_provider(provider_name), model
