"""Azure OpenAI async client.

Azure routes by deployment name, not model name:
    AsyncAzureOpenAI(api_key=..., azure_endpoint=..., api_version=...)
    client.chat.completions.create(model=<deployment>, ...)

Stage 0 fix — the OpenAI Agents SDK is gone. This module used to import
`agents` and expose `azure_chat_model()`, `extract_model()`, `compose_model()`
and `configure_runtime()`. Karpathy's K2 fix had already moved both Extract and
Compose onto the raw async client, which left those four functions with ZERO
callers except `configure_runtime()` — and all that did was configure an SDK
nothing used. The `openai-agents` dependency has been dropped from
pyproject.toml accordingly: a dependency whose only role is to be imported is
attack surface and CI weight with no offsetting value.
"""
from __future__ import annotations

from functools import lru_cache

from openai import AsyncAzureOpenAI

from customgpt_indexer.settings import settings


@lru_cache(maxsize=1)
def azure_client() -> AsyncAzureOpenAI:
    if not settings.azure_openai_main_key:
        raise RuntimeError(
            "AZURE_OPENAI_MAIN_KEY is empty. Populate .env from .env.example and set your own Azure OpenAI key."
        )
    return AsyncAzureOpenAI(
        api_key=settings.azure_openai_main_key,
        azure_endpoint=settings.azure_openai_main_api,
        api_version=settings.azure_openai_api_version,
    )
