"""The OpenAI chat-completions dialect, spoken by two providers.

Azure OpenAI and OpenAI-direct differ in exactly one thing that matters here:
how the client is constructed (deployment routing + api_version vs a bare API
key). The request they accept and the response they return are the same
object, so the kwarg juggling lives here ONCE and both providers call it.

That single copy is the point. The pre-Bake-off code had this logic inlined
three times and the three copies had already drifted apart.
"""
from __future__ import annotations

import logging
from typing import Any

from customgpt_indexer.agent.providers.base import (
    LLMResponse,
    ProviderError,
    is_reasoning_model,
)

log = logging.getLogger(__name__)


def cached_prompt_tokens(response: Any) -> int:
    """Prompt tokens the provider served from ITS cache, when reported.

    Exposed as `usage.prompt_tokens_details.cached_tokens`. It is a SUBSET of
    `prompt_tokens` and is billed at the cheaper `cached_in` rate, so ignoring
    it over-states cost. Absent field -> 0, which is the honest reading of
    "the provider did not tell us", not a guess.

    (Moved verbatim from `loop._cached_prompt_tokens`, which now delegates
    here so there is one implementation for every OpenAI-dialect provider.)
    """
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None)
    return int(getattr(details, "cached_tokens", 0) or 0)


def build_chat_kwargs(
    *,
    model: str,
    system: str,
    user: str,
    max_output_tokens: int | None,
    temperature: float | None,
    json_mode: bool,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The whole reasoning-vs-classic contract, in one place.

    Rules, and the pre-refactor call site each one preserves:

      * `json_mode`            -> `response_format={"type": "json_object"}`
                                  (loop._call_extract, classify).
      * reasoning model        -> `max_completion_tokens`, temperature OMITTED
                                  (loop._call_compose, classify).
                                  gpt-5.6-luna 400s on `max_tokens`; every
                                  gpt-5.x rejects temperature != 1.0.
      * classic model          -> `max_tokens` + temperature as given
                                  (loop._call_compose classic branch).
      * `max_output_tokens=None` -> NO cap key at all. `loop._call_extract`
                                  never sent one and adding one now would be
                                  a behaviour change, not a refactor.
      * `extra_body=None`        -> NO `extra_body` key at all. Azure and
                                  OpenAI-direct never pass one, so their
                                  request is byte-identical to before.

    `extra_body` is the OpenAI SDK's escape hatch for fields the typed client
    does not model. `OpenRouterProvider` uses it — and only it — to PIN the
    upstream route (`provider.only` + `allow_fallbacks: false`), because
    OpenRouter's catalogue price is the CHEAPEST route's price and an
    unpinned call can be served by a route costing up to 3.6x that. An
    unpinned openrouter cost is a number we cannot attribute; a pinned one is
    a fact. See `providers/openrouter.py::PINNED_ROUTES`.

    Split out from `complete()` so the tests can assert the exact kwargs
    without a live client — behaviour preservation is the gate on this
    change, and a gate you cannot inspect is not a gate.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    reasoning = is_reasoning_model(model)
    if max_output_tokens is not None:
        key = "max_completion_tokens" if reasoning else "max_tokens"
        kwargs[key] = int(max_output_tokens)
    if temperature is not None and not reasoning:
        kwargs["temperature"] = float(temperature)
    if extra_body:
        kwargs["extra_body"] = dict(extra_body)
    return kwargs


async def chat_complete(
    client: Any,
    *,
    provider_name: str,
    model: str,
    system: str,
    user: str,
    max_output_tokens: int | None,
    temperature: float | None,
    json_mode: bool,
    extra_body: dict[str, Any] | None = None,
) -> LLMResponse:
    """Issue one chat completion against an OpenAI-dialect client."""
    kwargs = build_chat_kwargs(
        model=model,
        system=system,
        user=user,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        json_mode=json_mode,
        extra_body=extra_body,
    )
    try:
        response = await client.chat.completions.create(**kwargs)
    except Exception as exc:  # re-raised as ProviderError, never swallowed
        raise ProviderError(
            f"{provider_name}:{model} chat.completions.create failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice is not None else None
    text = getattr(message, "content", None) or ""
    finish_reason = getattr(choice, "finish_reason", None) if choice is not None else None

    usage = getattr(response, "usage", None)
    return LLMResponse(
        text=text,
        tokens_in=int(getattr(usage, "prompt_tokens", 0) or 0),
        tokens_out=int(getattr(usage, "completion_tokens", 0) or 0),
        cached_tokens=cached_prompt_tokens(response),
        # What the provider says it ran, not what we asked for.
        model=str(getattr(response, "model", None) or model),
        finish_reason=finish_reason,
        raw=response,
    )
