"""`OpenRouterProvider` — the Chinese-lab tier, on a PINNED route.

Bake-off (Stage 3). OpenRouter is OpenAI-API-compatible, so this module is
deliberately thin: it builds an `AsyncOpenAI` handle at
`https://openrouter.ai/api/v1` and hands it to the same
`openai_compat.chat_complete` that Azure and OpenAI-direct use. There is no
bespoke HTTP client here, and there must not be one — a second dialect
implementation is a second place for the reasoning/classic kwarg rule to be
wrong.

Namespace is `openrouter:<vendor>/<model>` (`openrouter:qwen/qwen3.7-flash`).
`parse_model_id` splits on the FIRST colon only, so the slash in the model
half survives into both the API call and the price-book key.

---------------------------------------------------------------------------
WHY THIS FILE PINS THE UPSTREAM ROUTE
---------------------------------------------------------------------------
OpenRouter is a BROKER. `GET /models` publishes one price per model, but that
price is the CHEAPEST endpoint's price, and a request with no routing
preference may be served by any healthy endpoint. Verified 2026-08-07 against
`GET /models/<id>/endpoints`:

    inclusionai/ling-3.0-flash   Novita   $0.021/$0.063
                                 DeepInfra $0.075/$0.220   <- 3.6x / 3.5x
    qwen/qwen3-32b               SiliconFlow $0.14/$0.57
                                 Groq      $0.29/$0.59     <- 2.1x / 1.0x
    deepseek/deepseek-v4-flash   DeepInfra $0.09/$0.18
                                 Phala     $0.20/$0.40     <- 2.2x / 2.2x
    moonshotai/kimi-k2.6         Baidu     $0.5795/$2.44
                                 Together  $1.20/$4.50     <- 2.1x / 1.8x

So the rate rows in `model_rates.yaml` are only true of ONE route each. An
unpinned run would produce a cost column that is a lower bound of unknown
tightness — exactly the "cost number we cannot attribute" this repo refuses
to publish. `price()` cannot know which route served a call; it is keyed on
the model id alone and (correctly) has no provider dimension.

Rather than caveat the number, this module removes the variable:

  * every `openrouter:*` request carries
    `provider: {"only": [<tag>], "allow_fallbacks": false}`, so exactly one
    endpoint may serve it and the rate row is that endpoint's published rate;
  * the response's `provider` field is CHECKED against the pin, and a
    disagreement raises rather than being priced. With `allow_fallbacks:
    false` it should be unreachable; it is asserted anyway, because the whole
    value of the pin is that nothing silently substitutes for it;
  * a model with no entry in `PINNED_ROUTES` raises before the call. The
    alternative — let it route freely and price it off the catalogue — is a
    plausible-looking wrong number, which this repo treats as worse than a
    hole.

`LLMResponse.raw` keeps the whole response, so `served_provider()` and
`reported_upstream_cost()` below can recover what actually served the request
and what OpenRouter actually billed for it. The billed figure is the
independent check on the rate row: `tests/test_openrouter_provider.py`'s smoke
path reconciles `price()` against `usage.cost` to within a rounding epsilon.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from customgpt_indexer.agent.providers.base import (
    LLMResponse,
    ProviderError,
    ProviderNotConfiguredError,
)
from customgpt_indexer.agent.providers.openai_compat import chat_complete

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The pins
# ---------------------------------------------------------------------------
#
# model id (bare, as sent to the API)  ->  (endpoint tag, provider_name)
#
# `tag` is what `provider.only` accepts; `provider_name` is what the response
# echoes back in its `provider` field, which is what `_assert_route` compares.
# Both come from `GET /models/<id>/endpoints`, read 2026-08-07. Each pin is
# the endpoint whose published price IS the rate row in
# `src/customgpt_indexer/model_rates.yaml`, and
# `tests/test_openrouter_provider.py` asserts that correspondence against the
# `route:` block carried on every `openrouter:*` row — so the pin and the
# price cannot drift apart in a diff.
PINNED_ROUTES: dict[str, tuple[str, str]] = {
    # Alibaba is the ONLY endpoint for both Qwen flash SKUs, so these two pins
    # are documentation rather than a choice. Pinned anyway: "only one route
    # today" is not a property that stays true, and the day a second appears
    # is the day an unpinned arm starts quoting the wrong rate.
    "qwen/qwen3.7-flash": ("alibaba", "Alibaba"),
    "qwen/qwen3.5-flash-02-23": ("alibaba/fp8", "Alibaba"),
    # 24 endpoints, $0.09/$0.18 to $0.20/$0.40. DeepInfra is the cheapest AND
    # serves the full 1,048,576 window.
    "deepseek/deepseek-v4-flash-0731": ("deepinfra/fp4", "DeepInfra"),
    # 2 endpoints. Novita is 3.6x cheaper on input than DeepInfra and serves
    # the full 262,144 window (DeepInfra serves 131,072).
    "inclusionai/ling-3.0-flash": ("novita", "Novita"),
    # Single endpoint (ByteDance's own Seed).
    "bytedance-seed/seed-1.6-flash": ("seed/fp8", "Seed"),
    # 5 endpoints. REPINNED 2026-08-10, DeepInfra -> SiliconFlow, because the
    # cheapest route was not a route this corpus fits through.
    #
    # DeepInfra is the cheapest row ($0.08/$0.28) and serves the SMALLEST
    # window of the five, 40,960 tokens. The cn1 run proved that is not an
    # academic limit: `gutenberg_alice_excerpt` (49,491 tokens) and
    # `wikipedia_table_of_contents_layout` (45,816) both 400'd, so a12 was
    # scored on 13 self-selected documents while the other arms were scored
    # on 16. A cheaper price paid for with a smaller denominator is not a
    # cheaper arm; it is an incomparable one, and the arm whose whole job is
    # to be the price-comparable GENERATION CONTROL cannot be the one arm
    # measured on a different corpus.
    #
    # Endpoints re-probed 2026-08-10 (5 seen, prices per 1M in/out):
    #     deepinfra/fp8    0.08 /0.28    window  40,960   max_out  16,384
    #     nebius/base      0.10 /0.30    window  40,960   max_out  (none)
    #     alibaba/fp8      0.104/0.416   window 131,072   max_out   8,192  DEAD
    #     siliconflow/fp8  0.14 /0.57    window 131,072   max_out 131,072  <- pinned
    #     groq             0.29 /0.59    window 131,072   max_out  40,960
    #
    # WHY NOT ALIBABA, WHICH IS CHEAPER AND ALSO SERVES 131,072. Because it
    # does not work, and it does not work SILENTLY — a third instance of the
    # `availability does not prove usability` failure mode this file already
    # documents for ling-3.0-flash and qwen3.5-flash. A json_mode request to
    # alibaba/fp8 returns HTTP 200 with:
    #
    #     text ""   tokens_in 0   tokens_out 0   finish_reason None
    #     no `provider` field, no `usage` block, no `cost`
    #
    # It raises nothing. The pipeline built an init.md around the nothing and
    # every document came back EMPTY — caught only by the CN1 empty-artefact
    # gate, which turned 5 documents into error rows before the run was
    # killed. Note what the first probe of this endpoint said: a 20-token
    # ping "succeeded". It proved the endpoint ANSWERS, not that it RETURNS
    # ANYTHING, and those are different facts — the same distinction as
    # `a rate row proves arithmetic, not availability`, one level further in.
    # Probe for CONTENT, never for the absence of an exception.
    #
    # SiliconFlow verified 2026-08-10 on the same request: 2,039 in / 506 out,
    # finish_reason "stop", real JSON body, `usage.cost` reported. At
    # $0.14/$0.57 it is above a2's incumbent gpt-4o-mini ($0.15/$0.60) on
    # input and below it on output, so a12 remains a fair price-comparable
    # control. Its max_out of 131,072 also retires the output-cap caveat
    # entirely.
    "qwen/qwen3-32b": ("siliconflow/fp8", "SiliconFlow"),
    # 23 endpoints, $0.5795/$2.44 to $1.20/$4.50. Baidu is the cheapest.
    "moonshotai/kimi-k2.6": ("baidu/fp4", "Baidu"),
}


class UnpinnedRouteError(ProviderError):
    """An `openrouter:*` model with no entry in `PINNED_ROUTES`.

    Raised BEFORE the call. OpenRouter would happily serve it off any
    endpoint, and the ledger would price it off the catalogue's cheapest-route
    number — a cost that reads like a measurement and is not one."""


class RouteMismatchError(ProviderError):
    """OpenRouter served the request from an endpoint we did not pin.

    Should be unreachable with `allow_fallbacks: false`. If it ever fires, the
    cost the ledger is about to record is for the wrong endpoint, so it
    raises instead of being recorded."""


def _normalize(name: str) -> str:
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


@lru_cache(maxsize=1)
def openrouter_client() -> Any:
    """The one AsyncOpenAI handle aimed at OpenRouter, built on first use.

    Mirrors `openai_client()` / `azure_client()`: raises at CALL time, never
    at import time, so `tests/test_import_without_secrets.py` keeps passing.

    `default_headers` carries OpenRouter's requested etiquette headers
    (`HTTP-Referer`, `X-Title`), which identify the calling app on their
    dashboards. They are not authentication and their absence would not fail
    a call; sending them is the deal for using a broker."""
    from openai import AsyncOpenAI  # local import keeps import-time clean

    from customgpt_indexer.settings import settings

    if not settings.openrouter_api_key:
        raise ProviderNotConfiguredError(
            "OPENROUTER_API_KEY is empty, so no `openrouter:*` model can be "
            "called. Add it to .env (gitignored). This is a hard failure on "
            "purpose: a provider that silently falls back to a different "
            "vendor would make the bake-off compare two things while claiming "
            "to compare two others."
        )
    kwargs: dict[str, Any] = {
        "api_key": settings.openrouter_api_key,
        "base_url": settings.openrouter_base_url or "https://openrouter.ai/api/v1",
        "default_headers": {
            "HTTP-Referer": settings.openrouter_referer,
            "X-Title": settings.openrouter_title,
        },
    }
    if settings.llm_request_timeout_s:
        kwargs["timeout"] = float(settings.llm_request_timeout_s)
    return AsyncOpenAI(**kwargs)


def route_body(model: str) -> dict[str, Any]:
    """The `extra_body` that pins `model` to exactly one upstream endpoint.

    Raises `UnpinnedRouteError` for an unknown model rather than returning an
    empty body: "no pin" and "pinned to nothing" must not look the same to the
    request builder."""
    pin = PINNED_ROUTES.get(model)
    if pin is None:
        raise UnpinnedRouteError(
            f"openrouter:{model} has no pinned route in "
            f"providers/openrouter.py::PINNED_ROUTES. OpenRouter's catalogue "
            f"price is its CHEAPEST endpoint's price and an unpinned call may "
            f"be served by an endpoint costing several times that, so the "
            f"ledger's cost for this call would be a lower bound of unknown "
            f"tightness rather than a measurement. Add the model to "
            f"PINNED_ROUTES together with a matching `route:` block on its "
            f"model_rates.yaml row. Pinned: {sorted(PINNED_ROUTES)}"
        )
    tag, _provider_name = pin
    return {"provider": {"only": [tag], "allow_fallbacks": False}}


def served_provider(response: Any) -> str | None:
    """The endpoint OpenRouter says served the request, or None.

    OpenRouter adds a top-level `provider` field the typed OpenAI SDK does not
    model, so it arrives as a pydantic extra. Read both ways rather than
    assuming which one this SDK version uses."""
    direct = getattr(response, "provider", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    extra = getattr(response, "model_extra", None) or {}
    value = extra.get("provider") if isinstance(extra, dict) else None
    return value.strip() if isinstance(value, str) and value.strip() else None


def reported_upstream_cost(response: Any) -> float | None:
    """`usage.cost` — what OpenRouter says it actually billed, in USD.

    NOT used to price anything: `price()` and `model_rates.yaml` remain the
    single source of truth, exactly as for every other provider. This is the
    INDEPENDENT CHECK on the rate row — if the two disagree by more than
    rounding, either the row or the pin is wrong, and the smoke test says so.
    Returns None when the field is absent, which is the honest reading of "the
    broker did not tell us", never 0.0."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    value = getattr(usage, "cost", None)
    if value is None:
        extra = getattr(usage, "model_extra", None) or {}
        value = extra.get("cost") if isinstance(extra, dict) else None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class OpenRouterProvider:
    """OpenRouter, on a pinned route. Same dialect as OpenAI-direct."""

    name = "openrouter"

    #: CONSERVATIVE FLOOR across the pinned routes — see
    #: `AzureOpenAIProvider.max_input_tokens`. The smallest pinned window is
    #: qwen/qwen3-32b's, and a floor that quietly claimed the catalogue's
    #: maximum for that model would be a window we have not bought. Per-model
    #: windows are on the rate rows' `context:` blocks, sourced from the
    #: PINNED endpoint rather than from the catalogue's across-all-routes
    #: maximum.
    #:
    #: 2026-08-10: 40,960 -> 131,072, because qwen3-32b was repinned from
    #: DeepInfra to SiliconFlow (see `PINNED_ROUTES`). This constant is DERIVED,
    #: not chosen — `tests/test_openrouter_provider.py` recomputes it as the
    #: min over the rate rows and fails if the two ever disagree, so it
    #: cannot drift away from the routes it claims to describe.
    max_input_tokens = 131_072

    def __init__(self, *, client_factory: Callable[[], Any] | None = None) -> None:
        self._client_factory = client_factory or openrouter_client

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
        extra_body = route_body(model)          # raises on an unpinned model
        response = await chat_complete(
            self._client_factory(),
            provider_name=self.name,
            model=model,
            system=system,
            user=user,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            json_mode=json_mode,
            extra_body=extra_body,
        )
        self._assert_route(model, response)
        return response

    @staticmethod
    def _assert_route(model: str, response: LLMResponse) -> None:
        """Fail loudly if something other than the pinned endpoint answered."""
        expected = PINNED_ROUTES[model][1]
        actual = served_provider(response.raw)
        if actual is None:
            # Not fatal: the pin was still sent with allow_fallbacks: false, so
            # the broker could not have used another endpoint. But the check we
            # rely on did not run, and silence about that is how a check rots.
            log.warning(
                "openrouter:%s did not report a `provider` field, so the pinned "
                "route (%s) could not be confirmed from the response. The cost "
                "recorded for this call assumes it.",
                model, expected,
            )
            return
        if _normalize(actual) != _normalize(expected):
            raise RouteMismatchError(
                f"openrouter:{model} was pinned to {expected!r} "
                f"(provider.only=[{PINNED_ROUTES[model][0]!r}], "
                f"allow_fallbacks=False) but {actual!r} served the request. "
                f"model_rates.yaml prices this model at {expected!r}'s "
                f"published rate, so the cost of this call is unknown. "
                f"Refusing to record it."
            )
