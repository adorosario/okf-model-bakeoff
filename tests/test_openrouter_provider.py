"""Tests for the `openrouter:` provider (Bake-off, Stage 3).

Four things are under test, in descending order of how much a regression would
cost the bake-off:

1. **THE COST IS ATTRIBUTABLE.** OpenRouter is a broker: its catalogue price is
   the CHEAPEST endpoint's price, and an unpinned request may be served by an
   endpoint charging up to 3.6x that (measured 2026-08-07). `price()` has no
   provider dimension, so a free-routed `openrouter:*` cost would be a lower
   bound of unknown tightness dressed as a measurement. Every request must
   therefore carry a route pin, every pin must match the rate row it is
   priced against, and a response from another endpoint must RAISE.

2. **THE ID SURVIVES.** `openrouter:qwen/qwen3.7-flash` has a colon AND a
   slash. Split it wrong and you get a provider the registry does not know and
   a model the price book cannot key — silently, because both halves still
   look like plausible strings.

3. **NO SECOND DIALECT.** The provider must go through
   `openai_compat.chat_complete` like Azure and OpenAI-direct do. A bespoke
   client would be a second place for the reasoning/classic kwarg rule to be
   wrong, and that rule has already been wrong in three places once.

4. **AZURE AND OPENAI ARE UNTOUCHED.** `extra_body` is new plumbing on a
   shared function. Its default must produce a byte-identical request for
   every provider that does not use it.

Nothing here touches the network. The live proof is the smoke run recorded in
the handoff, plus `test_pins_match_the_live_catalogue`, which is marked
`live` and skipped unless LIVE_E2E=1.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import pytest

from customgpt_indexer.agent.providers import (
    KNOWN_PROVIDERS,
    OpenRouterProvider,
    get_provider,
    parse_model_id,
    resolve_provider,
)
from customgpt_indexer.agent.providers.openai_compat import build_chat_kwargs
from customgpt_indexer.agent.providers.openrouter import (
    PINNED_ROUTES,
    RouteMismatchError,
    UnpinnedRouteError,
    reported_upstream_cost,
    route_body,
    served_provider,
)
from customgpt_indexer.models import price, rate_book

LIVE_ENABLED = os.environ.get("LIVE_E2E") == "1"

# Every openrouter model the price book knows. Derived, not typed twice: a row
# added without a pin (or a pin added without a row) must fail a test rather
# than wait for a paid run to notice.
_OPENROUTER_ROWS = sorted(
    k for k in rate_book().models if k.startswith("openrouter:")
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _fake_response(
    *,
    provider: str | None = "Alibaba",
    model: str = "qwen/qwen3.7-flash",
    cost: float | None = 2.723e-05,
) -> Any:
    """A response shaped like OpenRouter's, including the two fields the typed
    OpenAI SDK does not model (`provider`, `usage.cost`)."""
    usage = SimpleNamespace(prompt_tokens=28, completion_tokens=203, cost=cost)
    payload: dict[str, Any] = {
        "choices": [
            SimpleNamespace(
                message=SimpleNamespace(content='{"ok": true}'),
                finish_reason="stop",
            )
        ],
        "usage": usage,
        "model": model,
    }
    if provider is not None:
        payload["provider"] = provider
    return SimpleNamespace(**payload)


class _RecordingClient:
    """Captures the kwargs the provider sends, returns a canned response."""

    def __init__(self, response: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._response = response
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._response


def _provider(response: Any) -> tuple[OpenRouterProvider, _RecordingClient]:
    client = _RecordingClient(response)
    return OpenRouterProvider(client_factory=lambda: client), client


# ===========================================================================
# (2) The id survives the split
# ===========================================================================


@pytest.mark.parametrize("model_id,expected_model", [
    ("openrouter:qwen/qwen3.7-flash", "qwen/qwen3.7-flash"),
    ("openrouter:deepseek/deepseek-v4-flash-0731", "deepseek/deepseek-v4-flash-0731"),
    ("openrouter:bytedance-seed/seed-1.6-flash", "bytedance-seed/seed-1.6-flash"),
    ("openrouter:moonshotai/kimi-k2.6", "moonshotai/kimi-k2.6"),
    ("openrouter:qwen/qwen3-32b", "qwen/qwen3-32b"),
])
def test_the_slash_rides_in_the_model_half(model_id: str, expected_model: str) -> None:
    """Split on the FIRST colon only, and never on the slash.

    `openrouter:qwen/qwen3.7-flash` is ONE provider and ONE model. An rsplit,
    or a split that also treated `/` as a separator, would yield a provider the
    registry rejects or — worse — a truncated model name that the API would
    404 on after the run had started."""
    provider, model = parse_model_id(model_id)
    assert provider == "openrouter"
    assert model == expected_model


def test_a_model_name_containing_a_colon_would_still_split_at_the_first_one() -> None:
    """Pathological but cheap to pin: only the first colon is a separator."""
    provider, model = parse_model_id("openrouter:vendor/model:tag")
    assert (provider, model) == ("openrouter", "vendor/model:tag")


def test_openrouter_is_a_known_provider_and_is_implemented() -> None:
    assert "openrouter" in KNOWN_PROVIDERS
    assert isinstance(get_provider("openrouter"), OpenRouterProvider)


def test_resolve_provider_round_trips_an_openrouter_id() -> None:
    instance, model = resolve_provider("openrouter:qwen/qwen3.7-flash")
    assert isinstance(instance, OpenRouterProvider)
    assert model == "qwen/qwen3.7-flash"


def test_every_price_book_row_is_reachable_as_a_provider_and_model() -> None:
    """The price-book key and the API model name must be the same string minus
    the namespace. If they ever diverge, a call is priced off a row that
    describes a different model."""
    for row in _OPENROUTER_ROWS:
        provider, model = parse_model_id(row)
        assert provider == "openrouter"
        assert model in PINNED_ROUTES, f"{row} is priced but has no pinned route"


# ===========================================================================
# (1) The cost is attributable
# ===========================================================================


def test_price_book_rows_and_pinned_routes_are_the_same_set() -> None:
    """Neither direction may drift.

    A pinned model with no row would be priced as unknown; a priced model with
    no pin would be routed freely and priced off the cheapest endpoint's
    number, which is the exact "cost we cannot attribute" this provider exists
    to eliminate."""
    priced = {parse_model_id(k)[1] for k in _OPENROUTER_ROWS}
    assert priced == set(PINNED_ROUTES), (
        f"priced-but-unpinned: {sorted(priced - set(PINNED_ROUTES))}; "
        f"pinned-but-unpriced: {sorted(set(PINNED_ROUTES) - priced)}"
    )


def test_every_row_records_the_route_its_rate_belongs_to() -> None:
    """The `route:` block is the attribution without which the `in`/`out`
    numbers above it are a lower bound rather than a cost. It must exist, and
    it must name the endpoint the code actually pins."""
    book = rate_book()
    for row_id in _OPENROUTER_ROWS:
        row = book.models[row_id]
        route = row.get("route")
        assert isinstance(route, dict), f"{row_id}: no `route:` block"
        _, model = parse_model_id(row_id)
        tag, provider_name = PINNED_ROUTES[model]
        assert route.get("pinned_tag") == tag, (
            f"{row_id}: rate row says route {route.get('pinned_tag')!r}, "
            f"PINNED_ROUTES says {tag!r}. The rate is only true of one of them."
        )
        assert route.get("pinned_provider") == provider_name, (
            f"{row_id}: rate row and PINNED_ROUTES disagree on the endpoint name "
            "the response is checked against"
        )


@pytest.mark.asyncio
async def test_every_request_pins_exactly_one_upstream_endpoint() -> None:
    """The pin, on the wire, with fallbacks OFF.

    `allow_fallbacks: false` is the load-bearing half. With fallbacks on,
    OpenRouter may serve from another endpoint when the pinned one is busy —
    the call succeeds, the arm keeps running, and the cost silently belongs to
    a rate row we did not use."""
    for model, (tag, _name) in PINNED_ROUTES.items():
        provider, client = _provider(_fake_response(provider=_name_for(model)))
        await provider.complete(model=model, system="s", user="u")
        body = client.calls[-1]["extra_body"]
        assert body == {"provider": {"only": [tag], "allow_fallbacks": False}}, (
            f"{model}: wrong route pin on the wire"
        )


def _name_for(model: str) -> str:
    return PINNED_ROUTES[model][1]


@pytest.mark.asyncio
async def test_an_unpinned_model_raises_before_the_call_is_made() -> None:
    """Refuse, do not free-route. A model with no pin would be billed at
    whatever endpoint answered and priced at whatever the catalogue said."""
    provider, client = _provider(_fake_response())
    with pytest.raises(UnpinnedRouteError) as exc:
        await provider.complete(model="somelab/some-new-model", system="s", user="u")
    assert not client.calls, "the request was sent before the pin was checked"
    assert "PINNED_ROUTES" in str(exc.value)


def test_route_body_names_the_file_and_the_fix_when_it_refuses() -> None:
    with pytest.raises(UnpinnedRouteError) as exc:
        route_body("nobody/nothing")
    message = str(exc.value)
    assert "openrouter.py" in message and "model_rates.yaml" in message


@pytest.mark.asyncio
async def test_a_response_from_another_endpoint_raises_instead_of_being_priced() -> None:
    """Defence in depth behind `allow_fallbacks: false`.

    This should be unreachable. It is asserted anyway, because the entire
    value of the pin is that nothing substitutes for it silently — and a check
    that is never exercised is a check that quietly stops working."""
    provider, _client = _provider(_fake_response(provider="Together"))
    with pytest.raises(RouteMismatchError) as exc:
        await provider.complete(model="qwen/qwen3.7-flash", system="s", user="u")
    message = str(exc.value)
    assert "Together" in message and "Alibaba" in message
    assert "Refusing" in message


@pytest.mark.asyncio
async def test_the_route_check_ignores_case_and_punctuation() -> None:
    """`DeepInfra` / `deepinfra` / `Deep Infra` are the same endpoint. A
    cosmetic difference in how the broker spells its own name must not abort a
    paid run."""
    provider, _client = _provider(_fake_response(provider="deep infra"))
    response = await provider.complete(
        model="deepseek/deepseek-v4-flash-0731", system="s", user="u"
    )
    assert response.text == '{"ok": true}'


@pytest.mark.asyncio
async def test_a_missing_provider_field_warns_but_does_not_abort(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The pin was still sent with fallbacks off, so the route is still
    forced; what failed is our ability to CONFIRM it from the response. That
    is a warning, not a crash — but it must not be silence."""
    provider, _client = _provider(_fake_response(provider=None))
    with caplog.at_level("WARNING"):
        await provider.complete(model="qwen/qwen3.7-flash", system="s", user="u")
    assert any("could not be confirmed" in r.message for r in caplog.records)


def test_served_provider_reads_both_shapes() -> None:
    """OpenRouter's `provider` field is an extra the typed SDK does not model.
    Depending on SDK version it lands as an attribute or in `model_extra`."""
    assert served_provider(SimpleNamespace(provider="Baidu")) == "Baidu"
    assert served_provider(SimpleNamespace(model_extra={"provider": "Baidu"})) == "Baidu"
    assert served_provider(SimpleNamespace()) is None
    assert served_provider(SimpleNamespace(provider="   ")) is None


def test_reported_upstream_cost_never_invents_a_zero() -> None:
    """`usage.cost` absent means the broker did not tell us. That is None —
    the same discipline `price()` applies to a missing rate row. A 0.0 here
    would read as 'this call was free'."""
    assert reported_upstream_cost(_fake_response(cost=2.723e-05)) == pytest.approx(2.723e-05)
    assert reported_upstream_cost(_fake_response(cost=None)) is None
    assert reported_upstream_cost(SimpleNamespace(usage=None)) is None
    assert reported_upstream_cost(SimpleNamespace()) is None


def test_the_rate_row_reproduces_a_real_billed_amount() -> None:
    """Reconciliation against the broker's own arithmetic.

    On 2026-08-07 a live probe of `openrouter:qwen/qwen3.7-flash` on the
    pinned Alibaba route reported 28 prompt / 203 completion tokens and
    `usage.cost = 2.723e-05`, split by OpenRouter as 8.4e-07 prompt +
    2.639e-05 completion. If `price()` cannot reproduce that from the rate
    row, either the row or the pin is wrong — and this is the only check in
    the file that can tell the difference between a plausible rate and a
    correct one."""
    got = price(
        "openrouter:qwen/qwen3.7-flash", tokens_in=28, tokens_out=203
    ).cost_usd
    assert got == pytest.approx(2.723e-05, rel=1e-6)


# ===========================================================================
# Rate-row shape: the things that would silently misprice a run
# ===========================================================================


def test_the_two_context_tiered_rows_are_not_flattened() -> None:
    """qwen3.7-flash and seed-1.6-flash both price by prompt size, and both
    boundaries are FAR below the 272,000 the OpenAI models use — 32,000 and
    128,000. Quoting either at its headline rate on a document that crosses
    the boundary understates input 3.3x / output 2.7x respectively.

    `rel=1e-6` rather than 1e-9 throughout: `price()` rounds its result to 8
    decimal places, which is coarser than 1e-9 on sub-cent figures. The
    tolerance is about the pricer's output precision, not about the tier
    boundaries — those are asserted on the exact token either side."""
    # qwen3.7-flash: 0.03/0.13 below 32,000, 0.10/0.40 to 256,000, then 0.20/0.80.
    q = "openrouter:qwen/qwen3.7-flash"
    assert price(q, tokens_in=31_999, tokens_out=0).cost_usd == pytest.approx(
        31_999 * 0.03 / 1e6, rel=1e-6)
    assert price(q, tokens_in=32_000, tokens_out=0).cost_usd == pytest.approx(
        32_000 * 0.10 / 1e6, rel=1e-6)
    assert price(q, tokens_in=256_000, tokens_out=0).cost_usd == pytest.approx(
        256_000 * 0.20 / 1e6, rel=1e-6)
    assert price(q, tokens_in=0, tokens_out=1_000).cost_usd == pytest.approx(
        1_000 * 0.13 / 1e6, rel=1e-6)

    # seed-1.6-flash: output MORE THAN DOUBLES above 128,000 while input rises 33%.
    s = "openrouter:bytedance-seed/seed-1.6-flash"
    assert price(s, tokens_in=127_999, tokens_out=0).cost_usd == pytest.approx(
        127_999 * 0.075 / 1e6, rel=1e-6)
    assert price(s, tokens_in=128_000, tokens_out=0).cost_usd == pytest.approx(
        128_000 * 0.10 / 1e6, rel=1e-6)
    assert price(s, tokens_in=128_000, tokens_out=1_000).cost_usd == pytest.approx(
        (128_000 * 0.10 + 1_000 * 0.80) / 1e6, rel=1e-6)


def test_kimi_is_priced_at_the_endpoint_number_not_a_rounded_one() -> None:
    """The bake-off brief said $0.58. The live endpoint says $0.5795. The
    difference is 0.09% in dollars and total in provenance: a rounded rate is
    a rate somebody typed."""
    row = rate_book().models["openrouter:moonshotai/kimi-k2.6"]
    assert row["in"] == 0.5795
    assert row["out"] == 2.44


def test_qwen3_32b_records_the_window_of_the_route_we_pay_for() -> None:
    """The catalogue advertises 131,072 tokens and $0.08/$0.28. Those come
    from DIFFERENT endpoints and are never true together, so the row must
    record the window belonging to the route whose PRICE it records.

    Repinned 2026-08-10, DeepInfra -> Alibaba. The old pin took the
    catalogue's cheapest rate ($0.08/$0.28) and honestly recorded its 40,960
    window — and the honesty did not save the measurement: 40,960 400'd 2 of
    the 16 corpus documents, so a12 was scored on 13 documents it had
    self-selected while every other arm was scored on 16. This asserts the
    PAIRING (Alibaba's rate next to Alibaba's window), which is the property
    that was true before and must stay true now that the numbers moved."""
    row = rate_book().models["openrouter:qwen/qwen3-32b"]
    assert row["in"] == 0.14
    assert row["out"] == 0.57
    assert row["context"]["max_input_tokens"] == 131_072
    assert PINNED_ROUTES["qwen/qwen3-32b"] == ("siliconflow/fp8", "SiliconFlow")


def test_qwen3_32b_is_not_pinned_to_the_endpoint_that_returns_nothing() -> None:
    """Alibaba is cheaper than SiliconFlow and serves the same 131,072-token
    window. It is not pinned because it DOES NOT WORK, and the way it fails is
    the reason this test exists rather than a comment.

    A json_mode request to alibaba/fp8 returns HTTP 200 with an empty body,
    no `usage` block, no `cost`, no `finish_reason` and no `provider` field.
    Nothing raises. Pinned there, every document produced an empty init.md.

    The pin was originally made on a 20-token ping that "succeeded" — which
    proved the endpoint ANSWERS, not that it RETURNS ANYTHING. That is this
    repo's founding lesson one level further in: a rate row proves arithmetic,
    not availability; and availability proves an answer, not content."""
    assert PINNED_ROUTES["qwen/qwen3-32b"][0] != "alibaba/fp8"


def test_every_pinned_route_can_return_what_compose_asks_for() -> None:
    """A pinned route whose output cap is below what Compose requests would
    SILENTLY TRUNCATE the artefact — a short init.md that reads as a complete
    one, which is the failure mode this repo refuses.

    Stated as an invariant over ALL pinned rows rather than as a fact about
    one endpoint, so the next repin is checked by the same assertion. Compose
    asks for `init_md_token_cap + 2048` (see `loop._call_compose`)."""
    from customgpt_indexer.settings import settings

    requested = settings.init_md_token_cap + 2048
    for row_id in _OPENROUTER_ROWS:
        ctx = rate_book().models[row_id]["context"]
        cap = int(ctx["max_output_tokens"])
        assert cap >= requested, (
            f"{row_id}: its pinned route caps output at {cap} tokens while "
            f"Compose requests {requested}. Output would be truncated below "
            "the length the pipeline keeps, and the short artefact would be "
            "scored as a complete one. Repin to an endpoint with a larger "
            "max_completion_tokens."
        )


def test_the_provider_floor_is_the_smallest_pinned_window() -> None:
    """`max_input_tokens` on a provider is a CONSERVATIVE FLOOR. Claiming a
    window larger than the smallest pinned route's would be a window we do
    not have.

    The literal moved 40,960 -> 131,072 with the qwen3-32b repin. The
    assertion that matters is `== smallest`: the constant is DERIVED from the
    rate rows, so it cannot drift away from the routes it describes no matter
    which way a future repin moves it."""
    smallest = min(
        int(rate_book().models[row]["context"]["max_input_tokens"])
        for row in _OPENROUTER_ROWS
    )
    assert OpenRouterProvider.max_input_tokens == smallest == 131_072


def test_the_two_refused_models_are_priced_but_carry_no_arm() -> None:
    """AVAILABILITY DOES NOT PROVE USABILITY — the third failure mode, after
    'unpriced' and 'priced but not deployed'.

    Both of these are priced, fresh, namespaced and reachable, and neither can
    complete one document: ling-3.0-flash 400s on json_mode (unsupported on
    every endpoint) and qwen3.5-flash returns a bare float instead of an
    object in json_mode. They stay in the price book so the refusal is a
    documented finding with a number attached; they must never acquire an
    arm without a fresh probe."""
    import customgpt_indexer.bench.cli as bench_cli

    book = rate_book()
    arms, _path = bench_cli.load_arms()
    armed = {
        str(spec.get(role))
        for spec in arms.values()
        if isinstance(spec, dict)
        for role in ("extract", "compose")
    }
    for row_id, expected_status in (
        ("openrouter:inclusionai/ling-3.0-flash", "json_mode_unsupported"),
        ("openrouter:qwen/qwen3.5-flash-02-23", "json_mode_broken"),
    ):
        row = book.models[row_id]
        assert row["availability"]["status"] == expected_status
        assert str(row["availability"]["note"]).strip(), f"{row_id}: unexplained refusal"
        assert row_id not in armed, (
            f"{row_id} has an arm but was refused on {expected_status}; re-probe "
            "with json_mode=True before arming it"
        )


# ===========================================================================
# (3) No second dialect / (4) Azure and OpenAI are untouched
# ===========================================================================


@pytest.mark.asyncio
async def test_the_request_is_the_ordinary_openai_dialect_plus_the_pin() -> None:
    """Everything except `extra_body` must be exactly what OpenAI-direct
    sends. None of these models is a reasoning model by
    `is_reasoning_model`'s rule, so they take `max_tokens` and a temperature —
    which is right: all five arm models advertise both parameters."""
    provider, client = _provider(_fake_response())
    await provider.complete(
        model="qwen/qwen3.7-flash",
        system="sys", user="usr",
        max_output_tokens=10_240, temperature=0.2, json_mode=True,
    )
    sent = client.calls[-1]
    assert sent["model"] == "qwen/qwen3.7-flash"
    assert sent["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["max_tokens"] == 10_240      # classic contract, not reasoning
    assert "max_completion_tokens" not in sent
    assert sent["temperature"] == 0.2


def test_extra_body_defaults_to_absent_so_other_providers_are_byte_identical() -> None:
    """`extra_body` is new plumbing on a function Azure and OpenAI-direct
    share. Its default must add NOTHING — the gate on the Stage 2 refactor was
    that the Azure request is unchanged, and that gate does not expire."""
    without = build_chat_kwargs(
        model="gpt-4.1-mini", system="s", user="u",
        max_output_tokens=None, temperature=None, json_mode=True,
    )
    assert "extra_body" not in without
    assert build_chat_kwargs(
        model="gpt-4.1-mini", system="s", user="u",
        max_output_tokens=None, temperature=None, json_mode=True,
        extra_body=None,
    ) == without
    assert build_chat_kwargs(
        model="gpt-4.1-mini", system="s", user="u",
        max_output_tokens=None, temperature=None, json_mode=True,
        extra_body={},
    ) == without


@pytest.mark.asyncio
async def test_usage_and_reported_model_come_from_the_response_not_the_request() -> None:
    """`LLMResponse.model` is what the broker SAID it ran. That is how a
    silently repointed alias stays visible in `GenerationStats.models_used`."""
    provider, _client = _provider(
        _fake_response(model="qwen/qwen3.7-flash-20260727")
    )
    response = await provider.complete(
        model="qwen/qwen3.7-flash", system="s", user="u"
    )
    assert response.model == "qwen/qwen3.7-flash-20260727"
    assert (response.tokens_in, response.tokens_out) == (28, 203)


def test_importing_the_provider_never_touches_the_credential() -> None:
    """Same contract as every other provider: construction is free, calling
    is what requires a key. `tests/test_import_without_secrets.py` depends on
    it holding for every provider we add."""
    import importlib

    module = importlib.import_module("customgpt_indexer.agent.providers.openrouter")
    assert module.OpenRouterProvider().name == "openrouter"


# ===========================================================================
# Live: the pins are still the cheapest routes and the rates still hold
# ===========================================================================


@pytest.mark.live
@pytest.mark.skipif(
    not LIVE_ENABLED, reason="set LIVE_E2E=1 to re-probe the OpenRouter catalogue"
)
def test_pins_match_the_live_catalogue() -> None:
    """Re-probe. A rate row's `verified_on` is a claim about a date; this is
    the only thing that can turn it back into a fact.

    Deliberately NOT part of the offline suite: it needs a credential and the
    network, and a CI job that silently skips a check is how the price book
    rotted the first time."""
    import httpx

    from customgpt_indexer.settings import settings

    book = rate_book()
    response = httpx.get(
        f"{settings.openrouter_base_url}/models",
        headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
        timeout=30.0,
    )
    response.raise_for_status()
    catalogue = {m["id"]: m for m in response.json()["data"]}

    drift: list[str] = []
    for row_id in _OPENROUTER_ROWS:
        _, model = parse_model_id(row_id)
        live = catalogue.get(model)
        if live is None:
            drift.append(f"{row_id}: no longer in the catalogue")
            continue
        row = book.models[row_id]
        base_in = float(live["pricing"]["prompt"]) * 1e6
        base_out = float(live["pricing"]["completion"]) * 1e6
        book_in = (
            row["context_tiers"][0]["in"] if "context_tiers" in row else row["in"]
        )
        book_out = (
            row["context_tiers"][0]["out"] if "context_tiers" in row else row["out"]
        )
        if abs(base_in - book_in) > 1e-9 or abs(base_out - book_out) > 1e-9:
            drift.append(
                f"{row_id}: live {base_in}/{base_out} vs book {book_in}/{book_out}"
            )
    assert not drift, "OpenRouter rates have moved: " + "; ".join(drift)
