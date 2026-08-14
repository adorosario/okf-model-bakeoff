"""Tests for the cross-vendor provider seam (Bake-off, Stage 2).

Three things are under test here, in descending order of how much a
regression would cost:

1. **BEHAVIOUR PRESERVATION ON AZURE.** The refactor moved kwarg construction
   out of three inlined call sites and into one function. The gate on that
   change is that the Azure request is byte-identical, so the exact kwargs
   each pre-refactor call site produced are pinned as golden values here. If
   these fail, the bake-off cannot carry a decision, because the "before" arm
   is not the code that produced the "before" numbers.

2. **THE REASONING RULE.** `_is_reasoning_model` predated gpt-5.6. Verified
   live 2026-08-06: gpt-5.6-luna rejects `max_tokens`. The replacement is
   tested against the whole gpt-5.6 family, against gpt-6+ (which does not
   exist yet — that is the point of a fail-safe rule), and against every model
   the pre-refactor rule classified, so the generalization is proven not to
   have flipped any existing answer.

3. **NAMESPACING.** Every id the bake-off can put in front of a client is a
   key the price book knows. This is the lock on the "priced as the wrong
   model" bug class.

No test in this file touches the network: OpenAI-dialect providers get a fake
client object, Gemini gets an `httpx.MockTransport`.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

# Bound HERE, at import time, on purpose: conftest's autouse
# `_no_classifier_call` fixture replaces the module ATTRIBUTE with a no-op, and
# the classify tests below need the real function.
from customgpt_indexer.agent.classify import classify_via_separate_pass
from customgpt_indexer.agent.providers import (
    KNOWN_PROVIDERS,
    AzureOpenAIProvider,
    GeminiProvider,
    LLMResponse,
    OpenAIProvider,
    ProviderError,
    UnknownProviderError,
    get_provider,
    is_reasoning_model,
    parse_model_id,
    resolve_provider,
    verified_context_window,
)
from customgpt_indexer.agent.providers.openai_compat import build_chat_kwargs
from customgpt_indexer.agent.tools import now_utc

# ---------------------------------------------------------------------------
# Reload hazard (real, and it bit this file)
# ---------------------------------------------------------------------------
# `tests/test_import_without_secrets.py` PURGES every `customgpt_indexer.agent*`
# module (and `customgpt_indexer.settings`) from `sys.modules` mid-run to prove
# the package imports without credentials. Anything this module bound at import
# time therefore becomes a stale DUPLICATE of a class that gets re-created —
# and a stale `ProviderError` does not catch a fresh `ProviderError`, so
# `pytest.raises` sails straight past a correctly-raised exception and the test
# fails for a reason that has nothing to do with the code under test.
#
# The fix is to rebind this module's names against the live modules before each
# test, so every symbol in one test comes from one generation of the import.
_REBOUND_FROM_PROVIDERS = (
    "KNOWN_PROVIDERS", "AzureOpenAIProvider", "GeminiProvider", "LLMResponse",
    "OpenAIProvider", "ProviderError", "UnknownProviderError", "get_provider",
    "is_reasoning_model", "parse_model_id", "resolve_provider",
    "verified_context_window",
)


@pytest.fixture(autouse=True)
def _rebind_against_the_live_modules() -> None:
    """Re-resolve this module's imports against whatever is in sys.modules now."""
    import importlib

    providers = importlib.import_module("customgpt_indexer.agent.providers")
    compat = importlib.import_module("customgpt_indexer.agent.providers.openai_compat")
    g = globals()
    for name in _REBOUND_FROM_PROVIDERS:
        g[name] = getattr(providers, name)
    g["build_chat_kwargs"] = compat.build_chat_kwargs


# ============================================================================
# (b) Reasoning-model detection
# ============================================================================


@pytest.mark.parametrize("model", [
    # The family that motivated this change. Verified live 2026-08-06:
    # gpt-5.6-luna 400s on `max_tokens` and requires `max_completion_tokens`.
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gpt-5.6-luna-2026-07-09",
    # Already in the tier table.
    "gpt-5-nano", "gpt-5.4-nano", "gpt-5.4", "gpt-5.5",
    # Fail-safe: a family that does not exist yet must still be treated as
    # reasoning. An exact-match allow-list would answer False here and send
    # `max_tokens` to a model that rejects it.
    "gpt-6", "gpt-6.2-mini", "gpt-7.0-whatever", "gpt-12-x",
    # o-series.
    "o1", "o1-mini", "o3", "o3-mini", "o4-mini", "o5-future",
    # Namespaced ids answer identically to bare ones.
    "openai:gpt-5.6-luna", "azure:gpt-5.5",
    # Case does not matter.
    "GPT-5.6-LUNA",
])
def test_reasoning_models_are_detected(model: str) -> None:
    assert is_reasoning_model(model) is True


@pytest.mark.parametrize("model", [
    "gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-4.1", "gpt-4o",
    "gpt-3.5-turbo",
    "gemini-2.5-flash-lite", "gemini-3.1-flash-lite",
    "gemini:gemini-2.5-flash-lite",
    "claude-sonnet-4-5-20250929",
    # Not the o-series: "omni" is a word, not an o-model.
    "omni-moderation-latest",
    "",
])
def test_classic_models_are_not_misdetected(model: str) -> None:
    assert is_reasoning_model(model) is False


def test_generalized_rule_agrees_with_the_rule_it_replaced() -> None:
    """No pre-existing answer flipped.

    The old rule was `startswith(("gpt-5", "o1", "o3", "o4"))`. It is replaced
    by a family-NUMBER comparison, which is strictly broader. This asserts the
    broadening is additive over every model this repo can currently select —
    a generalization that quietly reclassified an existing deployment would
    change what the 'before' arm of the bake-off measured.
    """
    from customgpt_indexer.agent.loop import COST_TIER_MODELS

    def old_rule(d: str) -> bool:
        return d.lower().startswith(("gpt-5", "o1", "o3", "o4"))

    models = {m for pair in COST_TIER_MODELS.values() for m in pair}
    models |= {"gpt-4o-mini", "gpt-4.1", "gpt-4.1-nano"}
    for model in models:
        assert is_reasoning_model(model) == old_rule(model), model


def test_loop_alias_still_exists_and_delegates() -> None:
    """`loop._is_reasoning_model` is referenced by comments and by anyone who
    grepped for it; it must keep answering, and answer the new rule."""
    from customgpt_indexer.agent.loop import _is_reasoning_model

    assert _is_reasoning_model("gpt-5.6-luna") is True
    assert _is_reasoning_model("gpt-4o-mini") is False


# ============================================================================
# Namespaced model ids
# ============================================================================


def test_parse_model_id_splits_namespaced_ids() -> None:
    assert parse_model_id("openai:gpt-5.6-luna") == ("openai", "gpt-5.6-luna")
    assert parse_model_id("gemini:gemini-2.5-flash-lite") == (
        "gemini", "gemini-2.5-flash-lite",
    )
    assert parse_model_id("azure:gpt-4.1-mini") == ("azure", "gpt-4.1-mini")


def test_bare_id_uses_the_default_provider() -> None:
    """Legacy config compatibility. `COST_TIER_MODELS` holds bare deployment
    names and always meant Azure; that must keep being true or every existing
    rate_id changes."""
    assert parse_model_id("gpt-4.1-mini", default_provider="azure") == (
        "azure", "gpt-4.1-mini",
    )


def test_bare_id_without_a_default_raises() -> None:
    with pytest.raises(UnknownProviderError, match="not namespaced"):
        parse_model_id("gpt-4.1-mini")


def test_unknown_namespace_raises_instead_of_guessing() -> None:
    """The whole point of namespacing: an unrecognized prefix is an error, not
    a model name that happens to contain a colon."""
    with pytest.raises(UnknownProviderError, match="does not implement"):
        parse_model_id("bedrock:claude-3")


@pytest.mark.parametrize("bad", ["", "   ", "openai:", "openai:   "])
def test_malformed_ids_raise(bad: str) -> None:
    with pytest.raises(UnknownProviderError):
        parse_model_id(bad, default_provider="azure")


def test_registry_knows_the_three_bake_off_providers() -> None:
    assert get_provider("azure").name == "azure"
    assert get_provider("openai").name == "openai"
    assert get_provider("gemini").name == "gemini"


def test_anthropic_is_a_valid_namespace_but_has_no_provider_yet() -> None:
    """`anthropic:*` is a real price-book namespace and `classify.py` can route
    there through its own client. It has no `LLMProvider`, and the error says
    exactly that rather than pretending the provider is unknown."""
    assert "anthropic" in KNOWN_PROVIDERS
    with pytest.raises(UnknownProviderError, match="no LLMProvider implementation"):
        get_provider("anthropic")


def test_resolve_provider_honours_an_injected_azure_client_factory() -> None:
    sentinel = object()
    provider, model = resolve_provider(
        "gpt-4.1-mini",
        default_provider="azure",
        azure_client_factory=lambda: sentinel,
    )
    assert isinstance(provider, AzureOpenAIProvider)
    assert model == "gpt-4.1-mini"
    assert provider._client_factory() is sentinel


def test_verified_context_windows_only_contain_verified_numbers() -> None:
    """Same discipline as the price book: present means checked, absent means
    unknown. `gemini:*` is absent because nobody verified it here, and an
    unverified window must not be readable as a measurement."""
    window = verified_context_window("openai:gpt-5.6-luna")
    assert window is not None
    max_in, max_out, provenance = window
    assert (max_in, max_out) == (922_000, 128_000)
    # The provenance must say the numbers are second-hand, because they are:
    # the OpenAI models endpoint does not expose context length, so this repo
    # could not re-check them. A row that reads as first-hand when it is not is
    # the same defect as an invented rate.
    assert "second-hand" in provenance and "not re-verified" in provenance

    assert verified_context_window("gemini:gemini-2.5-flash-lite") is None
    assert verified_context_window("azure:gpt-4.1-mini") is None


# ============================================================================
# (d) BEHAVIOUR PRESERVATION — the exact kwargs the old call sites produced
# ============================================================================


def test_extract_kwargs_match_the_pre_refactor_call_site_classic() -> None:
    """`loop._call_extract` on a classic model, verbatim from the old source:

        {"model", "messages", "response_format"} + temperature=0.0
        and NO output cap.
    """
    kwargs = build_chat_kwargs(
        model="gpt-4.1-mini", system="SYS", user="USR",
        max_output_tokens=None, temperature=0.0, json_mode=True,
    )
    assert kwargs == {
        "model": "gpt-4.1-mini",
        "messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "USR"},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
    }


def test_extract_kwargs_match_the_pre_refactor_call_site_reasoning() -> None:
    """Same call site, reasoning model: temperature dropped, still no cap."""
    kwargs = build_chat_kwargs(
        model="gpt-5-nano", system="SYS", user="USR",
        max_output_tokens=None, temperature=0.0, json_mode=True,
    )
    assert "temperature" not in kwargs
    assert "max_tokens" not in kwargs and "max_completion_tokens" not in kwargs
    assert kwargs["response_format"] == {"type": "json_object"}


def test_compose_kwargs_match_the_pre_refactor_call_site_classic() -> None:
    """`loop._call_compose` classic branch: `max_tokens` + temperature=0.2,
    and NO response_format (compose emits markdown, not JSON)."""
    kwargs = build_chat_kwargs(
        model="gpt-4.1-mini", system="SYS", user="USR",
        max_output_tokens=10_240, temperature=0.2, json_mode=False,
    )
    assert kwargs["max_tokens"] == 10_240
    assert kwargs["temperature"] == 0.2
    assert "max_completion_tokens" not in kwargs
    assert "response_format" not in kwargs


def test_compose_kwargs_match_the_pre_refactor_call_site_reasoning() -> None:
    """Reasoning branch: `max_completion_tokens`, temperature omitted.

    This is the exact pair gpt-5.6-luna requires — verified live: it 400s on
    `max_tokens`."""
    kwargs = build_chat_kwargs(
        model="gpt-5.6-luna", system="SYS", user="USR",
        max_output_tokens=10_240, temperature=0.2, json_mode=False,
    )
    assert kwargs["max_completion_tokens"] == 10_240
    assert "max_tokens" not in kwargs
    assert "temperature" not in kwargs


def test_classify_kwargs_match_the_pre_refactor_call_site() -> None:
    """`classify_via_separate_pass`, both branches."""
    reasoning = build_chat_kwargs(
        model="gpt-5-nano", system="SYS", user="USR",
        max_output_tokens=512, temperature=0.0, json_mode=True,
    )
    assert reasoning["max_completion_tokens"] == 512
    assert "temperature" not in reasoning

    classic = build_chat_kwargs(
        model="gpt-4.1-mini", system="SYS", user="USR",
        max_output_tokens=None, temperature=0.0, json_mode=True,
    )
    assert classic["temperature"] == 0.0
    assert "max_tokens" not in classic


# ============================================================================
# OpenAI-dialect providers (azure + openai direct)
# ============================================================================


def _fake_openai_client(response: Any, captured: dict) -> Any:
    async def _create(**kwargs):
        captured.update(kwargs)
        if isinstance(response, Exception):
            raise response
        return response

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )


def _chat_response(
    text: str,
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    cached_tokens: int | None = None,
    finish_reason: str = "stop",
    model: str = "gpt-4.1-mini-2025-04-14",
) -> Any:
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
    )
    if cached_tokens is not None:
        usage.prompt_tokens_details = SimpleNamespace(cached_tokens=cached_tokens)
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=text), finish_reason=finish_reason,
        )],
        usage=usage,
        model=model,
    )


@pytest.mark.asyncio
async def test_azure_provider_maps_the_response_onto_the_ledger_fields() -> None:
    captured: dict = {}
    client = _fake_openai_client(
        _chat_response("hello", prompt_tokens=412, completion_tokens=29,
                       cached_tokens=128),
        captured,
    )
    provider = AzureOpenAIProvider(client_factory=lambda: client)
    resp = await provider.complete(
        model="gpt-4.1-mini", system="SYS", user="USR",
        temperature=0.0, json_mode=True,
    )
    assert isinstance(resp, LLMResponse)
    assert resp.text == "hello"
    assert (resp.tokens_in, resp.tokens_out, resp.cached_tokens) == (412, 29, 128)
    # `model` is what the PROVIDER said it ran, not what we asked for — that is
    # how a silent Azure-side alias swap stays visible in `models_used`.
    assert resp.model == "gpt-4.1-mini-2025-04-14"
    assert resp.finish_reason == "stop"
    assert resp.truncated is False
    assert captured["model"] == "gpt-4.1-mini"


@pytest.mark.asyncio
async def test_missing_cached_tokens_field_reads_as_zero_not_as_a_guess() -> None:
    provider = AzureOpenAIProvider(
        client_factory=lambda: _fake_openai_client(_chat_response("x"), {}),
    )
    resp = await provider.complete(model="gpt-4.1-mini", system="S", user="U")
    assert resp.cached_tokens == 0


@pytest.mark.asyncio
async def test_truncated_completion_is_flagged_not_swallowed() -> None:
    """A cut-off answer must never read as a finished one."""
    provider = AzureOpenAIProvider(
        client_factory=lambda: _fake_openai_client(
            _chat_response("half an ans", finish_reason="length"), {},
        ),
    )
    resp = await provider.complete(model="gpt-5.5", system="S", user="U")
    assert resp.truncated is True


@pytest.mark.asyncio
async def test_openai_provider_speaks_the_same_dialect() -> None:
    captured: dict = {}
    provider = OpenAIProvider(
        client_factory=lambda: _fake_openai_client(
            _chat_response("ok", model="gpt-5.6-luna-2026-07-09"), captured,
        ),
    )
    resp = await provider.complete(
        model="gpt-5.6-luna", system="S", user="U",
        max_output_tokens=256, temperature=0.2,
    )
    assert provider.name == "openai"
    assert resp.model == "gpt-5.6-luna-2026-07-09"
    # The reasoning contract, on the provider that actually enforces it.
    assert captured["max_completion_tokens"] == 256
    assert "max_tokens" not in captured
    assert "temperature" not in captured


@pytest.mark.asyncio
async def test_provider_failures_surface_as_provider_error() -> None:
    """A vendor refusal must be distinguishable from 'the vendor answered and
    the answer was unusable' — different bugs, different fixes."""
    provider = OpenAIProvider(
        client_factory=lambda: _fake_openai_client(RuntimeError("400 boom"), {}),
    )
    with pytest.raises(ProviderError, match=re.escape("openai:gpt-5.6-luna")):
        await provider.complete(model="gpt-5.6-luna", system="S", user="U")


def test_openai_client_raises_a_named_error_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Import-time safety is pinned elsewhere; this pins CALL-time loudness."""
    import importlib

    openai_direct = importlib.import_module(
        "customgpt_indexer.agent.providers.openai_direct",
    )
    # Same generation as the module under test — see the reload note above.
    settings = importlib.import_module("customgpt_indexer.settings").settings

    monkeypatch.setattr(settings, "openai_api_key", "")
    openai_direct.openai_client.cache_clear()
    try:
        with pytest.raises(ProviderError, match="OPENAI_API_KEY is empty"):
            openai_direct.openai_client()
    finally:
        openai_direct.openai_client.cache_clear()


# ============================================================================
# (c) Gemini — REST over httpx
# ============================================================================


def _gemini_body(
    text: str = '{"document_type": "contract"}',
    *,
    prompt_tokens: int = 321,
    candidate_tokens: int = 17,
    thoughts_tokens: int | None = None,
    finish_reason: str = "STOP",
) -> dict:
    usage: dict[str, Any] = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": candidate_tokens,
        "totalTokenCount": prompt_tokens + candidate_tokens,
    }
    if thoughts_tokens is not None:
        usage["thoughtsTokenCount"] = thoughts_tokens
    return {
        "candidates": [{
            "content": {"parts": [{"text": text}], "role": "model"},
            "finishReason": finish_reason,
        }],
        "usageMetadata": usage,
        "modelVersion": "gemini-2.5-flash-lite",
    }


def _mock_gemini(handler) -> GeminiProvider:
    return GeminiProvider(
        api_key="test-key-not-a-real-secret",
        base_url="https://gen.example/v1beta",
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
        ),
    )


@pytest.mark.asyncio
async def test_gemini_request_shape_and_usage_mapping() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["json"] = json.loads(request.content)
        return httpx.Response(200, json=_gemini_body())

    provider = _mock_gemini(handler)
    resp = await provider.complete(
        model="gemini-2.5-flash-lite", system="SYS", user="USR",
        max_output_tokens=512, temperature=0.0, json_mode=True,
    )

    assert seen["url"] == (
        "https://gen.example/v1beta/models/gemini-2.5-flash-lite:generateContent"
    )
    # The key travels in a header, never in the URL — URLs end up in exception
    # messages, proxy logs and reports.
    assert "key=" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "test-key-not-a-real-secret"

    body = seen["json"]
    assert body["contents"] == [{"role": "user", "parts": [{"text": "USR"}]}]
    assert body["systemInstruction"] == {"parts": [{"text": "SYS"}]}
    gc = body["generationConfig"]
    assert gc["responseMimeType"] == "application/json"
    assert gc["maxOutputTokens"] == 512
    assert gc["temperature"] == 0.0
    # flash-lite: thinking off, or "cheap" silently stops meaning cheap.
    assert gc["thinkingConfig"] == {"thinkingBudget": 0}

    assert resp.tokens_in == 321 and resp.tokens_out == 17
    assert resp.model == "gemini-2.5-flash-lite"
    assert resp.finish_reason == "STOP"
    assert json.loads(resp.text)["document_type"] == "contract"


@pytest.mark.asyncio
async def test_gemini_thinking_tokens_are_billed_as_output() -> None:
    """Google reports thinking tokens SEPARATELY from `candidatesTokenCount`
    but bills them at the output rate. Pricing candidates alone would
    under-report cost — the exact quiet understatement the price book exists
    to kill."""
    provider = _mock_gemini(
        lambda r: httpx.Response(200, json=_gemini_body(
            candidate_tokens=17, thoughts_tokens=900,
        )),
    )
    resp = await provider.complete(model="gemini-3.1-flash-lite", system="S", user="U")
    assert resp.tokens_out == 917


@pytest.mark.asyncio
async def test_gemini_max_tokens_finish_reason_is_reported_as_truncation() -> None:
    provider = _mock_gemini(
        lambda r: httpx.Response(200, json=_gemini_body(finish_reason="MAX_TOKENS")),
    )
    resp = await provider.complete(model="gemini-2.5-flash-lite", system="S", user="U")
    assert resp.truncated is True, "MAX_TOKENS must normalize to truncated"


@pytest.mark.asyncio
async def test_gemini_no_candidates_raises_instead_of_returning_empty_text() -> None:
    """An empty completion and a blocked/failed request must not be the same
    object downstream — one is a model answer, the other is a missing one."""
    provider = _mock_gemini(
        lambda r: httpx.Response(200, json={
            "promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {},
        }),
    )
    with pytest.raises(ProviderError, match="no candidates"):
        await provider.complete(model="gemini-2.5-flash-lite", system="S", user="U")


@pytest.mark.asyncio
async def test_gemini_http_error_carries_status_and_body_but_never_the_key() -> None:
    provider = _mock_gemini(
        lambda r: httpx.Response(429, text="RESOURCE_EXHAUSTED: quota"),
    )
    with pytest.raises(ProviderError) as exc:
        await provider.complete(model="gemini-2.5-flash-lite", system="S", user="U")
    assert "429" in str(exc.value)
    assert "RESOURCE_EXHAUSTED" in str(exc.value)
    assert "test-key-not-a-real-secret" not in str(exc.value)


@pytest.mark.asyncio
async def test_gemini_retries_once_without_thinking_config_on_400() -> None:
    """The single sanctioned retry: an API version that does not know
    `thinkingConfig`. The retry is narrow, and the caller is warned because
    the retried call bills thinking tokens the first one would not have."""
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if "thinkingConfig" in body.get("generationConfig", {}):
            return httpx.Response(400, text="Unknown name 'thinkingConfig'")
        return httpx.Response(200, json=_gemini_body(text="ok"))

    provider = _mock_gemini(handler)
    resp = await provider.complete(model="gemini-2.5-flash-lite", system="S", user="U")
    assert resp.text == "ok"
    assert len(calls) == 2
    assert "thinkingConfig" in calls[0]["generationConfig"]
    assert "thinkingConfig" not in calls[1].get("generationConfig", {})


@pytest.mark.asyncio
async def test_gemini_does_not_retry_other_400s() -> None:
    """A 400 that is not about thinkingConfig is a real error and must not be
    retried into a different (and differently-billed) request."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, text="API key not valid")

    provider = _mock_gemini(handler)
    with pytest.raises(ProviderError, match="API key not valid"):
        await provider.complete(model="gemini-2.5-flash-lite", system="S", user="U")
    assert len(calls) == 1


def test_gemini_does_not_apply_the_openai_reasoning_quirk() -> None:
    """`is_reasoning_model` describes the OpenAI chat API's parameter
    contract. Gemini accepts temperature on every SKU, so applying that rule
    here would silently drop the temperature we said we were running at."""
    payload = GeminiProvider.build_payload(
        model="gemini-3.1-flash-lite", system="S", user="U",
        max_output_tokens=64, temperature=0.2, json_mode=False,
        disable_thinking=False,
    )
    assert payload["generationConfig"]["temperature"] == 0.2
    assert payload["generationConfig"]["maxOutputTokens"] == 64
    assert "thinkingConfig" not in payload["generationConfig"]


def test_gemini_key_absence_is_a_named_call_time_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    settings = importlib.import_module("customgpt_indexer.settings").settings

    monkeypatch.setattr(settings, "gemini_api_key", "")
    with pytest.raises(ProviderError, match="GEMINI_API_KEY is empty"):
        GeminiProvider()._resolved_api_key()


# ============================================================================
# The namespacing lock: every bake-off id is a price-book key
# ============================================================================

#: The ids the bake-off is being built to compare. Each must exist in the
#: price book — priced, or explicitly acknowledged as unpriced. There is no
#: third state, and this test is what stops a new arm from being added to the
#: runner without a rate row (the failure mode that produced a 50x
#: overstatement on gpt-5-nano).
BAKE_OFF_MODEL_IDS = (
    "azure:gpt-4o-mini",
    "azure:gpt-4.1-mini",
    "openai:gpt-5.6-luna",
    "gemini:gemini-2.5-flash-lite",
    "gemini:gemini-3.1-flash-lite",
)


@pytest.mark.parametrize("model_id", BAKE_OFF_MODEL_IDS)
def test_every_bake_off_model_id_is_known_to_the_price_book(model_id: str) -> None:
    from customgpt_indexer.models import rate_book

    book = rate_book()
    assert model_id in set(book.models) | set(book.unpriced), (
        f"{model_id!r} can be selected by a bake-off arm but has no price-book "
        "entry. Add a verified row to model_rates.yaml, or add it to "
        "`unpriced:` with a reason. Do NOT add a fallback rate."
    )


@pytest.mark.parametrize("model_id", BAKE_OFF_MODEL_IDS)
def test_every_bake_off_model_id_resolves_to_an_implemented_provider(
    model_id: str,
) -> None:
    """The id that picks the rate row is the id that picks the client. If these
    two ever diverge, a call is priced against another vendor's rates."""
    provider_name, bare = parse_model_id(model_id)
    provider = get_provider(provider_name)
    assert provider.name == provider_name
    assert bare and ":" not in bare


# ============================================================================
# The seam as wired into loop.py and classify.py
# ============================================================================


class _RecordingProvider:
    """Captures the `complete()` call and returns a canned response."""

    name = "recording"
    max_input_tokens = 128_000

    def __init__(self, text: str = "{}", **response_kwargs: Any) -> None:
        self.calls: list[dict] = []
        self._text = text
        self._response_kwargs = {
            "tokens_in": 111, "tokens_out": 22, "cached_tokens": 3,
            "model": "recorded-model-id", "finish_reason": "stop",
        } | response_kwargs

    async def complete(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        return LLMResponse(text=self._text, raw=None, **self._response_kwargs)


@pytest.mark.asyncio
async def test_loop_call_extract_sends_the_pre_refactor_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Behaviour preservation at the call site, not just in the kwarg builder."""
    from customgpt_indexer.agent import loop as loop_mod
    from customgpt_indexer.agent.prompts import EXTRACT_SYSTEM
    from customgpt_indexer.models import (
        ExtractionMetadata,
        GenerateRequest,
        SourceDescriptor,
    )

    recorder = _RecordingProvider(text='{"title": "T"}')
    monkeypatch.setattr(
        loop_mod, "_provider_for", lambda mid: (recorder, mid.split(":")[-1]),
    )

    req = GenerateRequest(
        document_id="01HXPROVIDER0000000000",
        project_id=1, page_id=1,
        source=SourceDescriptor(type="md", filename="x.md", mimetype="text/markdown",
                                bytes=10, sha256="0" * 64),
        full_text="# Title\n\nSome body text.\n",
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
    )
    data, usage = await loop_mod._call_extract(req, {"word_count": 4},
                                               deployment="gpt-4.1-mini")

    assert data == {"title": "T"}
    (call,) = recorder.calls
    assert call["model"] == "gpt-4.1-mini"
    assert call["system"] == EXTRACT_SYSTEM
    assert call["json_mode"] is True
    assert call["temperature"] == 0.0
    # Extract has never sent an output cap. Adding one would be a behaviour
    # change dressed as a refactor.
    assert call["max_output_tokens"] is None
    # Ledger fields come off the response, including cached tokens.
    assert usage["tokens_in"] == 111
    assert usage["tokens_out"] == 22
    assert usage["cached_tokens"] == 3


@pytest.mark.asyncio
async def test_loop_call_compose_sends_the_pre_refactor_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from customgpt_indexer.agent import loop as loop_mod
    from customgpt_indexer.agent.prompts import COMPOSE_SYSTEM
    from customgpt_indexer.models import DocumentMetadata
    from customgpt_indexer.settings import settings

    recorder = _RecordingProvider(text="# init\n\nbody\n")
    monkeypatch.setattr(
        loop_mod, "_provider_for", lambda mid: (recorder, mid.split(":")[-1]),
    )

    metadata = DocumentMetadata(
        document_id="01HXPROVIDER0000000001", project_id=1, page_id=1,
        pipeline_version="test",
        source_type="md", source_uri="x.md", source_mimetype="text/markdown",
        source_bytes=10, file_sha256="0" * 64, extraction_tool="raw-md",
        original_format="text/markdown",
        ingest_timestamp=now_utc(),
        title="T", abstract="ab", summary_short="ss", summary_long="sl",
        document_type="report", domain="general",
    )
    init_md, usage, actual_model = await loop_mod._call_compose(
        metadata, "some source text", deployment="gpt-5.5",
    )

    (call,) = recorder.calls
    assert call["system"] == COMPOSE_SYSTEM
    assert call["json_mode"] is False
    assert call["temperature"] == 0.2  # dropped INSIDE the provider for gpt-5.x
    assert call["max_output_tokens"] == settings.init_md_token_cap + 2048
    assert init_md.startswith("# init")
    # D3: the model the provider reported, not the alias we asked for.
    assert actual_model == "recorded-model-id"
    assert usage["cached_tokens"] == 3


@pytest.mark.asyncio
async def test_classify_caps_non_azure_providers_but_preserves_azure_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Azure classic models keep the uncapped, temperature=0.0 request they
    have always sent. A NEW vendor gets the 512 cap, because an uncapped
    classify call on every document is an unbounded cost hole and there is no
    prior behaviour there to preserve."""

    # Reload hazard, part two: conftest's autouse `_no_classifier_call` replaces
    # `classify_mod.classify_via_separate_pass` with a no-op, so the real
    # function is only reachable through this module's import-time binding —
    # whose globals may belong to a PREVIOUS generation of the classify module.
    # Patching the function's own `__globals__` is the only way to be sure we
    # are patching the namespace it actually reads names from.
    globals_under_test = classify_via_separate_pass.__globals__

    async def run(model_id: str, provider_name: str) -> dict:
        recorder = _RecordingProvider(text='{"document_type": "faq", "reason": "r"}')
        monkeypatch.setitem(
            globals_under_test, "resolve_classify_model",
            lambda dep: (provider_name, model_id),
        )
        monkeypatch.setitem(
            globals_under_test, "resolve_provider",
            lambda m, **kw: (recorder, m),
        )
        outcome = await classify_via_separate_pass(
            title="T", body_first_500="B", has_tables=False, has_code=False,
            section_count=1, deployment=model_id,
        )
        assert outcome is not None and outcome.hit == ("faq", "r")
        return recorder.calls[0]

    azure_classic = await run("gpt-4.1-mini", "azure")
    assert azure_classic["max_output_tokens"] is None
    assert azure_classic["temperature"] == 0.0

    azure_reasoning = await run("gpt-5-nano", "azure")
    assert azure_reasoning["max_output_tokens"] == 512

    gemini = await run("gemini-2.5-flash-lite", "gemini")
    assert gemini["max_output_tokens"] == 512, (
        "a new vendor must not inherit the uncapped Azure classic path"
    )


def test_classify_inherits_the_extract_models_vendor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a namespaced extract model and no CLASSIFY_* override, the
    classify pass follows that vendor. Calling Azure with an OpenAI model id
    would 404 on every document and silently disable the second
    polite-reclassification defense layer."""
    from customgpt_indexer.agent.classify import resolve_classify_model

    monkeypatch.delenv("CLASSIFY_PROVIDER", raising=False)
    monkeypatch.delenv("CLASSIFY_MODEL", raising=False)
    assert resolve_classify_model("openai:gpt-5.6-luna") == ("openai", "gpt-5.6-luna")
    assert resolve_classify_model("gemini:gemini-2.5-flash-lite") == (
        "gemini", "gemini-2.5-flash-lite",
    )
    # Legacy bare names still mean Azure. Unchanged.
    assert resolve_classify_model("gpt-4.1-mini") == ("azure", "gpt-4.1-mini")


def test_bake_off_overrides_replace_the_tier_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`EXTRACT_MODEL_ID` / `COMPOSE_MODEL_ID` are the knob the cross-vendor
    bake-off turns. Unset, `_resolve_deployments` is byte-for-byte what it was."""
    from customgpt_indexer.agent import loop as loop_mod

    # `loop_mod.settings` — NOT a fresh `from customgpt_indexer.settings import
    # settings`. After the sys.modules purge described at the top of this file
    # those can be two different Settings INSTANCES, and patching the one loop
    # does not read is a test that passes for the wrong reason (or, here,
    # fails for one).
    _resolve_deployments = loop_mod._resolve_deployments
    settings = loop_mod.settings

    monkeypatch.setattr(settings, "extract_model_id", "")
    monkeypatch.setattr(settings, "compose_model_id", "")
    assert _resolve_deployments("xhigh") == ("gpt-4.1-mini", "gpt-5.5")

    monkeypatch.setattr(settings, "extract_model_id", "openai:gpt-5.6-luna")
    monkeypatch.setattr(settings, "compose_model_id", "gemini:gemini-2.5-flash-lite")
    assert _resolve_deployments("xhigh") == (
        "openai:gpt-5.6-luna", "gemini:gemini-2.5-flash-lite",
    )


@pytest.mark.asyncio
async def test_namespaced_models_are_priced_under_their_own_vendor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """THE POINT OF THE WHOLE CHANGE.

    A run whose compose model is `gemini:gemini-2.5-flash-lite` must produce a
    ledger row with `rate_id == "gemini:gemini-2.5-flash-lite"`. Before
    namespacing, `_record_call` hardcoded `provider="azure"`, so the same model
    would have been priced as `azure:gemini-2.5-flash-lite` — a key with no
    row, i.e. the exact 'unknown model silently gets a rate' path.
    """
    from unittest.mock import AsyncMock, patch

    from customgpt_indexer.agent import loop as loop_module
    from customgpt_indexer.models import (
        ExtractionMetadata,
        GenerateRequest,
        SourceDescriptor,
    )

    body = "\n\n".join(
        f"## Section {i}\n\n" + ("Acme Corp reported steady operating results. " * 20)
        for i in range(12)
    )
    req = GenerateRequest(
        document_id="01HXPROVIDER0000000002", project_id=1, page_id=1,
        source=SourceDescriptor(type="md", filename="x.md", mimetype="text/markdown",
                                bytes=len(body), sha256="0" * 64),
        full_text=f"# Quarterly Operating Review\n\n{body}\n",
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
    )
    extract_payload = {
        "title": "Quarterly Operating Review", "language": "en",
        "abstract": "a", "summary_short": "s", "summary_long": "l",
        "document_type": "report", "domain": "finance", "topics": ["ops"],
        "keywords": ["ops"], "entities": [], "audience": "executive",
        "intent": "inform", "quality_tier": "high", "completeness": 1.0,
        "reasoning_complexity": "moderate", "do_not_chunk": False,
        "freshness_horizon": "evergreen", "read_priority": 0.5,
        "access_level": "internal", "noise_signals": [], "safety_flags": [],
    }

    with (
        patch.object(loop_module, "_resolve_deployments",
                     new=lambda _t: ("azure:gpt-4.1-mini",
                                     "gemini:gemini-2.5-flash-lite")),
        patch.object(loop_module, "_call_extract", new=AsyncMock(return_value=(
            extract_payload,
            {"tokens_in": 1_000, "tokens_out": 100, "duration_ms": 1},
        ))),
        patch.object(loop_module, "_call_compose", new=AsyncMock(return_value=(
            "---\ndocument_id: x\n---\n# H\n\n## TL;DR\nshort\n",
            {"tokens_in": 2_000, "tokens_out": 500, "duration_ms": 2},
            "gemini-2.5-flash-lite",
        ))),
        patch.object(loop_module, "classify_via_separate_pass",
                     new=AsyncMock(return_value=None)),
    ):
        result = await loop_module.run_loop(req)

    ledger = {e.step: e for e in result.generation.ledger}
    assert ledger["extract"].rate_id == "azure:gpt-4.1-mini"
    assert ledger["compose"].rate_id == "gemini:gemini-2.5-flash-lite"
    assert ledger["compose"].provider == "gemini"
    # Priced from the gemini row (0.10 / 0.40 per MTok), not an azure one.
    assert ledger["compose"].cost_usd == pytest.approx(
        (2_000 * 0.10 + 500 * 0.40) / 1e6,
    )
