"""`GeminiProvider` — Google Gemini over the REST API, via httpx.

WHY REST AND NOT `google-genai`
-------------------------------
The `google-genai` SDK would be the nicer client, but adding it means editing
`pyproject.toml` and rebuilding the image — neither of which this change owns
(Bake-off ownership split). `httpx` is already a dependency and already in the
image, so the REST endpoint is the option that makes the bake-off runnable
TODAY without a rebuild. The wire format is small and stable enough that this
is a fair trade; if the SDK is ever added, only `complete()` changes and the
seam above it does not.

WIRE FORMAT (verified live 2026-08-06, Bake-off)
------------------------------------------------
  POST {base}/models/{model}:generateContent
  text          -> .candidates[0].content.parts[*].text
  finish reason -> .candidates[0].finishReason        ("STOP" | "MAX_TOKENS" | ...)
  usage         -> .usageMetadata.{promptTokenCount, candidatesTokenCount,
                                   totalTokenCount}
  json mode     -> generationConfig.responseMimeType = "application/json"
  no thinking   -> generationConfig.thinkingConfig.thinkingBudget = 0

The API key travels in the `x-goog-api-key` HEADER rather than the documented
`?key=` query parameter. Same authentication, but a URL never carries the
secret — and URLs are what end up in exception messages, proxy logs, and
`httpx` debug output. A key that leaks into a log is a key that leaks into a
report, and this repo's rule is that a key is never written anywhere it can be
read back.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import httpx

from customgpt_indexer.agent.providers.base import (
    LLMResponse,
    ProviderError,
    ProviderNotConfiguredError,
)

log = logging.getLogger(__name__)

#: Models for which we send `thinkingConfig.thinkingBudget = 0`. The flash-lite
#: SKUs are the cheap tier being benchmarked; leaving thinking on would bill
#: thinking tokens at the output rate and quietly change what "cheap" means.
#: Matching is a substring test rather than an exact list so a new flash-lite
#: point release does not silently regain a thinking budget.
_THINKING_DISABLED_SUBSTRINGS: tuple[str, ...] = ("flash-lite",)


def _wants_thinking_disabled(model: str) -> bool:
    m = model.lower()
    return any(s in m for s in _THINKING_DISABLED_SUBSTRINGS)


class GeminiProvider:
    """Google Gemini via `generateContent`."""

    name = "gemini"

    #: CONSERVATIVE FLOOR, not a measurement — see the note on
    #: `AzureOpenAIProvider.max_input_tokens`. Google advertises 1M for the
    #: 2.5/3.1 flash SKUs but this repo has not verified it against the live
    #: API, so the verified table stays empty for gemini and the floor is what
    #: callers get.
    max_input_tokens = 128_000

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._timeout = timeout
        # Injectable for tests: an `httpx.MockTransport`-backed client lets the
        # request body be asserted byte for byte with no network.
        self._client_factory = client_factory

    # ---- configuration -------------------------------------------------

    def _resolved_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        from customgpt_indexer.settings import settings

        if not settings.gemini_api_key:
            raise ProviderNotConfiguredError(
                "GEMINI_API_KEY is empty, so no `gemini:*` model can be called. "
                "Add it to .env (gitignored)."
            )
        return settings.gemini_api_key

    def _resolved_base_url(self) -> str:
        if self._base_url:
            return self._base_url.rstrip("/")
        from customgpt_indexer.settings import settings

        return settings.gemini_api_base.rstrip("/")

    def _resolved_timeout(self) -> float:
        if self._timeout is not None:
            return self._timeout
        from customgpt_indexer.settings import settings

        return float(settings.llm_request_timeout_s)

    # ---- request construction ------------------------------------------

    @staticmethod
    def build_payload(
        *,
        model: str,
        system: str,
        user: str,
        max_output_tokens: int | None,
        temperature: float | None,
        json_mode: bool,
        disable_thinking: bool,
    ) -> dict[str, Any]:
        """The request body. Split out so tests can assert it without a socket.

        Note what is NOT here: `is_reasoning_model`. That rule describes the
        OpenAI chat API's `max_tokens`/temperature contract and has no meaning
        for Gemini, which accepts `temperature` and `maxOutputTokens` on every
        SKU. Applying it here would be cargo-culting one vendor's quirk onto
        another.
        """
        generation_config: dict[str, Any] = {}
        if temperature is not None:
            generation_config["temperature"] = float(temperature)
        if max_output_tokens is not None:
            generation_config["maxOutputTokens"] = int(max_output_tokens)
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        if disable_thinking:
            generation_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if generation_config:
            payload["generationConfig"] = generation_config
        return payload

    # ---- response parsing ----------------------------------------------

    @staticmethod
    def parse_response(data: dict[str, Any], *, requested_model: str) -> LLMResponse:
        """Map a `generateContent` body onto `LLMResponse`.

        Two deliberate decisions:

        1. No candidates at all raises. An empty answer that arrives as a
           successful `LLMResponse(text="")` would flow downstream as "the
           model said nothing", which is indistinguishable from a real empty
           answer and would be scored as one.
        2. `thoughtsTokenCount` is ADDED to `tokens_out`. Google reports
           thinking tokens separately from `candidatesTokenCount` but BILLS
           them at the output rate, so pricing `candidatesTokenCount` alone
           would under-report cost on any SKU where thinking is on — exactly
           the class of quiet under-statement the price book exists to kill.
        """
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            raise ProviderError(
                f"gemini:{requested_model} returned no candidates "
                f"(promptFeedback={feedback!r}). Treating this as a failure "
                "rather than as an empty completion."
            )
        candidate = candidates[0] or {}
        parts = ((candidate.get("content") or {}).get("parts")) or []
        text = "".join(
            str(p.get("text", "")) for p in parts if isinstance(p, dict)
        )
        finish_reason = candidate.get("finishReason")

        usage = data.get("usageMetadata") or {}
        tokens_in = int(usage.get("promptTokenCount", 0) or 0)
        tokens_out = int(usage.get("candidatesTokenCount", 0) or 0)
        tokens_out += int(usage.get("thoughtsTokenCount", 0) or 0)
        cached_tokens = int(usage.get("cachedContentTokenCount", 0) or 0)

        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cached_tokens=cached_tokens,
            model=str(data.get("modelVersion") or requested_model),
            finish_reason=finish_reason,
            raw=data,
        )

    # ---- the call -------------------------------------------------------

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
        api_key = self._resolved_api_key()
        url = f"{self._resolved_base_url()}/models/{model}:generateContent"
        disable_thinking = _wants_thinking_disabled(model)

        if self._client_factory is not None:
            client_cm = self._client_factory()
        else:
            client_cm = httpx.AsyncClient(timeout=self._resolved_timeout())

        async with client_cm as client:
            data = await self._post(
                client, url, api_key,
                model=model, system=system, user=user,
                max_output_tokens=max_output_tokens, temperature=temperature,
                json_mode=json_mode, disable_thinking=disable_thinking,
            )
            if data is None:
                # The single sanctioned retry: this API version does not know
                # `thinkingConfig`. Retrying WITHOUT it is a documented,
                # narrow fallback and it is logged at WARNING, because the
                # retried call is billed differently (thinking tokens on) from
                # the one we asked for and the reader must be able to see that.
                log.warning(
                    "gemini:%s rejected thinkingConfig; retrying WITHOUT it. "
                    "Thinking tokens will be billed at the output rate on this "
                    "call, so its cost is NOT comparable to a thinking-disabled "
                    "run.", model,
                )
                data = await self._post(
                    client, url, api_key,
                    model=model, system=system, user=user,
                    max_output_tokens=max_output_tokens, temperature=temperature,
                    json_mode=json_mode, disable_thinking=False,
                )
                if data is None:  # pragma: no cover - defensive
                    raise ProviderError(
                        f"gemini:{model} failed twice with a thinkingConfig 400"
                    )

        return self.parse_response(data, requested_model=model)

    async def _post(
        self,
        client: httpx.AsyncClient,
        url: str,
        api_key: str,
        *,
        model: str,
        system: str,
        user: str,
        max_output_tokens: int | None,
        temperature: float | None,
        json_mode: bool,
        disable_thinking: bool,
    ) -> dict[str, Any] | None:
        """POST once. Returns None ONLY for the retryable thinkingConfig 400."""
        payload = self.build_payload(
            model=model, system=system, user=user,
            max_output_tokens=max_output_tokens, temperature=temperature,
            json_mode=json_mode, disable_thinking=disable_thinking,
        )
        try:
            response = await client.post(
                url,
                json=payload,
                headers={
                    "x-goog-api-key": api_key,
                    "content-type": "application/json",
                },
            )
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"gemini:{model} transport error: {type(exc).__name__}: {exc}"
            ) from exc

        if response.status_code >= 400:
            # Body is truncated and the key is never in the URL or the body,
            # so this message is safe to log and to put in a report.
            body = response.text[:800]
            if (
                disable_thinking
                and response.status_code == 400
                and "thinking" in body.lower()
            ):
                return None
            raise ProviderError(
                f"gemini:{model} HTTP {response.status_code}: {body}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(
                f"gemini:{model} returned a non-JSON body: {response.text[:400]!r}"
            ) from exc
