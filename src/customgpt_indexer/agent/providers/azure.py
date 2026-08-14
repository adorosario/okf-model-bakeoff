"""`AzureOpenAIProvider` — today's client, behind the seam.

This wraps the EXISTING `agent.azure_client.azure_client()` handle. Nothing
about how the credential is read, how the endpoint is chosen, or how the
deployment name is routed changes: the whole point of Bake-off item (d) is
that the Azure path is provably identical before and after the refactor.

The only thing that moved is the per-call kwarg juggling, which now lives in
`openai_compat.build_chat_kwargs` and is therefore inspectable by a test.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from customgpt_indexer.agent.providers.base import LLMResponse
from customgpt_indexer.agent.providers.openai_compat import chat_complete


def _default_client() -> Any:
    """Late import so importing this package never touches credentials.

    `tests/test_import_without_secrets.py` pins that the package imports
    cleanly with an empty environment and only `azure_client()` raises."""
    from customgpt_indexer.agent.azure_client import azure_client

    return azure_client()


class AzureOpenAIProvider:
    """Azure OpenAI, routed by deployment name."""

    name = "azure"

    #: CONSERVATIVE FLOOR, not a measurement. The deployments this repo uses
    #: (gpt-4.1-mini, gpt-5-nano, gpt-5.4, gpt-5.5) all advertise windows at
    #: or above this, and none of the code paths here have ever verified a
    #: specific one against the live endpoint. Per-model numbers that WERE
    #: verified live in `base.VERIFIED_CONTEXT_WINDOWS`; anything absent from
    #: there is unknown and must not be rendered as if it were checked.
    max_input_tokens = 128_000

    def __init__(self, *, client_factory: Callable[[], Any] | None = None) -> None:
        """`client_factory` is injectable so a caller can keep its own module
        seam. `classify.py` passes a lambda that resolves its module-global
        `azure_client` at call time, which is what its existing tests
        monkeypatch — the seam is a feature, not an accident."""
        self._client_factory = client_factory or _default_client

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
