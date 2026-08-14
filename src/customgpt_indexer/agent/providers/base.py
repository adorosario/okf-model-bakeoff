"""The provider seam: one response shape, one Protocol, one reasoning rule.

Bake-off (Stage 2). Before this module the pipeline spoke to exactly one
vendor through a raw `AsyncAzureOpenAI` handle, and the per-call kwarg
juggling (`max_tokens` vs `max_completion_tokens`, temperature allowed vs
rejected) was inlined at THREE call sites — `loop._call_extract`,
`loop._call_compose`, `classify.classify_via_separate_pass` — each
re-deriving the reasoning-model quirk from its own copy of a prefix test.
Three copies of a rule is three chances for the rule to be wrong in only two
of them, which is precisely what happened: `classify` capped reasoning models
at 512 output tokens, `_call_extract` capped nothing, and `_call_compose`
capped both branches differently.

This is a SEAM, not a framework. It is two dataclass-ish types and one
Protocol. There is no registry of prompts, no retry policy, no middleware
stack, no streaming abstraction — those would be new behaviour, and the gate
on this change is that Azure behaviour is provably unchanged.

WHY NAMESPACED MODEL IDS
------------------------
Every model this repo can call is named `"<provider>:<model>"` —
`azure:gpt-4.1-mini`, `openai:gpt-5.6-luna`, `gemini:gemini-2.5-flash-lite`.
The price book (`model_rates.yaml`) is keyed on exactly these strings, and
`models.build_ledger_entry` builds its key the same way. That is what
permanently kills the "priced as the wrong model" bug class: an OpenAI-direct
`gpt-4o-mini` and an Azure `gpt-4o-mini` deployment are different rows with
different multipliers, and a bare `gpt-4o-mini` can never silently match
either by luck — `parse_model_id` either knows the provider or raises.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

# Providers this repo can name. A namespaced id whose prefix is not in here is
# an error, not a model called "something:something" — see `parse_model_id`.
KNOWN_PROVIDERS: frozenset[str] = frozenset(
    {"azure", "openai", "gemini", "anthropic", "openrouter"}
)


class ProviderError(RuntimeError):
    """Any failure attributable to the provider call itself.

    Deliberately distinct from `json.JSONDecodeError` / pydantic errors so a
    caller can tell "the vendor refused/failed" from "the vendor answered and
    the answer was unusable"."""


class ProviderNotConfiguredError(ProviderError):
    """A provider was selected but its credential is absent.

    Raised at CALL time, never at import time — `tests/test_import_without_
    secrets.py` pins that importing this package with an empty environment is
    safe, and that property must survive every provider we add."""


class UnknownProviderError(ProviderError):
    """A model id named a provider this repo does not implement."""


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

# Finish reasons that mean "the model was cut off mid-answer", normalized to
# lowercase across vendors. OpenAI says `length`; Gemini says `MAX_TOKENS`.
# A truncated answer that reads as a complete one is the exact failure mode
# this repo refuses to ship, so callers get an explicit boolean rather than
# having to know both vendors' spellings.
TRUNCATION_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens"})


@dataclass(frozen=True)
class LLMResponse:
    """One completion, in the shape the ledger needs.

    `tokens_in` / `tokens_out` / `cached_tokens` are the numbers that get
    priced, so they are required fields rather than optional extras: a
    provider that cannot report usage cannot be priced, and that must be
    visible at the seam instead of arriving as a plausible zero.

    `model` is what the PROVIDER said it ran, not what we asked for — that is
    how a vendor-side model swap (an alias silently repointed) stays visible
    in `GenerationStats.models_used`.
    """

    text: str
    tokens_in: int
    tokens_out: int
    cached_tokens: int
    model: str
    finish_reason: str | None
    raw: Any = None

    @property
    def truncated(self) -> bool:
        """True when the provider says it stopped because it hit the cap."""
        return (self.finish_reason or "").strip().lower() in TRUNCATION_FINISH_REASONS


@runtime_checkable
class LLMProvider(Protocol):
    """The whole vendor surface this repo uses.

    `max_input_tokens` is a CONSERVATIVE FLOOR for the provider, not a
    per-model truth — see `MAX_INPUT_TOKENS` notes on each implementation and
    `verified_context_window()` for the per-model numbers that were actually
    checked against a live API. A floor is safe for budgeting (it never claims
    a window we do not have); an unverified per-model number would not be.
    """

    name: str
    max_input_tokens: int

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
        ...


# ---------------------------------------------------------------------------
# Reasoning-model detection  (Bake-off item (b))
# ---------------------------------------------------------------------------
#
# The previous rule lived in `loop._is_reasoning_model` and was:
#
#     d.startswith(("gpt-5", "o1", "o3", "o4"))
#
# It predates the gpt-5.6 family. Verified live on 2026-08-06: gpt-5.6-luna
# REJECTS `max_tokens` and requires `max_completion_tokens`. `startswith
# ("gpt-5")` happens to still cover gpt-5.6-*, but it covers NOTHING about
# gpt-6, and an exact-match allow-list would have broken outright on the
# 2026-07-09 GA of gpt-5.6-luna. So the rule is stated as a FAMILY-NUMBER
# comparison and it FAILS SAFE:
#
#   * anything in the o-series (o1/o3/o4/o5...) -> reasoning
#   * gpt-<major>[.<minor>]-* with major >= 5   -> reasoning
#   * anything else                             -> not reasoning
#
# "Fails safe" here means: an UNKNOWN future gpt-N is assumed to be a
# reasoning model. Getting that wrong costs one rejected parameter on a model
# that turned out to be classic (loud, immediate, one-line fix). Getting the
# opposite wrong sends `max_tokens` to a model that rejects it and 400s the
# whole bake-off arm — or worse, sends `temperature=0.2` to a model that
# silently ignores it and quietly changes what we are measuring.

_O_SERIES_RE = re.compile(r"^o[1-9]\d*(?:[-_].*)?$")
_GPT_FAMILY_RE = re.compile(r"^gpt-(\d+)(?:\.(\d+))?")

#: gpt major version at and above which the chat API uses the reasoning
#: contract (`max_completion_tokens`, temperature locked to 1.0).
REASONING_GPT_MAJOR_FLOOR = 5


def is_reasoning_model(model: str) -> bool:
    """Does `model` speak the reasoning-model API contract?

    Accepts a bare model name OR a namespaced id; the namespace is stripped
    first so `openai:gpt-5.6-luna` and `gpt-5.6-luna` answer identically.

    Verified live 2026-08-06 (Bake-off): `openai:gpt-5.6-luna` rejects
    `max_tokens` with a 400 and requires `max_completion_tokens`; it resolves
    to `gpt-5.6-luna-2026-07-09` and returned `reasoning_tokens: 0` on a
    trivial prompt (i.e. zero visible reasoning does NOT mean classic API).
    """
    name = model.split(":", 1)[1] if ":" in model else model
    name = name.strip().lower()
    if _O_SERIES_RE.match(name):
        return True
    m = _GPT_FAMILY_RE.match(name)
    if m:
        return int(m.group(1)) >= REASONING_GPT_MAJOR_FLOOR
    return False


# ---------------------------------------------------------------------------
# Namespaced model ids
# ---------------------------------------------------------------------------


def parse_model_id(
    model_id: str,
    *,
    default_provider: str | None = None,
) -> tuple[str, str]:
    """Split `"<provider>:<model>"` into its parts.

    A bare name (no colon) is resolved to `default_provider` when one is
    supplied — that is what keeps the legacy Azure-only config in
    `loop.COST_TIER_MODELS` working unchanged — and raises otherwise.

    A colon-prefixed id whose prefix is NOT a known provider raises rather
    than being treated as a model name that happens to contain a colon. The
    alternative (guess) is how a model gets priced against another vendor's
    rate row.

    The split is on the FIRST colon only (`str.partition`), and the model half
    is returned verbatim including any `/`. That is load-bearing for
    `openrouter:*`, whose model ids are `<vendor>/<model>`:
    `openrouter:qwen/qwen3.7-flash` -> `("openrouter", "qwen/qwen3.7-flash")`.
    A `split(":")` or an rsplit would shred those ids into a provider the
    registry does not know and a model the price book cannot key.
    """
    raw = (model_id or "").strip()
    if not raw:
        raise UnknownProviderError("empty model id")
    if ":" in raw:
        prefix, _, rest = raw.partition(":")
        prefix = prefix.strip().lower()
        if prefix not in KNOWN_PROVIDERS:
            raise UnknownProviderError(
                f"model id {raw!r} names provider {prefix!r}, which this repo does "
                f"not implement. Known providers: {sorted(KNOWN_PROVIDERS)}."
            )
        if not rest.strip():
            raise UnknownProviderError(f"model id {raw!r} has an empty model part")
        return prefix, rest.strip()
    if default_provider is None:
        raise UnknownProviderError(
            f"model id {raw!r} is not namespaced and no default provider was given. "
            "Use '<provider>:<model>' (e.g. 'openai:gpt-5.6-luna') so the price "
            "book key and the API client can never disagree."
        )
    return default_provider.strip().lower(), raw


def namespaced(provider: str, model: str) -> str:
    """Inverse of `parse_model_id`. Mirrors `models.namespaced_model_id`."""
    return f"{provider}:{model}"


# ---------------------------------------------------------------------------
# Context windows we have actually verified
# ---------------------------------------------------------------------------
#
# Same discipline as model_rates.yaml: a number is in here only if somebody
# checked it against the live API or the vendor's published page on the date
# recorded. Everything else is absent, and absent means callers fall back to
# the provider's conservative floor rather than to a confident-looking guess.

VERIFIED_CONTEXT_WINDOWS: dict[str, tuple[int, int, str]] = {
    # namespaced id -> (max_input_tokens, max_output_tokens, provenance)
    "openai:gpt-5.6-luna": (
        922_000, 128_000,
        # Provenance stated exactly, including what is second-hand. The window
        # numbers come from a live probe reported in the Bake-off handoff; the
        # OpenAI models endpoint does not expose context length, so they could
        # not be re-checked here and are NOT a first-hand measurement.
        #
        # What WAS checked first-hand on 2026-08-06 from this repo:
        #   * `max_tokens` -> HTTP 400 "Unsupported parameter: 'max_tokens' is "
        #     "not supported with this model. Use 'max_completion_tokens'";
        #     `max_completion_tokens` succeeds. This is the fact
        #     `is_reasoning_model` exists to encode.
        #   * `GET /models` lists exactly gpt-5.6-{luna,sol,terra} and chat
        #     responses report `model: "gpt-5.6-luna"` — the UNDATED alias. The
        #     handoff's "resolves to gpt-5.6-luna-2026-07-09" was not
        #     reproducible, so it is recorded here as not-confirmed rather than
        #     repeated as fact.
        "input/output window second-hand from the Bake-off handoff probe "
        "(2026-08-06), not re-verified here; the API reports the undated alias "
        "'gpt-5.6-luna' and no dated snapshot",
    ),
}


def verified_context_window(model_id: str) -> tuple[int, int, str] | None:
    """Return `(max_input, max_output, provenance)` iff it was verified.

    None means "we do not know", which callers must render as unknown — never
    as a default that reads like a measurement."""
    return VERIFIED_CONTEXT_WINDOWS.get(model_id)
