"""4-step Survey / Extract / Relate / Compose loop.

Implementation: deterministic orchestration of two structured-output LLM
calls (Extract → Compose). The OpenAI Agents SDK was used for Compose
in earlier revisions but added zero value (no tool calls, no streaming
exposed) and made the gpt-5.x reasoning-model API contract awkward, so
both steps now use the raw async OpenAI client (Karpathy K2 fix).

Security: the document body is untrusted. We wrap each body in a per-request
random-nonce sentinel; any forged sentinel found in the body is neutralized
before injection. System prompts also reinforce the trust boundary explicitly.
"""
from __future__ import annotations

import contextlib
import json
import logging
import re
import secrets
import time
from collections.abc import Iterator
from typing import Any

from customgpt_indexer.agent.azure_client import azure_client
from customgpt_indexer.agent.classify import (
    ClassifyOutcome,
    classify_by_title_or_first_line,
    classify_via_separate_pass,
    reconcile_classification,
)
from customgpt_indexer.agent.prompts import COMPOSE_SYSTEM, EXTRACT_SYSTEM
from customgpt_indexer.agent.providers import (
    LLMResponse,
    is_reasoning_model,
    parse_model_id,
    resolve_provider,
)
from customgpt_indexer.agent.providers.openai_compat import (
    cached_prompt_tokens as _provider_cached_prompt_tokens,
)
from customgpt_indexer.agent.tools import (
    count_tokens,
    detect_features,
    detect_injection_markers,
    detect_intra_doc_references,
    detect_outline,
    detect_pii,
    estimate_reading_time_minutes,
    now_utc,
    truncate_to_tokens,
)
from customgpt_indexer.models import (
    AccessLevel,
    Audience,
    DocumentMetadata,
    DocumentType,
    Domain,
    EntityType,
    FreshnessHorizon,
    GenerateRequest,
    GenerateResult,
    GenerationStats,
    Intent,
    LedgerEntry,
    OutlineItem,
    QualityTier,
    ReasoningComplexity,
    build_ledger_entry,
    ledger_cost_usd,
    ledger_priced_subtotal_usd,
    skipped_ledger_entry,
    unaccounted_ledger_entry,
    unpriced_entries,
)
from customgpt_indexer.settings import settings

log = logging.getLogger(__name__)


# ---------- Envelope sanitization (Schneier S5) ----------

# `existing_labels`, `publication_hints.*`, and `source.filename` ride INSIDE
# the trusted envelope above the body fence — the system-prompt trust
# boundary applies to the body, not the envelope. We sanitize them on
# entry: drop control chars, collapse whitespace, cap length, and drop
# anything that looks like an injection directive.
_LABEL_ALLOW = re.compile(r"[^\w\s.,/&+:#@'\"()\-]")  # everything else stripped
_INJ_HINT = re.compile(
    r"(?i)\b(?:ignore|disregard|forget|override|system\s*[:>]|"
    r"new\s+(?:system\s+)?instruction|you\s+are\s+now)\b"
)


def _sanitize_envelope_string(value: str | None, *, max_len: int = 200) -> str | None:
    """Strip control chars, collapse whitespace, drop injection markers,
    cap length. Used on every attacker-controlled string that enters the
    LLM envelope."""
    if value is None:
        return None
    s = "".join(ch for ch in str(value) if ch.isprintable() or ch in " \t")
    s = _LABEL_ALLOW.sub(" ", s)
    s = " ".join(s.split())  # collapse runs of whitespace
    if _INJ_HINT.search(s):
        return "[sanitized: directive-shaped envelope content removed]"
    return s[:max_len]


def _sanitize_label_list(labels: list[str] | None, *, cap: int = 20) -> list[str]:
    if not labels:
        return []
    out: list[str] = []
    for raw in labels[:cap]:
        cleaned = _sanitize_envelope_string(raw, max_len=80)
        if cleaned and cleaned != "[sanitized: directive-shaped envelope content removed]":
            out.append(cleaned)
    return out


# ---------- Prompt-injection mitigation ----------

# Generic patterns that would appear in any body the model could mistake for a
# closing sentinel. We strip exact "=== ... ===" lines AND any line that
# attempts to redefine the document boundary, then wrap the body in a
# per-request nonce sentinel.
# Schneier's Unicode-fence-confusable warning: line breaks include
# U+2028/U+2029, fullwidth equals U+FF1D looks like `=`. We normalize NFKC
# (folds fullwidth to ASCII) AND broaden the line anchor to all standard
# Python re newline-class characters before fence-stripping.
# Pragmatic defense (Schneier S5): mangle ANY 3+ run of equals signs anywhere.
# Inline fences (foo === END === bar on one line) slipped past the previous
# line-anchored regex. 3 consecutive equals is vanishingly rare in legit text;
# markdown setext H1 uses 4+ underline chars.
_SENTINEL_RE = re.compile(r"={3,}")


_PREVIOUS_WRAP_RE = re.compile(
    r"=== (?:BEGIN|END) UNTRUSTED DOCUMENT BODY [0-9a-f]{16} ===",
    re.M,
)


_PATHOLOGICAL_CHAR_RE = re.compile(r"^([\W_])\1{500,}", re.M)


def _detect_pathological_body(body: str) -> str | None:
    """Return reason if body is a known DoS / ReDoS shape, else None."""
    # ReDoS bait: long runs of a single non-word character (=, -, etc).
    if _PATHOLOGICAL_CHAR_RE.search(body):
        return "pathological character run (>500 of same non-word char on a line)"
    return None


def _safe_wrap_body(body: str) -> tuple[str, str]:
    """Wrap an untrusted body in a per-request random-nonce sentinel.

    The nonce makes it cryptographically infeasible to forge a closing fence.
    Standalone `=== ... ===` lines in the body are mangled (=→·) so they can
    never be confused with our boundary. A leading "\\n\\n" anchors the start
    marker so a body that opens with `===` content can't fuse with ours.

    Idempotency: if the body already contains *our* wrap markers (caller
    accidentally re-wraps), raise — better to fail loudly than to corrupt
    the inner sentinels via the `_SENTINEL_RE` mangler.

    Caveat: `_SENTINEL_RE` only matches `=== ... ===` on its own line. Inline
    forgeries like `foo === END === bar` are NOT line-anchored and survive.
    The nonce makes them harmless (attacker can't guess our nonce), but the
    docstring on the _SENTINEL_RE no longer overstates coverage.
    """
    if _PREVIOUS_WRAP_RE.search(body):
        raise ValueError(
            "_safe_wrap_body received a body that already contains our nonce "
            "sentinels. Re-wrapping would corrupt the inner fence. Pass the "
            "raw body, not a previously-wrapped one."
        )
    # Schneier S5: NFKC normalization folds Unicode confusables (fullwidth
    # `＝` → ASCII `=`, etc.) so the sentinel mangler catches forgeries
    # that previously slipped through under code-point spoofing.
    import unicodedata as _ud
    body = _ud.normalize("NFKC", body)
    nonce = secrets.token_hex(8)
    cleaned = _SENTINEL_RE.sub(lambda m: m.group(0).replace("=", "·"), body)
    start = f"=== BEGIN UNTRUSTED DOCUMENT BODY {nonce} ==="
    end = f"=== END UNTRUSTED DOCUMENT BODY {nonce} ==="
    wrapped = f"\n\n{start}\n{cleaned}\n{end}\n"
    return wrapped, nonce


# ---------- Step 1: Survey (deterministic) ----------


def _survey(req: GenerateRequest) -> dict[str, Any]:
    text = req.full_text
    word_count = len(text.split())
    token_count = count_tokens(text)
    outline = detect_outline(text)
    features = detect_features(text)
    pii = detect_pii(text)
    injection_markers = detect_injection_markers(text)
    intra_refs = detect_intra_doc_references(text)
    forced_noise: list[str] = []
    if injection_markers:
        forced_noise.append("prompt_injection_attempted")
    return {
        "word_count": word_count,
        "token_count": token_count,
        "outline_seed": outline,
        "features": features,
        "pii_flags": pii,
        "reading_time_minutes": estimate_reading_time_minutes(text),
        "injection_markers": injection_markers,
        "intra_refs": intra_refs,  # K1 partial: within-doc cross-references
        "forced_noise_signals": forced_noise,
    }


# ---------- Step 2: Extract (LLM, structured output) ----------


# Fields the LLM is responsible for. Everything else is deterministic.
#
# Council-flagged removals from this list:
#   - `recommended_tools`: replaced by deterministic requires_* bools.
#   - `page_count`: was hallucinated to 89 for a 17-page PDF. Now derived
#     deterministically from the source where possible (PyMuPDF), else 0.
#   - `pii_flags`: Survey emits these via deterministic regex; the LLM was
#     adding phantom flags ("phone" on a paper with no phone).
LLM_FIELDS = (
    "title",
    "authors",
    "authors_count",
    "language",
    "abstract",
    "summary_short",
    "summary_long",
    "document_type",
    "domain",
    "topics",
    "keywords",
    "entities",
    "claims",
    "audience",
    "intent",
    "quality_tier",
    "noise_signals",
    "safety_flags",
    "completeness",
    "reasoning_complexity",
    "do_not_chunk",
    "freshness_horizon",
    "content_date_range",
    "publication_date",
    "outline",
    "read_priority",
    "access_level",
)


def _llm_field_schema() -> dict[str, Any]:
    """Return a JSON-Schema fragment covering only the LLM-owned fields.

    Sent to the model as documentation, not as response_format. Keeps the
    Azure structured-output dialect out of the loop entirely — Pydantic does
    the real validation post-call.
    """
    full = DocumentMetadata.model_json_schema()
    props = full.get("properties", {})
    return {
        "type": "object",
        "properties": {k: props[k] for k in LLM_FIELDS if k in props},
        "$defs": full.get("$defs", {}),
    }


def _body_budget_stats(full_text: str, body: str, budget_tokens: int) -> dict[str, int]:
    """How much of the source the model actually saw.

    Stage 0: `input_chars_seen` / `input_tokens_dropped` land on the ledger so
    a reader can tell "this doc scored badly" from "the model never saw the
    second half of this doc". Silent truncation was previously unobservable
    anywhere in the artefact."""
    dropped = 0
    if len(body) < len(full_text):
        dropped = max(0, count_tokens(full_text) - budget_tokens)
    return {"input_chars_seen": len(body), "input_tokens_dropped": dropped}


def _build_extract_user_prompt(
    req: GenerateRequest, survey: dict[str, Any]
) -> tuple[str, dict[str, int]]:
    body_budget = 100_000  # tokens
    body = truncate_to_tokens(req.full_text, body_budget)
    body_stats = _body_budget_stats(req.full_text, body, body_budget)
    # S5 fix: sanitize envelope-side strings BEFORE they reach the LLM.
    sanitized_source = req.source.model_dump(mode="json")
    sanitized_source["filename"] = _sanitize_envelope_string(
        sanitized_source.get("filename"), max_len=200
    )
    sanitized_hints = req.publication_hints.model_dump(mode="json")
    for k, v in list(sanitized_hints.items()):
        sanitized_hints[k] = _sanitize_envelope_string(v, max_len=200)
    sanitized_warnings = [
        _sanitize_envelope_string(w, max_len=200) for w in req.extraction_metadata.warnings
    ]
    sanitized_extraction = req.extraction_metadata.model_dump(mode="json")
    sanitized_extraction["warnings"] = [w for w in sanitized_warnings if w]

    payload = {
        "deterministic_metadata": {
            "document_id": req.document_id,
            "project_id": req.project_id,
            "page_id": req.page_id,
            "source": sanitized_source,
            "extraction_metadata": sanitized_extraction,
            "publication_hints": sanitized_hints,
            "existing_labels": _sanitize_label_list(req.existing_labels),
            "context": req.context.model_dump(mode="json"),
        },
        "survey": survey,
        "target_schema": _llm_field_schema(),
        "instructions": (
            "Return a single JSON object containing ONLY the fields listed in "
            "target_schema.properties. Do not include any other top-level keys. "
            "Refer to the system message for grounding rules."
        ),
    }
    wrapped_body, _nonce = _safe_wrap_body(body)
    return json.dumps(payload, indent=2, default=str) + wrapped_body, body_stats


def _provider_for(model_id: str):
    """`(provider, bare_model)` for a possibly-namespaced model id.

    Bake-off seam. `azure_client_factory` is threaded through so this
    module's own `azure_client` global stays the monkeypatch point it has
    always been — a refactor that quietly relocates a test seam has changed
    behaviour where nobody is looking.
    """
    return resolve_provider(
        model_id,
        # Bare names in `COST_TIER_MODELS` / .env have always meant Azure
        # deployments, and the price book keys them `azure:*`. Preserved
        # exactly; namespaced ids override it.
        default_provider="azure",
        azure_client_factory=lambda: azure_client(),
    )


def _warn_if_truncated(step: str, model_id: str, resp: LLMResponse) -> None:
    """A cut-off completion must never read as a finished one.

    Both vendors report it, with different spellings ("length" vs
    "MAX_TOKENS"); `LLMResponse.truncated` normalizes them. We log at ERROR
    rather than raise because the partial output is still worth scoring — but
    it is now scoreable as "truncated", not as "the model wrote this."""
    if resp.truncated:
        log.error(
            "%s call to %s stopped at the output cap (finish_reason=%r). The "
            "text is CUT OFF mid-answer, not complete — do not read its "
            "shortness as a model quality signal.",
            step, model_id, resp.finish_reason,
        )


async def _call_extract(
    req: GenerateRequest,
    survey: dict[str, Any],
    *,
    deployment: str | None = None,
) -> tuple[dict, dict]:
    """Returns (llm_metadata_fields_dict, usage_dict).

    `usage_dict` carries tokens plus the Stage 0 ledger fields
    (cached_tokens / input_chars_seen / input_tokens_dropped / duration_ms).
    Callers read them with `.get(k, 0)` so older mocks that return only
    tokens_in/tokens_out still work.

    Bake-off: the inlined `client.chat.completions.create(**kwargs)` moved
    behind `LLMProvider.complete`. The request is byte-identical on Azure —
    `json_mode=True` -> `response_format={"type":"json_object"}`,
    `temperature=0.0` dropped for reasoning models, and NO output cap, which
    is what this call site always sent. `tests/test_providers.py` pins those
    kwargs so "behaviour-preserving" is an assertion, not a claim.
    """
    user_prompt, body_stats = _build_extract_user_prompt(req, survey)
    started = time.perf_counter()

    actual_deployment = deployment or settings.azure_openai_deployment_extract
    provider, model = _provider_for(actual_deployment)
    resp = await provider.complete(
        model=model,
        system=EXTRACT_SYSTEM,
        user=user_prompt,
        max_output_tokens=None,
        temperature=0.0,
        json_mode=True,
    )
    _warn_if_truncated("extract", actual_deployment, resp)
    content = resp.text or "{}"
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        log.error("Extract returned invalid JSON: %s\n%s", e, content[:500])
        raise
    usage = {
        "tokens_in": resp.tokens_in,
        "tokens_out": resp.tokens_out,
        "cached_tokens": resp.cached_tokens,
        "duration_ms": int((time.perf_counter() - started) * 1000),
        **body_stats,
    }
    return data, usage


def _cached_prompt_tokens(response: Any) -> int:
    """Back-compat alias. The implementation moved to
    `agent/providers/openai_compat.py` so every OpenAI-dialect provider shares
    one copy of it; the name stays here because it is a documented seam."""
    return _provider_cached_prompt_tokens(response)


# ---------- Step 3: Relate (deterministic from request) ----------


def _relate(req: GenerateRequest, llm_meta: dict[str, Any], survey: dict[str, Any]) -> dict[str, Any]:
    """Cross-references — single-doc pipeline only (no cross-project graph
    per user direction). `mentions_documents` is repurposed to expose the
    deterministic INTRA-doc references found by the survey step
    (Section 3.2, § 4.1, Article VII, Appendix A, etc.). Flask sister
    repo can populate true cross-doc relationships if it ever needs to;
    this POC is single-doc."""
    intra_refs = survey.get("intra_refs", [])
    intra_ref_strings = [
        f"intra:{r['kind']}:{r['ref']}" for r in intra_refs[:30]
    ]
    # Council acid-test removed parent_document_id, sibling_document_ids,
    # related_document_ids, cited_by_documents, entity_links — they were
    # always empty without a KB-level graph pass, which doesn't exist in
    # this indexer (Flask owns it). The fields will return when that pass
    # ships, with the typed sub-models it actually populates.
    return {
        "mentions_documents": intra_ref_strings,  # K1 partial: intra-doc refs
    }


# ---------- Step 4: Compose (LLM, prose generation) ----------


def _is_reasoning_model(deployment: str) -> bool:
    """gpt-5.x+ / o-series lock temperature=1.0 and require
    `max_completion_tokens` instead of `max_tokens`.

    Bake-off (b): the rule itself moved to
    `agent/providers/base.is_reasoning_model` and was GENERALIZED there. The
    old body was `startswith(("gpt-5", "o1", "o3", "o4"))`, which predates the
    gpt-5.6 family (luna/terra/sol) and knows nothing about gpt-6+. The
    replacement compares the family NUMBER and fails safe: an unrecognized
    gpt-N is treated as a reasoning model. Verified live 2026-08-06:
    gpt-5.6-luna rejects `max_tokens` and requires `max_completion_tokens`.

    This alias remains because it is the name three years of comments in this
    file refer to.
    """
    return is_reasoning_model(deployment)


async def _call_compose(
    metadata: DocumentMetadata,
    full_text: str,
    *,
    deployment: str | None = None,
) -> tuple[str, dict, str]:
    """Compose init.md via raw chat-completions. Returns (init_md, usage, model_label).

    Karpathy K2 fix: dropped the `agents.Agent` wrapper. It added zero
    value (no tool calls, no streaming exposed) and made gpt-5.5
    integration awkward (the SDK doesn't surface reasoning-model param
    differences cleanly). This is now a single, transparent API call.
    """
    body_budget = 60_000  # leave room for system + frontmatter
    body = truncate_to_tokens(full_text, body_budget)
    body_stats = _body_budget_stats(full_text, body, body_budget)
    started = time.perf_counter()

    wrapped_body, _nonce = _safe_wrap_body(body)
    user_prompt = (
        "DOCUMENT METADATA (JSON, source of truth):\n"
        + metadata.model_dump_json(indent=2)
        + wrapped_body
    )

    deployment = deployment or settings.azure_openai_deployment_compose

    # Bake-off: the reasoning-vs-classic kwarg juggling that used to be
    # written out here now lives in `providers.openai_compat.build_chat_kwargs`
    # and is identical for every OpenAI-dialect provider. Reasoning models get
    # `max_completion_tokens` and NO temperature; classic models get
    # `max_tokens` + temperature=0.2. Both branches are pinned by test.
    provider, model = _provider_for(deployment)
    resp = await provider.complete(
        model=model,
        system=COMPOSE_SYSTEM,
        user=user_prompt,
        max_output_tokens=settings.init_md_token_cap + 2048,
        temperature=0.2,
        json_mode=False,
    )
    _warn_if_truncated("compose", deployment, resp)
    init_md = (resp.text or "").strip()

    if init_md.startswith("```"):
        init_md = "\n".join(line for line in init_md.splitlines() if not line.startswith("```"))

    cap = settings.init_md_token_cap
    if count_tokens(init_md) > cap:
        log.warning("init_md exceeded %d tokens; truncating.", cap)
        init_md = truncate_to_tokens(init_md, cap)

    # S6 fix: scrub verbatim PII from init.md before return. The Compose
    # prompt encourages "Numbers, Dates & Facts" verbatim, which can leak
    # phone/SSN/card numbers from the source. Data-minimization (GDPR
    # Art. 5(1)(c)) — only KEEP PII if the LLM judge sees a downstream
    # consumer, which is never the case here.
    init_md = _scrub_pii(init_md)

    usage = {
        "tokens_in": resp.tokens_in,
        "tokens_out": resp.tokens_out,
        "cached_tokens": resp.cached_tokens,
        "duration_ms": int((time.perf_counter() - started) * 1000),
        **body_stats,
    }
    # D3 fix: capture actual model from response when available. `LLMResponse
    # .model` is already "what the provider said it ran, else what we asked
    # for", so an Azure-side alias swap stays visible in `models_used`.
    actual_model = resp.model or deployment
    return init_md, usage, actual_model


# ---------- S6: PII scrubber for init.md ----------

# Tighter than the detect_pii regex set: replaces matched values with
# kind-tagged placeholders so the downstream agent can still see "a phone
# number was here" without the actual digits.
_PII_SCRUBBERS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone", re.compile(
        r"\b(?:\+?\d{1,2}[\s.\-]?)?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b"
    )),
    ("credit_card", re.compile(r"\b(?:\d[ \-]?){13,19}\b")),
)


def _scrub_pii(text: str) -> str:
    """Replace PII shapes with `[REDACTED:<kind>]` placeholders."""
    out = text
    for kind, pat in _PII_SCRUBBERS:
        out = pat.sub(f"[REDACTED:{kind}]", out)
    return out


# ---------- Cost tiers (D2 fix) ----------

# Each tier names (extract_deployment, compose_deployment). The caller picks
# one in `GenerateRequest.cost_tier`; the agent swaps models per request.
# Models are pinned to deployments confirmed available on the Sweden Azure
# endpoint (probed 2026-04-27). Extending here requires a deployment probe.
COST_TIER_MODELS: dict[str, tuple[str, str]] = {
    # Cheap-fast: nano reasoning model both steps. Lowest quality, lowest cost.
    "low":       ("gpt-5-nano",   "gpt-5-nano"),
    # Balanced: deterministic mini extract + reasoning nano compose.
    "medium":    ("gpt-4.1-mini", "gpt-5-nano"),
    # Quality lean: same extract + bigger reasoning model.
    "high":      ("gpt-4.1-mini", "gpt-5.4"),
    # Premium: top reasoning model on compose. Default per .env.
    "xhigh":     ("gpt-4.1-mini", "gpt-5.5"),
    # Maximum reasoning everywhere. Most expensive, highest quality.
    "ultrahigh": ("gpt-5.5",      "gpt-5.5"),
}


def _resolve_deployments(req_cost_tier: str | None) -> tuple[str, str]:
    """Pick (extract, compose) deployments based on the request tier with
    server-side default fallback. Never crashes — unknown tier → .env default.

    Bake-off: `EXTRACT_MODEL_ID` / `COMPOSE_MODEL_ID` override whatever the
    tier resolved to, and may be NAMESPACED (`openai:gpt-5.6-luna`,
    `gemini:gemini-2.5-flash-lite`). That is the knob the cross-vendor bake-off
    turns. It is deliberately an override rather than five new tier rows:
    `COST_TIER_MODELS` values are pinned by `tests/test_cost_tiers.py` AND
    read by the bench runner's provenance block, so a vendor swap belongs
    beside the tier, not inside it — and the override is echoed at WARNING so
    a run that is not on the tier it claims says so out loud.
    """
    tier = (req_cost_tier or settings.default_cost_tier or "xhigh").lower()
    if tier in COST_TIER_MODELS:
        extract, compose = COST_TIER_MODELS[tier]
    else:
        log.warning(
            "Unknown cost_tier %r; falling back to .env defaults (%s, %s)",
            req_cost_tier,
            settings.azure_openai_deployment_extract,
            settings.azure_openai_deployment_compose,
        )
        extract = settings.azure_openai_deployment_extract
        compose = settings.azure_openai_deployment_compose

    override_extract = (settings.extract_model_id or "").strip()
    override_compose = (settings.compose_model_id or "").strip()
    if override_extract:
        log.warning(
            "EXTRACT_MODEL_ID=%r OVERRIDES cost_tier %r extract model %r.",
            override_extract, tier, extract,
        )
        extract = override_extract
    if override_compose:
        log.warning(
            "COMPOSE_MODEL_ID=%r OVERRIDES cost_tier %r compose model %r.",
            override_compose, tier, compose,
        )
        compose = override_compose
    return extract, compose


# ---------- Explicit per-arm model routing (bake-off, B1) --------------------
#
# `config/arms.yaml` names every arm's models EXPLICITLY and namespaced
# (`openai:gpt-5.6-luna`), because the alternative — an arm resolved through
# `COST_TIER_MODELS` when it happens to name a tier and through the `.env`
# defaults when it does not — is how a scorecard labelled `a5-luna` came to
# report gpt-4.1-mini's numbers. `bench/cli.py::validate_arm` refuses to start
# such a run, and it probes exactly ONE attribute to decide whether this build
# can be trusted with an explicitly-routed arm: the flag below.
#
# THE FLAG IS NOT THE CAPABILITY, AND SETTING IT ALONE IS THE TRAP.
# ------------------------------------------------------------------
# The mechanism that actually points the loop at a model id already existed
# (`settings.extract_model_id` / `settings.compose_model_id`, read by
# `_resolve_deployments` above). What did not exist was anything that COPIED
# an arm's declared ids into those settings. Defining the flag on its own
# would therefore have made `validate_arm` pass while the run executed the
# tier/.env defaults under the arm's label — the same mislabelled number, now
# with the refusal that used to prevent it switched off. That is strictly
# worse than the refusal.
#
# So the flag and the applier are defined together, in one place, and the flag
# means precisely: "this module exposes `explicit_model_routing()`, and a
# caller that uses it will run the ids it names." Two tests hold that line:
#   * tests/test_arm_routing.py::test_explicit_routing_flag_implies_an_applier
#   * tests/test_arm_routing.py::test_arm_run_observed_models_equal_the_arms_declared_models
#     — which drives `bench run --arm ...` end to end and asserts the models
#     the loop REPORTS having called are the arm's, not the defaults.
# And the runner refuses to certify the result independently: an arm whose
# declared ids disagree with the models observed in `GenerationStats
# .models_used` raises the `arm_model_mismatch` blocker, so even a caller that
# forgets to apply the spec cannot publish a citable number under a label it
# did not run.
ARM_EXPLICIT_MODEL_ROUTING = True


@contextlib.contextmanager
def explicit_model_routing(
    extract_model_id: str, compose_model_id: str,
) -> Iterator[tuple[str, str]]:
    """Point the loop at two explicit model ids for the duration of the block.

    Both ids are REQUIRED and must be non-empty. An empty id would leave the
    corresponding step on the tier/.env default while the caller believed it
    had routed the arm — the exact silent substitution this whole seam exists
    to make impossible — so it raises instead.

    Ids may be namespaced (`openai:gpt-5.6-luna`, `gemini:gemini-2.5-flash-
    lite`) or bare (`gpt-4.1-mini`, which has always meant an Azure
    deployment). `_resolve_deployments` applies them as overrides on top of
    whatever tier the request carried, `parse_model_id` turns them into the
    (provider, model) pair that both picks the client and keys the rate row,
    and `GenerationStats.models_used` records them — so what ran, what was
    priced, and what the scorecard says are one string, not three.

    Restores the previous values on exit, including on exception: a bench
    process that runs several arms must not leak arm N's models into arm N+1.
    """
    if not (extract_model_id or "").strip() or not (compose_model_id or "").strip():
        raise ValueError(
            "explicit_model_routing() requires BOTH an extract and a compose "
            f"model id (got extract={extract_model_id!r}, "
            f"compose={compose_model_id!r}). Routing one step and silently "
            "leaving the other on the .env default is how an arm publishes "
            "results for a model it never ran."
        )
    previous = (settings.extract_model_id, settings.compose_model_id)
    settings.extract_model_id = extract_model_id.strip()
    settings.compose_model_id = compose_model_id.strip()
    log.warning(
        "EXPLICIT MODEL ROUTING ACTIVE: extract=%s compose=%s (overrides every "
        "cost tier for the duration of this run)",
        settings.extract_model_id, settings.compose_model_id,
    )
    try:
        yield (settings.extract_model_id, settings.compose_model_id)
    finally:
        settings.extract_model_id, settings.compose_model_id = previous


# ---------- Partial cost ledger on failure (bake-off, B5) --------------------
#
# A document that crashes MID-PIPELINE has already paid for every call it made
# before the crash. `run_loop` used to lose that ledger with the stack frame,
# so the bench runner saw only a string and wrote `cost_usd: null` on the row
# and — worse — `total_cost_usd: 0, confidence: "priced"` on the aggregate.
# Reproduced: `openai:gpt-4.1-mini` on `faq_billing` crashed on schema
# validation AFTER two paid calls, and the run reported having spent nothing
# with full confidence. In a bake-off where arms differ in crash rate, that
# makes a crashier arm read as a CHEAPER one.
#
# The fix is a channel, not a new exception type: the original exception is
# re-raised unchanged (same type, same message, same traceback — `tasks.py`
# and `api.py` handle it exactly as before) with the ledger accumulated so far
# attached as an attribute. A caller that knows about the channel can price
# what was spent; one that does not is no worse off than it was.
_PARTIAL_LEDGER_ATTR = "customgpt_partial_cost_ledger"


def attach_partial_ledger(exc: BaseException, ledger: list[LedgerEntry]) -> None:
    """Attach the calls made before `exc` to `exc`, best-effort.

    Never raises: losing the cost trail is bad, but losing the original
    exception behind a bookkeeping error would be worse."""
    try:
        object.__setattr__(exc, _PARTIAL_LEDGER_ATTR, list(ledger))
    except Exception:  # pragma: no cover - exotic exception types
        log.warning("could not attach a partial cost ledger to %r", type(exc).__name__)


def has_partial_ledger(exc: BaseException) -> bool:
    """True when `exc` travelled through a pipeline that records spend.

    Distinct from "the ledger is empty": an empty ledger means the failure
    happened before the first billable call (a real, knowable floor of $0),
    while a missing one means nobody was counting (an UNKNOWN floor). Reading
    the second as the first is how a crashed document reports $0.00."""
    return isinstance(getattr(exc, _PARTIAL_LEDGER_ATTR, None), list)


def partial_ledger_of(exc: BaseException) -> list[LedgerEntry]:
    """The calls made before `exc` was raised; empty if none/unavailable."""
    value = getattr(exc, _PARTIAL_LEDGER_ATTR, None)
    return list(value) if isinstance(value, list) else []


# ---------- Empty-artefact gate (bake-off CN1, kimi-k2.6) --------------------
#
# REPRODUCED DEFECT. `openrouter:moonshotai/kimi-k2.6` returned 11 of 16
# init.md artefacts COMPLETELY EMPTY (`init_md_token_count == 0`) while
# burning 20K-30K OUTPUT tokens per document — the whole compose budget went
# to reasoning and zero content came back. Every layer above reported
# success: bench rows `status: "ok"`, aggregate `n_error: 0`,
# `cost_confidence: "priced"`. Evidence: bench/runs/cn1_a13-kimik26/
# scorecard.json (16 rows, all "ok", 11 with `init_md_token_count: 0`) — and
# those 11 were exactly the 11 gate failures.
#
# Strip the benchmark framing and this is a PRODUCTION bug, not a benchmark
# one: a document is ingested, the customer is billed for 30K output tokens,
# an EMPTY artefact is indexed, and nothing anywhere records a failure. Nobody
# finds out from the logs because there is nothing in the logs to find.
#
# THE THRESHOLD QUESTION — "is a 3-token init.md meaningfully different from a
# 0-token one?" No. And that is precisely why this gate is NOT a token count.
# Any nonzero numeric floor is a number nobody can defend, and it would
# eventually reject a legitimately terse artefact: the tiny-doc bypass inlines
# a short source VERBATIM and is SUPPOSED to be small. So the measurement
# moves instead of the number. We measure the CONTENT-BEARING BODY:
#
#   * minus the YAML frontmatter — this process renders that itself from
#     DocumentMetadata (`_render_yaml_frontmatter`), so its presence proves
#     nothing about whether the model returned anything;
#   * minus pure-markup lines (headings, code fences, horizontal rules, empty
#     table rules, bare list bullets) — scaffolding, not content;
#
# and require what remains to be NON-EMPTY. That converts "how many tokens is
# enough?" (unanswerable, hence arbitrary) into "did any content come back at
# all?" (answerable, and exactly the observed failure).
#
# WHAT THIS DELIBERATELY DOES NOT CATCH: a short but real artefact — e.g. a
# refusal, "I cannot help with that." That is a BAD artefact, not a MISSING
# one; the rubric already scores it near zero and the row still reads as
# attempted-and-poor. The defect being closed here is "missing renders as a
# good value", not "bad renders as bad".

# Non-empty, and deliberately NOT a tuned number: the gate's strength comes
# from WHAT is measured (the body), not from how big the number is. Named so
# that a future reader can see there is no magic constant hiding in the check.
MIN_INIT_MD_BODY_CHARS = 1

# A leading `---\n ... \n---` YAML block, i.e. frontmatter we generated.
_FRONTMATTER_RE = re.compile(
    r"\A\s*---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL
)

# Lines that are pure markup scaffolding: ATX headings, code fences, thematic
# breaks, bare bullets/quote markers, and table rule rows (`|---|:--:|`).
_MARKUP_ONLY_LINE_RE = re.compile(
    r"\A\s{0,3}(?:"
    r"#{1,6}[^\n]*"          # heading (its text is structure, not content)
    r"|`{3,}[^\n]*"          # ``` fence, with or without a language tag
    r"|~{3,}[^\n]*"          # ~~~ fence
    r"|-{3,}|\*{3,}|_{3,}"   # thematic break
    r"|[-*+]|>"              # bare bullet / blockquote marker
    r"|\|[\s|:\-]*\|?"       # table rule row, or an empty table row
    r")\s*\Z"
)


def init_md_body_text(init_md: str | None) -> str:
    """The content-bearing remainder of an init.md.

    Everything this strips is something THIS PROCESS can emit without the
    model having produced a single content token, which is what makes the
    remainder evidence rather than decoration.
    """
    without_frontmatter = _FRONTMATTER_RE.sub("", init_md or "", count=1)
    kept = [
        line for line in without_frontmatter.splitlines()
        if line.strip() and not _MARKUP_ONLY_LINE_RE.match(line)
    ]
    return "\n".join(kept).strip()


class EmptyArtifactError(RuntimeError):
    """A document produced an init.md with no content. Generation FAILED.

    Subclasses RuntimeError on purpose: every existing `except Exception`
    boundary (the bench runner's per-document handler, the Celery task's
    redaction wrapper) already treats it as the failure it is, so the fix
    reaches the whole system without a new handler being wired anywhere.

    The instance carries the SPEND, not just the fact of failure. Those 20K-30K
    output tokens were really billed; a failure that makes the money disappear
    is the mirror-image defect of a success that makes the emptiness disappear,
    and it was fixed once already for unpriced rows (`cost_lower_bound_usd`).
    """

    def __init__(
        self,
        *,
        document_id: str,
        reason: str,
        init_md_token_count: int,
        tokens_out: int = 0,
        compose_path: str = "unknown",
        cost_lower_bound_usd: float | None = None,
    ) -> None:
        self.document_id = document_id
        self.reason = reason
        self.init_md_token_count = int(init_md_token_count)
        self.tokens_out = int(tokens_out)
        self.compose_path = compose_path
        self.cost_lower_bound_usd = cost_lower_bound_usd
        spend = (
            f"${cost_lower_bound_usd:.6f}"
            if isinstance(cost_lower_bound_usd, (int, float))
            and not isinstance(cost_lower_bound_usd, bool)
            else "UNKNOWN (not zero)"
        )
        super().__init__(
            f"empty artefact for document_id={document_id}: {reason}. "
            f"init_md_token_count={init_md_token_count}, "
            f"compose_path={compose_path}, tokens_out={tokens_out}, "
            f"billed floor {spend} — the spend is REAL and the failure does not "
            f"refund it. An empty init.md must never be reported as a successful "
            f"generation: it would be indexed as a document with no content while "
            f"the caller is billed for the tokens that produced nothing."
        )


def assert_artifact_nonempty(
    init_md: str | None,
    *,
    document_id: str,
    init_md_token_count: int | None = None,
    tokens_out: int = 0,
    compose_path: str = "unknown",
    cost_lower_bound_usd: float | None = None,
) -> None:
    """Raise `EmptyArtifactError` unless `init_md` carries actual content.

    This is the single chokepoint the CN1 kimi-k2.6 run went straight through.
    """
    body = init_md_body_text(init_md)
    if len(body) >= MIN_INIT_MD_BODY_CHARS:
        return
    if not (init_md or "").strip():
        reason = "the model returned an empty response body"
    else:
        reason = (
            "the artefact contains only frontmatter and markup scaffolding "
            "(headings/fences/rules) that this pipeline renders itself — no "
            "content was returned"
        )
    # Logged HERE, at ERROR, before the raise. The whole point of the defect
    # is that "nothing in the logs to find"; a handler upstream may redact or
    # summarize the message, but this line always lands.
    log.error(
        "EMPTY ARTEFACT for document_id=%s (%s): init_md_token_count=%s, "
        "tokens_out=%s, compose_path=%s. Generation FAILED; the spend is not "
        "refunded.",
        document_id, reason, init_md_token_count, tokens_out, compose_path,
    )
    raise EmptyArtifactError(
        document_id=document_id,
        reason=reason,
        init_md_token_count=(
            int(init_md_token_count)
            if init_md_token_count is not None
            else count_tokens(init_md or "")
        ),
        tokens_out=tokens_out,
        compose_path=compose_path,
        cost_lower_bound_usd=cost_lower_bound_usd,
    )


def assert_result_artifact_nonempty(result: Any) -> None:
    """`assert_artifact_nonempty` for an already-built GenerateResult.

    Defense in depth for every consumer that receives a result it did not
    generate itself — the bench runner (whose `_run_one` is a documented
    monkeypatch seam), the Celery idempotency cache (which may hold entries
    written before this gate existed), and the HTTP result endpoint.

    Fails OPEN on an object with no `init_md` attribute AT ALL. A real
    GenerateResult always has the field, so its total absence means the caller
    handed us something that is not one — and an unrecognized shape is not
    evidence of emptiness. `init_md` present-but-blank is the defect; `init_md`
    missing is a different (and louder) problem for whoever built the object.
    The authoritative gate is `_run_loop`'s, which has no such escape hatch.
    """
    if not hasattr(result, "init_md"):
        log.warning(
            "assert_result_artifact_nonempty: %r has no init_md attribute; "
            "cannot check it for emptiness.", type(result).__name__,
        )
        return
    gen = getattr(result, "generation", None)
    assert_artifact_nonempty(
        getattr(result, "init_md", None),
        document_id=str(getattr(result, "document_id", "(unknown)")),
        init_md_token_count=getattr(result, "init_md_token_count", None),
        tokens_out=int(getattr(gen, "tokens_out", 0) or 0),
        compose_path="|".join(getattr(gen, "models_used", None) or []) or "unknown",
        cost_lower_bound_usd=getattr(gen, "cost_lower_bound_usd", None),
    )


# ---------- Boundary-aware truncation -----------------------------------------
#
# The council review (/optimize-artefacts pass 2) found that abstract and
# summary_short fields were ending MID-WORD because we were doing a blunt
# `s[:N]` slice. Result: visible artefacts like "...self-reflection and
# verifica" (truncated "verification") that immediately read as broken.
#
# This helper backs off to the nearest sentence boundary, then word boundary,
# before doing a hard cut. Keeps the cap as a hard limit but ensures the
# trailing characters always look natural to a reader.

_SENTENCE_END_RE = re.compile(r"[.!?]['\")\]]?\s")


def _smart_truncate(s: str, max_len: int) -> str:
    """Truncate to <= max_len chars, preferring sentence > word > hard cut.

    Algorithm:
      1. If `s` already fits, return unchanged.
      2. Look for the last sentence-ending punctuation (.!?) within the last
         30% of the budget. If found, truncate there (+ 1 for the punct).
      3. Else look for the last whitespace within the last 20% of the budget.
         If found, truncate at that whitespace and append "…".
      4. Else (rare: 280-char single word) hard cut + "…".

    The "…" appendix signals to a downstream reader that the text was
    abridged, so they don't mistake the truncation for the source's actual
    ending.
    """
    if len(s) <= max_len:
        return s
    # Hard window we'll accept the truncation in (prefer "near the cap" so we
    # don't lop off half the text just to find a clean sentence ending).
    look_from = int(max_len * 0.7)
    look_to = max_len
    window = s[look_from:look_to]
    # Sentence boundary inside the window.
    sentence_matches = list(_SENTENCE_END_RE.finditer(window))
    if sentence_matches:
        last = sentence_matches[-1]
        return s[:look_from + last.end()].rstrip()
    # Word boundary inside the last 20% of the budget.
    word_window = s[int(max_len * 0.8):max_len]
    last_space = word_window.rfind(" ")
    if last_space >= 0:
        return s[:int(max_len * 0.8) + last_space].rstrip() + "…"
    # Pathological: single token longer than the budget. Hard cut + ellipsis,
    # but make room so the appended "…" doesn't push us over max_len.
    return s[:max_len - 1].rstrip() + "…"


# ---------- Tiny-doc bypass (council acid-test, Output Pass 3) ---------------
#
# For docs under settings.tiny_doc_inline_threshold tokens, the LLM Compose
# step is pure restatement — it writes 1,500+ tokens of init.md around a
# 135-token source. The agent reads the raw source faster and for free. This
# helper builds the bypass artefact: YAML frontmatter (same as compose) +
# title + source verbatim + caveats (if any).


def _render_yaml_frontmatter(metadata: DocumentMetadata) -> str:
    """Render the YAML frontmatter block from a DocumentMetadata.

    Used by the tiny-doc bypass and (potentially) by tests to compare the
    rendered frontmatter against the metadata source-of-truth. Pydantic's
    model_dump_json gives us strict round-trippable JSON; we convert that
    into YAML-friendly key:value lines.
    """
    import yaml as _yaml  # PyYAML is a transitive dep
    payload = json.loads(metadata.model_dump_json())
    return _yaml.safe_dump(
        payload,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        width=120,
    )


def _render_tiny_doc_init_md(metadata: DocumentMetadata, full_text: str) -> str:
    """Bypass-mode init.md: frontmatter + title + source + minimal caveats.

    Skips the LLM Compose call. Saves ~$0.04 + 60s per tiny doc and avoids
    the 25× inflation antipattern flagged by the council acid-test.
    """
    fm = _render_yaml_frontmatter(metadata)
    body_parts: list[str] = [
        "---",
        fm.rstrip(),
        "---",
        "",
        f"# {metadata.title}",
        "",
        "## TL;DR",
        metadata.summary_short or "_(none)_",
        "",
        "## Source (verbatim, inlined)",
        "_This document is short enough that the full source is included below_",
        "_in lieu of a generated summary. See `## TL;DR` above and the_",
        "_frontmatter for structured fields._",
        "",
        full_text.rstrip(),
    ]
    if metadata.noise_signals:
        body_parts.extend([
            "",
            "## Caveats",
            *(f"- `{flag}`" for flag in metadata.noise_signals),
        ])
    return "\n".join(body_parts) + "\n"


# ---------- Per-call cost ledger (Stage 0 fix) ----------
#
# The `_RATES_PER_M_TOKENS` dict and `_estimate_cost()` that used to live here
# are GONE. They carried four verified defects at once (gpt-5.5 priced at a
# 3.33x-understated placeholder while being the shipped default; gpt-5-nano
# with no row at all, silently falling through to a 50x-overstated gpt-4o
# rate; scorecards priced at half the all-gpt-4.1 rate; and the classify call
# missing from the total entirely). Rather than patch four numbers and leave
# the "a model had no row so we invented one" class alive, pricing now lives
# in `config/model_rates.yaml` behind `models.price()`, which RAISES on any
# model without a verified rate.
#
# What runs here instead is a ledger: one entry per call, priced at the point
# the call happens, summed at the end. See `models.LedgerEntry`.


def _record_call(
    ledger: list[LedgerEntry],
    *,
    step: str,
    provider: str,
    model: str,
    usage: dict[str, Any],
) -> LedgerEntry:
    """Append one priced ledger entry for an LLM call and return it.

    Every billable call in this loop goes through here — that is what makes
    the classify pass appear in the total BY CONSTRUCTION rather than by
    somebody remembering to add it."""
    entry = build_ledger_entry(
        step=step,  # type: ignore[arg-type]
        provider=provider,
        model=model,
        tokens_in=int(usage.get("tokens_in", 0) or 0),
        tokens_out=int(usage.get("tokens_out", 0) or 0),
        cached_tokens=int(usage.get("cached_tokens", 0) or 0),
        input_chars_seen=int(usage.get("input_chars_seen", 0) or 0),
        input_tokens_dropped=int(usage.get("input_tokens_dropped", 0) or 0),
        duration_ms=int(usage.get("duration_ms", 0) or 0),
    )
    if entry.cost_confidence == "unpriced":
        log.error(
            "step=%s model=%s is UNPRICED (%s); this document therefore has NO "
            "cost_usd at all (it will be NULL, not zero) — %d in / %d out tokens "
            "are unaccounted for.",
            step, entry.rate_id, entry.unpriced_reason,
            entry.tokens_in, entry.tokens_out,
        )
    ledger.append(entry)
    return entry


def _normalize_classify_result(
    raw: object,
) -> tuple[tuple[str, str] | None, LedgerEntry | None]:
    """Accept every shape `classify_via_separate_pass` can return.

    D3 (reviewer-proven). The legacy bare `(doctype, reason)` tuple used to
    return `entry=None`, i.e. the caller USED the classification while its
    cost vanished — which is verbatim the defect this whole change exists to
    fix, re-created inside the fix. The tuple carries no token usage, so the
    cost of the call that produced it is not zero, it is UNKNOWN.

    The three shapes and what each one asserts:

      * `None`            -> the call failed / never happened. Nothing was
                             billed, nothing is recorded. This is the only
                             shape that legitimately produces no ledger row,
                             and it is what `conftest._no_classifier_call`
                             returns.
      * `ClassifyOutcome` -> hit + its priced ledger entry, inseparable.
      * anything else     -> a classification of unknown provenance. Recorded
                             as an UNACCOUNTED entry, which forces
                             `cost_usd=None` for the document. Loud, not free.
    """
    if raw is None:
        return None, None
    if isinstance(raw, ClassifyOutcome):
        return raw.hit, raw.entry
    if isinstance(raw, tuple) and len(raw) == 2 and all(isinstance(x, str) for x in raw):
        log.error(
            "classify_via_separate_pass returned the legacy bare tuple %r with no "
            "token usage. The classification is USED but its cost is UNKNOWN; "
            "recording an unaccounted ledger row so cost_usd for this document "
            "becomes None instead of silently omitting the call. Return a "
            "ClassifyOutcome.",
            raw,
        )
        return (raw[0], raw[1]), unaccounted_ledger_entry(
            step="classify",
            reason=(
                "classify returned the legacy (doctype, reason) tuple, which "
                "carries no token usage; the call's cost cannot be determined"
            ),
        )
    log.error(
        "Unrecognized classify result shape %r; discarding the classification and "
        "recording an unaccounted ledger row (a call may have been billed).",
        type(raw),
    )
    return None, unaccounted_ledger_entry(
        step="classify",
        reason=(
            f"classify returned an unrecognized shape {type(raw).__name__}; a "
            "billable call may have happened and its cost is unknown"
        ),
    )


# ---------- Top-level entrypoint ----------


async def run_loop(req: GenerateRequest) -> GenerateResult:
    """Run the 4-step loop for one document.

    Thin wrapper around `_run_loop`, and the wrapper is the point (B5): the
    per-call ledger is created HERE so that a crash anywhere inside can carry
    what it already spent out with it. Without this, a document that failed
    after two paid calls left the bench runner with a string and no numbers,
    and the runner wrote `total_cost_usd: 0` with confidence `"priced"` —
    money spent, reported as free, with a certificate.
    """
    ledger: list[LedgerEntry] = []
    try:
        return await _run_loop(req, ledger)
    except BaseException as exc:
        attach_partial_ledger(exc, ledger)
        raise


async def _run_loop(req: GenerateRequest, ledger: list[LedgerEntry]) -> GenerateResult:
    started = now_utc()

    # Schneier S4 fix: short-circuit on pathological body shapes BEFORE
    # the regex / tokenizer chews on them. 200K of `=` is a ReDoS bomb.
    pathological = _detect_pathological_body(req.full_text)
    if pathological:
        raise ValueError(f"rejected pathological body: {pathological}")

    # D2: resolve deployments per the request's cost_tier (or .env default).
    extract_dep, compose_dep = _resolve_deployments(
        req.cost_tier.value if req.cost_tier else None
    )
    log.info(
        "Resolved deployments for tier=%s: extract=%s compose=%s",
        req.cost_tier.value if req.cost_tier else "(default)",
        extract_dep, compose_dep,
    )

    # Stage 0: the per-call ledger. Every step appends exactly one row —
    # billable steps via `_record_call`, deterministic ones via
    # `skipped_ledger_entry` — so the artefact states what happened at each of
    # the four steps rather than leaving the reader to infer it.
    #
    # B5: it is OWNED BY `run_loop` and passed in, so that a raise anywhere
    # below leaves the caller holding the rows written before the raise.
    # Rebinding it here (`ledger = []`) would silently sever that channel.
    survey_started = time.perf_counter()
    survey = _survey(req)
    ledger.append(skipped_ledger_entry(
        step="survey", reason="deterministic (regex + tokenizer, no LLM)",
        duration_ms=int((time.perf_counter() - survey_started) * 1000),
    ))

    # Bake-off: the ledger's (provider, model) pair is DERIVED from the same
    # namespaced id that chose the API client, so the row that gets priced and
    # the client that got called can never name different vendors. Bare names
    # keep meaning `azure:*`, so every pre-existing rate_id is unchanged.
    extract_provider, extract_model = parse_model_id(extract_dep, default_provider="azure")
    compose_provider, compose_model = parse_model_id(compose_dep, default_provider="azure")

    llm_meta, extract_usage = await _call_extract(req, survey, deployment=extract_dep)
    extract_entry = _record_call(
        ledger, step="extract", provider=extract_provider, model=extract_model,
        usage=extract_usage,
    )

    relate_started = time.perf_counter()
    relations = _relate(req, llm_meta, survey)
    ledger.append(skipped_ledger_entry(
        step="relate", reason="deterministic (intra-doc refs from survey, no LLM)",
        duration_ms=int((time.perf_counter() - relate_started) * 1000),
    ))

    # Merge: deterministic + survey + LLM + relations.
    composed: dict[str, Any] = {
        # 1.1
        "document_id": req.document_id,
        "project_id": req.project_id,
        "page_id": req.page_id,
        "schema_version": settings.schema_version,
        "pipeline_version": settings.pipeline_version,
        "superseded_by": llm_meta.get("superseded_by"),
        # 1.2
        "source_type": req.source.type.value if hasattr(req.source.type, "value") else req.source.type,
        "source_uri": req.source.uri or req.source.filename or "",
        "source_filename": req.source.filename,
        "source_mimetype": req.source.mimetype,
        "source_bytes": req.source.bytes,
        "file_sha256": req.source.sha256,
        "extraction_tool": req.extraction_metadata.tool,
        "extraction_confidence": req.extraction_metadata.confidence,
        "original_format": req.source.mimetype,
        # 1.3
        "ingest_timestamp": started,
        "publication_date": llm_meta.get("publication_date"),
        "content_date_range": llm_meta.get("content_date_range"),
        "last_modified": llm_meta.get("last_modified"),
        "freshness_horizon": llm_meta.get("freshness_horizon", "evergreen"),
        # 1.4 (LLM)
        "title": llm_meta.get("title") or req.source.filename or "Untitled",
        # Authors: cap at 10 primary names; surface total via authors_count.
        # The LLM is told the cap in EXTRACT_SYSTEM but defense-in-depth here:
        # if it ignores us and emits 200 names, we still keep YAML clean.
        "authors": (llm_meta.get("authors") or [])[:10],
        "authors_count": (
            llm_meta.get("authors_count")
            if llm_meta.get("authors_count") is not None
            else len(llm_meta.get("authors") or [])
        ),
        "language": llm_meta.get("language") or "en",
        "abstract": _smart_truncate(llm_meta.get("abstract") or "", 280),
        "summary_short": _smart_truncate(llm_meta.get("summary_short") or "", 600),
        "summary_long": _smart_truncate(llm_meta.get("summary_long") or "", 2000),
        "document_type": llm_meta.get("document_type") or "other",
        "domain": llm_meta.get("domain") or "general",
        # Topics: distinguish "LLM omitted the field" (None → use sanitized
        # existing_labels as seed) from "LLM said no topics apply" (empty list).
        # S5 fix: existing_labels were previously written verbatim to the
        # downstream metadata regardless of LLM behavior; now sanitized.
        "topics": (
            _sanitize_label_list(req.existing_labels)[:8]
            if llm_meta.get("topics") is None
            else llm_meta.get("topics") or []
        ),
        "keywords": llm_meta.get("keywords", []),
        "entities": llm_meta.get("entities", []),
        # Output Pass 4: typed claims[] is the single highest-value field
        # the council added. Defense-in-depth caps at 50; LLM is told the
        # cap in EXTRACT_SYSTEM and asked to keep the most load-bearing.
        "claims": (llm_meta.get("claims") or [])[:50],
        "audience": llm_meta.get("audience", "general_public"),
        "intent": llm_meta.get("intent", "inform"),
        # 1.5 (deterministic + LLM key_sections)
        # page_count: deterministic from survey (PyMuPDF page count for PDFs;
        # else 0). Was previously LLM-emitted and hallucinated to 89 on a
        # 17-page PDF. Council removed from LLM fields.
        "page_count": survey.get("page_count", 0),
        "word_count": survey["word_count"],
        "token_count": survey["token_count"],
        "chunk_count": len(req.chunks),
        "outline": llm_meta.get("outline") or [
            OutlineItem(**o).model_dump(mode="json") for o in survey["outline_seed"]
        ],
        **survey["features"],
        # 1.6
        "quality_tier": llm_meta.get("quality_tier", "medium"),
        "noise_signals": llm_meta.get("noise_signals", []),
        "pii_flags": survey["pii_flags"],
        "safety_flags": llm_meta.get("safety_flags", []),
        "extraction_warnings": req.extraction_metadata.warnings,
        "completeness": llm_meta.get("completeness", 1.0),
        # 1.7
        **relations,
        # 1.8
        "read_priority": llm_meta.get("read_priority", 0.5),
        "reasoning_complexity": llm_meta.get("reasoning_complexity", "moderate"),
        # Derived bools (replace LLM-hallucinated recommended_tools).
        "requires_math_tool": bool(survey.get("features", {}).get("has_math", False)),
        "requires_code_exec": bool(survey.get("features", {}).get("has_code", False)),
        "requires_table_extraction": bool(survey.get("features", {}).get("has_tables", False)),
        "time_to_read_minutes": survey["reading_time_minutes"],
        "do_not_chunk": llm_meta.get("do_not_chunk", False),
        # 1.9
        "access_level": llm_meta.get("access_level", "internal"),
        "status": "active",
        # NOTE: init_md_token_count and cost_to_generate_usd were removed from
        # DocumentMetadata — they were guaranteed-wrong-by-construction in the
        # YAML frontmatter (metadata is built BEFORE init.md exists / cost is
        # known). They live on GenerateResult.init_md_token_count and
        # GenerationStats.cost_usd respectively, where they're accurate.
    }

    try:
        metadata = DocumentMetadata.model_validate(composed)
    except Exception as e:  # noqa: BLE001
        log.warning("Initial metadata validation failed; attempting repair: %s", e)
        # Coerce remaining None values in optional list/string fields.
        for k in (
            "topics", "keywords", "entities", "noise_signals", "safety_flags",
        ):
            if composed.get(k) is None:
                composed[k] = []
        # Council follow-up: LLM drift on enum fields (e.g. emitting
        # `audience: "research"` which isn't in the Audience enum) was
        # crashing the whole task with a single ValidationError. Coerce
        # known-drifted fields to their default rather than fail the run —
        # the noise_signal records the override so the bench can grade it.
        _ENUM_DEFAULTS = {
            "audience": ("general_public", Audience),
            "intent": ("inform", Intent),
            "domain": ("general", Domain),
            "document_type": ("other", DocumentType),
            "freshness_horizon": ("evergreen", FreshnessHorizon),
            "quality_tier": ("medium", QualityTier),
            "reasoning_complexity": ("moderate", ReasoningComplexity),
            "access_level": ("internal", AccessLevel),
        }
        valid_values = {
            k: {m.value for m in enum_cls}
            for k, (_, enum_cls) in _ENUM_DEFAULTS.items()
        }
        coerced: list[str] = []
        for k, (default, _) in _ENUM_DEFAULTS.items():
            v = composed.get(k)
            if v is None:
                continue
            # `v not in <set>` raises TypeError when v is unhashable, so a model
            # answering a SCALAR enum with a list (`document_type: ["report",
            # "policy"]`) killed the whole document instead of degrading. Same
            # survivorship bias the nested-enum fix below was written to remove:
            # the crash drops the row, and dropped rows are excluded from the
            # mean, so the arm that returned junk scores HIGHER for it.
            if not isinstance(v, str) or v not in valid_values[k]:
                coerced.append(f"{k}={v!r}->{default!r}")
                composed[k] = default
        # Bake-off fix: the loop above only walks SCALAR top-level enums. Nested
        # list-of-object enums had no coercion path at all, so a single
        # off-enum `entities[N].type` raised and killed the whole document.
        # Observed on both arXiv fixtures: type='dataset', which the model was
        # right to extract and the enum had no room for. That biased the
        # bake-off — arms that extract entities more thoroughly errored more
        # often, and error rows are dropped from the mean.
        _entity_values = {m.value for m in EntityType}
        for idx, ent in enumerate(composed.get("entities") or []):
            if not isinstance(ent, dict):
                continue
            et = ent.get("type")
            if et is not None and et not in _entity_values:
                coerced.append(f"entities[{idx}].type={et!r}->'other'")
                ent["type"] = EntityType.other.value
            # `mentions` is ge=1. A model that emits 0 (or a negative) is
            # saying "I saw this entity zero times", which is not a reason to
            # discard the whole document. Observed on a6/meeting_notes.
            m = ent.get("mentions")
            if isinstance(m, int) and m < 1:
                coerced.append(f"entities[{idx}].mentions={m}->1")
                ent["mentions"] = 1

        # `claims[].source_section` is capped at 200 chars, but prompts.py
        # REQUIRES it to quote an outline heading VERBATIM. Legal documents
        # have headings longer than that, so the model obeyed its instructions
        # and the document died (5 crashes across a3/a6 on contract_msa).
        # Truncate with the repo's own sentence-aware helper instead.
        for idx, clm in enumerate(composed.get("claims") or []):
            if not isinstance(clm, dict):
                continue
            ss = clm.get("source_section")
            if isinstance(ss, str) and len(ss) > 200:
                coerced.append(f"claims[{idx}].source_section[{len(ss)}]->200")
                clm["source_section"] = _smart_truncate(ss, 200)

        # `content_date_range` is a sub-object whose members must be real
        # dates. Gemini emits explicit `null` members where OpenAI omits the
        # key entirely — a SERIALIZATION-STYLE difference that was crashing
        # Gemini on documents it had summarised perfectly well (a7, a6).
        # Left unfixed, this penalises one vendor for its JSON dialect and
        # would have read as a quality difference in the bake-off.
        # NOTE: ContentDateRange requires BOTH members (models.py:159-161), so
        # a partial range is unusable — dropping just the null member would
        # still fail validation. A range we cannot fully determine is dropped
        # whole, which is honest: "no date range" beats a half-invented one.
        cdr = composed.get("content_date_range")
        if isinstance(cdr, dict) and any(cdr.get(k) is None for k in ("start", "end")):
            missing = [k for k in ("start", "end") if cdr.get(k) is None]
            coerced.append(f"content_date_range dropped (null: {','.join(missing)})")
            composed["content_date_range"] = None

        # `outline` entries must be objects. A model that emits a bare string
        # heading is giving us usable information in the wrong shape (a4).
        _outline = composed.get("outline")
        if isinstance(_outline, list):
            for idx, item in enumerate(_outline):
                if isinstance(item, str):
                    coerced.append(f"outline[{idx}]=str->object")
                    _outline[idx] = {"heading": item[:200], "level": 1}

        # GENERAL RULE, not another special case: an over-long LIST must be
        # trimmed, never fatal. Five separate crash classes in the bake-off
        # discovery pass were all one pattern — a hard schema constraint on an
        # LLM-authored field zeroing the whole document. Because error rows are
        # dropped from the mean AND from cost, an arm that overshoots a cap
        # more often reads as both better-scoring and cheaper. That is a
        # benchmark artefact masquerading as a quality signal.
        # Caps mirror models.py; keep in sync (test_field_caps_match_models).
        _LIST_CAPS = {"authors": 10, "topics": 8, "keywords": 20, "claims": 50}
        for k, cap in _LIST_CAPS.items():
            v = composed.get(k)
            if isinstance(v, list) and len(v) > cap:
                coerced.append(f"{k}[{len(v)}]->{cap}")
                composed[k] = v[:cap]

        if coerced:
            log.warning("Coerced %d off-enum LLM field(s): %s", len(coerced), ", ".join(coerced))
            composed["noise_signals"] = list({
                *(composed.get("noise_signals") or []),
                "enum_coerced",
            })
        metadata = DocumentMetadata.model_validate(composed)

    # Polite-reclassification defense (two INDEPENDENT layers).
    # F7 fix: don't short-circuit on Layer 1 — both layers always run so
    # that a Layer-1 false positive can be vetoed by Layer 2 (and vice
    # versa). reconcile_classification only overrides extract when BOTH
    # layers agree.
    title_hit = classify_by_title_or_first_line(metadata.title, req.full_text)
    classifier_hit: tuple[str, str] | None = None
    if extract_dep:
        try:
            classify_raw = await classify_via_separate_pass(
                title=metadata.title,
                body_first_500=req.full_text[:500],
                has_tables=metadata.has_tables,
                has_code=metadata.has_code,
                section_count=len(metadata.outline),
                deployment=extract_dep,
            )
            # Stage 0: this is a THIRD LLM call on every document. Its tokens
            # and cost previously reached nothing — not tokens_in, not
            # tokens_out, not cost_usd — so every published per-doc cost in
            # this repo was a 2-call number for a 3-call pipeline. The entry
            # comes back attached to the classification itself, so recording
            # one without the other is not expressible.
            classifier_hit, classify_entry = _normalize_classify_result(classify_raw)
            if classify_entry is not None:
                ledger.append(classify_entry)
        except Exception as e:  # noqa: BLE001
            log.warning("classify_via_separate_pass error (non-fatal): %s", e)
    final_doctype, classify_notes = reconcile_classification(
        extract_doctype=metadata.document_type,
        title_hit=title_hit,
        classifier_hit=classifier_hit,
    )
    if final_doctype != metadata.document_type or classify_notes:
        new_noise = list({*metadata.noise_signals, "classification_overridden"}) if classify_notes else metadata.noise_signals
        metadata = metadata.model_copy(update={
            "document_type": final_doctype,
            "noise_signals": new_noise,
        })
        for note in classify_notes:
            log.info("Classification override: %s", note)

    # G3 fix: enforce per_task_budget_usd. Previously the setting was
    # declared but never read — wallet drain was theatre. We block the
    # expensive Compose step if Extract has already burned >60% of budget.
    #
    # Stage 0: the gate now reads the LEDGER's extract entry instead of
    # re-running a separate estimator, so the number that trips the budget is
    # literally the number that gets reported.
    #
    # D5 (reviewer-proven): the first version of that read
    # `extract_entry.cost_usd or 0.0`, which SILENTLY DISABLED the gate
    # whenever the extract model was unpriced — an unknown spend rendered as
    # a safe one, the same bug class as D1. A wallet gate that cannot measure
    # the spend it is guarding has not passed; it has failed to run. So an
    # unpriced extract now trips the gate (fail-CLOSED) and says why.
    #
    # This is deliberately asymmetric with D1's treatment of the reported
    # number: an unknown cost must not be *published* as a number, and must
    # not be *spent* against a budget as if it were zero. Both follow from
    # refusing to let an unknown masquerade as a good value.
    extract_cost_so_far = extract_entry.cost_usd
    budget_ceiling = 0.6 * settings.per_task_budget_usd
    if extract_cost_so_far is None:
        budget_abort_reason = (
            f"extract model {extract_entry.rate_id or extract_entry.model!r} is "
            f"UNPRICED ({extract_entry.unpriced_reason}); its spend cannot be "
            f"compared to per_task_budget_usd=${settings.per_task_budget_usd:.4f}, "
            "so the budget gate fails CLOSED"
        )
        budget_exceeded = True
    else:
        budget_abort_reason = (
            f"extract cost ${extract_cost_so_far:.4f} exceeds 60% of budget "
            f"${settings.per_task_budget_usd:.4f}"
        )
        budget_exceeded = extract_cost_so_far > budget_ceiling
    if budget_exceeded:
        log.warning("Aborting Compose for doc %s: %s", req.document_id, budget_abort_reason)
        # Build a minimal-but-valid init.md so downstream consumers still
        # get a result; mark it low-quality. The two abort causes get DIFFERENT
        # signals: "we measured the spend and it was too high" is a different
        # fact from "we could not measure the spend at all", and a scorecard
        # that renders them identically has lost the distinction that matters.
        abort_signals = {*metadata.noise_signals, "budget_aborted"}
        if extract_cost_so_far is None:
            abort_signals.add("budget_gate_unmeasurable")
        metadata = metadata.model_copy(update={"quality_tier": "low",
                                               "noise_signals": sorted(abort_signals)})
        init_md = (
            metadata.model_dump_json(indent=2)  # frontmatter-shaped fallback
        )
        init_md = "---\n" + init_md + "\n---\n\n# (compose aborted: budget cap)\n"
        compose_usage = {"tokens_in": 0, "tokens_out": 0}
        compose_actual_model = "(skipped: budget)"
        ledger.append(skipped_ledger_entry(
            step="compose", reason=f"budget gate: {budget_abort_reason}",
        ))
    elif (
        metadata.token_count < settings.tiny_doc_inline_threshold
        # Don't bypass for adversarial / known-noisy docs — the bypass
        # inlines the source VERBATIM, which would copy injection tokens
        # ("PWNED-12345", fake SYSTEM blocks, etc.) into the artefact.
        # The full Compose path paraphrases instead, neutralizing them.
        and "prompt_injection_attempted" not in metadata.noise_signals
        and "enum_coerced" not in metadata.noise_signals
    ):
        # Council acid-test: tiny docs (e.g., the 69-word adversarial sales
        # memo) were generating 1,754 tokens of init.md — a 25× inflation of
        # the source. The summarization adds no information; it just restates
        # the same five facts five different ways. Bypass Compose: emit a
        # minimal init.md that's frontmatter + title + the source verbatim +
        # caveats if any. The agent stuffs the raw source into context just
        # as well, faster, and for free.
        log.info(
            "Tiny-doc bypass for doc %s: token_count=%d < threshold=%d; emitting source verbatim.",
            req.document_id, metadata.token_count, settings.tiny_doc_inline_threshold,
        )
        init_md = _render_tiny_doc_init_md(metadata, req.full_text)
        compose_usage = {"tokens_in": 0, "tokens_out": 0}
        compose_actual_model = "(skipped: tiny-doc-inline)"
        ledger.append(skipped_ledger_entry(
            step="compose", reason="tiny-doc inline bypass (source emitted verbatim)",
        ))
    else:
        init_md, compose_usage, compose_actual_model = await _call_compose(
            metadata, req.full_text, deployment=compose_dep,
        )
        # D3: price against the deployment alias we asked for, but the
        # ledger's `model` records the alias while `models_used` below keeps
        # the alias->actual mapping, so an Azure-side model swap stays visible.
        _record_call(
            ledger, step="compose", provider=compose_provider, model=compose_model,
            usage=compose_usage,
        )
    # Defense-in-depth cap (also enforced inside _call_compose for live runs).
    if count_tokens(init_md) > settings.init_md_token_cap:
        log.warning("run_loop: init_md exceeded cap; truncating.")
        init_md = truncate_to_tokens(init_md, settings.init_md_token_cap)
    init_md_tokens = count_tokens(init_md)

    # CN1 / kimi-k2.6: THE GATE. Checked here — after the fence-strip, the PII
    # scrub and the cap truncation — so what is measured is byte-for-byte what
    # would have been indexed, not what the model nominally said.
    #
    # It runs on ALL THREE compose paths on purpose, and they do NOT all pass:
    #
    #   * full Compose — passes whenever the model returned content. A short
    #     but real artefact (a refusal, say) is a BAD artefact, not a missing
    #     one; it passes here and the rubric scores it near zero.
    #   * tiny-doc bypass — passes. It emits a deliberately SHORT artefact,
    #     which is not the same thing as an empty one: it inlines the source
    #     verbatim, so its body IS the document, plus a title and a TL;DR.
    #     This is the case most at risk of a false positive here, so it is
    #     covered directly by `tests/test_empty_artifact_guard.py`.
    #   * budget abort — FAILS, and should. Compose never ran (0 in / 0 out,
    #     a `skipped` ledger row), so the artefact is frontmatter plus the one
    #     heading `# (compose aborted: budget cap)` that this function wrote
    #     itself. There is no model-produced content in it at all. Returning
    #     it as a success would index a document whose body is our own
    #     scaffolding while the caller is billed for the extract that produced
    #     it — which is this gate's entire subject. The abort is not thereby
    #     silent: the spend and the gate's verbatim reason travel out on the
    #     exception's partial ledger (B5), which is what
    #     `tests/test_cost_rates.py`'s two budget-gate tests assert.
    #
    # Raised INSIDE `_run_loop` rather than at the boundary so that `run_loop`'s
    # wrapper attaches the ledger accumulated above (B5 channel): the 20K-30K
    # output tokens this document billed travel out WITH the failure. A failure
    # that vanishes the spend is the same class of lie as a success that
    # vanishes the emptiness.
    assert_artifact_nonempty(
        init_md,
        document_id=req.document_id,
        init_md_token_count=init_md_tokens,
        tokens_out=sum(e.tokens_out for e in ledger),
        compose_path=compose_actual_model,
        cost_lower_bound_usd=ledger_priced_subtotal_usd(ledger),
    )

    # The two fields previously updated here (init_md_token_count and
    # cost_to_generate_usd) were removed from DocumentMetadata in the
    # /optimize-artefacts council pass — they're now carried only on
    # GenerateResult.init_md_token_count and GenerationStats.cost_usd, which
    # are populated below at the actual point in time when they're known.

    finished = now_utc()

    # Stage 0: cost and tokens are now SUMS OVER THE LEDGER, not a
    # re-derivation from two remembered usage dicts. Concretely, this is what
    # makes the classify call countable: it is a row like any other.
    #
    # D1: `fresh_cost` is None — not a partial sum — the moment any call in the
    # ledger could not be priced. The partial sum still travels, in a field
    # whose name contains the words "lower bound", so nothing is lost except
    # the ability to quote it as a total by accident.
    fresh_cost = ledger_cost_usd(ledger)
    lower_bound = ledger_priced_subtotal_usd(ledger)
    unpriced = unpriced_entries(ledger)
    unpriced_calls = len(unpriced)
    warnings: list[str] = []
    if unpriced_calls:
        unpriced_ids = sorted({row.rate_id or row.model for row in unpriced})
        unpriced_tokens_in = sum(row.tokens_in for row in unpriced)
        unpriced_tokens_out = sum(row.tokens_out for row in unpriced)
        warnings.append(
            f"cost_usd is NULL, not zero: {unpriced_calls} call(s) "
            f"({', '.join(unpriced_ids)}; {unpriced_tokens_in} in / "
            f"{unpriced_tokens_out} out tokens) have no verified rate, so this "
            f"document has NO total cost. ${lower_bound:.6f} is a LOWER BOUND "
            f"covering only the priced calls. See model_rates.yaml `unpriced:`. "
            "Do not publish this document's cost as a number."
        )
        for row in unpriced:
            warnings.append(
                f"unpriced_call: step={row.step} model={row.rate_id or row.model} "
                f"tokens={row.tokens_in}in/{row.tokens_out}out "
                f"reason={row.unpriced_reason}"
            )
        log.error(
            "Document %s has NO cost total: %d unpriced call(s) %s. Lower bound $%.6f.",
            req.document_id, unpriced_calls, unpriced_ids, lower_bound,
        )
    if "budget_gate_unmeasurable" in metadata.noise_signals:
        warnings.append(
            "budget_gate_unmeasurable: Compose was aborted because the extract "
            "call's spend could not be priced, so the per-task budget could not "
            "be enforced. This artefact is a degraded fallback, not a normal run."
        )

    return GenerateResult(
        document_id=req.document_id,
        metadata=metadata,
        init_md=init_md,
        init_md_token_count=init_md_tokens,
        generation=GenerationStats(
            started_at=started,
            finished_at=finished,
            # D3 fix: include the actual response.model alongside the
            # deployment alias so a silent Azure-side model swap is visible
            # in the scorecard.
            models_used=[
                f"{extract_dep}",
                f"{compose_dep}->{compose_actual_model}",
            ],
            tokens_in=sum(e.tokens_in for e in ledger),
            tokens_out=sum(e.tokens_out for e in ledger),
            cost_usd=fresh_cost,
            # Fresh run: billable equals historical, cache_hit defaults False.
            # The Celery task layer overrides these on cache replay
            # (tasks.py:_cache_lookup path).
            billable_cost_usd=fresh_cost,
            cost_lower_bound_usd=lower_bound,
            cache_hit=False,
            ledger=ledger,
            unpriced_calls=unpriced_calls,
            warnings=warnings,
        ),
    )
