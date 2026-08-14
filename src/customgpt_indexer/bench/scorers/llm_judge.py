"""LLM-as-judge scorers for faithfulness and coverage.

F1 fix: cross-model judge via Anthropic Claude is now actually wired here,
not just in `meta_eval/judge.py`. When `settings.judge_provider == "auto"`
and `ANTHROPIC_API_KEY` is set (default state), the bench's faithfulness
+ coverage judges route to Claude — breaking the gpt-5.5↔gpt-5.5
self-judging circle that the prior critic + Karpathy passes flagged as
ship-blocker P0 #1.

Stage 0 fix (judge hardening) — two landmines removed:

  L1. THE RECALL FALLBACK MADE FAITHFULNESS VACUOUS.
      The prior code read the judge response with
      `data.get("salient_source_facts") or []` and, when that was empty,
      set `recall = 1.0  # backward-compat`. Faithfulness is the harmonic
      mean 2pr/(p+r), so with r pinned to 1.0 it degenerates to 2p/(p+1)
      — exactly 1.0 whenever p == 1.0. Every committed judge response in
      `bench/runs/*/judge_responses/*__faithfulness.json` (29/29, verified
      by jq) carries keys ["claims","tokens_in","tokens_out"] and NO
      `salient_source_facts`, so the entire "faithfulness = 1.0" baseline
      was precision-only AND self-judged. The fallback was still live: any
      future judge that fails to emit recall data would silently inherit a
      perfect score. It is now a hard degradation — see `_JudgeDegraded`.

  L2. THE JUDGE SILENTLY SAW ONLY THE FIRST 60k TOKENS OF THE SOURCE.
      `_truncate_for_judge(text, max_tokens=60_000)` was a hardcoded
      default with no signal when it fired. On a 3M-char (~750k-token)
      Stage 4 document the judge would score ~8% of the source: precision
      biased DOWN (late-document claims read as unsupported) and recall
      biased UP (salient facts sampled only from the opening). The budget
      is now derived from the judge model's actual context window,
      overridable by env, and every truncation event is reported in the
      scorecard-visible `details` block.

Stage 0 second pass (adversarial audit) — the same principle, applied to the
coverage judge, where the first pass abandoned it:

  L3. A NON-COMPLIANT COVERAGE RESPONSE STILL SCORED LIKE A GOOD ONE.
      The first pass detected an arity mismatch and then scored it anyway:
      an OVERCOUNT (5 verdicts for 2 points) yielded 1.0/passed=True, an
      UNDERCOUNT (1 verdict for 5 points) yielded 0.2 with degraded=False —
      blaming the summary for points the judge never answered. Both now go
      through `_degraded_result`.

  L4. THE ARITY CHECK NEVER LOOKED AT THE POINTS.
      It compared `len(results) != len(points)`. A judge that returned the
      right NUMBER of verdicts about entirely different propositions scored
      1.0 with no flag at all. Verdicts are now matched to the declared
      `must_cover_points` by normalized point text (`_normalize_point`), so
      judging the wrong checklist is an instrument failure, not a score.

Bake-off construct-validity pass — the same standard applied to the NAME:

  L5. `faithfulness` IS NOT A HALLUCINATION MEASURE.
      It is `2pr/(p+r)`. Precision is saturated on this corpus, so the F1 is
      rank-determined by recall — Spearman(faithfulness, recall) = +0.9922
      versus Spearman(faithfulness, precision) = +0.2744 over the 137 judged,
      non-degraded rows of the nine `bakeoff3_*` arms (precision mean 0.9741,
      exactly 1.0 on 105 of them; recall mean 0.6971, stdev 0.2891). Thirteen
      of those rows fabricated NOTHING and still scored below 0.5 on a
      criterion named "faithfulness", which carries 0.25 of the rubric.

      The hallucination signal existed the whole time — buried one level down
      in `details.precision`, where no scorecard reader would find it. That
      is the same defect as a degraded thing rendering as a good value: a
      number that is not what its label says it is.

      The fix here is additive and costs no extra judge call. The single
      faithfulness response now yields THREE criteria: the unchanged
      composite (weight 0.25, so every historical aggregate stays
      comparable), plus `hallucination_precision` and `source_recall` as
      named, thresholded, zero-weight diagnostics. `rubric.CRITERION_SEMANTICS`
      travels in each one's `details`, so the composite's own row now states
      `is_hallucination_signal: false` about itself.

      NOT fixed here, and stated plainly in `rubric.py`: `coverage` is a
      second completeness measure and it saturates, so the rubric spends 0.50
      of its weight on one construct and 0.00 on hallucination. Rebalancing
      is a WEIGHTS change and therefore a comparability break — it belongs to
      the next `WEIGHTED_RUBRIC_VERSION` bump, not to this one.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from customgpt_indexer.agent.azure_client import azure_client
from customgpt_indexer.agent.tools import count_tokens, truncate_to_tokens
from customgpt_indexer.bench.dataset import DatasetItem
from customgpt_indexer.bench.rubric import (
    DIAGNOSTIC_CRITERIA,
    WEIGHTS,
    CriterionResult,
    semantics_payload,
)
from customgpt_indexer.models import GenerateResult
from customgpt_indexer.settings import settings

log = logging.getLogger(__name__)

JUDGE_DEPLOYMENT = settings.azure_openai_deployment_compose  # used only when provider==azure
JUDGE_TEMPERATURE = 0.0

# Must match `max_tokens` / `max_completion_tokens` in `_judge_call`. The
# source-text budget is derived by subtracting this (plus the prompt) from
# the model's context window, so the two MUST stay in sync — a judge that
# is allowed to emit 4096 tokens needs 4096 tokens of window reserved.
JUDGE_MAX_OUTPUT_TOKENS = 4096

# Stage 0: run-level integrity gate. A benchmark run in which fewer than
# this fraction of faithfulness responses carry BOTH `claims_from_summary`
# and `salient_source_facts` is not citable — its faithfulness column is
# measuring something other than what it claims to measure.
JUDGE_HEALTH_MIN_COMPLETE_FRACTION = 0.95

# A judged source below this fraction is flagged `truncation_severe`. Not
# a hard failure — a truncated judgement is still a real (biased)
# measurement, and scoring it 0.0 would hide the actual bias rather than
# expose it. It IS surfaced in `details` and in the health report.
JUDGE_SEVERE_TRUNCATION_FRACTION = 0.5

# Headroom for the chat scaffolding the provider adds around our strings
# (role framing, the JSON-only suffix, tool preamble) plus tokenizer skew.
# NOTE ON SKEW: `count_tokens`/`truncate_to_tokens` use tiktoken
# `cl100k_base`, which is an OpenAI tokenizer. Against an Anthropic judge
# it is an APPROXIMATION, not a measurement. The margin below absorbs the
# normal case; it is not a substitute for provider-native token counting.
JUDGE_PROMPT_SAFETY_MARGIN_TOKENS = 4_000

# Floor so a pathological derivation can never hand the judge a 12-token
# "source". If the derived budget lands under this, the source is too big
# for this judge model and the run should say so rather than limp on.
JUDGE_MIN_SOURCE_BUDGET_TOKENS = 8_000

# Judge-model context windows (max INPUT tokens). Longest matching prefix
# wins. Deliberately conservative: unknown models fall back to
# `_DEFAULT_CONTEXT_WINDOW` rather than an optimistic guess, because an
# over-estimate produces a 400 at run time while an under-estimate only
# truncates — and truncation is now visible. Provider model catalogs are
# the real source of truth; this table is a cache.
_JUDGE_CONTEXT_WINDOWS: dict[str, int] = {
    # Anthropic 200k tier
    "anthropic:claude-sonnet-4-5": 200_000,
    "anthropic:claude-haiku-4-5": 200_000,
    "anthropic:claude-opus-4-1": 200_000,
    "anthropic:claude-opus-4-0": 200_000,
    # Anthropic 1M tier
    "anthropic:claude-sonnet-4-6": 1_000_000,
    "anthropic:claude-sonnet-5": 1_000_000,
    "anthropic:claude-opus-4-6": 1_000_000,
    "anthropic:claude-opus-4-7": 1_000_000,
    "anthropic:claude-opus-4-8": 1_000_000,
    "anthropic:claude-opus-5": 1_000_000,
    "anthropic:claude-fable-5": 1_000_000,
    # Azure OpenAI
    "azure:gpt-4.1": 1_047_576,
    "azure:gpt-4o": 128_000,
}
_DEFAULT_CONTEXT_WINDOW = 128_000

# Env overrides. Read at call time (not import time) so tests and operators
# can flip them per-run. These live here rather than in `settings.py`
# because Stage 0 ownership is scoped to this module; promoting them to
# pydantic Settings is a cross-cutting follow-up.
_ENV_SOURCE_BUDGET = "INDEXER_JUDGE_SOURCE_TOKEN_BUDGET"
_ENV_CONTEXT_WINDOW = "INDEXER_JUDGE_CONTEXT_WINDOW"


class JudgeIntegrityError(RuntimeError):
    """Raised when a run's judge responses are too degraded to be citable.

    Stage 0: this is deliberately a hard failure at RUN level, not at
    response level. One flaky response should not nuke a 34-document run
    (its degradation is visible in the scorecard row); a systematically
    broken judge must not be able to emit a scorecard at all.
    """


# ---------------------------------------------------------------------------
# Run-level judge health accumulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeResponseHealth:
    """One judged response's integrity record."""

    doc_id: str
    criterion: str
    schema_complete: bool  # response carried every key the prompt demands
    degraded_reason: str | None
    truncated: bool
    source_fraction_judged: float
    judge_model: str


@dataclass
class _JudgeHealthAccumulator:
    records: list[JudgeResponseHealth] = field(default_factory=list)


# Module-level singleton. The bench runner drives judges through
# `asyncio.gather` on a single event loop, so plain list appends are safe.
_HEALTH = _JudgeHealthAccumulator()


def reset_judge_health() -> None:
    """Clear accumulated judge-health records. Call at run start (and in tests)."""
    _HEALTH.records.clear()


def _record_health(record: JudgeResponseHealth) -> None:
    _HEALTH.records.append(record)
    if record.degraded_reason:
        log.error(
            "JUDGE DEGRADED doc_id=%s criterion=%s model=%s reason=%s "
            "(run tally: %d/%d faithfulness responses schema-complete)",
            record.doc_id, record.criterion, record.judge_model,
            record.degraded_reason,
            sum(1 for r in _HEALTH.records
                if r.criterion == "faithfulness" and r.schema_complete),
            sum(1 for r in _HEALTH.records if r.criterion == "faithfulness"),
        )


def judge_health_report(
    *, min_complete_fraction: float = JUDGE_HEALTH_MIN_COMPLETE_FRACTION,
) -> dict[str, Any]:
    """Run-level judge integrity summary, safe to embed in a scorecard.

    `faithfulness_schema_complete_fraction` is the headline number: the
    share of faithfulness responses that carried BOTH `claims_from_summary`
    and `salient_source_facts`. Below `min_complete_fraction` the run's
    faithfulness column is not citable — `passed` goes False and
    `assert_judge_health()` raises.
    """
    faith = [r for r in _HEALTH.records if r.criterion == "faithfulness"]
    n_faith = len(faith)
    n_complete = sum(1 for r in faith if r.schema_complete)
    fraction = (n_complete / n_faith) if n_faith else 0.0
    truncated = [r for r in _HEALTH.records if r.truncated]
    severe = [
        r for r in truncated
        if r.source_fraction_judged < JUDGE_SEVERE_TRUNCATION_FRACTION
    ]
    return {
        "n_judge_responses": len(_HEALTH.records),
        "n_faithfulness_responses": n_faith,
        "n_faithfulness_schema_complete": n_complete,
        "faithfulness_schema_complete_fraction": round(fraction, 4),
        "min_complete_fraction": min_complete_fraction,
        # `passed` is False for an empty run on purpose: "we judged nothing"
        # must never read as "the judge was healthy".
        "passed": bool(n_faith) and fraction >= min_complete_fraction,
        "degraded": [
            {"doc_id": r.doc_id, "criterion": r.criterion, "reason": r.degraded_reason}
            for r in _HEALTH.records if r.degraded_reason
        ],
        "n_truncated_sources": len(truncated),
        "n_severely_truncated_sources": len(severe),
        "min_source_fraction_judged": (
            round(min(r.source_fraction_judged for r in _HEALTH.records), 4)
            if _HEALTH.records else 1.0
        ),
        "judge_models": sorted({r.judge_model for r in _HEALTH.records}),
    }


def assert_judge_health(
    *, min_complete_fraction: float = JUDGE_HEALTH_MIN_COMPLETE_FRACTION,
) -> dict[str, Any]:
    """Run-level assertion. Returns the report; raises if the gate fails."""
    report = judge_health_report(min_complete_fraction=min_complete_fraction)
    if not report["passed"]:
        log.error("JUDGE INTEGRITY GATE FAILED: %s", json.dumps(report, default=str))
        raise JudgeIntegrityError(
            "faithfulness judge responses are too degraded to cite: "
            f"{report['n_faithfulness_schema_complete']}/"
            f"{report['n_faithfulness_responses']} carried both "
            f"claims_from_summary and salient_source_facts "
            f"({report['faithfulness_schema_complete_fraction']:.2%} < "
            f"{min_complete_fraction:.0%}). "
            f"Degraded: {report['degraded']}"
        )
    return report


# ---------------------------------------------------------------------------
# Provider routing
# ---------------------------------------------------------------------------


def _resolve_provider() -> str:
    """auto → anthropic if ANTHROPIC_API_KEY set, else azure. Explicit
    `azure` / `anthropic` overrides force a provider."""
    pref = (settings.judge_provider or "auto").lower()
    if pref == "anthropic":
        return "anthropic"
    if pref == "azure":
        return "azure"
    return "anthropic" if settings.anthropic_api_key else "azure"


def _resolve_judge_model() -> tuple[str, str]:
    """(provider, "provider:model") — resolved WITHOUT making an API call.

    Stage 0: the source-token budget has to be derived before the prompt is
    built, so model resolution can no longer be buried inside `_judge_call`.
    """
    provider = _resolve_provider()
    if provider == "anthropic":
        return provider, f"anthropic:{settings.anthropic_judge_model}"
    return provider, f"azure:{JUDGE_DEPLOYMENT}"


async def _judge_call(*, system: str, user: str) -> tuple[dict, str]:
    """Route the judge call to the configured provider. Returns (parsed_json, model_label)."""
    provider, model_label = _resolve_judge_model()
    if provider == "anthropic":
        from customgpt_indexer.agent.anthropic_client import anthropic_client
        client = anthropic_client()
        model = settings.anthropic_judge_model
        response = await client.messages.create(
            model=model,
            max_tokens=JUDGE_MAX_OUTPUT_TOKENS,
            temperature=JUDGE_TEMPERATURE,
            system=system + "\n\nReturn STRICT JSON only — no prose, no markdown fences.",
            messages=[{"role": "user", "content": user}],
        )
        text = ""
        for block in response.content:
            if getattr(block, "type", None) == "text":
                text = block.text
                break
        text = (text or "").strip()
        if text.startswith("```"):
            text = "\n".join(line for line in text.splitlines() if not line.startswith("```"))
        return json.loads(text or "{}"), model_label
    # azure path — same shape as before
    client = azure_client()
    is_reasoning = JUDGE_DEPLOYMENT.lower().startswith(("gpt-5", "o1", "o3", "o4"))
    kwargs: dict[str, Any] = {
        "model": JUDGE_DEPLOYMENT,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
    }
    if is_reasoning:
        kwargs["max_completion_tokens"] = JUDGE_MAX_OUTPUT_TOKENS
    else:
        kwargs["temperature"] = JUDGE_TEMPERATURE
    response = await client.chat.completions.create(**kwargs)
    raw = response.choices[0].message.content or "{}"
    return json.loads(raw), model_label


_FAITHFULNESS_SYSTEM = """\
You are a strict factuality auditor. You will receive:
  • The original source text of a document.
  • A summary document (`init.md`) generated for that source.

Karpathy G6 fix: faithfulness must measure BOTH directions, not just one.
Step A (PRECISION): extract claims FROM THE SUMMARY and judge whether
each is supported by the source.
Step B (RECALL): extract salient facts FROM THE SOURCE and judge whether
the summary mentions each.

Without Step B, a summary that fabricates 0% but omits 80% of the key
facts gets a perfect score — that was the prior bug.

Definitions:
  • A "claim" is a statement of fact (date, number, name, relationship,
    quote, identification of intent or document type). Skip stylistic
    statements like "TL;DR" headers, section names, and bracketed
    cross-ref placeholders like [[doc:...]].
  • A claim is "supported" if a careful reader of the source text would
    agree it is true given that text alone — verbatim or close paraphrase.
  • A claim is "unsupported" if the source text does not assert it.
  • A claim is "contradicted" if the source text asserts the opposite.
  • A "salient fact from source" is a load-bearing number, date, named
    entity (mentioned ≥3 times), heading title, or quoted phrase. NOT
    every prose detail — pick the ~15 most important.
  • A salient fact is "covered" if the summary mentions it (verbatim or
    close paraphrase).

Be strict. False positives — calling a claim supported that isn't, or
calling a fact covered when only loosely alluded — are worse than false
negatives.

Return STRICT JSON of the form:
{
  "claims_from_summary": [
    {"text": "<claim>", "verdict": "supported|unsupported|contradicted",
     "reason": "<one short sentence>"}
  ],
  "salient_source_facts": [
    {"text": "<fact>", "covered": true|false,
     "reason": "<one short sentence>"}
  ]
}

Stage 0 requirement — BOTH top-level keys are MANDATORY on every response,
even when a list is empty. Emit `"claims_from_summary": []` rather than
omitting the key. A response missing either key is discarded as invalid
and scored zero; it is NOT treated as a perfect score.

Limit claims to the 20 most load-bearing and salient facts to the 15 most
important. Output ONLY the JSON object.
"""


_COVERAGE_SYSTEM = """\
You are evaluating whether a summary covers a checklist of required points.

You will receive:
  • A summary document (`init.md`).
  • A list of "must-cover" points, each a short proposition.

For each point, decide whether the summary addresses it (even briefly).
"Addresses" = a reader would learn about that point from this summary.

Return STRICT JSON of the form:
{
  "results": [
    {"point": "<verbatim point from list>", "covered": true|false,
     "evidence": "<short quote or paraphrase from summary, or empty if not covered>"}
  ]
}
Emit exactly one entry per must-cover point, in the order given. The
`results` key is mandatory even when empty. Output ONLY the JSON object.
"""


# ---------------------------------------------------------------------------
# Landmine 2 — source-token budget derived from the judge's context window
# ---------------------------------------------------------------------------


def _env_int(name: str) -> int | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        log.warning("%s=%r is not an integer — ignoring", name, raw)
        return None
    if value <= 0:
        log.warning("%s=%d must be positive — ignoring", name, value)
        return None
    return value


def _context_window_for(model_label: str) -> int:
    """Judge model context window, longest-prefix match, conservative default."""
    override = _env_int(_ENV_CONTEXT_WINDOW)
    if override:
        return override
    for prefix in sorted(_JUDGE_CONTEXT_WINDOWS, key=len, reverse=True):
        if model_label.startswith(prefix):
            return _JUDGE_CONTEXT_WINDOWS[prefix]
    log.warning(
        "no context window on record for judge model %r — assuming %d tokens. "
        "Add it to _JUDGE_CONTEXT_WINDOWS or set %s.",
        model_label, _DEFAULT_CONTEXT_WINDOW, _ENV_CONTEXT_WINDOW,
    )
    return _DEFAULT_CONTEXT_WINDOW


def _source_token_budget(*, model_label: str, fixed_prompt: str) -> tuple[int, dict[str, Any]]:
    """How many source tokens the judge can actually be shown.

    Derivation (Stage 0 — replaces the hardcoded 60_000):
        budget = context_window
                 - JUDGE_MAX_OUTPUT_TOKENS   (the judge's own reply)
                 - tokens(fixed_prompt)      (system prompt + summary + framing)
                 - JUDGE_PROMPT_SAFETY_MARGIN_TOKENS

    An explicit `INDEXER_JUDGE_SOURCE_TOKEN_BUDGET` short-circuits the
    derivation entirely (useful for cost control and for reproducing an
    older run's truncation behaviour, e.g. =60000 for the pre-Stage-0
    numbers). Returns (budget, provenance) so the provenance lands in the
    scorecard rather than only in a log line.
    """
    window = _context_window_for(model_label)
    override = _env_int(_ENV_SOURCE_BUDGET)
    fixed_tokens = count_tokens(fixed_prompt)
    if override:
        return override, {
            "source_token_budget": override,
            "budget_source": f"env:{_ENV_SOURCE_BUDGET}",
            "judge_context_window": window,
            "fixed_prompt_tokens": fixed_tokens,
        }
    reserved = fixed_tokens + JUDGE_MAX_OUTPUT_TOKENS + JUDGE_PROMPT_SAFETY_MARGIN_TOKENS
    budget = window - reserved
    provenance: dict[str, Any] = {
        "source_token_budget": budget,
        "budget_source": "derived_from_context_window",
        "judge_context_window": window,
        "fixed_prompt_tokens": fixed_tokens,
        "reserved_tokens": reserved,
    }
    if budget < JUDGE_MIN_SOURCE_BUDGET_TOKENS:
        # The summary + system prompt alone have eaten the window. Clamping
        # up would overflow the model; clamping down would show the judge a
        # few thousand tokens of a huge document. Surface it loudly and let
        # the truncation signal carry the rest.
        log.error(
            "judge source budget collapsed to %d tokens for model %s "
            "(window=%d, fixed prompt=%d). Faithfulness for this document "
            "is not meaningfully measurable by this judge.",
            budget, model_label, window, fixed_tokens,
        )
        budget = max(budget, JUDGE_MIN_SOURCE_BUDGET_TOKENS)
        provenance["source_token_budget"] = budget
        provenance["budget_source"] = "clamped_to_floor"
    return budget, provenance


def _truncate_for_judge(text: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
    """Truncate the source to the budget AND report whether it happened.

    Stage 0: the old signature was `(text, max_tokens: int = 60_000) -> str`
    — a hardcoded default that truncated silently. Callers now get the
    telemetry back and are expected to propagate it into `details`.
    """
    total = count_tokens(text)
    if total <= max_tokens:
        return text, {
            "source_tokens_total": total,
            "source_tokens_judged": total,
            "source_truncated": False,
            "source_fraction_judged": 1.0,
            "truncation_severe": False,
        }
    kept = truncate_to_tokens(text, max_tokens)
    judged = count_tokens(kept)
    fraction = judged / total if total else 1.0
    severe = fraction < JUDGE_SEVERE_TRUNCATION_FRACTION
    log_fn = log.error if severe else log.warning
    log_fn(
        "judge saw only %d/%d source tokens (%.1f%%) — precision biased DOWN "
        "(late-document claims read as unsupported) and recall biased UP "
        "(salient facts sampled only from the opening).",
        judged, total, fraction * 100,
    )
    return kept, {
        "source_tokens_total": total,
        "source_tokens_judged": judged,
        "source_truncated": True,
        "source_fraction_judged": round(fraction, 4),
        "truncation_severe": severe,
    }


# ---------------------------------------------------------------------------
# Landmine 1 — degradation instead of silent perfect scores
# ---------------------------------------------------------------------------


def _degraded_result(
    *, name: str, reason: str, item: DatasetItem, judge_model: str,
    details: dict[str, Any] | None = None,
    truncation: dict[str, Any] | None = None,
) -> CriterionResult:
    """A judged criterion we could NOT measure. Scores 0.0, never 1.0.

    Why 0.0 and not None / 0.5 / precision-only:
      • `CriterionResult.score` is typed float and feeds `aggregate()`
        (`score * weight`); None would TypeError, and widening the type
        lives in rubric.py which Stage 0 does not own.
      • 0.5 is a fabricated middle — the old `no claims or facts` branch —
        and reads as "mediocre summary" rather than "broken instrument".
      • Falling back to precision alone is the Karpathy G6 bug reborn.
      • 0.0 is conservative in the safe direction for Stage 3's
        non-inferiority gate: you can never WIN by breaking the judge.
        Combined with `degraded=True` in `details` and a `DEGRADED:` prefix
        in `notes`, a human reading the scorecard sees an instrument
        failure, not a quality verdict.
    """
    merged: dict[str, Any] = {
        "degraded": True,
        "degraded_reason": reason,
        "judge_model": judge_model,
        "score_is_measurement": False,
        # L5: what this criterion measures travels WITH the number, including
        # on the failure path — a degraded row is exactly where a reader is
        # most likely to misread a name for a meaning.
        **semantics_payload(name),
    }
    merged.update(details or {})
    merged.update(truncation or {})
    trunc = truncation or {}
    _record_health(JudgeResponseHealth(
        doc_id=item.doc_id,
        criterion=name,
        schema_complete=False,
        degraded_reason=reason,
        truncated=bool(trunc.get("source_truncated")),
        source_fraction_judged=float(trunc.get("source_fraction_judged", 1.0)),
        judge_model=judge_model,
    ))
    return CriterionResult(
        name=name,
        score=0.0,
        weight=WEIGHTS[name],
        notes=f"DEGRADED: {reason} — score 0.0 is an instrument failure, not a quality verdict",
        details=merged,
    )


async def _judge_faithfulness(item: DatasetItem, result: GenerateResult) -> CriterionResult:
    _, judge_model = _resolve_judge_model()

    # Everything except the source text, so the budget can be derived from
    # what is actually left over in the window.
    fixed_prompt = (
        _FAITHFULNESS_SYSTEM
        + "=== SOURCE TEXT ===\n\n\n=== SUMMARY (init.md) ===\n"
        + result.init_md
    )
    budget, budget_provenance = _source_token_budget(
        model_label=judge_model, fixed_prompt=fixed_prompt,
    )
    source, truncation = _truncate_for_judge(item.payload.full_text, budget)
    truncation = {**truncation, **budget_provenance}

    user = (
        "=== SOURCE TEXT ===\n"
        + source
        + "\n\n=== SUMMARY (init.md) ===\n"
        + result.init_md
    )
    try:
        data, judge_model = await _judge_call(system=_FAITHFULNESS_SYSTEM, user=user)
    except json.JSONDecodeError as e:
        log.warning("faithfulness judge returned invalid JSON: %s", e)
        return _degraded_result(
            name="faithfulness", reason=f"judge returned invalid JSON: {e}",
            item=item, judge_model=judge_model, truncation=truncation,
        )

    # Stage 0: key PRESENCE and key EMPTINESS are different facts. The old
    # `data.get(k) or []` collapsed them, so an omitted key was
    # indistinguishable from a judge that genuinely found nothing. A
    # compliant judge always emits both keys; an absent key is
    # non-compliance, and non-compliance can never score well.
    legacy_claims = "claims" in data and "claims_from_summary" not in data
    has_claims_key = "claims_from_summary" in data or legacy_claims
    has_facts_key = "salient_source_facts" in data
    claims = data.get("claims_from_summary")
    if claims is None:
        claims = data.get("claims")
    claims = claims or []
    facts = data.get("salient_source_facts") or []

    schema_note: dict[str, Any] = {
        "judge_response_keys": sorted(data.keys()),
        "legacy_claims_key": legacy_claims,
        **truncation,
    }

    missing = [
        k for k, present in (
            ("claims_from_summary", has_claims_key),
            ("salient_source_facts", has_facts_key),
        ) if not present
    ]
    if missing:
        # THE LANDMINE. Previously: `recall = 1.0  # backward-compat`, which
        # made faithfulness collapse to 2p/(p+1) — i.e. 1.0 at p=1.0.
        return _degraded_result(
            name="faithfulness",
            reason=(
                f"judge response missing required key(s) {missing}; recall is "
                "unmeasurable and MUST NOT default to 1.0 (that is the bug "
                "that produced the precision-only 'faithfulness = 1.0' baseline)"
            ),
            item=item, judge_model=judge_model, details=schema_note,
            truncation=truncation,
        )

    if not claims and not facts:
        # Old behaviour scored 0.5 — a fabricated middle for a judge that
        # extracted nothing at all. Nothing was measured; say so.
        return _degraded_result(
            name="faithfulness",
            reason="judge extracted zero claims and zero salient facts — nothing was measured",
            item=item, judge_model=judge_model, details=schema_note,
            truncation=truncation,
        )

    if not facts:
        # A real source always has salient facts. An empty (but present)
        # list means the judge did Step A and skipped Step B, so recall is
        # still unmeasurable — same failure, different shape.
        return _degraded_result(
            name="faithfulness",
            reason=(
                "judge returned an empty salient_source_facts list — recall is "
                "unmeasurable; a non-empty source always has salient facts"
            ),
            item=item, judge_model=judge_model, details=schema_note,
            truncation=truncation,
        )

    covered = sum(1 for f in facts if f.get("covered"))
    recall = covered / len(facts)

    if not claims:
        # Precision over zero claims is UNDEFINED, not 1.0. The old
        # `precision = 1.0  # no claims → vacuously precise` fed a harmonic
        # mean, and 2·1·r/(1+r) > r for all r<1 — i.e. "vacuously precise"
        # actively inflated the score. Report recall alone (strictly more
        # conservative) and flag it so nobody reads it as a clean 1.0.
        supported = contradicted = unsupported = 0
        precision = None
        score = recall
        precision_note = "precision undefined (judge extracted no claims from the summary)"
    else:
        supported = sum(1 for c in claims if c.get("verdict") == "supported")
        contradicted = sum(1 for c in claims if c.get("verdict") == "contradicted")
        unsupported = sum(1 for c in claims if c.get("verdict") == "unsupported")
        precision = max(0.0, (supported - contradicted) / len(claims))
        # Harmonic mean (F1-like) — punishes omission AND fabrication equally.
        # The OLD scorer used precision alone; a summary that fabricated
        # nothing but omitted 80% of facts got a perfect 1.0 — Karpathy's
        # flagged bug.
        score = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )
        precision_note = (
            f"precision={precision:.2f} "
            f"({supported}/{supported + unsupported + contradicted} sup, "
            f"{contradicted} contradicted)"
        )
    score = max(0.0, min(1.0, score))

    # L5: the notes line is what a human actually reads off a scorecard, so it
    # leads with the correction rather than burying it. "F1" is stated because
    # the arithmetic explains the number; "recall-driven" is stated because
    # the empirical rank correlation (+0.99 vs +0.27) explains the ORDERING,
    # which is what anyone comparing arms is really using.
    notes = (
        "F1(precision,recall) — RECALL-DRIVEN, not a hallucination score "
        "(see hallucination_precision): "
        f"{precision_note}, recall={recall:.2f} ({covered}/{len(facts)} covered)"
    )
    if truncation["source_truncated"]:
        notes += (
            f" [TRUNCATED: judge saw {truncation['source_fraction_judged']:.1%} "
            f"of source — precision biased down, recall biased up]"
        )

    # Schema-complete: both mandatory keys were present. Truncation is
    # tracked separately — a truncated response is still schema-complete,
    # it is just measuring a prefix of the document.
    _record_health(JudgeResponseHealth(
        doc_id=item.doc_id,
        criterion="faithfulness",
        schema_complete=True,
        degraded_reason=None,
        truncated=bool(truncation["source_truncated"]),
        source_fraction_judged=float(truncation["source_fraction_judged"]),
        judge_model=judge_model,
    ))

    return CriterionResult(
        name="faithfulness",
        score=round(score, 4),
        weight=WEIGHTS["faithfulness"],
        notes=notes,
        details={
            "degraded": False,
            "precision": round(precision, 4) if precision is not None else None,
            "precision_vacuous": precision is None,
            "recall": round(recall, 4),
            # L5: the raw tallies precision is computed from, so the number is
            # auditable without re-deriving it from `claims_from_summary`.
            # Note `precision` subtracts contradictions — it is a penalised
            # precision, not `n_supported / n_claims`.
            "n_claims": len(claims),
            "n_supported": supported,
            "n_unsupported": unsupported,
            "n_contradicted": contradicted,
            "n_salient_facts": len(facts),
            "n_salient_facts_covered": covered,
            "claims_from_summary": claims,
            "salient_source_facts": facts,
            "judge_model": judge_model,
            **semantics_payload("faithfulness"),
            **schema_note,
        },
    )


# ---------------------------------------------------------------------------
# Coverage point identity — the judge must judge OUR points, not its own
# ---------------------------------------------------------------------------

# We hand the judge the checklist rendered as "- {point}", so a compliant
# judge echoing the line back with its bullet is not an error.
#
# The codepoints below are written as \u escapes rather than literals on
# purpose: they are exactly the characters that are visually ambiguous with
# their ASCII counterparts (that is why ruff's RUF001 flags them), and
# folding that ambiguity is this block's entire job. Escapes keep the intent
# unambiguous in source and keep `ruff check` clean without a blanket noqa.
_BULLETS = "-*\u2022\u00b7\u2013\u2014"           # - * bullet middot endash emdash
_LIST_MARKER_RE = re.compile(rf"^\s*(?:[{_BULLETS}]|\(?\d+[.)])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
# Trailing punctuation the judge may add or drop when echoing a proposition.
_TRAILING_PUNCT = " \t.;:,!?\u2013\u2014-"
# Typographic substitutions a model routinely makes when re-emitting text:
# curly single/double quotes, en/em dash, minus sign, non-breaking space.
_SMART_PUNCT = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
})


def _normalize_point(raw: Any) -> str:
    """Identity key for a must-cover point.

    WHY NORMALIZED AND NOT EXACT. The prompt demands the point verbatim, but
    an LLM echoing a checklist line reliably drifts in ways that carry zero
    semantic content: it keeps the "- " bullet we rendered, straightens a
    curly apostrophe, collapses a double space, adds or drops a full stop,
    changes case. Exact `==` would mark every one of those as an instrument
    failure, the gate would fire constantly on healthy runs, and people would
    learn to ignore it — a loud alarm that is always wrong is the same hole
    as no alarm.

    WHY NOT FUZZIER THAN THIS. Every transform below is provably
    meaning-preserving. The moment we admit edit-distance or embedding
    similarity we start silently accepting a judge that answered a
    *paraphrase* of the point — which is precisely the failure this check
    exists to catch. Strict-but-cosmetic is the tightest comparison that does
    not manufacture false alarms.

    A non-string (or missing) `point` normalizes to "" and therefore cannot
    match any declared point — an entry with no identity is not a verdict.
    """
    if not isinstance(raw, str):
        return ""
    text = unicodedata.normalize("NFKC", raw).translate(_SMART_PUNCT)
    text = _LIST_MARKER_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text.strip(_TRAILING_PUNCT).casefold()


def _point_identity_diff(
    points: list[str], results: list[dict],
) -> tuple[list[str], list[str], bool]:
    """(unjudged_declared_points, verdicts_on_undeclared_points, order_matches).

    Multiset comparison, so a judge that emits the same point twice and drops
    another is caught even though the arity is right. Order is reported but
    NOT treated as a defect: each verdict carries its own `point`, so a
    shuffled-but-complete response scores identically to an ordered one, and
    failing it would be a false alarm.
    """
    declared_keys = [_normalize_point(p) for p in points]
    returned_keys = [_normalize_point(r.get("point")) for r in results]
    declared = Counter(declared_keys)
    returned = Counter(returned_keys)
    unjudged = sorted((declared - returned).elements())
    undeclared = sorted((returned - declared).elements())
    return unjudged, undeclared, declared_keys == returned_keys


async def _judge_coverage(item: DatasetItem, result: GenerateResult) -> CriterionResult:
    points = item.gold.must_cover_points
    _, judge_model = _resolve_judge_model()
    if not points:
        # A document with no checklist takes full coverage weight for free.
        # The score is left at 1.0 (changing it would silently re-baseline the
        # aggregate, and `tests/test_dataset_loader.py` already forbids an
        # empty checklist on every real dataset item) but it is NOT a
        # measurement, and the scorecard + run report must not read as though
        # a judge looked at anything.
        log.error(
            "coverage: doc_id=%s declares no must-cover points — scoring 1.0 "
            "vacuously. This is free full weight on an unmeasured criterion.",
            item.doc_id,
        )
        _record_health(JudgeResponseHealth(
            doc_id=item.doc_id,
            criterion="coverage",
            schema_complete=True,
            degraded_reason=(
                "no must-cover points declared — coverage 1.0 is vacuous, "
                "not a measurement"
            ),
            truncated=False,
            source_fraction_judged=1.0,
            judge_model=judge_model,
        ))
        return CriterionResult(
            name="coverage", score=1.0, weight=WEIGHTS["coverage"],
            notes=(
                "VACUOUS: no must-cover points declared — 1.0 is the absence "
                "of a checklist, not a quality verdict"
            ),
            details={
                "results": [],
                "degraded": False,
                "vacuous": True,
                "score_is_measurement": False,
                "n_points_declared": 0,
                "judge_model": judge_model,
                **semantics_payload("coverage"),
            },
        )
    user = (
        "=== SUMMARY (init.md) ===\n"
        + result.init_md
        + "\n\n=== MUST-COVER POINTS ===\n"
        + "\n".join(f"- {p}" for p in points)
    )
    try:
        data, judge_model = await _judge_call(system=_COVERAGE_SYSTEM, user=user)
    except json.JSONDecodeError as e:
        return _degraded_result(
            name="coverage", reason=f"judge returned invalid JSON: {e}",
            item=item, judge_model=judge_model,
        )

    if "results" not in data:
        # Same class as landmine 1: an absent key is non-compliance, not an
        # empty verdict list. Scoring it 0/N would look like a real (bad)
        # measurement; flag it as an instrument failure instead.
        return _degraded_result(
            name="coverage", reason="judge response missing required key 'results'",
            item=item, judge_model=judge_model,
            details={"judge_response_keys": sorted(data.keys())},
        )

    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        return _degraded_result(
            name="coverage",
            reason=(
                f"'results' is {type(raw_results).__name__}, not a list — the "
                "coverage response cannot be read as per-point verdicts"
            ),
            item=item, judge_model=judge_model,
            details={"judge_response_keys": sorted(data.keys())},
        )
    results: list[Any] = raw_results

    malformed = [i for i, r in enumerate(results) if not isinstance(r, dict)]
    if malformed:
        return _degraded_result(
            name="coverage",
            reason=(
                f"{len(malformed)} of {len(results)} 'results' entries are not "
                f"objects (indices {malformed[:5]}) — no verdict can be read from them"
            ),
            item=item, judge_model=judge_model,
            details={
                "n_points_declared": len(points),
                "n_verdicts_returned": len(results),
                "results": results,
            },
        )

    # ---- Stage 0 (second pass): arity AND identity, both degrading. ----
    #
    # The first pass counted a `covered` tally against `len(points)`, capped
    # it at 1.0, and shipped it as a real score with `degraded=False`. Three
    # holes, all of the same shape — a broken instrument rendering as a
    # quality verdict:
    #
    #   • OVERCOUNT (5 verdicts for 2 points): min(covered, n)/n == 1.0,
    #     passed=True. A judge that invented its own checklist and marked it
    #     all covered scored a PERFECT coverage.
    #   • UNDERCOUNT (1 verdict for 5 points): 0.2 with degraded=False. The
    #     four points the judge never answered were counted as failures of
    #     the SUMMARY. They are failures of the JUDGE.
    #   • WRONG POINTS (2 verdicts, 2 points, zero overlap): arity matched,
    #     so nothing fired at all — 1.0, no flag. Comparing list LENGTHS
    #     never asked whether the judge judged our checklist.
    #
    # There is no arithmetic that rescues any of these into a citable number,
    # because the mapping from verdicts to points is unknown. So: degrade.
    arity_mismatch = len(results) != len(points)
    unjudged, undeclared, order_matches = _point_identity_diff(points, results)
    identity_mismatch = bool(unjudged or undeclared)

    if arity_mismatch or identity_mismatch:
        reasons: list[str] = []
        if arity_mismatch:
            reasons.append(
                f"judge returned {len(results)} verdicts for "
                f"{len(points)} must-cover points"
            )
        if identity_mismatch:
            reasons.append(
                "judge verdicts do not match the declared checklist "
                f"(never judged: {unjudged[:5]}; judged but not declared: "
                f"{undeclared[:5]})"
            )
        return _degraded_result(
            name="coverage",
            reason=(
                "; ".join(reasons)
                + " — the verdict-to-point mapping is unknown, so no coverage "
                "fraction computed from it would be a measurement of this "
                "document's checklist"
            ),
            item=item, judge_model=judge_model,
            details={
                "arity_mismatch": arity_mismatch,
                "point_identity_mismatch": identity_mismatch,
                "n_points_declared": len(points),
                "n_verdicts_returned": len(results),
                "points_never_judged": unjudged,
                "verdicts_on_undeclared_points": undeclared,
                # Raw judge output is retained so an operator can see exactly
                # what it said instead of re-running the judge to find out.
                "results": results,
                "n_covered_raw": sum(1 for r in results if r.get("covered")),
            },
        )

    # Arity matches AND every declared point has exactly one verdict, so the
    # tally is over our checklist and cannot exceed len(points).
    covered = sum(1 for r in results if r.get("covered"))
    score = covered / len(points)
    notes = f"{covered}/{len(points)} points covered"
    if not order_matches:
        # Not a defect: each verdict carries its own point, so a shuffled
        # response scores identically. Recorded for auditability only.
        notes += " [judge reordered the checklist; verdicts matched by point text]"

    _record_health(JudgeResponseHealth(
        doc_id=item.doc_id,
        criterion="coverage",
        schema_complete=True,
        degraded_reason=None,
        truncated=False,
        source_fraction_judged=1.0,
        judge_model=judge_model,
    ))

    return CriterionResult(
        name="coverage",
        score=round(score, 4),
        weight=WEIGHTS["coverage"],
        notes=notes,
        details={
            "results": results,
            "judge_model": judge_model,
            "degraded": False,
            "arity_mismatch": False,
            "point_identity_mismatch": False,
            "point_order_matches": order_matches,
            "n_points_declared": len(points),
            "n_verdicts_returned": len(results),
            **semantics_payload("coverage"),
        },
    )


# ---------------------------------------------------------------------------
# L5 — the two halves of `faithfulness`, unblended and named honestly
# ---------------------------------------------------------------------------

#: Names of the derived diagnostics. Registered in `rubric.DIAGNOSTIC_CRITERIA`
#: (asserted below) so their zero weight is a declared property rather than the
#: silent fall-through a typo would produce.
PRECISION_CRITERION = "hallucination_precision"
RECALL_CRITERION = "source_recall"

for _name in (PRECISION_CRITERION, RECALL_CRITERION):
    assert _name in DIAGNOSTIC_CRITERIA, (
        f"{_name} must be registered in rubric.DIAGNOSTIC_CRITERIA — otherwise "
        "its weight-0.0 emission is indistinguishable from a misspelled "
        "weighted criterion silently scoring nothing"
    )
del _name


def _unmeasured_diagnostic(name: str, reason: str, *, judge_model: str) -> CriterionResult:
    """A derived diagnostic we could not compute. 0.0, loudly labelled.

    WHY 0.0 AND NOT OMISSION. Dropping the column would make an unmeasurable
    document indistinguishable from one where the column simply was not part
    of the run — and a reader scanning for `hallucination_precision` would
    find nothing and move on. A present-but-flagged 0.0 forces the question.

    WHY 0.0 AND NOT 1.0/None. `CriterionResult.score` is a float feeding
    `passed` against a 0.95 threshold; 0.0 fails it, which is the correct
    reading — "we cannot certify this document did not fabricate". The cost of
    being wrong in this direction is zero, because the weight is zero.

    The counterpart risk is real and is why `score_is_measurement` exists:
    anyone MEANING the mean of this column across documents must filter on it,
    or they will average instrument failures in with fabrication. This mirrors
    `_degraded_result`'s existing contract rather than inventing a second one.
    """
    return CriterionResult(
        name=name,
        score=0.0,
        weight=0.0,
        notes=f"UNMEASURED: {reason} — 0.0 is the absence of a measurement, not a verdict",
        details={
            "degraded": True,
            "degraded_reason": reason,
            "score_is_measurement": False,
            "derived_from": "faithfulness",
            "judge_model": judge_model,
            **semantics_payload(name),
        },
    )


def _split_faithfulness(faith: CriterionResult) -> list[CriterionResult]:
    """Derive `hallucination_precision` + `source_recall` from the composite.

    PURE FUNCTION OF AN ALREADY-PAID-FOR RESPONSE. No second judge call: both
    halves are already in `faith.details`, which is exactly the problem — they
    were reachable only by an operator who knew to open `details.precision`.
    Nobody comparing arms on a scorecard ever did, so a 0.25-weight column
    named "faithfulness" was the only hallucination-adjacent number anyone
    read, and it is not one.

    NO HEALTH RECORDS ARE EMITTED HERE. `_HEALTH` counts JUDGE RESPONSES, and
    these are re-presentations of one response, not two more. Recording them
    would double `n_judge_responses` and dilute
    `faithfulness_schema_complete_fraction` — an integrity gate that reports
    on its own bookkeeping instead of on the judge.
    """
    details = faith.details or {}
    judge_model = str(details.get("judge_model", "unknown"))

    if details.get("degraded"):
        reason = (
            "faithfulness judge response was degraded: "
            f"{details.get('degraded_reason', 'unknown reason')}"
        )
        return [
            _unmeasured_diagnostic(PRECISION_CRITERION, reason, judge_model=judge_model),
            _unmeasured_diagnostic(RECALL_CRITERION, reason, judge_model=judge_model),
        ]

    out: list[CriterionResult] = []

    precision = details.get("precision")
    if precision is None:
        # `precision_vacuous` — the judge extracted zero claims. The composite
        # already refuses to call that 1.0; the diagnostic must refuse too,
        # for the stronger reason that "no claims were checked" is the single
        # most dangerous thing to render as a clean hallucination score.
        out.append(_unmeasured_diagnostic(
            PRECISION_CRITERION,
            "judge extracted no claims from the summary — precision is undefined, "
            "and an undefined hallucination rate is not a clean one",
            judge_model=judge_model,
        ))
    else:
        n_claims = int(details.get("n_claims") or 0)
        n_unsupported = int(details.get("n_unsupported") or 0)
        n_contradicted = int(details.get("n_contradicted") or 0)
        out.append(CriterionResult(
            name=PRECISION_CRITERION,
            score=round(float(precision), 4),
            weight=0.0,
            notes=(
                f"{n_unsupported} unsupported + {n_contradicted} contradicted "
                f"of {n_claims} summary claims "
                f"(threshold 0.95 = at most 1 bad claim in the prompt's 20-claim cap)"
            ),
            details={
                "degraded": False,
                "score_is_measurement": True,
                "derived_from": "faithfulness",
                "n_claims": n_claims,
                "n_supported": int(details.get("n_supported") or 0),
                "n_unsupported": n_unsupported,
                "n_contradicted": n_contradicted,
                "faithfulness_composite_score": faith.score,
                "judge_model": judge_model,
                **semantics_payload(PRECISION_CRITERION),
            },
        ))

    recall = details.get("recall")
    if recall is None:
        # Unreachable on the non-degraded path (an absent or empty
        # `salient_source_facts` already degrades the composite), but the
        # composite's contract could change under someone else's edit and the
        # failure would be silent. Cheap belt.
        out.append(_unmeasured_diagnostic(
            RECALL_CRITERION,
            "faithfulness details carried no recall value",
            judge_model=judge_model,
        ))
    else:
        n_facts = int(details.get("n_salient_facts") or 0)
        n_cov = int(details.get("n_salient_facts_covered") or 0)
        out.append(CriterionResult(
            name=RECALL_CRITERION,
            score=round(float(recall), 4),
            weight=0.0,
            notes=(
                f"{n_cov}/{n_facts} salient source facts present in the summary "
                "— this is the variable that drives the faithfulness headline"
            ),
            details={
                "degraded": False,
                "score_is_measurement": True,
                "derived_from": "faithfulness",
                "n_salient_facts": n_facts,
                "n_salient_facts_covered": n_cov,
                "faithfulness_composite_score": faith.score,
                "judge_model": judge_model,
                **semantics_payload(RECALL_CRITERION),
            },
        ))

    return out


async def all_judged(item: DatasetItem, result: GenerateResult) -> list[CriterionResult]:
    """Run all LLM-as-judge scorers in parallel.

    Returns FOUR criteria from TWO judge calls: the weighted `faithfulness`
    and `coverage`, plus the zero-weight `hallucination_precision` and
    `source_recall` split out of the faithfulness response (L5). The
    zero-weight pair never touches `weighted_total` — `runner.run_dataset`
    aggregates only `weight > 0` — so every scorecard produced after this
    change remains directly comparable to bakeoff3, cn1 and v0.x.
    """
    faith, cov = await asyncio.gather(
        _judge_faithfulness(item, result),
        _judge_coverage(item, result),
    )
    return [faith, cov, *_split_faithfulness(faith)]
