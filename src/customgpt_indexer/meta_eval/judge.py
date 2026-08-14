"""LLM-as-judge for meta-evaluation.

Takes (artifact_text, artifact_path, rubric) → structured per-criterion
score (1-5), evidence quote, reasoning, and concrete fix recommendations.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from customgpt_indexer.agent.azure_client import azure_client
from customgpt_indexer.agent.tools import truncate_to_tokens
from customgpt_indexer.meta_eval.rubrics import Rubric
from customgpt_indexer.settings import settings

log = logging.getLogger(__name__)

JUDGE_DEPLOYMENT = settings.azure_openai_deployment_compose


# USD per 1M tokens (input, output). Both 4o-class and 4.1-class deployment
# names are covered because settings.py defaults to gpt-4o* but .env on this
# project overrides to gpt-4.1*. Reviewer caught a previous version that
# silently fell through to a (1.0, 4.0) fallback for half of the runs.
_AZURE_RATES_PER_M = {
    "gpt-4o-mini":   (0.15,  0.60),
    "gpt-4o":        (2.50, 10.00),
    "gpt-4.1-mini":  (0.40,  1.60),
    "gpt-4.1":       (2.00,  8.00),
    "gpt-4.1-nano":  (0.10,  0.40),
    "gpt-5":         (1.25, 10.00),
    "gpt-5-mini":    (0.25,  2.00),
}


def _estimate_cost_usd(deployment: str, tokens_in: int, tokens_out: int) -> float:
    rates = _AZURE_RATES_PER_M.get(deployment)
    if rates is None:
        log.warning("no cost rate for deployment %r; using conservative fallback", deployment)
        rates = (2.50, 10.00)  # gpt-4o tier (worst case)
    rin, rout = rates
    return (tokens_in * rin + tokens_out * rout) / 1_000_000


class CriterionScore(BaseModel):
    name: str
    score: int = Field(ge=1, le=5)
    weight: float
    evidence: str = Field(default="", description="A short quote or paraphrase from the artifact backing the score.")
    reasoning: str = Field(default="", description="Why this score, not the next-higher one.")
    recommended_fixes: list[str] = Field(default_factory=list, description="Concrete actions to raise the score.")


class ArtifactScorecard(BaseModel):
    artifact_path: str
    artifact_type: str
    artifact_bytes: int
    judged_at: datetime
    judge_model: str
    weighted_score: float = Field(ge=0.0, le=1.0)
    minimum_criterion_score: int = Field(ge=1, le=5)
    passing: bool
    rubric_aggregate_threshold: float
    rubric_minimum_criterion: int
    criteria: list[CriterionScore]
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


def _build_prompt(rubric: Rubric, artifact_path: str, artifact_text: str) -> tuple[str, str]:
    """Return (system, user) prompt strings."""
    criteria_block = "\n".join(
        f"--- {c.name} (weight={c.weight}) ---\n"
        f"  Description: {c.description}\n"
        f"  Score guide:\n"
        + "\n".join(f"    {lvl}: {desc}" for lvl, desc in c.rubric.items())
        for c in rubric.criteria
    )

    system = f"""\
You are a senior staff engineer doing a rigorous artifact review.

Artifact type: **{rubric.artifact_type}**
Description: {rubric.description}

You will score the artifact on each of the criteria below. For EACH
criterion, return:
  - score: 1-5 integer. Pick the HIGHEST score whose description the
           artifact fully satisfies. If the artifact does some of what
           level N describes but is missing pieces, score N-1.
  - evidence: a short quote or paraphrase from the artifact (or "(none
              found)" if absent) — pick the exemplar of why you chose
              this score
  - reasoning: one or two sentences. WHY this score and not score+1.
  - recommended_fixes: 1-4 concrete actions (file:line where possible)
                       that would raise the score by ≥1. Empty list if
                       score == 5.

Be honest. Do not inflate. A 5 is exceptional and rare. A 4 is strong.
A 3 is competent / adequate. A 2 is poor. A 1 is absent or wrong.

Criteria:
{criteria_block}

Return STRICT JSON of the form:
{{
  "criteria": [
    {{
      "name": "<criterion_name>",
      "score": <int>,
      "evidence": "<quote>",
      "reasoning": "<sentence>",
      "recommended_fixes": ["<action 1>", "<action 2>"]
    }},
    ...
  ]
}}

Output ONLY the JSON object. No prose. No markdown fences.
"""

    user = (
        f"=== ARTIFACT: {artifact_path} ===\n"
        f"Length: {len(artifact_text)} chars\n\n"
        f"{artifact_text}"
    )
    return system, user


def _resolve_judge_provider() -> str:
    """Decide which judge provider to use.

    `auto` (default): Anthropic if `ANTHROPIC_API_KEY` is set (cross-model),
    else fall back to Azure compose deployment (circular but functional).
    Explicit `azure` / `anthropic` overrides force a provider.
    """
    pref = (settings.judge_provider or "auto").lower()
    if pref == "anthropic":
        return "anthropic"
    if pref == "azure":
        return "azure"
    # auto
    return "anthropic" if settings.anthropic_api_key else "azure"


async def _judge_via_azure(system: str, user: str) -> tuple[dict, str, int, int]:
    """Returns (parsed_json, model_label, tokens_in, tokens_out)."""
    client = azure_client()
    response = await client.chat.completions.create(
        model=JUDGE_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    raw = response.choices[0].message.content or "{}"
    return (
        json.loads(raw),
        f"azure:{JUDGE_DEPLOYMENT}",
        getattr(response.usage, "prompt_tokens", 0) or 0,
        getattr(response.usage, "completion_tokens", 0) or 0,
    )


async def _judge_via_anthropic(system: str, user: str) -> tuple[dict, str, int, int]:
    """Cross-model judge via Anthropic Claude. Solves circular eval."""
    from customgpt_indexer.agent.anthropic_client import anthropic_client

    client = anthropic_client()
    model = settings.anthropic_judge_model
    response = await client.messages.create(
        model=model,
        max_tokens=4096,
        temperature=0.0,
        system=system + "\n\nReturn STRICT JSON only — no prose, no markdown fences.",
        messages=[{"role": "user", "content": user}],
    )
    # Anthropic returns blocks; first text block is the JSON.
    text = ""
    for block in response.content:
        if getattr(block, "type", None) == "text":
            text = block.text
            break
    if not text:
        raise RuntimeError("Anthropic judge returned no text content")
    # Strip accidental ```json fences if the model added them despite the rule.
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(line for line in text.splitlines() if not line.startswith("```"))
    return (
        json.loads(text),
        f"anthropic:{model}",
        response.usage.input_tokens,
        response.usage.output_tokens,
    )


# USD per 1M tokens for Anthropic models (input, output).
_ANTHROPIC_RATES_PER_M = {
    "claude-sonnet-4-5-20250929":   (3.00, 15.00),
    "claude-opus-4-1-20250805":      (15.00, 75.00),
    "claude-haiku-4-5-20251001":     (1.00,  5.00),
    "claude-3-5-sonnet-20241022":    (3.00, 15.00),
    "claude-3-5-haiku-20241022":     (0.80,  4.00),
}


def _estimate_anthropic_cost_usd(model: str, tin: int, tout: int) -> float:
    rin, rout = _ANTHROPIC_RATES_PER_M.get(model, (3.00, 15.00))
    return (tin * rin + tout * rout) / 1_000_000


async def judge_artifact(
    *,
    artifact_path: str,
    artifact_text: str,
    rubric: Rubric,
    max_tokens_artifact: int = 80_000,
) -> ArtifactScorecard:
    """Run the LLM judge on one artifact.

    Picks judge provider per `_resolve_judge_provider`:
      - Anthropic Claude (cross-model — preferred when key present)
      - Azure compose deployment (fallback — same model as generator)
    """
    system, user = _build_prompt(
        rubric, artifact_path, truncate_to_tokens(artifact_text, max_tokens_artifact),
    )

    provider = _resolve_judge_provider()
    try:
        if provider == "anthropic":
            data, model_label, tokens_in, tokens_out = await _judge_via_anthropic(system, user)
        else:
            data, model_label, tokens_in, tokens_out = await _judge_via_azure(system, user)
    except json.JSONDecodeError as e:
        log.error("Meta-judge returned invalid JSON (provider=%s): %s", provider, e)
        raise

    # Stage 0 lint fix: a `name_to_crit` lookup dict was built here and never
    # read — the loop below iterates `rubric.criteria` directly and indexes
    # `incoming`. Dead code removed; no behaviour change.
    incoming = {c["name"]: c for c in data.get("criteria") or []}

    scored: list[CriterionScore] = []
    for c in rubric.criteria:
        got = incoming.get(c.name)
        if not got:
            log.warning("judge omitted criterion %s for %s — defaulting to 1", c.name, artifact_path)
            scored.append(CriterionScore(
                name=c.name, score=1, weight=c.weight,
                evidence="(criterion not addressed by judge)",
                reasoning="Judge omitted this criterion.",
                recommended_fixes=["Re-run meta-eval for this criterion."],
            ))
            continue
        scored.append(CriterionScore(
            name=c.name,
            score=int(got.get("score", 1)),
            weight=c.weight,
            evidence=str(got.get("evidence", ""))[:1000],
            reasoning=str(got.get("reasoning", ""))[:1000],
            recommended_fixes=[str(r)[:400] for r in (got.get("recommended_fixes") or [])][:6],
        ))

    weighted = round(sum((cs.score / 5.0) * cs.weight for cs in scored), 4)
    min_score = min((cs.score for cs in scored), default=1)
    passing = (
        weighted >= rubric.passing_aggregate
        and min_score >= rubric.minimum_criterion
    )

    if model_label.startswith("anthropic:"):
        cost = round(_estimate_anthropic_cost_usd(
            model_label.split(":", 1)[1], tokens_in, tokens_out
        ), 6)
    else:
        cost = round(_estimate_cost_usd(JUDGE_DEPLOYMENT, tokens_in, tokens_out), 6)

    return ArtifactScorecard(
        artifact_path=artifact_path,
        artifact_type=rubric.artifact_type,
        artifact_bytes=len(artifact_text),
        judged_at=datetime.now(tz=UTC),
        judge_model=model_label,
        weighted_score=weighted,
        minimum_criterion_score=min_score,
        passing=passing,
        rubric_aggregate_threshold=rubric.passing_aggregate,
        rubric_minimum_criterion=rubric.minimum_criterion,
        criteria=scored,
        cost_usd=cost,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )


def render_scorecard_summary(sc: ArtifactScorecard) -> str:
    """One-line + per-criterion table for terminal output."""
    lines = [
        f"=== {sc.artifact_path} [{sc.artifact_type}] ===",
        f"  weighted_score      : {sc.weighted_score:.4f}  (threshold: {sc.rubric_aggregate_threshold})",
        f"  min_criterion_score : {sc.minimum_criterion_score}     (floor: {sc.rubric_minimum_criterion})",
        f"  passing             : {'PASS' if sc.passing else 'FAIL'}",
        f"  judge               : {sc.judge_model}  cost=${sc.cost_usd:.4f}  tokens={sc.tokens_in}/{sc.tokens_out}",
        "",
        f"  {'criterion':32s} {'score':>5s} {'wgt':>4s}  reasoning",
    ]
    for c in sc.criteria:
        marker = " " if c.score >= 3 else "!"
        reason = (c.reasoning or "").replace("\n", " ")[:80]
        lines.append(f"  {marker}{c.name:31s} {c.score:>3}/5 {c.weight:>4.2f}  {reason}")
    return "\n".join(lines)
