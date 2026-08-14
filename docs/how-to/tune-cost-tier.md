# How to tune the cost tier

*How-to — picks the right `cost_tier` for a document so you don't pay for `gpt-5.5` on a one-line FAQ or get a `gpt-5-nano` summary of your annual report.*

`GenerateRequest.cost_tier` is the single knob that swaps which Azure deployment runs each step. The mapping lives in `src/customgpt_indexer/agent/loop.py:COST_TIER_MODELS`.

## The mapping

```
COST_TIER_MODELS:
  low:       (gpt-5-nano,   gpt-5-nano)
  medium:    (gpt-4.1-mini, gpt-5-nano)
  high:      (gpt-4.1-mini, gpt-5.4)
  xhigh:     (gpt-4.1-mini, gpt-5.5)       ← default per .env
  ultrahigh: (gpt-5.5,      gpt-5.5)
```

The first element runs **Extract** (structured-output JSON; runs on every document). The second runs **Compose** (`init.md` prose; runs unless the `PER_TASK_BUDGET_USD` interlock skips it).

> **Note:** `_resolve_deployments` falls back to the `.env` defaults for an unknown tier (and logs a warning) — never raises. If you spell `--cost-tier xhighest`, you silently get the default.

## Pick a tier

| Tier | Use when | Approx $/doc | Approx p50 latency |
|---|---|---|---|
| `low` | Smoke tests; one-line FAQs; short, generic content. | ~$0.005 | 4–8 s |
| `medium` | Bulk ingest of low-stakes docs (blog posts, marketing pages). | ~$0.01 | 6–10 s |
| `high` | Default-ish quality for typical RAG (most knowledge-base docs). | ~$0.02 | 10–18 s |
| `xhigh` | Default. Customer-facing canonical docs; contracts; reports; multi-page transcripts. | ~$0.03 | 12–25 s |
| `ultrahigh` | Legal opinion, M&A diligence, scientific paper — anywhere a Compose hallucination is unacceptable. | ~$0.05–$0.10 | 18–40 s |

Numbers are rough — measure them with `bench show` after a `--trials 3+` run on documents that look like yours. The exact $/doc varies with body length (tokens drive cost linearly).

## Set it per request

```bash
jq '.cost_tier = "ultrahigh"' data/extracted/big-report.json > /tmp/payload.json

curl -s -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-localhost-test-key" \
  -d @/tmp/payload.json
```

Or in Python:

```python
from customgpt_indexer.models import GenerateRequest, CostTier
req = GenerateRequest(..., cost_tier=CostTier.ultrahigh)
```

## Set the server default

`.env`:

```
DEFAULT_COST_TIER=xhigh
```

Used when the request omits `cost_tier`. The default in code is `xhigh` (per `settings.py`). The legacy fallback inside `_resolve_deployments` if both the request and `DEFAULT_COST_TIER` are absent is also `xhigh`.

## Idempotency interaction

The cache key in `tasks._idempotency_key` includes the resolved `extract_dep`, `compose_dep`, AND the requested `cost_tier`. A `low`-tier result will not be served back to a later `ultrahigh` request for the same `(file_sha256, schema_version, pipeline_version)` — F2 fix. Re-issuing the same tier is free; upgrading the tier costs again.

## Budget interlock

`PER_TASK_BUDGET_USD` (default `0.50`) caps per-document spend. If Extract burns more than 60% of the budget, `run_loop` aborts Compose, marks `quality_tier: low`, adds `noise_signals: ["budget_aborted"]`, and emits a frontmatter-only `init.md`. This protects against runaway docs (10 MB of OCR sludge) on `ultrahigh` more than it does on `low`.

If you regularly see `budget_aborted` on `ultrahigh`, raise `PER_TASK_BUDGET_USD` rather than dropping tiers — the `low`-tier output of a 10 MB doc isn't useful either.

## What changes between tiers

| | `low` | `medium` | `high` | `xhigh` | `ultrahigh` |
|---|---|---|---|---|---|
| Extract is a reasoning model | yes | no | no | no | yes |
| Compose is a reasoning model | yes | yes | yes | yes | yes |
| `temperature=0` on Extract | no (locked 1.0) | yes | yes | yes | no (locked 1.0) |
| Schema-violation rate (qualitative) | higher | low | low | low | lowest |
| Prose quality on Compose (qualitative) | adequate | adequate | strong | strongest | strongest |

Reasoning models (`gpt-5*`, `o-series`) lock `temperature=1.0` and use `max_completion_tokens` instead of `max_tokens`. The loop detects this in `_is_reasoning_model()` and adjusts kwargs automatically — you don't manage it.

## Verifying you got what you asked for

`generation.models_used` records both the deployment alias requested and the actual `response.model` Azure returned (D3 fix). On a successful response:

```json
{
  "generation": {
    "models_used": ["gpt-4.1-mini", "gpt-5.5->gpt-5.5-2026-04-15"],
    ...
  }
}
```

If the deployment alias and actual model diverge, Azure swapped under you — usually fine, but worth a heads-up if a regression appears.

## Next

- The canonical mapping table: `../reference/cost-tiers.md`.
- The full bench loop with cost reporting: `run-the-bench.md`.
