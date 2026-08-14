# Cost Tiers Reference

*Reference — the canonical mapping from `cost_tier` to (Extract deployment, Compose deployment) plus expected cost and latency. Authoritative source: `src/customgpt_indexer/agent/loop.py:COST_TIER_MODELS`.*

The `cost_tier` field on `GenerateRequest` (enum `CostTier` in `models.py`) is the single dial that picks which Azure deployment runs each LLM step. There are exactly five tiers; adding a tier requires updating both the enum and `COST_TIER_MODELS`.

## Mapping

| `cost_tier` | Extract deployment | Compose deployment | Judge model (bench) | Notes |
|---|---|---|---|---|
| `low` | `gpt-5-nano` | `gpt-5-nano` | `claude-sonnet-4-5-20250929` | Both steps use the cheapest reasoning model. |
| `medium` | `gpt-4.1-mini` | `gpt-5-nano` | `claude-sonnet-4-5-20250929` | Deterministic mini extract + reasoning nano compose. |
| `high` | `gpt-4.1-mini` | `gpt-5.4` | `claude-sonnet-4-5-20250929` | Same extract + bigger reasoning model. |
| `xhigh` | `gpt-4.1-mini` | `gpt-5.5` | `claude-sonnet-4-5-20250929` | Server default per `.env.example` and `settings.default_cost_tier`. |
| `ultrahigh` | `gpt-5.5` | `gpt-5.5` | `claude-sonnet-4-5-20250929` | Top reasoning everywhere; most expensive. |

The judge model is **not** controlled by the request `cost_tier` — it comes from `ANTHROPIC_JUDGE_MODEL` (Claude when `ANTHROPIC_API_KEY` is set, the same Azure deployment used for Compose otherwise). Cross-model judging is the whole point of the cross-model judge — so the judge column is constant across tiers by design.

## Expected cost per document

Approximate, on a typical 5,000-word document with `GenerateResult.init_md_token_count ≈ 4500`. Real numbers come from `bench show --tag <tag>` after a `--trials 3` run; the rates here come from `_RATES_PER_M_TOKENS` in `loop.py`.

| Tier | $/doc range | $ per 10K-doc cold init |
|---|---|---|
| `low` | $0.003 – $0.008 | $30 – $80 |
| `medium` | $0.006 – $0.015 | $60 – $150 |
| `high` | $0.015 – $0.030 | $150 – $300 |
| `xhigh` | $0.020 – $0.040 | $200 – $400 |
| `ultrahigh` | $0.040 – $0.100 | $400 – $1,000 |

> **Note:** the rates for `gpt-5.4` and `gpt-5.5` in `_RATES_PER_M_TOKENS` are placeholders pending Azure list-price publication. `_estimate_cost` falls back to a `gpt-4o`-class conservative estimate (`$2.50 / $10.00` per million in/out) for unknown deployment names rather than under-reporting.

## Expected p50 latency

Wall-clock, end-to-end, on the default `concurrency=2`. Reasoning models add 5–15 s of "thinking" overhead per call.

| Tier | Extract p50 | Compose p50 | Total p50 | Total p99 |
|---|---|---|---|---|
| `low` | 4–8 s | 5–10 s | 10–18 s | 30 s |
| `medium` | 1–3 s | 5–10 s | 6–13 s | 25 s |
| `high` | 1–3 s | 8–14 s | 10–17 s | 30 s |
| `xhigh` | 1–3 s | 12–20 s | 14–23 s | 45 s |
| `ultrahigh` | 4–10 s | 12–20 s | 18–30 s | 60 s |

Celery's `task_time_limit` is `15 min` (hard kill) and `task_soft_time_limit` is `10 min`. Documents that p99 above 60 s are usually running into rate limits, not model latency — check the worker log.

## Reasoning-model behavior

`_is_reasoning_model(deployment)` in `loop.py` returns `True` for any deployment whose name starts with `gpt-5`, `o1`, `o3`, or `o4`. When `True`:

- `temperature=1.0` is locked — the loop omits the field entirely. Setting `temperature=0.0` for determinism (which the non-reasoning Extract path does) raises `BadRequestError` on these models.
- `max_completion_tokens` is used instead of `max_tokens`.
- The Compose call uses `INIT_MD_TOKEN_CAP + 2048` as the upper bound (extra room for the model's reasoning tokens).

This is why `low` and `ultrahigh` show different qualitative behavior even when other tiers run the same Compose model — the Extract step swaps between `temperature=0` mini and `temperature=1` reasoning.

## Idempotency interaction

The cache key in `tasks._idempotency_key` includes the resolved `(extract_dep, compose_dep)` AND the requested `cost_tier`. So:

- Re-issuing `xhigh` for the same `(file_sha256, schema_version, pipeline_version)` returns a cache hit; cost is `$0`.
- Upgrading `xhigh` → `ultrahigh` for the same document re-runs the loop and pays full cost.
- Downgrading `ultrahigh` → `xhigh` re-runs and pays — even though the higher-quality cached result exists, the cache is keyed on the request, not on quality.

## Fallback semantics

`_resolve_deployments(tier)` is the only place a tier is decoded. Behavior:

1. If `tier` is in `COST_TIER_MODELS` → return the mapped pair.
2. Else, log a warning, fall back to `(settings.azure_openai_deployment_extract, settings.azure_openai_deployment_compose)`.

Never raises. A typo in the request silently maps to the server default.

## Cost-rate table (USD per 1M tokens, in/out)

From `loop._RATES_PER_M_TOKENS`. Update when Azure publishes new list prices.

| Deployment | Input | Output |
|---|---|---|
| `gpt-4o-mini` | 0.15 | 0.60 |
| `gpt-4o` | 2.50 | 10.00 |
| `gpt-4.1-mini` | 0.40 | 1.60 |
| `gpt-4.1` | 2.00 | 8.00 |
| `gpt-4.1-nano` | 0.10 | 0.40 |
| `gpt-5` | 1.25 | 10.00 |
| `gpt-5-mini` | 0.25 | 2.00 |
| `gpt-5.4` | 1.25 | 10.00 (placeholder) |
| `gpt-5.5` | 1.50 | 12.00 (placeholder) |
| `gpt-5.5-mini` | 0.30 | 2.40 |
| _unknown_ | 2.50 | 10.00 (conservative fallback, D3 fix) |

`gpt-5-nano` is **not** in this table — its cost falls back to the conservative `gpt-4o`-class estimate, which over-reports `low`-tier cost. That's a known gap; refine when Azure publishes pricing.

## Next

- The recipe for picking a tier: `../how-to/tune-cost-tier.md`.
- The settings backing the defaults: `settings.md`.
