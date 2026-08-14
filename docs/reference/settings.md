# Settings Reference

*Reference — every field on `Settings` in `src/customgpt_indexer/settings.py`. The class extends Pydantic's `BaseSettings` and reads `.env`; environment variables override defaults.*

Pydantic-settings is configured with `env_file=".env"` and `extra="ignore"`, so unknown keys in `.env` don't crash startup. All field names are lowercase Python identifiers; their env-var counterparts are the upper-case form (Pydantic does the case fold).

## Azure OpenAI (primary)

| Field | Env var | Default | Description |
|---|---|---|---|
| `azure_openai_main_key` | `AZURE_OPENAI_MAIN_KEY` | `""` | API key for the primary Azure deployment. Required for any LLM call; empty key = every request 401s. |
| `azure_openai_main_api` | `AZURE_OPENAI_MAIN_API` | `https://<your-resource>.openai.azure.com/` | Azure endpoint base URL. The `.env.example` ships with the Sweden host (`<your-azure-resource>`) because that's where `gpt-5.5` lives. |
| `azure_openai_api_version` | `AZURE_OPENAI_API_VERSION` | `2024-08-01-preview` | Azure REST API version. The `.env.example` overrides to `2025-03-01-preview` (needed for reasoning-model param surface). |
| `azure_openai_deployment_extract` | `AZURE_OPENAI_DEPLOYMENT_EXTRACT` | `gpt-4.1-mini` | Default Extract-step deployment when `cost_tier` is unknown / unset. The `medium` cost-tier mapping. |
| `azure_openai_deployment_compose` | `AZURE_OPENAI_DEPLOYMENT_COMPOSE` | `gpt-5.5` | Default Compose-step deployment. The `xhigh` cost-tier mapping. |
| `default_cost_tier` | `DEFAULT_COST_TIER` | `xhigh` | Tier used when `GenerateRequest.cost_tier` is `None`. See `cost-tiers.md`. |

## Azure OpenAI (fallback)

| Field | Env var | Default | Description |
|---|---|---|---|
| `azure_openai_fallback_key` | `AZURE_OPENAI_FALLBACK_KEY` | `""` | Secondary key. Wired in `azure_client.py` as a backup if main is partial-down. Empty = disabled. |
| `azure_openai_fallback_api` | `AZURE_OPENAI_FALLBACK_API` | `""` | Secondary endpoint. Empty = disabled. |

## Anthropic (cross-model judge + classifier)

| Field | Env var | Default | Description |
|---|---|---|---|
| `anthropic_api_key` | `ANTHROPIC_API_KEY` | `""` | When set, the bench's LLM judge AND the polite-reclass classifier (F11) route to Claude instead of the same Azure deployment that ran Extract. Closes the circular-eval loop. |
| `anthropic_judge_model` | `ANTHROPIC_JUDGE_MODEL` | `claude-sonnet-4-5-20250929` | Claude model id for judging and the separate-pass classifier. |
| `judge_provider` | `JUDGE_PROVIDER` | `auto` | `auto` (Anthropic if key set else Azure), `azure` (force same-model), or `anthropic` (force cross-model — fails if key missing). |

## Celery / Redis

| Field | Env var | Default | Description |
|---|---|---|---|
| `redis_url` | `REDIS_URL` | `redis://localhost:6379/0` | Used as both the Celery broker and the result backend. Compose rewrites this with the password at runtime. |
| `redis_password` | `REDIS_PASSWORD` | `""` | Required for any non-local deploy (S3). Empty allowed in dev only. |

Celery's other tunables live in `celery_app.py` (not env-overridable today): `task_time_limit=15min`, `task_soft_time_limit=10min`, `worker_prefetch_multiplier=1`, `task_acks_late=True`.

## API auth (S2 / F6)

| Field | Env var | Default | Description |
|---|---|---|---|
| `indexer_api_keys` | `INDEXER_API_KEYS` | `""` | Comma-separated allowlist for the `X-API-Key` header. Empty = AUTH DISABLED (dev only). The derived property `allowed_api_keys` parses this into a `set[str]`. |
| `environment` | `ENVIRONMENT` | `dev` | When `production`, the API refuses to start with an empty allowlist (F6 interlock in `api.py`). |

## Schema / pipeline versioning

| Field | Env var | Default | Description |
|---|---|---|---|
| `schema_version` | `SCHEMA_VERSION` | `v1.0.0` | Bump on a `DocumentMetadata` schema break. Triggers cache invalidation (idempotency key includes this) and downstream re-ingest. |
| `pipeline_version` | `PIPELINE_VERSION` | `indexer-poc@dev` | Tags the model+prompt combo. Bumping invalidates the idempotency cache without changing the schema. |

## Resource guardrails

| Field | Env var | Default | Description |
|---|---|---|---|
| `init_md_token_cap` | `INIT_MD_TOKEN_CAP` | `8192` | Hard ceiling on `init.md` length (cl100k_base tokens). Truncated at this cap in `_call_compose` and again in `run_loop` (defense in depth). |
| `per_task_budget_usd` | `PER_TASK_BUDGET_USD` | `0.50` | Enforced (G3 fix). If Extract burns > 60% of this, Compose is skipped and a frontmatter-only `init.md` is emitted with `quality_tier: low` and `noise_signals: ["budget_aborted"]`. |
| `max_full_text_bytes` | `MAX_FULL_TEXT_BYTES` | `10_000_000` | Hard cap on `GenerateRequest.full_text` (S4). 422 returned at validation time. |
| `tiny_doc_inline_threshold` | `TINY_DOC_INLINE_THRESHOLD` | `500` | Token threshold below which the LLM Compose step is skipped and `init.md` is emitted as YAML frontmatter + title + the source verbatim + caveats. See "Tiny-doc bypass" below. |

### Tiny-doc bypass

For documents shorter than `tiny_doc_inline_threshold` cl100k_base tokens (default 500), the LLM Compose step adds no information — it just restates the same handful of facts in different words. Council acid-test sample: a 69-word adversarial sales memo (135 source tokens) generated 1,754 tokens of `init.md`, a 25× inflation. The bypass emits frontmatter + title + the source verbatim + (if any) a `## Caveats` section, saving the Compose call (≈$0.04 + ≈60 s/doc on `xhigh`).

Two safety carve-outs run the full Compose path even below the threshold:

- `noise_signals` containing `prompt_injection_attempted` — verbatim inlining would copy the injection tokens into the artefact.
- `noise_signals` containing `enum_coerced` — the LLM emitted off-enum values and the metadata is already shaky; a paraphrased Compose pass is safer than verbatim source.

When to raise the threshold: if your KB is dominated by short tickets / FAQs and you have evidence the verbatim format is sufficient for downstream agents. When to lower: if downstream agents struggle without the structured `## Key Takeaways` section even on short docs.

The threshold lives on `Settings`; override per-deployment via `TINY_DOC_INLINE_THRESHOLD`. Set to `0` to disable the bypass entirely (every doc goes through Compose).

## Derived properties

```python
settings.allowed_api_keys  # → set[str], parsed from indexer_api_keys
```

This is what `require_api_key` in `api.py` checks against.

## Reading order

1. `.env` is read first (file path is fixed at `".env"` relative to the working directory — Compose mounts the file at the working dir).
2. Process environment variables override `.env`.
3. Pydantic-settings field defaults fill the rest.

So in dev, `.env` rules; in prod, the orchestrator's environment block rules. Don't ship a `.env` to prod images — set env vars in the deployment manifest.

## Verifying current settings

```bash
docker compose run --rm dev python -c '
from customgpt_indexer.settings import settings
import json
# Don't dump keys.
safe = {k: ("<set>" if "key" in k or "password" in k else v)
        for k, v in settings.model_dump().items()}
print(json.dumps(safe, indent=2, default=str))
'
```

## Next

- The cost-tier model-deployment mapping the deployment fields slot into: `cost-tiers.md`.
- Production posture using these settings: `../how-to/deploy-to-prod.md`.
