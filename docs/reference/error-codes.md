# Error Codes Reference

*Reference — task statuses, HTTP codes, the redaction pipeline, and the failure modes you'll actually see. Source: `src/customgpt_indexer/api.py` and `src/customgpt_indexer/tasks.py`.*

## Task statuses

`TaskStatusResponse.status` is one of four values, mapped from Celery state in `_CELERY_TO_STATE`:

| Status | Celery states | Meaning |
|---|---|---|
| `queued` | `PENDING`, `RECEIVED` | Task accepted, not picked up yet (or unknown — Celery returns `PENDING` for any ID it has no record of). |
| `running` | `STARTED`, `RETRY` | Worker has picked it up. `RETRY` covers the auto-retry path on `ConnectionError` / `TimeoutError`. |
| `succeeded` | `SUCCESS` | Worker returned a `GenerateResult`. `result` is populated. |
| `failed` | `FAILURE`, `REVOKED` | Worker raised, OR the task was canceled. `error` is populated (redacted). |

> **Caveat:** `queued` is the default for any unknown state. A `task_id` that doesn't exist returns `200 {status: "queued"}`, not `404`. Callers must know the IDs they submitted.

## HTTP codes by endpoint

### `GET /health`

| Code | When |
|---|---|
| `200` | Always — `{"status": "ok"}`. |

### `POST /tasks`

| Code | When | `error` body |
|---|---|---|
| `202` | Task queued. | — |
| `401` | Missing or invalid `X-API-Key` (when `INDEXER_API_KEYS` is non-empty). | `{"detail": "missing or invalid X-API-Key"}` |
| `422` | Pydantic validation failed: `full_text` > `MAX_FULL_TEXT_BYTES` (10 MB), `existing_labels` > 20 entries or any label > 80 chars (S5), missing required field, malformed `cost_tier`. | Pydantic-style `{"detail": [...]}` |

### `GET /tasks/{task_id}`

| Code | When |
|---|---|
| `200` | Status returned. Caller polls until terminal. |
| `401` | Missing or invalid `X-API-Key`. |

(There is no 404 for unknown task IDs — see the caveat above.)

### `DELETE /tasks/{task_id}`

| Code | When |
|---|---|
| `204` | Task revoked (`async_result.revoke(terminate=True)`). |
| `409` | Task already terminal (`SUCCESS`, `FAILURE`, `REVOKED`). |
| `401` | Missing or invalid `X-API-Key`. |

## Redaction pipeline

There are TWO redaction stages — they hit different artefacts:

### Stage 1: API-side (`api._REDACT_PATTERNS`)

Applied to the `error` field of `TaskStatusResponse` before it leaves the API. Capped at 500 characters.

| Pattern | Replacement |
|---|---|
| `Bearer\s+\S+` | `Bearer [REDACTED]` |
| `\bsk-[A-Za-z0-9_-]{20,}` | `[REDACTED_API_KEY]` |
| `\bsk-ant-[A-Za-z0-9_-]{20,}` | `[REDACTED_API_KEY]` |
| `(?i)([a-z][a-z0-9_-]*[_-]?key|x-api-key|authorization)\s*[:=]\s*[A-Fa-f0-9]{32,}` | `<key>=[REDACTED_API_KEY]` |
| `(?i)\b(token|secret|password|passwd)\s*[:=]\s*\S+` | `<name>=[REDACTED]` |
| `(https?://)[^/@\s:]+:[^/@\s]+@` | `<scheme>://[REDACTED]@` |

What is **deliberately preserved** (F1 fix from the prior `\b[A-Za-z0-9]{32,}\b` catch-all): `file_sha256` hashes, OpenAI / Azure `x-request-id` values, base64 payloads, generic 32-char alphanumerics not proximate to a key name. The reviewer found that the catch-all destroyed the very correlation IDs operators need to chase failures.

### Stage 2: Worker-side (`tasks._WORKER_REDACT`)

Applied to the full traceback before Celery stores it as the result of a `FAILURE`. Capped at 4000 characters.

| Pattern | Replacement |
|---|---|
| Azure URLs (`https?://*.openai.azure.com/*`) | `[AZURE_ENDPOINT_REDACTED]` |
| `\bsk-ant-[A-Za-z0-9_-]{20,}` | `[ANTHROPIC_KEY_REDACTED]` |
| `\bsk-[A-Za-z0-9_-]{30,}` | `[OPENAI_KEY_REDACTED]` |
| `(?i)(authorization|api[_-]?key|x-api-key)\s*[:=]\s*\S+` | `<name>=[REDACTED]` |
| `\bapi-version=\d{4}-\d{2}-\d{2}[^\s'"<>]*` | `api-version=[REDACTED]` |

After Stage 2 stores it, Stage 1 still runs on the API side when the failure is fetched — so a key that survives one is usually caught by the other.

## Common failure modes

| `error` substring | Cause | Where it's raised | Fix |
|---|---|---|---|
| `rejected pathological body: pathological character run …` | Body has 500+ of the same non-word character on a line (S8 ReDoS guardrail). | `loop._detect_pathological_body` | Scrub the input — usually OCR sludge. |
| `result deserialization failed: …` | Worker returned a payload that fails `GenerateResult.model_validate`. | `api.get_task` | Check worker log; usually a `schema_version` drift between worker and API. |
| `_safe_wrap_body received a body that already contains our nonce sentinels` | Caller pre-wrapped the body. | `loop._safe_wrap_body` | Pass raw text — the loop wraps it itself. |
| `BadRequestError … from Azure` | Deployment alias unknown to your Azure subscription, or reasoning model received `temperature` parameter. | `_call_extract` / `_call_compose` | Check `AZURE_OPENAI_DEPLOYMENT_*` and the cost-tier mapping; confirm reasoning-model branch is taken. |
| `invalid payload: …` | Pydantic validation of `GenerateRequest` failed inside the worker (rare — should fail at API-side validation first). | `tasks.generate_init_md` | Look at the redacted message; usually a chunk schema mismatch. |
| `init_md exceeded N tokens; truncating` (warning, not error) | Compose returned > `INIT_MD_TOKEN_CAP`. | `_call_compose` | Hard-truncated; not a failure. Investigate prompt tuning if frequent. |

## Idempotency cache hits

A cache hit is **not an error** — it's annotated on success. When `_cache_lookup` finds a stored result, the response includes:

```json
{
  "generation": {
    "cache_hit": true,
    "cost_usd": 0.043,
    "billable_cost_usd": 0.0,
    ...
  }
}
```

`cost_usd` is preserved as the **historical** generation cost (so dashboards keep answering "what does this doc cost to produce?"); `billable_cost_usd` is set to `0.0` (so the current caller sees they didn't pay); `cache_hit: true` flags the replay so renderers can mark it loudly. See `api.md` for the `GenerationStats` contract.

Cache key is `sha256("|".join([file_sha256, schema_version, pipeline_version, extract_dep, compose_dep, cost_tier, page_id]))`, prefixed with `indexer:idem:`. TTL is 7 days. Cache miss falls through to a fresh run silently.

## Budget-abort outcome

Triggered when `_estimate_cost(extract_dep, ...)` exceeds 60% of `PER_TASK_BUDGET_USD` (G3). Not a failure — the task succeeds with:

- `metadata.quality_tier = "low"`.
- `metadata.noise_signals` contains `"budget_aborted"`.
- `init_md` is the frontmatter wrapped in `---\n…\n---\n\n# (compose aborted: budget cap)\n`.
- `generation.models_used` includes `"(skipped: budget)"` for Compose.

A downstream consumer that wants to retry these can filter on `noise_signals contains "budget_aborted"` and re-submit at a higher tier or after raising the budget.

## Other `noise_signals` values

These appear on successful (`status: "succeeded"`) responses; they signal degraded quality, not failure:

| `noise_signals` | Meaning |
|---|---|
| `prompt_injection_attempted` | Deterministic detector matched an injection marker in the body (S5 / S8). |
| `classification_overridden` | The polite-reclass defense fired — both Layer 1 (title heuristic) and Layer 2 (separate-pass classifier) agreed on a doctype that disagreed with Extract (F7). |
| `classification_disputed` | Only one of Layer 1 / Layer 2 disagreed with Extract; kept Extract but flagged. |
| `budget_aborted` | See above. |

## Next

- The deploy-time interlock that prevents the worst auth misconfiguration: `../how-to/deploy-to-prod.md`.
- The full settings table: `settings.md`.
