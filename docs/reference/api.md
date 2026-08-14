# API Reference

*Reference — exact request/response shapes for the three task endpoints plus `/health`.*

Base URL: `http://localhost:8000` in dev. Production deploys behind an API gateway; the path is unchanged.

All endpoints except `/health` require an `X-API-Key` header (S2). The allowlist comes from the `INDEXER_API_KEYS` env var. Empty allowlist = auth disabled (dev only); `ENVIRONMENT=production` refuses to start in that posture.

Content type is always `application/json`.

## `GET /health`

```http
GET /health HTTP/1.1
```

```json
HTTP/1.1 200 OK
{ "status": "ok" }
```

No auth required. Used by container orchestrators.

---

## `POST /tasks`

Submit a document for processing. Returns a task ID immediately; processing happens async on the Celery worker.

### Request

```http
POST /tasks HTTP/1.1
Content-Type: application/json
X-API-Key: <one of INDEXER_API_KEYS>
```

Body — `GenerateRequest` (see `src/customgpt_indexer/models.py`):

| Field | Type | Required | Notes |
|---|---|---|---|
| `document_id` | string (UUIDv7 / ULID) | yes | Stable across re-ingests. |
| `project_id` | int | yes | CustomGPT project. |
| `page_id` | int | yes | Existing Laravel `pages.id`. |
| `source` | object | yes | `{ type, filename?, uri?, mimetype, bytes, sha256 }` — see `SourceDescriptor`. |
| `full_text` | string ≤ 10 MB | yes | The extracted plaintext. Hard cap from `MAX_FULL_TEXT_BYTES`. |
| `chunks` | object[] | no | Pre-chunked text if Flask already chunked. Each chunk is `{ chunk_id, ord, text, token_length, page_range?, heading_path[] }`. |
| `existing_labels` | string[] | no | Up to 20 labels, ≤ 80 chars each. Sanitized (S5) before reaching the LLM. |
| `extraction_metadata` | object | yes | `{ tool, confidence, warnings[] }`. |
| `publication_hints` | object | no | PDF metadata, OG tags, `og_published_time`, `sitemap_lastmod`, `file_mtime`. |
| `context` | object | no | `{ project_kb_size?, siblings_hint[] }`. |
| `cost_tier` | enum | no | `low` / `medium` / `high` / `xhigh` / `ultrahigh`. Default = `DEFAULT_COST_TIER`. See `cost-tiers.md`. |

### Responses

```json
HTTP/1.1 202 Accepted
{
  "task_id": "tsk_01HX...",
  "status": "queued",
  "result_url": "/tasks/tsk_01HX..."
}
```

| Code | Meaning |
|---|---|
| `202` | Task queued. Poll `result_url`. |
| `401` | Missing or invalid `X-API-Key`. |
| `422` | Body failed Pydantic validation (e.g. `full_text` exceeds 10 MB cap, missing required field). |

---

## `GET /tasks/{task_id}`

Poll for task status / result.

### Request

```http
GET /tasks/tsk_01HX... HTTP/1.1
X-API-Key: <one of INDEXER_API_KEYS>
```

### Responses

```json
HTTP/1.1 200 OK
{
  "task_id": "tsk_01HX...",
  "status": "queued" | "running" | "succeeded" | "failed",
  "started_at": "2026-04-27T18:30:00Z" | null,
  "finished_at": "2026-04-27T18:30:24Z" | null,
  "result": <GenerateResult> | null,
  "error": "<redacted message>" | null
}
```

When `status == "succeeded"`, `result` is populated with the `GenerateResult` payload:

| Field | Type | Notes |
|---|---|---|
| `document_id` | string | Echoed from request. |
| `schema_version` | `"v1.0.0"` | |
| `metadata` | object | `DocumentMetadata` per `metadata-schema.md`. |
| `init_md` | string | The composed Karpathy-style wiki, ≤ `INIT_MD_TOKEN_CAP` (default 8192) tokens. For docs under `tiny_doc_inline_threshold` (default 500 tokens), the Compose call is skipped and the source is inlined verbatim — see `metadata-schema.md` and `init-md-template.md`. |
| `init_md_token_count` | int | Convenience counter. (Lives on `GenerateResult`, not on `metadata` — it's known only after Compose runs.) |
| `generation` | object | `GenerationStats`; see below. |

#### `GenerationStats`

| Field | Type | Notes |
|---|---|---|
| `started_at` | RFC3339 | When `run_loop` started. |
| `finished_at` | RFC3339 | When `run_loop` returned. |
| `models_used` | string[] | E.g. `["gpt-4.1-mini", "gpt-5.5->gpt-5.5"]`. The `->` form surfaces an Azure-side silent model swap. |
| `tokens_in` | int | Sum across Extract + Compose. |
| `tokens_out` | int | Sum across Extract + Compose. |
| `cost_usd` | float | **Historical** generation cost. Stays equal to the original cost on a cache replay so dashboards can answer "what does this doc cost to produce?" without joining against task history. |
| `billable_cost_usd` | float | What the **current** caller paid. Equals `cost_usd` on a fresh run; `0.0` on a cache hit. Distinguishes "what does this doc cost to produce" from "what did this call cost me". |
| `cache_hit` | bool | `true` when this result was served from the idempotency cache. Renderers should flag cache replays loudly. |
| `warnings` | string[] | Loop-level warnings (rare). |

Example success response:

```json
{
  "task_id": "tsk_01HX...",
  "status": "succeeded",
  "started_at": "2026-04-27T18:30:00Z",
  "finished_at": "2026-04-27T18:30:24Z",
  "result": {
    "document_id": "01HX...",
    "schema_version": "v1.0.0",
    "metadata": {
      "title": "Q1 2026 Earnings Report",
      "claims": [
        { "subject": "revenue", "predicate": "amount", "value": "$412M",
          "unit": "USD", "period": "Q1 2026", "source_section": "2.1 Revenue",
          "claim_type": "fact", "confidence": 1.0 }
      ],
      "entities": [
        { "type": "org", "name": "Acme Corp", "mentions": 47,
          "description": "Issuer of this earnings report; subject of every section." }
      ],
      "authors_count": 1,
      "requires_table_extraction": true,
      "requires_math_tool": false,
      "requires_code_exec": false
    },
    "init_md": "---\n…\n---\n\n# Q1 2026 Earnings Report\n…",
    "init_md_token_count": 5612,
    "generation": {
      "started_at": "2026-04-27T18:30:00Z",
      "finished_at": "2026-04-27T18:30:24Z",
      "models_used": ["gpt-4.1-mini", "gpt-5.5->gpt-5.5"],
      "tokens_in": 14532,
      "tokens_out": 5612,
      "cost_usd": 0.043,
      "billable_cost_usd": 0.043,
      "cache_hit": false,
      "warnings": []
    },
    "error": null
  }
}
```

A cache replay of the same payload returns `cost_usd: 0.043` (preserved), `billable_cost_usd: 0.0`, and `cache_hit: true`.

When `status == "failed"`, `error` contains a redacted human-readable message. The full exception is in the worker log. Redaction patterns: Bearer tokens, `sk-…` keys, key-named hex blobs, URL credentials. SHA-256 hashes and request IDs **are not** redacted (operator needs them for correlation).

| Code | Meaning |
|---|---|
| `200` | Status returned. Caller polls until terminal. |
| `401` | Missing or invalid `X-API-Key`. |

> **Status mapping.** Celery's `PENDING` and `RECEIVED` map to `queued`. `STARTED` and `RETRY` map to `running`. `SUCCESS` → `succeeded`. `FAILURE` and `REVOKED` → `failed`. Unknown states default to `queued`.

---

## `DELETE /tasks/{task_id}`

Cancel a queued or running task. No-op on terminal tasks (returns 409).

### Responses

| Code | Meaning |
|---|---|
| `204` | Task revoked. |
| `409` | Task already in terminal state (`succeeded` / `failed`). |
| `401` | Missing or invalid `X-API-Key`. |

---

## Error contract

Failures are returned as `error` strings on the polling endpoint. They are sanitized via `_redact()` in `api.py` and capped at 500 characters. Categories you'll see:

| Pattern | Cause | Fix |
|---|---|---|
| `rejected pathological body: …` | S8 short-circuit on regex-bait | Scrub input |
| `result deserialization failed: …` | Worker returned a payload that fails `GenerateResult.model_validate` | Worker log; usually a schema-version drift |
| `BadRequestError from Azure …` | Deployment name unknown to Azure | Check `AZURE_OPENAI_DEPLOYMENT_*` |
| `_safe_wrap_body received a body that already contains our nonce sentinels` | Caller passed pre-wrapped body | Don't pre-wrap; pass raw text |

See `error-codes.md` for the full table.
