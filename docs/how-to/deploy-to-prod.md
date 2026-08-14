# How to deploy to production

*How-to — sets the `ENVIRONMENT=production` interlock, configures rotated API keys, and verifies the security posture before exposing the API.*

The service ships with a single, deliberate hard-fail: when `ENVIRONMENT=production` and `INDEXER_API_KEYS` is empty, the API refuses to start (F6 interlock in `api.py:_check_auth_posture`). This guide walks the rest of the way.

## Pre-reqs

- A tested image (`docker compose run --rm dev pytest -q` green; `bench gate --tag <release>` green).
- A production Redis (with auth, in-VPC, AOF on for the result backend).
- Azure OpenAI keys with the deployments your `cost_tier` traffic will hit.
- An Anthropic key if you want the cross-model judge / classifier (F11 routes the polite-reclass classifier to Anthropic when set).

## 1. Generate API keys

Each consumer (Flask, Laravel, internal tooling, dev laptops) gets its own. Comma-separated, no spaces:

```bash
# 32 random bytes, URL-safe, per consumer.
docker compose run --rm dev python -c "import secrets; print(secrets.token_urlsafe(32))"
# → AbCd...   (one per consumer; keep them in your secret manager)

INDEXER_API_KEYS="flask-prod-AbCd...,laravel-prod-EfGh...,bench-ci-IjKl..."
```

`Settings.allowed_api_keys` parses this on startup; the FastAPI dependency `require_api_key` rejects anything not in the set. Empty allowlist = auth disabled — fine in dev, refused at startup in prod.

## 2. Set the production env

```
# In your secret manager, not in the repo.
ENVIRONMENT=production
INDEXER_API_KEYS=flask-prod-AbCd...,laravel-prod-EfGh...,bench-ci-IjKl...

AZURE_OPENAI_MAIN_KEY=<rotated>
AZURE_OPENAI_MAIN_API=https://<your-resource>.openai.azure.com/
ANTHROPIC_API_KEY=<rotated>

REDIS_URL=redis://:${REDIS_PASSWORD}@redis.example.internal:6379/0
REDIS_PASSWORD=<long random; rotate with the keys>
PER_TASK_BUDGET_USD=0.50            # raise on KBs of long docs
DEFAULT_COST_TIER=xhigh             # tune to traffic mix
```

The `ENVIRONMENT=production` line is the interlock — it makes any deploy that forgets `INDEXER_API_KEYS` crash loudly:

```
RuntimeError: ENVIRONMENT=production but INDEXER_API_KEYS is empty.
API auth would be silently disabled. Refusing to start.
```

## 3. Boot and verify

```bash
docker compose up -d redis api worker
docker compose logs api | head -30
# Expect:  "API auth enabled with N key(s)"
```

Smoke from the host:

```bash
curl -s http://api.example.internal:8000/health        # → {"status":"ok"}
curl -s http://api.example.internal:8000/tasks/foo     # → 401 missing or invalid X-API-Key
curl -s -X POST http://api.example.internal:8000/tasks \
  -H "X-API-Key: flask-prod-AbCd..." \
  -H "Content-Type: application/json" \
  -d @docs/reference/sample-request.json
# → 202 Accepted
```

If you get `200`s on `/tasks` without an `X-API-Key`, auth is misconfigured — check the startup log line. The interlock should have prevented that posture, but check anyway.

## 4. Key rotation

There is no in-place rotation primitive — adding a key is non-disruptive, removing one breaks live consumers. Standard sequence:

1. Mint the new key.
2. Append it to `INDEXER_API_KEYS` (now N+1 keys live).
3. Restart the API. Verify both keys auth.
4. Cut consumers over to the new key one at a time.
5. Once metrics show 0 traffic on the old key for 24 h, remove it from `INDEXER_API_KEYS`.
6. Restart. Verify the old key now returns 401.

The same sequence applies to `REDIS_PASSWORD` and the Azure / Anthropic keys, with the caveat that the latter two restart the worker too.

## 5. The redaction posture

Errors surfaced to the API caller are run through `_redact()` in `api.py` and capped at 500 characters. Worker tracebacks are run through `_redact_worker_text()` in `tasks.py` (caps at 4000) before Celery stores them.

What gets redacted:

- `Bearer ...` Authorization header values.
- OpenAI / Anthropic-style API keys (`sk-...`, `sk-ant-...`).
- Azure-style 32-char hex blobs **only when proximate to a key name** (`*_key=`, `x-api-key=`, `authorization=`).
- `token=`, `secret=`, `password=` k=v pairs.
- URL credentials (`https://user:pass@host`).
- Worker-only: full Azure endpoint URLs, `api-version=...` query params.

What does **not** get redacted, deliberately:

- SHA-256 hashes (`file_sha256`, content hashes).
- OpenAI request IDs (`x-request-id`).
- Generic 32+ char alphanumerics that aren't proximate to a key name.

This is the F1 fix: the prior catch-all regex `\b[A-Za-z0-9]{32,}\b` was destroying the very correlation IDs an operator needs to chase a failure back to its source document. The trade-off: a freshly-mint key embedded in a non-key-shaped exception string would survive. Mitigations: don't put keys in non-`Authorization` headers; the worker redactor catches Azure URLs and api-versions explicitly anyway.

## 6. Healthchecks and SLOs

| Check | Endpoint / signal | Threshold |
|---|---|---|
| Liveness | `GET /health` → `200 {"status":"ok"}` | 1 s |
| API auth posture | startup log: `API auth enabled with N key(s)` | once at boot |
| Worker liveness | Celery `worker_ready` event; `task_track_started=True` is on | < 60 s |
| Per-task SLO | `task_time_limit=15min`; `task_soft_time_limit=10min` (in `celery_app.py`) | hard kill at 15 |
| Idempotency cache | Redis `indexer:idem:*` keys; TTL 7 days | cache hit logged at INFO |

`task_acks_late=True` + `worker_prefetch_multiplier=1` means a task survives a worker crash mid-run (D1 partial fix). Combined with the redacted traceback storage, a failed task surfaces a sanitized error with full operator-visible context (task_id, document_id, page_id, sha256 prefix) via `bind_task_context`.

## 7. What to watch

- `error` strings on `GET /tasks/{id}` containing `[REDACTED_API_KEY]` — means a key leaked into an exception. Tighten the call site.
- Cache hit ratio. Should be near 0 on first ingest, near 1 on re-ingest. A sustained low ratio with no schema changes means consumers are jittering payloads.
- Suite drift via the bench: `bench run --tag prod-$(date +%F)` weekly; `bench diff --a prod-2026-04-20 --b prod-2026-04-27`. Regressions surface a model swap on Azure's side (D3 fix exposes them in `models_used`).

## Next

- The full settings table: `../reference/settings.md`.
- Error-code reference: `../reference/error-codes.md`.
- Why FastAPI + Celery: `../explanation/architecture.md`.
