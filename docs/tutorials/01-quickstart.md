# Quickstart — your first init.md in 15 minutes

*Tutorial — assumes a fresh clone and Docker installed; gets you to one successful `init.md` with all 55 metadata fields populated.*

You will:

1. Configure two API keys.
2. Bring up the stack (`api`, `worker`, `redis`).
3. Submit a small public document.
4. Poll for the result.
5. Read your first `init.md`.

At the end you will have **built a working per-document LLM wiki** for a real PDF.

## Prerequisites

- Docker 24+ with Compose v2 (`docker compose version`).
- Linux, macOS, or WSL2.
- An Azure OpenAI key with a `gpt-5.5` and `gpt-4.1-mini` deployment in Sweden Central. (any region your subscription serves)
- An Anthropic API key (for the cross-model judge; not strictly required for `/tasks`, but used by the bench).
- ~2 GB of disk for the Python image.

## 1. Configure secrets

```bash
cp .env.example .env
```

Open `.env` and fill in:

- `AZURE_OPENAI_MAIN_KEY` — your Azure key.
- `ANTHROPIC_API_KEY` — your Anthropic key.
- `REDIS_PASSWORD` — any long random string.
- `INDEXER_API_KEYS` — leave the default `dev-localhost-test-key` for now.

Leave `ENVIRONMENT=dev` for this tutorial. **Do not** set it to `production` yet — the API will refuse to start unless `INDEXER_API_KEYS` is non-empty (that's the F6 interlock).

## 2. Bring up the stack

```bash
docker compose up -d redis api worker
```

Wait ~10 seconds, then:

```bash
curl -s http://localhost:8000/health
# → {"status":"ok"}
```

If the API container exited, check `docker compose logs api`. The most common cause is a missing `AZURE_OPENAI_MAIN_KEY`.

## 3. Submit a document

Use the canned payload at `docs/reference/sample-request.json` (a short FAQ document, ~600 words). Submit it:

```bash
TASK_ID=$(curl -s -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-localhost-test-key" \
  -d @docs/reference/sample-request.json | jq -r '.task_id')
echo "Submitted: $TASK_ID"
```

You should see something like `tsk_01HX...`. The API has accepted the work and queued it on Redis. Celery is now running the 4-step agent loop in the background.

## 4. Poll for the result

```bash
while true; do
  RESPONSE=$(curl -s http://localhost:8000/tasks/$TASK_ID \
    -H "X-API-Key: dev-localhost-test-key")
  STATUS=$(echo "$RESPONSE" | jq -r '.status')
  echo "status=$STATUS"
  if [ "$STATUS" = "succeeded" ] || [ "$STATUS" = "failed" ]; then
    echo "$RESPONSE" > /tmp/result.json
    break
  fi
  sleep 2
done
```

Expected timeline: ~10–25 s for the FAQ. The `xhigh` cost tier (default) uses `gpt-4.1-mini` for Extract and `gpt-5.5` for Compose, which is a reasoning model — it's slower than `gpt-4o`, but the prose quality is materially better.

## 5. Read your first init.md

```bash
jq -r '.result.init_md' /tmp/result.json | less
```

You should see:

- **YAML frontmatter** with the `DocumentMetadata` fields populated (`document_id`, `title`, `topics`, `entities`, `claims`, `quality_tier`, …).
- **TL;DR** — one paragraph capturing the document's "context prefix" à la Anthropic Contextual Retrieval.
- **Key Takeaways** — 5–10 self-contained bullets, each ending with `[§ <heading>]`.
- **Per-Section Summaries**, plus the optional sections **Entities & Glossary**, **Numbers, Dates & Facts**, **Caveats & Limitations**, **Cross-References** when their content is non-empty.

Glance at the metadata block separately:

```bash
jq '.result.metadata | { title, document_type, domain, topics, entities, claims }' /tmp/result.json
jq '{ init_md_token_count: .result.init_md_token_count, generation: .result.generation }' /tmp/result.json
```

You built `(structured_metadata, init.md)` for one document. The same payload, fed to a downstream agent, lets it answer *"what is this document about?"* and *"who is mentioned?"* without reading any chunks.

## What just happened

```
POST /tasks  ──▶ FastAPI (api.py)  ──enqueue──▶ Redis
                                                   │
                                                   ▼
                                              Celery worker
                                                   │
                                  ┌────────────────┼────────────────┐
                                  ▼                ▼                ▼
                              1. Survey       2. Extract        3. Relate
                              (deterministic) (LLM, JSON)       (deterministic)
                                                   │
                                                   ▼
                                              4. Compose
                                              (LLM, prose, ≤8K tokens)
```

See `../explanation/architecture.md` for a deeper view, or `../explanation/spec.md` for the full design doc.

## Next steps

- **Try a real PDF**: `../how-to/extract-a-pdf.md` shows how to turn a local PDF into a payload.
- **Run the bench**: `../how-to/run-the-bench.md` runs all 13 fixture documents and produces a scorecard.
- **Tune cost / quality**: `../how-to/tune-cost-tier.md` walks through the `low` → `ultrahigh` lever.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `401 missing or invalid X-API-Key` | Header name wrong, value not in allowlist | Check the `X-API-Key` header matches an entry in `INDEXER_API_KEYS` |
| Task stuck on `queued` for >60s | Worker not running | `docker compose ps`; should show `worker` healthy. Restart with `docker compose up -d worker`. |
| Task `failed`, error mentions `BadRequestError` from Azure | Deployment name doesn't match an Azure deployment in your subscription | Check `AZURE_OPENAI_DEPLOYMENT_*` in `.env`; probe deployments with `curl` or Azure Portal |
| Body returns `rejected pathological body` | Submitted ≥500 of the same non-word char on a line | This is a S8 guardrail; it is working as intended. Scrub the input. |
