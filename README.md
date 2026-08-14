# customgpt-file-indexer-poc

A FastAPI + Celery service that turns a single document into a Karpathy-style "LLM wiki" — a `(structured_metadata, init.md)` pair — using a 4-step agent loop (Survey → Extract → Relate → Compose) on Azure OpenAI, with optional Anthropic Claude as a cross-model judge.

## Why this exists

CustomGPT.ai today stores only chunk-level artefacts. There is no per-document view: an agent can't answer *"show all contracts expiring in Q3"* or *"what does this doc say at a glance?"* without reading hundreds of chunks. This service generates one `init.md` per document at ingest time so a downstream agent can list, filter, read, and cross-reference its KB like a navigable file system. See `docs/explanation/why-init-md.md` for the full rationale.

## Quickstart (60 seconds)

```bash
cp .env.example .env       # then fill in AZURE_OPENAI_MAIN_KEY + ANTHROPIC_API_KEY
docker compose up -d redis api worker
curl -s http://localhost:8000/health
```

Submit a document, poll for the result:

```bash
curl -s -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-localhost-test-key" \
  -d @docs/reference/sample-request.json | jq

curl -s http://localhost:8000/tasks/tsk_... \
  -H "X-API-Key: dev-localhost-test-key" | jq
```

Full walk-through: `docs/tutorials/01-quickstart.md`.

## Status

- 432 unit tests, 29 live tests (E2E + pen + cross-model-judge) — all green at `0.1.0`.
- Public-doc benchmark with multi-trial scoring; baseline scorecards in `bench/runs/`.
- Production-mode interlock (`ENVIRONMENT=production` refuses to start without `INDEXER_API_KEYS`).

## Which docs to read

| Audience | Start here |
|---|---|
| **Operator** running this service | `docs/tutorials/01-quickstart.md` → `docs/how-to/deploy-to-prod.md` |
| **Integrator** calling the API from Flask/Laravel | `docs/reference/api.md` → `docs/reference/metadata-schema.md` |
| **Researcher** running the bench / tuning the judge | `docs/how-to/run-the-bench.md` → `docs/how-to/calibrate-the-judge.md` |
| **Reviewer** auditing the design | `docs/explanation/spec.md` → `docs/explanation/architecture.md` |

The `docs/` tree follows the [Diátaxis](https://diataxis.fr/) framework: tutorials (learning), how-to (tasks), reference (look-up), explanation (understanding). See `docs/README.md`.

## License

To be set by the project owner. Treat this repository as proprietary, all-rights-reserved until `LICENSE` is finalized.
