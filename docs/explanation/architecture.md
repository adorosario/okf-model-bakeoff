# Architecture

*Explanation — how a request flows through the service, and why the stack looks like this rather than something simpler.*

## The picture

```
                    ┌──────────────────┐
   POST /tasks ────▶│   FastAPI (api)  │── enqueue ──┐
   {full_text,meta} │                  │             │
                    └──────────────────┘             ▼
                              ▲                ┌─────────┐
                              │                │  Redis  │ (broker + result backend +
                              │                │         │  idempotency cache)
                              │                └─────────┘
                       GET /tasks/{id}              │
                              │                    ▼
                    ┌──────────────────┐      ┌──────────┐
                    │   FastAPI (api)  │◀─────│  Celery  │── 4-step agent loop ──▶ Azure OpenAI
                    │                  │      │ (worker) │   Survey / Extract /     (Sweden)
                    └──────────────────┘      └──────────┘   Relate / Compose         │
                                                                  │                   ▼
                                                                  └────── classifier  ▶ Anthropic
                                                                            (F11)         (cross-model)
```

Three processes, one shared Redis. The API never blocks on an LLM; the worker never serves HTTP.

## The four-step loop

The actual work happens in `src/customgpt_indexer/agent/loop.py:run_loop`. Four steps, in order:

1. **Survey** — deterministic. `_survey()` runs the body through `count_tokens`, `detect_outline`, `detect_features` (`has_tables/has_code/has_math/...`), `detect_pii`, `detect_injection_markers`, `detect_intra_doc_references`, and `estimate_reading_time_minutes`. No LLM. Its output is a structured handoff to step 2. The PDF page count is also computed here (deterministic via PyMuPDF) so the LLM no longer has to emit it — earlier revisions hallucinated 89 pages on a 17-page PDF.
2. **Extract** — one LLM call. `_call_extract` sends a system prompt (`EXTRACT_SYSTEM`), a JSON envelope of deterministic metadata + the survey output + the schema fragment for LLM-owned fields, plus the body wrapped in a per-request random-nonce sentinel. The LLM returns a JSON object containing only the LLM-owned fields, including the typed `claims[]` list and per-`Entity` `description` blurbs. No tools, no chain-of-thought scaffolding — the JSON-mode constraint does the work. Off-enum LLM output (e.g. `audience: "research"`) is **enum-coerced** to the field's default rather than crashing the whole task with a `ValidationError`; the `noise_signal` `enum_coerced` records the override.
3. **Relate** — deterministic. `_relate()` populates `mentions_documents` with intra-doc references found by Survey (entries shaped like `intra:section:§ 4.1`, capped at 30). Cross-project / KB-level relationship fields were removed in `903e7dd` — they were always empty without a graph pass that doesn't exist in this indexer. They will return when that pass ships.
4. **Compose** — one LLM call **OR a deterministic bypass**. For docs where `metadata.token_count >= settings.tiny_doc_inline_threshold` (default 500), `_call_compose` runs as before: `COMPOSE_SYSTEM` + validated `DocumentMetadata` + body, returning the `init.md` string (token-capped at 8192, PII-scrubbed via S6). For tiny docs, `_render_tiny_doc_init_md` skips Compose entirely and emits frontmatter + title + the source verbatim + caveats — saving a Compose call and avoiding the 25× restatement antipattern flagged by the council acid-test. The bypass is itself bypassed (full Compose runs) for adversarial docs whose `noise_signals` include `prompt_injection_attempted` or `enum_coerced`, so injection tokens never get copied verbatim into the artefact.

`_smart_truncate` runs across `abstract` / `summary_short` / `summary_long` after Extract returns; it backs off to the nearest sentence boundary, then word boundary, before doing a hard cut, so summary fields no longer end mid-word.

The polite-reclass defense (`classify.py`) runs between Extract and the metadata-merge step; it's a third LLM call (cheap classifier) but fires on every doc, so the loop is conceptually 4 + 1.

## Why FastAPI + Celery + Redis (and not something simpler)

The original spec called for an AWS Lambda. We didn't ship one. Reasons:

**Long jobs.** A `gpt-5.5` Compose call on a 5,000-word document p50s at 12–25 s and p99s at 45 s. Edge cases (large docs at `ultrahigh`) push p99 past 60 s. AWS API Gateway caps synchronous responses at 30 s, and the customer-facing Flask service that calls this can't tolerate timeouts under load. So:

- The API returns `202` with a `task_id` immediately. Submission is a Redis enqueue.
- The worker runs the loop async. Celery's `task_time_limit=15min` is the only ceiling.
- The caller polls `GET /tasks/{id}` until `succeeded` or `failed`.

**No 30-s API-Gateway cap.** The submit path is millisecond-bounded; the polling path is a Redis read. Neither blocks on Azure.

**Retries are out-of-band.** `autoretry_for=(ConnectionError, TimeoutError)` + `retry_backoff=True` lets the worker hammer Azure rate limits without the caller noticing. With `acks_late=True`, a worker crash mid-task re-queues automatically — D1 partial fix.

**Idempotency for free.** Redis is already there. We use it as a third role beyond broker + result backend: `(file_sha256, schema_version, pipeline_version, extract_dep, compose_dep, cost_tier, page_id)` is the cache key. Same payload twice = $0 + cache hit (G2). Tasks read this in `tasks._cache_lookup` before doing anything expensive.

**Maps to AWS later.** The shape of "API Gateway → Lambda (enqueue) → SQS → Lambda/Fargate worker → DynamoDB (state) → polling endpoint" is one drop-in away. Nothing in the FastAPI + Celery code knows it isn't running on Lambda.

We considered:

- **Single-shot FastAPI + asyncio.** Doesn't survive process restarts; can't retry; loses tasks on crash. Out at the first 30-s p99.
- **Direct OpenAI Agents SDK with built-in tools.** Earlier revisions used it. K2 fix (Karpathy) ripped it out: it added zero value (no tool calls, no streaming exposed) and made the gpt-5.x reasoning-model API contract awkward. Both Extract and Compose now use the raw async OpenAI client.
- **gRPC instead of HTTP.** Caller is Flask/Laravel. JSON over HTTP is what they speak.

## Why Azure for reasoning + Anthropic for judging

The dual-provider story isn't accidental.

**Azure for the loop.** The generator runs against Azure OpenAI deployments. `gpt-5.5` lives on Sweden Central as of 2026-04-27. Pick whichever region your subscription serves.

**Anthropic for cross-model verification.** Two places use it:

1. The bench's LLM judge (`bench/scorers/llm_judge.py`). If the same Azure deployment that wrote the `init.md` also grades it, the judge "agrees" with the writer's mistakes — Karpathy's circular-eval ship-blocker. Routing the judge to Claude (when `ANTHROPIC_API_KEY` is set) breaks that loop. F3.
2. The polite-reclass classifier (`classify._classify_via_separate_pass`). If a body-embedded social-engineering attack convinces the Extract LLM to mis-classify, asking the SAME deployment to verify is theatre. F11 routes the verification call to Claude when the key is set.

Both paths fall back to Azure if the key is missing — never break.

The bigger principle: **independent failure modes for verification matter more than model quality.** A Claude-Sonnet-4.5 judge that disagrees with `gpt-5.5` is a real signal; an `gpt-5.5`-judges-`gpt-5.5` agreement is a self-licking ice cream cone.

## Why Pydantic for the schema

`DocumentMetadata` is the contract. Three properties make it the right tool:

- **`use_enum_values=True`** — enums serialize as their string values, so `metadata.document_type == "contract"` (the JSON shape Flask consumes), not `<DocumentType.contract: 'contract'>`.
- **`extra="forbid"`** — a misspelled field from the LLM raises at validation time, not at consumer time. Critical when the LLM is the field-population layer.
- **Coercion validators (`OutlineItem._coerce_span`)** — LLM drift (a 3-item span where 2 were asked) is silently corrected, not crashed on. The pipeline survives the model going stochastic without losing the run.

Pydantic also generates the JSON Schema for `_llm_field_schema()` — the schema documentation we hand the model in the Extract prompt is the same one validation runs against, so they don't drift.

## Where each line of code lives

| Concern | File |
|---|---|
| FastAPI app + auth + redaction | `src/customgpt_indexer/api.py` |
| Celery setup + task definitions + idempotency cache | `src/customgpt_indexer/celery_app.py`, `src/customgpt_indexer/tasks.py` |
| 4-step loop + cost tiers + budget interlock | `src/customgpt_indexer/agent/loop.py` |
| Polite-reclass defense (Layer 1 + Layer 2) | `src/customgpt_indexer/agent/classify.py` |
| LLM clients | `src/customgpt_indexer/agent/azure_client.py`, `src/customgpt_indexer/agent/anthropic_client.py` |
| Prompts | `src/customgpt_indexer/agent/prompts.py` |
| Deterministic survey tools | `src/customgpt_indexer/agent/tools.py` |
| Schema | `src/customgpt_indexer/models.py`, `schemas/init_v1.json` |
| Pluggable parsers | `src/customgpt_indexer/parsers/` |
| Bench (runner / CLI / scorers / calibration) | `src/customgpt_indexer/bench/` |
| Settings | `src/customgpt_indexer/settings.py` |

## What this architecture does **not** include

Out of scope per spec §9, deliberate:

- **Storage.** Flask/Laravel pick MySQL JSON column / S3 sidecar / Pinecone. We emit the payload; we don't persist it.
- **Embeddings.** Flask owns chunk-time and doc-summary embedding.
- **GraphRAG.** Our job is producing the entity-rich JSON GraphRAG consumes.
- **Cross-document similarity.** The cross-doc graph fields (`related_document_ids`, `parent_document_id`, `sibling_document_ids`, `cited_by_documents`, `entity_links`) were removed from `DocumentMetadata` in `903e7dd` — they were guaranteed-empty without a KB-level graph pass. `mentions_documents` is intra-doc only.
- **Builder UI.** Laravel.

These are real boundaries — when the spec disagrees with what the code does, the code wins, but the boundaries don't move.

## Next

- Why `init.md` looks the way it does: `why-init-md.md`.
- The injection-defense design: `prompt-injection-defense.md`.
- The judge calibration math: `llm-judge-and-calibration.md`.
