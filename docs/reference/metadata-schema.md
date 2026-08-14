# Metadata Schema (v1.0.0)

*Reference — every field in `DocumentMetadata`. Authoritative source: `src/customgpt_indexer/models.py` and `schemas/init_v1.json` (regenerate via `scripts/export_schema.py`).*

The schema is grouped into nine sections matching `docs/explanation/spec.md` §1. Bumping any required-field shape or any enum value is a `schema_version` break and triggers re-ingest.

The shape was tightened by the council acid-test (commit `903e7dd`): fields that were guaranteed-empty without a KB-level graph pass, or that the LLM reliably hallucinated, were removed. The "Removed in 903e7dd" subsection at the bottom of this page records what went and why.

## Conventions

- "Required" = required in the output. Many fields have safe defaults; required-without-default fields will fail Pydantic validation if the LLM omits them.
- "Owner" = `det` (deterministic from request), `survey` (deterministic from `_survey()` step), `llm` (LLM-extracted), `mixed` (LLM with deterministic fallback).
- All enums are stored as their string value (`use_enum_values=True`).

## §1.1 Identity & versioning

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `document_id` | string | yes | — | det | Stable across re-ingests; survives URL/filename changes. |
| `project_id` | int | yes | — | det | CustomGPT project. |
| `page_id` | int | yes | — | det | Existing Laravel `pages.id`. |
| `schema_version` | `"v1.0.0"` | yes | `"v1.0.0"` | det | Bump on schema break. |
| `pipeline_version` | string | yes | — | det | E.g. `indexer-poc@a1b2c3`. |
| `superseded_by` | string \| null | no | `null` | mixed | Set when a re-ingest replaces this doc. |

## §1.2 Provenance

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `source_type` | enum | yes | — | det | `pdf` / `docx` / `pptx` / `xlsx` / `txt` / `md` / `html` / `webpage` / `sitemap_entry` / `audio_transcript` / `video_transcript` / `image_ocr` / `email` / `structured_data` / `unknown`. |
| `source_uri` | string | yes | — | det | Original URL or `s3://...`. |
| `source_filename` | string \| null | no | `null` | det | If file upload. |
| `source_mimetype` | string | yes | — | det | |
| `source_bytes` | int ≥ 0 | yes | — | det | Pre-extraction file size. |
| `file_sha256` | string | yes | — | det | Dedup + change detection. |
| `extraction_tool` | string | yes | — | det | E.g. `pymupdf-1.23`, `python-docx`, `docling-2.0`. |
| `extraction_confidence` | float [0,1] | no | `1.0` | det | Per-extractor heuristic. |
| `original_format` | string | yes | — | det | E.g. `application/pdf`. |

## §1.3 Temporal

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `ingest_timestamp` | RFC3339 | yes | `now_utc()` | det | When the loop started. |
| `publication_date` | date \| null | no | `null` | llm | From PDF metadata, OG tags, sitemap `<lastmod>`. |
| `content_date_range` | `{start, end}` \| null | no | `null` | llm | Range covered by the *content* (not publication). |
| `last_modified` | RFC3339 \| null | no | `null` | llm | From source headers / file mtime. |
| `freshness_horizon` | enum | no | `evergreen` | llm | `evergreen` / `time_sensitive` / `dated`. |

## §1.4 Content semantics (LLM-extracted)

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `title` | string | yes | filename or `"Untitled"` | mixed | Best-available: PDF title → first heading → `<title>` → filename. |
| `authors` | string[] (≤10) | no | `[]` | llm | Hard cap at 10 names. If the source lists more, the array holds the first 10 in document order; the total goes in `authors_count`. |
| `authors_count` | int ≥ 0 | no | `0` | llm | Total author count as stated by the source. Equals `len(authors)` when ≤ 10; > 10 means `authors` is the first 10. |
| `language` | ISO 639-1 | no | `"en"` | llm | Detected. |
| `abstract` | string ≤ 280 | yes | — | llm | One-tweet summary. Smart-truncated on a sentence boundary if the LLM overshoots. |
| `summary_short` | string ≤ 600 | yes | — | llm | Two-sentence summary. Smart-truncated. |
| `summary_long` | string ≤ 2000 | yes | — | llm | Paragraph summary. Smart-truncated. |
| `document_type` | enum | yes | — | mixed | `contract` / `policy` / `report` / `blog_post` / `support_ticket` / `manual` / `faq` / `email_thread` / `meeting_notes` / `code` / `paper` / `news_article` / `landing_page` / `legal_filing` / `transcript` / `dataset` / `slide_deck` / `other`. Reconciled across LLM + title heuristic + classifier (F9). |
| `domain` | enum | yes | `general` | llm | `finance` / `legal` / `healthcare` / `engineering` / `marketing` / `hr` / `operations` / `research` / `customer_support` / `general`. |
| `topics` | string[] (≤8) | no | sanitized `existing_labels` | llm | Topic tags. Falls back to caller-supplied labels (sanitized) if LLM omits. |
| `keywords` | string[] (≤20) | no | `[]` | llm | BM25-friendly terms. |
| `entities` | object[] | no | `[]` | llm | See `Entity` sub-model below. Now carries an in-document `description`. |
| `claims` | object[] (≤50) | no | `[]` | llm | Typed structured facts; see `Claim` sub-model below. Replaces the prose `## Numbers, Dates & Facts` extraction. |
| `audience` | enum | no | `general_public` | llm | `internal` / `customer` / `developer` / `executive` / `legal` / `general_public`. |
| `intent` | enum | no | `inform` | llm | `inform` / `instruct` / `decide` / `persuade` / `record` / `sell`. |

### `Claim` (sub-model)

One typed fact extracted from the document. The whole point of `claims[]` is that a downstream agent can SQL-filter facts across a 10K-doc KB ("show all docs where any claim has subject containing `revenue` AND `period='Q1 2026'`") instead of grepping prose summaries.

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `subject` | string ≤ 200 | yes | — | What the claim is about — typically an entity or topic. |
| `predicate` | string ≤ 200 | yes | — | The relation or attribute. Lowercase `snake_case` preferred (`revenue`, `pass_at_1`, `expires`, `headcount`). |
| `value` | string ≤ 500 | yes | — | The value as a string. Preserves units / notation verbatim from the source (`$5M`, `77.9%`, `6.2× annualized`, `flat`). |
| `unit` | string ≤ 40 \| null | no | `null` | Optional canonical unit (`USD`, `tokens`, `%`, `GPU-hours`). `null` for non-numeric or self-describing values. |
| `period` | string ≤ 80 \| null | no | `null` | Time period the claim applies to (`Q1 2026`, `2026-04-15`, `FY2026`). `null` = timeless / unstated. |
| `source_section` | string ≤ 200 \| null | no | `null` | Heading from `outline[].heading` where the claim appears, exactly as written. Lets the agent jump to the supporting section without re-extracting. |
| `claim_type` | enum (`ClaimType`) | no | `fact` | `fact` / `benchmark` / `opinion` / `forward_looking` / `definition`. |
| `confidence` | float [0,1] | no | `1.0` | LLM's self-rated extraction confidence. Lower values flag claims the agent should verify against source. |

The LLM is told to keep the most load-bearing claims if the source has more than 50; the `max_length=50` validator is a hard cap as defense-in-depth.

### `Entity` (sub-model)

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `type` | enum (`EntityType`) | yes | — | `person` / `org` / `product` / `location` / `event` / `law` / `metric` / `date`. |
| `name` | string | yes | — | |
| `canonical_id` | string \| null | no | `null` | |
| `mentions` | int ≥ 1 | no | `1` | Approximate count. |
| `description` | string ≤ 200 \| null | no | `null` | One-line factual blurb in the context of THIS document — what role does the entity play here? Empty for entities mentioned only in passing. |

## §1.5 Structure

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `page_count` | int ≥ 0 | no | `0` | survey | Deterministic from the source (PyMuPDF page count for PDFs; else `0`). The LLM no longer emits this — it was hallucinating 89 pages on a 17-page PDF. |
| `word_count` | int ≥ 0 | no | `0` | survey | `len(text.split())`. |
| `token_count` | int ≥ 0 | no | `0` | survey | tiktoken cl100k_base. |
| `chunk_count` | int ≥ 0 | no | `0` | det | `len(req.chunks)`. |
| `outline` | object[] | no | `[]` | mixed | `{ level, heading, anchor?, span? }`. LLM-extracted with deterministic fallback. |
| `has_tables` | bool | no | `false` | survey | |
| `has_figures` | bool | no | `false` | survey | |
| `has_code` | bool | no | `false` | survey | |
| `has_math` | bool | no | `false` | survey | |
| `has_citations` | bool | no | `false` | survey | |

## §1.6 Quality & confidence

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `quality_tier` | enum | no | `medium` | llm | `canonical` / `high` / `medium` / `low` / `noise`. Forced to `low` on budget abort. |
| `noise_signals` | string[] | no | `[]` | llm | Includes `prompt_injection_attempted` (S8), `classification_overridden` (F9), `budget_aborted` (G3), `enum_coerced` (loop coerced an off-enum LLM value to the default rather than crashing the run). |
| `pii_flags` | string[] | no | `[]` | survey | Regex hits: `email`, `phone`, `ssn`, `credit_card`. |
| `safety_flags` | string[] | no | `[]` | llm | `nsfw` / `violence` / `legal_sensitive`. |
| `extraction_warnings` | string[] | no | `req.extraction_metadata.warnings` | det | Echoed from request. |
| `completeness` | float [0,1] | no | `1.0` | llm | LLM judgment of coverage. |

## §1.7 Relationships

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `mentions_documents` | string[] | no | `[]` | survey | F12: intra-doc references like `intra:section:§ 4.1` (capped at 30). The other graph-shaped relationship fields were removed in `903e7dd` — see "Removed" below. |

## §1.8 Agent hints

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `read_priority` | float [0,1] | no | `0.5` | llm | Composite score. |
| `reasoning_complexity` | enum | no | `moderate` | llm | `simple` / `moderate` / `complex`. |
| `requires_math_tool` | bool | no | `false` | survey | Mirror of `has_math`. Lets the agent's tool router read this directly without an LLM hallucination. |
| `requires_code_exec` | bool | no | `false` | survey | Mirror of `has_code`. |
| `requires_table_extraction` | bool | no | `false` | survey | Mirror of `has_tables`. |
| `time_to_read_minutes` | float ≥ 0 | no | `0.0` | survey | Word-count / 220 wpm. |
| `do_not_chunk` | bool | no | `false` | llm | For short FAQs / JSON schemas. |

## §1.9 Operational

| Field | Type | Required | Default | Owner | Notes |
|---|---|---|---|---|---|
| `access_level` | enum | no | `internal` | llm | `public` / `internal` / `restricted` / `confidential`. |
| `status` | enum | no | `active` | det | `active` / `archived` / `superseded` / `failed` / `human-edited`. |

The `init.md` token count and the per-task LLM cost no longer live on `DocumentMetadata` — see "Where the missing fields live now" below.

## Sub-model summary

```python
ContentDateRange = { start: date, end: date }
OutlineItem      = { level: int 1..6, heading: str, anchor?: str, span?: [int, int] }
Entity           = { type: enum, name: str, canonical_id?: str, mentions: int >= 1,
                     description?: str (<=200) }
Claim            = { subject: str, predicate: str, value: str,
                     unit?: str, period?: str, source_section?: str,
                     claim_type: enum, confidence: float [0,1] }
```

`OutlineItem.span` auto-coerces 3-item LLM drift (`[start, end, length]`) to `[start, end]` and treats 0/1-item spans as missing — see `_coerce_span` in `models.py`.

## Where the missing fields live now

Two fields were moved off `DocumentMetadata` because they're impossible to populate correctly at metadata-build time (the metadata is built BEFORE `init.md` is composed and BEFORE the per-call cost is known):

| Old field on `DocumentMetadata` | Now lives on | Notes |
|---|---|---|
| `init_md_token_count` | `GenerateResult.init_md_token_count` | Counted after Compose returns. |
| `cost_to_generate_usd` | `GenerationStats.cost_usd` | Historical generation cost, USD. Stays equal to the original cost on cache replay. See `GenerationStats.billable_cost_usd` and `cache_hit` for cache-replay accounting. |

See `api.md` for the full `GenerateResult` / `GenerationStats` shape.

## Removed in 903e7dd (council acid-test)

These fields were removed because they were empty in 4–5 of 5 sample artefacts, or because the LLM was reliably hallucinating them. They are NOT in the schema today; the LLM is not asked to produce them; and `extra="forbid"` will reject any payload that includes them.

| Removed field | Reason |
|---|---|
| `subtitle` | Always `null` in 5/5 sample artefacts. |
| `sentiment` | `null` in 4/5; only sometimes useful for `support_ticket` / `news_article`. |
| `key_sections` | Always a literal subset of `outline[].heading` — pure duplication. |
| `tags` | Subset of `topics + keywords` in 5/5 samples. |
| `boost_terms` | Subset of `keywords[:8]` in 5/5 samples. |
| `recommended_tools` | Category-error magnet (LLM listed the document's PRODUCTS as "tools"). Replaced by deterministic `requires_math_tool` / `requires_code_exec` / `requires_table_extraction` bools. |
| `parent_document_id` | Empty in 5/5 samples — needs a KB-level graph pass that doesn't exist yet. |
| `sibling_document_ids` | Same as above. |
| `related_document_ids` | Same as above. |
| `cited_by_documents` | Same as above. |
| `entity_links` | Same as above. |

The graph fields will return when a KB-level graph pass ships, with the typed sub-models it actually populates. They are not coming back as empty arrays.
