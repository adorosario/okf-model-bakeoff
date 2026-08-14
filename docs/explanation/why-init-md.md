# Why `init.md`?

*Explanation — the gap in v3, the Karpathy LLM-wiki gist, the Anthropic Contextual Retrieval result, RAPTOR's level-1 nodes, and what the agent team endorsed in an internal design review.*

This document explains the motivation. The artefact's structure is in `../reference/init-md-template.md`; the schema is in `../reference/metadata-schema.md`; the architecture is in `architecture.md`. Read this one if you want to understand **why this exists at all**.

## The problem v3 has today

CustomGPT.ai stores chunk-level artefacts: text + a `text-embedding-ada-002` vector + a thin Pinecone metadata payload (`page_id`, `section`, `token_length`, `section_patterns`). When the v3 agent works against a 10,000-document KB it has **no document-level view** of the corpus. It can only sample chunks via vector search.

This breaks four things:

1. **No KB-wide reasoning.** "Show all contracts expiring in Q3" is impossible — there's no per-doc structured metadata to filter on. The agent can't answer the question because the only artefacts in the KB are 192-token chunks; the concept of "a contract" doesn't exist there.
2. **No big-picture context.** Even after retrieving chunks, the agent doesn't know what the surrounding document is *about*. A passage from "ACME's Q1 2026 earnings report" reads identical to a passage from "ACME 2024 marketing FAQ" — the chunk doesn't carry that context.
3. **No temporal grounding.** Alden's example: a query for "what does Chip Hazard believe in" pulls a 15-year-old blog post because there's no concept of `content_date` vs `publication_date`. The chunk has no temporal signal beyond what the body text accidentally contains.
4. **No cross-references.** the agent team's "deepdive" / "file analyst" tools — particularly for batches like `ticket1.md` … `ticket25.md` — need to discover that documents belong together. With chunk-only storage, sibling-batch discovery is heuristic at best.

There's a fifth, more painful issue: `app/labeling/string_labels_generator.py` **already produces** 10 semantic labels per document. The labels are generated, used briefly, and thrown away. They aren't persisted to Pinecone or MySQL. We've been paying the labeling LLM cost and then deleting the output.

## Karpathy's LLM wiki

Andrej Karpathy posted a gist (https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) suggesting that LLM-aware systems should maintain a structured, LLM-maintained markdown artefact per source. Not an embedding, not a chunk — an actual markdown file with structure an LLM can read and a human can edit.

The argument has three legs:

- **An agent that sees one well-structured `init.md` summary outperforms an agent that sees N raw chunks** for "what is this document?" questions. Token-for-token, the summary is denser signal.
- **The artefact is git-able and human-editable.** A builder can fix a wrong abstract by hand; the system flags it `status: human-edited` and stops auto-regenerating. Chunks in Pinecone don't admit this workflow.
- **It composes.** A KB of 10K `init.md` files is itself a corpus you can search, filter, and reason over — turning the KB from a bag of chunks into a navigable file system.

An internal design review endorsed this pattern, naming the per-page artefact `init.md` and pointing out that:

> "We need a way for the agent to look at a document at-a-glance and decide whether to read more — chunk-level retrieval can't do that. An `init.md` per page is the right level."
>
> — internal design review

The 8K-token cap on `init.md` came from the same discussion: anything larger defeats the at-a-glance purpose; anything smaller can't carry the structural detail an agent needs.

## Anthropic Contextual Retrieval

Anthropic published "Introducing Contextual Retrieval" (https://www.anthropic.com/news/contextual-retrieval) in late 2024. The headline result: prepending a 50–100 token "context prefix" to each chunk before embedding it cuts retrieval errors by ~67%. The prefix is a synthesized sentence like:

> "This chunk is from Acme Corp's Q1 2026 earnings report, in the Revenue section, discussing FY26 guidance."

The mechanism is straightforward — the prefix gives the embedding model real information about the chunk's context, which the chunk itself often elides.

`init.md`'s **TL;DR** + **Key Takeaways** sections do exactly this work for the document level. The first 200 tokens of every `init.md` carry the document's context prefix in synthesized form. When v2 wires per-chunk contextualization (Flask owns that — out of scope here), it can derive each chunk's prefix from the parent `init.md` rather than re-synthesizing.

This is why `init.md`'s structure is fixed and front-loaded: the cheapest place to put "what this document is about" is the place an embedding model is most likely to read.

## RAPTOR level-1 nodes

The RAPTOR paper (Sarthi et al., 2024 — "Recursive Abstractive Processing for Tree-Organized Retrieval") proposes a tree of summaries: leaves are chunks; internal nodes are LLM-summarized clusters of children. At query time the retriever can pick the right level for the question — coarse for "what is this corpus about?", fine for "what does §4.1 say?".

`init.md`'s **Per-Section Summaries** are RAPTOR's level-1 nodes for a single document. Each one is a 2–5 sentence summary of one major section, addressable by heading. An agent doing "explore" can `cat init.md` and read just the section summaries; an agent doing "drill" can use those summaries to decide which raw chunks to retrieve.

The deeper RAPTOR construction (level-2 nodes summarizing groups of sections, etc.) is out of scope. For a single doc, level-1 is sufficient — at the corpus level, the `init.md` itself BECOMES a level-1 node when v2 builds the corpus tree.

## What `init.md` solves for v3 (concretely)

Putting the three influences together against the four problems:

| Problem | What `init.md` provides |
|---|---|
| No KB-wide reasoning | YAML frontmatter with structured fields, queryable from MySQL JSON / Pinecone metadata / S3 sidecar / GraphRAG. "All contracts expiring in Q3 with `quality_tier: canonical`" is a JSON filter; "all docs with a claim where `subject` contains `revenue` AND `period='Q1 2026'`" is a SQL filter over `claims[]`. |
| No big-picture context | TL;DR + Key Takeaways carry the Anthropic-style context prefix at the top of every doc. |
| No temporal grounding | `publication_date` (when published) is distinct from `content_date_range` (period the content covers). The 15-year-old blog post about Chip Hazard now has both, and the agent can filter on either. |
| No cross-references | `mentions_documents` carries intra-doc references (`intra:section:§ 4.1`) the survey step finds. KB-level cross-references (parent / sibling / related / cited-by / entity-link) were removed in the `903e7dd` cleanup — see "What we removed and why" below. |

Plus the labeling-cost recovery: `existing_labels` from `string_labels_generator.py` are now consumed as a topics seed (sanitized — S5 — so directive-shaped labels don't escape) instead of regenerated.

## Typed claims, not prose facts

The single highest-value field added in the council acid-test is `claims[]` — a list of typed structured facts that replaces the prose `## Numbers, Dates & Facts` section:

```json
{
  "subject": "DeepSeek-R1",
  "predicate": "pass_at_1",
  "value": "79.8",
  "unit": "%",
  "period": "AIME 2024",
  "source_section": "4. Experiment",
  "claim_type": "benchmark",
  "confidence": 1.0
}
```

The mechanism is the same one that makes the frontmatter useful: structure the agent can filter on, instead of prose the agent has to grep. With prose facts the agent can answer "what did this doc say about revenue?" only by reading the prose; with `claims[]` the agent can answer "show every doc in the KB where any claim's subject contains `revenue` and `period='Q1 2026'`" with a SQL `WHERE`. Across a 10K-doc KB that's the difference between feasible and infeasible.

Right-shape vs wrong-shape examples and the full extraction contract live in `agent/prompts.py:EXTRACT_SYSTEM`. The LLM is told to keep the most load-bearing claims if the source has more than 50; the schema validator hard-caps at 50 as defense-in-depth.

## The tiny-doc bypass: a deliberate cost/quality tradeoff

The same council acid-test that added `claims[]` also flagged a real-world antipattern: a 69-word adversarial sales memo (135 source tokens) was generating 1,754 tokens of `init.md` — a 25× inflation. The Compose summarization added no information; it just restated the same five facts five different ways.

The bypass: documents shorter than `settings.tiny_doc_inline_threshold` (default 500 tokens) skip the Compose LLM call entirely. The `init.md` is built deterministically from frontmatter + title + the source verbatim + caveats. The agent reads the raw source faster, and for free.

This is a tradeoff, not a free win. We give up the structured `## Key Takeaways` section in exchange for skipping ≈$0.04 + ≈60 s/doc on `xhigh` and avoiding restatement noise. For tiny docs the structured frontmatter (`document_type`, `domain`, `claims[]`, `entities[]`) already carries enough signal for an agent to decide whether to read further; the verbatim source IS the per-section summary.

Two safety carve-outs run the full Compose path even below the threshold: docs with `prompt_injection_attempted` (verbatim inlining would copy injection tokens into the artefact) and docs with `enum_coerced` (the metadata is already shaky, so a paraphrased Compose pass is safer than verbatim source).

Implementation: `loop._render_tiny_doc_init_md`. Threshold tuning: `../reference/settings.md`.

## What we removed and why

The council acid-test (output pass over 5 sample artefacts) flagged a tier of fields that were guaranteed-wrong-by-construction or guaranteed-empty without infrastructure that doesn't exist in this indexer. They were removed in `903e7dd`:

- `subtitle`, `sentiment` — empty in 4–5 of 5 samples; agents that want them can re-extract.
- `key_sections`, `tags`, `boost_terms` — pure subsets of `outline[].heading`, `topics + keywords`, and `keywords[:8]` respectively. Duplication, not signal.
- `recommended_tools` — category-error magnet (the LLM listed the document's PRODUCTS as "tools"). Replaced by deterministic `requires_math_tool` / `requires_code_exec` / `requires_table_extraction` bools that mirror the survey's `has_*` flags.
- `parent_document_id`, `sibling_document_ids`, `related_document_ids`, `cited_by_documents`, `entity_links` — the graph fields. All empty in 5/5 samples because no part of this indexer populates them. They need a separate KB-level graph pass that lives on the Flask side. They will return when that pass ships, with the typed sub-models it actually populates — not as empty arrays in the meantime.
- `init_md_token_count` and `cost_to_generate_usd` on `DocumentMetadata` — both are guaranteed-wrong inside the YAML frontmatter (the metadata is built BEFORE Compose runs and BEFORE the per-call cost is known). They live on `GenerateResult.init_md_token_count` and `GenerationStats.cost_usd` respectively, where they're populated at the point in time when they're actually known.

The principle: a metadata field that's wrong-by-construction or empty-in-practice is worse than no field. It teaches the consuming agent to ignore the field, which generalizes to ignoring fields that do carry signal. Better to ship a smaller, honest schema and grow it back as the infrastructure that populates new fields actually ships.

## Why a markdown file specifically

Three alternatives we considered:

- **Pure JSON.** Loses the prose. The body sections (TL;DR, Per-Section Summaries, Caveats) are READ by both humans and LLMs; markdown is the medium.
- **HTML.** Heavier, no advantage. LLMs read markdown more reliably.
- **Hybrid (frontmatter JSON + markdown body).** This is what we shipped. The YAML frontmatter is JSON-equivalent (every field is JSON-serializable per `models.py`); the body is markdown. Best of both.

Builder editability is the kicker. A builder fixing a wrong fact in the body keeps the structural fields; a builder fixing a wrong topic in the frontmatter keeps the body. JSON-only loses the body; HTML-only is awkward to hand-edit.

## What it doesn't try to do

`init.md` is **not** a replacement for the chunks. The chunk-level RAG path still works — `init.md` adds a doc-level path on top. If `init.md` generation fails, chunk RAG continues; only the doc-level features degrade gracefully. This is the "purely additive" property in spec §3.1.

It's also **not** the storage decision. Spec §4 lists three options (hybrid, Pinecone-only, MySQL-only); none of them are this repo's choice. We emit the `(metadata, init_md)` payload; Flask/Laravel decide where to write it.

## Where this leaves us

The minimum bar for v3 is "the agent can list, filter, read, and cross-reference the KB." `init.md` is the artefact that makes all four verbs cheap. Once it exists at ingest time, v3's prompt can include:

> "You have access to a tool that returns the `init.md` for any document_id, plus structured queries over their metadata."

That single tool subsumes a large fraction of what current v3 does with chunk retrieval — and unlocks the queries chunk retrieval CANNOT answer.

## Where to look

- `src/customgpt_indexer/agent/prompts.py:COMPOSE_SYSTEM` — the actual template the LLM follows.
- `src/customgpt_indexer/agent/loop.py:_call_compose` — the Compose call.
- `docs/explanation/spec.md` — the full design context, with the Karpathy / Anthropic / RAPTOR references and the agent team's endorsement quoted.
- an internal design review — the source transcript for the internal design review (gitignored; internal).

## Next

- The artefact's exact structure: `../reference/init-md-template.md`.
- The architecture that produces it: `architecture.md`.
- The 55-field schema embedded in the frontmatter: `../reference/metadata-schema.md`.
