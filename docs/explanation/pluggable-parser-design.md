# Pluggable Parser Design

*Explanation — why text extraction is an interface, why PyMuPDF is the default, and how Docling / LangExtract / Unstructured plug in without touching the loop.*

## The shape of the problem

The four-step agent loop (`Survey → Extract → Relate → Compose`) operates on a `GenerateRequest` whose `full_text` is already extracted. The caller (Flask, in production) decides how that text was extracted. This is a deliberate boundary: the loop's job is metadata + `init.md`, not byte-to-text.

But "the loop is downstream of extraction" is only useful if **switching extractors is cheap**. Today the project ships PyMuPDF for PDFs and `python-docx` for Word; tomorrow we want IBM's Docling for hard PDFs (multi-column papers, scanned legal filings, table-heavy reports). Hard-coding `import pymupdf` in five places makes that switch painful.

The pluggable-parser layer (`src/customgpt_indexer/parsers/`) solves the cheap-switch problem.

## The Protocol

`DocumentParser` is a Python `Protocol` (PEP 544) with three required attributes:

```python
class DocumentParser(Protocol):
    name: str
    accepts_mimetypes: tuple[str, ...]
    def parse(self, *, payload: bytes, filename: str | None = None) -> ParseResult: ...
```

`ParseResult` is a dataclass with `full_text` (required) plus optional structured signals: `structured` (parser-specific dict — e.g. Docling's DoclingDocument or Unstructured's element list), page/word counts, feature flags, warnings, parser identification.

The Protocol is `@runtime_checkable`. A duck-typed class satisfies it; nothing has to inherit from a base class. This matters because parsers come from many vendors with their own object models — forcing inheritance would be hostile to integration.

The interface is INTENTIONALLY minimal. We don't expose:

- Streaming/chunked parsing — parsers either return everything or fail. A 30-second budget is the docstring contract.
- Async — most extraction libraries are CPU-bound C extensions; an async API would be theatre.
- Configuration — knobs go in the parser constructor, not the protocol. A `DoclingParser(use_vlm=True)` is just a different instance with the same `parse()` signature.
- Per-page methods — the loop doesn't need them. Per-page artefacts go in `structured` for parsers that produce them.

## The registry pattern

`_REGISTRY: dict[str, DocumentParser]` lives in `parsers/protocol.py`. Three functions:

- `register_parser(p)` — runtime checks `isinstance(p, DocumentParser)` then `_REGISTRY[p.name] = p`.
- `get_parser(name)` — keyed lookup; raises `KeyError` listing the registered names.
- `list_parsers()` — sorted list.

Parsers register **at module import time**, as a side effect:

```python
# parsers/pymupdf_parser.py — last line:
register_parser(PyMuPDFParser())
```

A caller picks a parser by importing the module (which fires the side effect) and then calling `get_parser`:

```python
import customgpt_indexer.parsers.pymupdf_parser  # noqa: F401  (registers)
from customgpt_indexer.parsers import get_parser

parser = get_parser("pymupdf")
result = parser.parse(payload=raw_bytes, filename="report.pdf")
```

The `noqa: F401` is intentional. Linters complain that the import is "unused" — but it's the import itself that does the work.

## Why side-effect registration

Three alternatives we rejected:

1. **Auto-discovery via `pkgutil.iter_modules` over `parsers/`.** Cold-start cost: importing every parser pulls every parser's heavy dependency (PyMuPDF, Docling's torch, Unstructured's NLTK data). A dev running `python -m customgpt_indexer.bench.cli` shouldn't have to wait for Docling to spin up.
2. **Entry-points via `pyproject.toml`'s `[project.entry-points]`.** Real solution at scale. Heavy for a project with two parsers; fine in production with 10+. We'll move here when we have more than four.
3. **Explicit central registration** in a `parsers/__init__.py:__init__()` block. Tightly couples the package init to every parser; defeats the "drop a new parser as one file" property.

Side-effect-on-import gives us "import what you need" — `extract_pdf.py` imports `pymupdf_parser`, `extract_docling.py` imports `docling_parser`, neither has to know about the other.

## Why PyMuPDF is the default

PyMuPDF is the right boring choice for the POC:

- **Native text extraction.** Most PDFs an enterprise customer pastes are native-text (exports from Word, Google Docs, generated reports). PyMuPDF reads the embedded text directly; no OCR cost, no LLM cost, deterministic output.
- **Fast.** Single-digit milliseconds per page on the kind of PDFs we see in practice.
- **No external services.** Docling can OCR via a VLM call; we'd want that opt-in, not the default.
- **Already in the dependency tree.** Adding it didn't change the deploy story.
- **Reasonable structural signals.** `page.find_tables()` (heuristic), `page.get_images()` for figures, `doc.metadata` for PDF-native title/author/date.

It also has known limits:

- Multi-column papers come out as interleaved text in row order. Docling's XY-Cut algorithm fixes this.
- Tables are detected (boolean) but not extracted as cells. Docling extracts cell-level data with ~97.9% accuracy on OmniDocBench.
- Scanned PDFs return empty `full_text`. PyMuPDF doesn't OCR.
- Code blocks and math are flagged `False` unconditionally — PyMuPDF can't reliably detect either. The Survey step catches some of this from raw text features.

When a customer's documents fall into one of those buckets, swap parsers. That's the point.

## The Docling / LangExtract / Unstructured path

These are next-sprint work. The shape:

- **Docling (IBM, MIT-licensed).** Replaces PyMuPDF for hard PDFs (multi-column, scanned, table-heavy). Same Protocol. New module `parsers/docling_parser.py`; new fixture set in `tests/`; new dependency in `pyproject.toml`. The how-to walks through the integration: `../how-to/add-a-new-parser.md`.
- **LangExtract (Google, Apache 2.0).** **Different protocol.** LangExtract is a structured-info extractor — it replaces our Extract LLM call's job, not the byte-to-text step. It would slot behind a *separate* registry (something like `extractors/`) where the Protocol is "given `full_text`, return `dict[str, Any]` matching the LLM-owned slice of `DocumentMetadata`." We haven't designed that registry yet. Lumping it under the parser layer would be a category error.
- **Unstructured.io (Apache 2.0).** Element-based parsing with hierarchical metadata. Same Protocol as Docling. Useful where Docling's table extraction is overkill but PyMuPDF's flat text loses too much structure (slide decks, emails with quoted threads).
- **OpenDataLoader.** Preserves multi-column reading order without Docling's heavier infrastructure. Same Protocol.

The point is: each of these is **one new file** plus a side-effect import. The loop, the schema, the API, and the bench don't move.

## What the Protocol does NOT promise

- **Equivalent output across parsers.** Different parsers produce different `full_text` for the same bytes. That's not a bug — it's the parser's value-add. The bench dataset pins parser identity per fixture so scoring is comparable.
- **Schema for `structured`.** Each parser's `structured` dict is parser-specific. Consumers MUST check `parser_name` first. We don't normalize this because the whole point is to surface parser-specific richness (DoclingDocument, Unstructured's element list).
- **Determinism.** A future VLM-backed parser like Docling-with-OCR is non-deterministic by design. The Protocol doesn't try to fight that.

## Surface area is small on purpose

Look at `parsers/protocol.py` — under 80 lines. There's room here for sophisticated abstractions: configurable retries, parser pipelines, fallback chains, content-aware parser selection. We've resisted all of them because:

1. The cost of a bad abstraction at this layer compounds (every parser pays for it).
2. The customer's real ask is "swap PyMuPDF for Docling on hard PDFs," not "build a parser orchestration framework."
3. Anything sophisticated can live ABOVE the Protocol — a `RouteByMimeType` class that consults `accepts_mimetypes` and dispatches to the right parser, for example. We don't need it yet, and it doesn't change the Protocol.

YAGNI is the rule here. The Protocol locks in the minimum that lets a new parser drop in as one file.

## Where to look

- `src/customgpt_indexer/parsers/protocol.py` — the Protocol, ParseResult, registry.
- `src/customgpt_indexer/parsers/pymupdf_parser.py` — the reference impl.
- `src/customgpt_indexer/parsers/__init__.py` — package surface and the rationale comment.
- `scripts/extract_pdf.py` — how a caller uses the registry.

## Next

- The recipe for adding one: `../how-to/add-a-new-parser.md`.
- Where this fits in the larger flow: `architecture.md`.
