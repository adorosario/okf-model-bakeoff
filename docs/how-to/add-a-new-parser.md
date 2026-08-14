# How to add a new parser

*How-to — implements the `DocumentParser` Protocol and registers it so a new source type or a stronger PDF backend slots into the pipeline without script rewrites.*

The pluggable-parser layer (`src/customgpt_indexer/parsers/`) decouples "extract text from bytes" from the rest of the pipeline. Today the registry contains exactly one parser: `pymupdf`. Docling, Unstructured, and LangExtract are the obvious next targets — each one is a single new file plus a side-effect import.

## Pre-reqs

- You can run the project (`docker compose run --rm dev pytest -k parser` should pass).
- You've read `src/customgpt_indexer/parsers/protocol.py` (≤ 80 lines) and `pymupdf_parser.py` (≤ 65 lines) for the reference impl.

## 1. Implement the Protocol

The Protocol (`parsers/protocol.py`) requires three things:

- `name: str` — registry key, e.g. `"docling"`.
- `accepts_mimetypes: tuple[str, ...]` — what mime types you handle.
- `parse(*, payload: bytes, filename: str | None = None) -> ParseResult` — convert bytes to a `ParseResult`.

`ParseResult` carries `full_text` (required), plus optional structured signals: `structured`, `page_count`, `word_count`, `has_tables`, `has_figures`, `has_code`, `has_math`, `extraction_warnings`, `extraction_confidence`, `parser_name`, `parser_version`.

Skeleton — `src/customgpt_indexer/parsers/docling_parser.py`:

```python
"""Docling parser — multi-column XY-Cut + table extraction via VLM."""
from __future__ import annotations

from customgpt_indexer.parsers.protocol import (
    DocumentParser,
    ParseResult,
    register_parser,
)


class DoclingParser:
    name = "docling"
    accepts_mimetypes = (
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    @property
    def parser_version(self) -> str:
        try:
            import docling
            return f"docling-{docling.__version__}"
        except Exception:
            return "docling-unknown"

    def parse(self, *, payload: bytes, filename: str | None = None) -> ParseResult:
        import io
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        source = io.BytesIO(payload)
        result = converter.convert(source=source, name=filename or "doc.pdf")
        doc = result.document

        full_text = doc.export_to_markdown()
        return ParseResult(
            full_text=full_text,
            structured={"docling_doc": doc.export_to_dict()},
            page_count=doc.num_pages(),
            word_count=len(full_text.split()),
            has_tables=any(t for t in doc.tables),
            has_figures=any(f for f in doc.pictures),
            extraction_warnings=[w.message for w in result.warnings],
            extraction_confidence=1.0,
            parser_name=self.name,
            parser_version=self.parser_version,
        )


# Register on module import — same pattern as pymupdf_parser.py.
register_parser(DoclingParser())
```

## 2. The registry pattern

Look at `parsers/protocol.py:_REGISTRY`. Three functions matter:

| Function | What it does |
|---|---|
| `register_parser(p)` | Calls `isinstance(p, DocumentParser)` (Protocol is `@runtime_checkable`) then `_REGISTRY[p.name] = p`. Replaces existing same-named parser. |
| `get_parser(name)` | Looks up by name; raises `KeyError` with the available names if missing. |
| `list_parsers()` | Sorted list of registered names. |

The Protocol uses `@runtime_checkable`, so duck-typed classes work — you don't have to inherit from anything. But if you forget `name` or `accepts_mimetypes`, `register_parser` will raise `TypeError`.

## 3. Wire side-effect registration

Parsers register themselves at module import. Two places need to import the new module so the side effect fires:

1. **The extract script** (e.g. `scripts/extract_pdf.py` does `import customgpt_indexer.parsers.pymupdf_parser  # noqa: F401  (registers)` before calling `get_parser("pymupdf")`). Add the same line for your new parser in any script that selects it.
2. **An auto-registration entry point** if you want `get_parser("docling")` to work without an explicit import elsewhere — add `from customgpt_indexer.parsers import docling_parser  # noqa: F401` at the top of `parsers/__init__.py`. (We deliberately don't auto-import everything today: heavy parsers like Docling pull large dependencies, so opt-in keeps cold-start cheap.)

## 4. Use it from a script

```python
import customgpt_indexer.parsers.docling_parser  # noqa: F401  (registers)
from customgpt_indexer.parsers import get_parser

parser = get_parser("docling")
result = parser.parse(payload=pdf_bytes, filename="report.pdf")
print(result.full_text[:500])
print(f"tables={result.has_tables}  pages={result.page_count}")
```

## 5. Test it

Add `tests/test_<name>_parser.py`. Mirror what `tests/test_tools.py` does for PyMuPDF heuristics — feed in a small fixture, assert `full_text`, `page_count`, and feature flags are sane. Don't assert byte-exact output — every parser drifts when its underlying library updates.

```python
def test_docling_parses_simple_pdf(tmp_path):
    import customgpt_indexer.parsers.docling_parser  # noqa
    from customgpt_indexer.parsers import get_parser

    parser = get_parser("docling")
    result = parser.parse(payload=(tmp_path / "fixture.pdf").read_bytes())
    assert result.full_text
    assert result.parser_name == "docling"
    assert result.page_count > 0
```

## What about LangExtract?

LangExtract is **not** a text-extraction parser — it's a structured-info extractor that would replace our Extract step's LLM call, not the byte-to-text step. It still goes behind a similar registry, but the protocol it satisfies is different (output is `dict[str, Any]` matching the LLM-owned slice of `DocumentMetadata`, not a `ParseResult`). Treat it as a separate-sprint design; the parser layer documented here is the one you change for new file formats.

## Common pitfalls

| Mistake | Symptom | Fix |
|---|---|---|
| Forgot the side-effect import | `KeyError: no parser registered as 'docling'` | Add `import customgpt_indexer.parsers.<your_module>` somewhere import-reachable. |
| `name` collides with `pymupdf` | New parser silently replaces the old one | Pick a distinct name; the registry takes the most-recently-registered. |
| Heavy imports at module load | Cold-start latency for unrelated CLIs | Push imports inside `parse()`; do it the way `PyMuPDFParser.parse` imports `pymupdf` lazily. |
| `parser_version` raises when the library isn't installed | Whole pipeline crashes | Wrap in `try/except` and return `"<name>-unknown"`. |

## Next

- The why: `../explanation/pluggable-parser-design.md`.
- Use your new parser from extraction: `extract-a-pdf.md`.
