"""DocumentParser Protocol — the abstraction the caller picks per document."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ParseResult:
    """Output of a DocumentParser. Mirrors what extract scripts produce
    today, but adds structured signals that PyMuPDF can't surface."""

    full_text: str
    """The flattened plaintext, already in reading order."""

    structured: dict[str, Any] = field(default_factory=dict)
    """Optional structured representation — what Docling's DoclingDocument
    or Unstructured's elements list provides. Schema is parser-specific;
    callers that need it must check the `parser` key first."""

    page_count: int = 0
    word_count: int = 0
    has_tables: bool = False
    has_figures: bool = False
    has_code: bool = False
    has_math: bool = False
    extraction_warnings: list[str] = field(default_factory=list)
    extraction_confidence: float = 1.0
    parser_name: str = ""
    parser_version: str = ""


@runtime_checkable
class DocumentParser(Protocol):
    """A parser that converts raw bytes (with a known mime type) into a
    `ParseResult`. Implementations:

      - `pymupdf` — current default for PDFs
      - `python-docx` — for .docx
      - `docling` (next-sprint) — for hard PDFs with tables / multi-column
      - `langextract` (next-sprint) — adjunct, for structured field extraction
      - `unstructured` (next-sprint) — for element-list + hierarchical metadata
    """

    name: str
    """Stable name registered in the parser registry."""

    accepts_mimetypes: tuple[str, ...]
    """Mime types this parser handles (e.g. ('application/pdf',))."""

    def parse(self, *, payload: bytes, filename: str | None = None) -> ParseResult:
        """Convert raw bytes to a ParseResult. Must not block beyond
        ~30s; longer parses are the caller's problem to time-out."""
        ...


# ---------- registry ----------

_REGISTRY: dict[str, DocumentParser] = {}


def register_parser(parser: DocumentParser) -> None:
    """Add a parser to the registry. Replaces any prior parser with the
    same `name`."""
    if not isinstance(parser, DocumentParser):
        raise TypeError(f"parser does not satisfy DocumentParser protocol: {parser!r}")
    _REGISTRY[parser.name] = parser


def get_parser(name: str) -> DocumentParser:
    if name not in _REGISTRY:
        raise KeyError(
            f"no parser registered as {name!r}. "
            f"Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def list_parsers() -> list[str]:
    return sorted(_REGISTRY)
