"""Pluggable document-parser abstraction.

Today the project receives `full_text` already extracted by the caller
(Flask) using PyMuPDF / python-docx. As we hit harder enterprise
documents (multi-column PDFs, scanned/OCR, complex tables, slide decks),
we'll want to swap in stronger parsers per source_type:

  - **PyMuPDF** (current default) — fast, native-text PDFs, no OCR
  - **IBM Docling** — multi-column XY-Cut, table extraction, OCR via VLM
    (97.9% table accuracy in CVPR-2025 OmniDocBench)
  - **LangExtract** (Google) — structured-info extraction with source
    grounding (replaces our Extract step, not the text-extraction step)
  - **Unstructured.io** — element-based parsing with hierarchical metadata
  - **OpenDataLoader** — preserves multi-column reading order

This module declares the `DocumentParser` Protocol; concrete parsers
live in their own modules and are registered via a simple registry. The
caller (Flask sister repo) chooses the parser per-document via the
`extraction_metadata.tool` field in the request payload.

Status: scaffolding only. A `pymupdf_parser.py` reference impl is
provided so the protocol is exercised; Docling / LangExtract /
Unstructured implementations are next-sprint work.

References:
  - Docling: https://github.com/docling-project/docling (MIT, IBM)
  - LangExtract: https://github.com/google/langextract (Apache 2.0, Google)
  - Unstructured.io: https://github.com/Unstructured-IO/unstructured (Apache 2.0)
  - OpenDataLoader: https://github.com/opendataloader-project/opendataloader-pdf
  - OmniDocBench (CVPR 2025): https://github.com/opendatalab/OmniDocBench
"""
from __future__ import annotations

from customgpt_indexer.parsers.protocol import (
    DocumentParser,
    ParseResult,
    get_parser,
    list_parsers,
    register_parser,
)

__all__ = [
    "DocumentParser",
    "ParseResult",
    "get_parser",
    "list_parsers",
    "register_parser",
]
