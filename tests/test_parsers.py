"""Tests for the pluggable-parser abstraction."""
from __future__ import annotations

import io

import pytest

from customgpt_indexer.parsers import (
    DocumentParser,
    ParseResult,
    get_parser,
    list_parsers,
    register_parser,
)


def test_pymupdf_parser_registered() -> None:
    """The default PyMuPDF parser registers on module import."""
    import customgpt_indexer.parsers.pymupdf_parser  # noqa: F401
    assert "pymupdf" in list_parsers()


def test_get_parser_unknown_raises_keyerror() -> None:
    with pytest.raises(KeyError, match="no parser registered"):
        get_parser("nonexistent-parser")


def test_register_rejects_non_protocol_objects() -> None:
    class NotAParser:
        pass
    with pytest.raises(TypeError):
        register_parser(NotAParser())  # type: ignore[arg-type]


def test_pymupdf_parser_round_trips_a_real_pdf() -> None:
    """End-to-end: synthesize a tiny PDF, parse through the protocol,
    assert text is recoverable."""
    import pymupdf
    p = get_parser("pymupdf")
    assert isinstance(p, DocumentParser)

    # Build a tiny in-memory PDF
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Hello, parser protocol world.", fontsize=11)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    raw = buf.getvalue()

    result: ParseResult = p.parse(payload=raw, filename="hello.pdf")
    assert "Hello, parser protocol world" in result.full_text
    assert result.page_count == 1
    assert result.parser_name == "pymupdf"
    assert result.parser_version.startswith("pymupdf-")


def test_protocol_dataclass_defaults() -> None:
    r = ParseResult(full_text="hi")
    assert r.full_text == "hi"
    assert r.structured == {}
    assert r.has_tables is False
    assert r.extraction_warnings == []
    assert r.extraction_confidence == 1.0
