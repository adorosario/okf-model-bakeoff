"""Extract a .pdf into a GenerateRequest JSON payload via PyMuPDF.

Usage:
    docker compose run --rm dev python scripts/extract_pdf.py \\
        --input data/sample.pdf \\
        --document-id 01HX... --project-id 1 --page-id 200 \\
        --out data/extracted/sample.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pymupdf


def extract_text(path: Path) -> tuple[str, dict]:
    """F12 fix: route through the pluggable-parser registry instead of
    calling pymupdf directly. Adding Docling later becomes a registry
    swap, not a script rewrite."""
    import customgpt_indexer.parsers.pymupdf_parser  # noqa: F401  (registers)
    from customgpt_indexer.parsers import get_parser

    parser = get_parser("pymupdf")
    raw = path.read_bytes()
    result = parser.parse(payload=raw, filename=path.name)

    # Pull PDF metadata directly (parser-agnostic protocol doesn't expose
    # PDF-specific metadata; we still fetch it from pymupdf for now).
    doc = pymupdf.open(str(path))
    meta = {
        "page_count": result.page_count or doc.page_count,
        "pdf_title": doc.metadata.get("title"),
        "pdf_author": doc.metadata.get("author"),
        "pdf_date": doc.metadata.get("creationDate") or doc.metadata.get("modDate"),
        "parser_name": result.parser_name,
        "parser_version": result.parser_version,
    }
    doc.close()
    return result.full_text, meta


def build_payload(
    *,
    text: str,
    pdf_meta: dict,
    raw_bytes: bytes,
    path: Path,
    document_id: str,
    project_id: int,
    page_id: int,
) -> dict:
    sha = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "document_id": document_id,
        "project_id": project_id,
        "page_id": page_id,
        "source": {
            "type": "pdf",
            "filename": path.name,
            "uri": f"file://{path.resolve()}",
            "mimetype": "application/pdf",
            "bytes": len(raw_bytes),
            "sha256": sha,
        },
        "full_text": text,
        "chunks": [],
        "existing_labels": [],
        "extraction_metadata": {
            "tool": "pymupdf",
            "confidence": 1.0,
            "warnings": [],
        },
        "publication_hints": {
            "pdf_title": pdf_meta.get("pdf_title"),
            "pdf_author": pdf_meta.get("pdf_author"),
            "pdf_date": pdf_meta.get("pdf_date"),
            "file_mtime": datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(),
        },
        "context": {"project_kb_size": 1, "siblings_hint": []},
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--document-id", required=True)
    p.add_argument("--project-id", required=True, type=int)
    p.add_argument("--page-id", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    raw = args.input.read_bytes()
    text, pdf_meta = extract_text(args.input)
    payload = build_payload(
        text=text,
        pdf_meta=pdf_meta,
        raw_bytes=raw,
        path=args.input,
        document_id=args.document_id,
        project_id=args.project_id,
        page_id=args.page_id,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({pdf_meta['page_count']} pages, {len(text.split())} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
