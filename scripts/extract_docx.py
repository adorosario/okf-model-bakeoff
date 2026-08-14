"""Extract a .docx into a GenerateRequest JSON payload.

Usage:
    docker compose run --rm dev python scripts/extract_docx.py \\
        --input data/documents/foo.docx \\
        --document-id 01HX... --project-id 1 --page-id 100 \\
        --out data/extracted/foo.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import docx  # python-docx


def extract_text(path: Path) -> str:
    doc = docx.Document(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            style = (para.style.name or "").lower()
            if style.startswith("heading"):
                level = "".join(c for c in style if c.isdigit()) or "1"
                parts.append(f"{'#' * int(level)} {para.text.strip()}")
            else:
                parts.append(para.text.strip())
    return "\n\n".join(parts)


def build_payload(
    *,
    text: str,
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
            "type": "docx",
            "filename": path.name,
            "uri": f"file://{path.resolve()}",
            "mimetype": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "bytes": len(raw_bytes),
            "sha256": sha,
        },
        "full_text": text,
        "chunks": [],
        "existing_labels": [],
        "extraction_metadata": {
            "tool": "python-docx",
            "confidence": 1.0,
            "warnings": [],
        },
        "publication_hints": {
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
    text = extract_text(args.input)
    payload = build_payload(
        text=text,
        raw_bytes=raw,
        path=args.input,
        document_id=args.document_id,
        project_id=args.project_id,
        page_id=args.page_id,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({len(text)} chars, {len(text.split())} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
