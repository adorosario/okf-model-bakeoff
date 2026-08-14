"""Schema sanity tests — runs without LLM access."""
from __future__ import annotations

from datetime import UTC, datetime

from customgpt_indexer.models import (
    DocumentMetadata,
    ExtractionMetadata,
    GenerateRequest,
    SourceDescriptor,
    TaskState,
    TaskStatusResponse,
)


def _minimal_metadata() -> DocumentMetadata:
    return DocumentMetadata(
        document_id="01HX000000000000000000",
        project_id=1,
        page_id=1,
        pipeline_version="indexer-poc@test",
        source_type="pdf",
        source_uri="s3://x/y",
        source_mimetype="application/pdf",
        source_bytes=100,
        file_sha256="0" * 64,
        extraction_tool="pymupdf",
        original_format="application/pdf",
        ingest_timestamp=datetime.now(tz=UTC),
        title="Sample",
        abstract="ab",
        summary_short="ss",
        summary_long="sl",
        document_type="report",
        domain="general",
    )


def test_metadata_minimal_validates() -> None:
    m = _minimal_metadata()
    assert m.schema_version == "v1.0.0"
    # Round-trip JSON serialization.
    j = m.model_dump_json()
    DocumentMetadata.model_validate_json(j)


def test_generate_request_validates() -> None:
    req = GenerateRequest(
        document_id="01HX000000000000000000",
        project_id=1,
        page_id=1,
        source=SourceDescriptor(
            type="docx",
            filename="x.docx",
            mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            bytes=10,
            sha256="0" * 64,
        ),
        full_text="hello world",
        extraction_metadata=ExtractionMetadata(tool="python-docx"),
    )
    assert req.full_text == "hello world"


def test_task_status_succeeded_serializes() -> None:
    t = TaskStatusResponse(task_id="tsk_x", status=TaskState.queued)
    assert t.result is None
    j = t.model_dump_json()
    assert "tsk_x" in j


def test_topics_max_length_enforced() -> None:
    """Schema cap: 8 topics max."""
    import pytest
    from pydantic import ValidationError

    base = _minimal_metadata().model_dump()
    base["topics"] = [f"t{i}" for i in range(9)]
    with pytest.raises(ValidationError):
        DocumentMetadata.model_validate(base)
