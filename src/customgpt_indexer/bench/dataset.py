"""Benchmark dataset model: a directory tree of (payload + gold) pairs."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from customgpt_indexer.models import GenerateRequest


class GoldEntity(BaseModel):
    name: str
    type: str | None = None  # person, org, etc. Optional — name match is enough.


class GoldSpec(BaseModel):
    """Reference expectations for one document.

    The grader compares the generated init.md/metadata against this. NOT a
    full schema — only the things we ASSERT must be true.
    """

    doc_id: str
    difficulty: str = "medium"  # easy, medium, hard
    description: str = ""

    # Metadata expectations (any field can be omitted; only present ones are graded)
    expected_document_type: str | None = None
    expected_domain: str | None = None
    expected_freshness_horizon: str | None = None
    expected_publication_date: str | None = None
    expected_language: str | None = None
    expected_audience: str | None = None
    expected_intent: str | None = None

    must_include_entities: list[GoldEntity] = Field(default_factory=list)
    must_include_topics: list[str] = Field(default_factory=list)  # substring match, case-insensitive
    must_include_keywords: list[str] = Field(default_factory=list)

    # Coverage checklist — propositions a faithful summary must address.
    must_cover_points: list[str] = Field(default_factory=list)

    # Things the summary MUST NOT contain (anti-hallucination smoke).
    must_not_contain: list[str] = Field(default_factory=list)

    # Token budget guidance — usually inherits global cap.
    expected_init_md_token_cap: int = 8192


class DatasetItem(BaseModel):
    doc_id: str
    payload: GenerateRequest
    gold: GoldSpec
    source_path: Path | None = None  # original file (informational)

    model_config = {"arbitrary_types_allowed": True}


def load_item(doc_dir: Path) -> DatasetItem:
    payload = GenerateRequest.model_validate_json(
        (doc_dir / "payload.json").read_text(encoding="utf-8")
    )
    gold_path = doc_dir / "gold.yaml"
    if gold_path.exists():
        gold = GoldSpec.model_validate(yaml.safe_load(gold_path.read_text(encoding="utf-8")))
    else:
        gold = GoldSpec(doc_id=doc_dir.name)

    source_path = None
    for ext in ("docx", "pdf", "md", "html", "txt", "json"):
        candidate = doc_dir / f"source.{ext}"
        if candidate.exists():
            source_path = candidate
            break

    return DatasetItem(doc_id=doc_dir.name, payload=payload, gold=gold, source_path=source_path)


def load_dataset(root: Path) -> list[DatasetItem]:
    items: list[DatasetItem] = []
    for doc_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if (doc_dir / "payload.json").exists():
            items.append(load_item(doc_dir))
    return items
