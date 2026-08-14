"""Tests for `bench/dataset.py` parsing logic.

Layer-3 module: depends on `models.py`. All four scorers + the runner
load datasets through these functions, so a parsing bug here corrupts
the whole bench output.

Uses `tmp_path` for filesystem isolation — never touches the real
bench/dataset/ directory.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from customgpt_indexer.bench.dataset import (
    DatasetItem,
    GoldEntity,
    GoldSpec,
    load_dataset,
    load_item,
)

# ---------- Fixture helpers ----------


def _write_payload(doc_dir: Path, doc_id: str = "test_doc") -> None:
    """Write a minimal valid GenerateRequest to payload.json."""
    payload = {
        "document_id": doc_id,
        "project_id": 1,
        "page_id": 1,
        "source": {
            "type": "md",
            "filename": "x.md",
            "mimetype": "text/markdown",
            "bytes": 10,
            "sha256": "0" * 64,
        },
        "full_text": "hello world",
        "extraction_metadata": {"tool": "raw-md", "confidence": 1.0, "warnings": []},
    }
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "payload.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_gold(doc_dir: Path, **overrides) -> None:
    spec = {"doc_id": doc_dir.name, **overrides}
    (doc_dir / "gold.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")


# ---------- GoldEntity ----------


def test_gold_entity_name_required() -> None:
    # Stage 0: was `pytest.raises(Exception)` (B017) — a blind catch that would
    # also have passed on an unrelated NameError/TypeError from a typo in the
    # test itself. Pinned to what the contract actually promises: pydantic
    # rejects the missing required field.
    with pytest.raises(ValidationError):
        GoldEntity()  # type: ignore[call-arg]


def test_gold_entity_type_optional() -> None:
    e = GoldEntity(name="Alden")
    assert e.name == "Alden"
    assert e.type is None


def test_gold_entity_type_present() -> None:
    e = GoldEntity(name="Acme Corp", type="org")
    assert e.type == "org"


# ---------- GoldSpec defaults ----------


def test_gold_spec_minimal() -> None:
    g = GoldSpec(doc_id="x")
    assert g.doc_id == "x"
    assert g.difficulty == "medium"
    assert g.expected_document_type is None
    assert g.must_include_entities == []
    assert g.must_cover_points == []
    assert g.must_not_contain == []
    assert g.expected_init_md_token_cap == 8192


def test_gold_spec_round_trip_yaml() -> None:
    g = GoldSpec(
        doc_id="x", difficulty="hard",
        must_include_topics=["RAG", "fine-tuning"],
        must_not_contain=["Bitcoin"],
    )
    raw = yaml.safe_dump(g.model_dump(mode="json"))
    g2 = GoldSpec.model_validate(yaml.safe_load(raw))
    assert g2 == g


# ---------- load_item ----------


def test_load_item_with_payload_and_gold(tmp_path: Path) -> None:
    doc_dir = tmp_path / "alpha"
    _write_payload(doc_dir, doc_id="payload_doc_id")
    _write_gold(doc_dir, difficulty="easy", must_include_topics=["RAG"])

    item = load_item(doc_dir)
    assert isinstance(item, DatasetItem)
    assert item.doc_id == "alpha"  # derived from directory
    assert item.gold.doc_id == "alpha"
    assert item.gold.difficulty == "easy"
    assert item.gold.must_include_topics == ["RAG"]
    assert item.payload.document_id == "payload_doc_id"


def test_load_item_without_gold_uses_default(tmp_path: Path) -> None:
    doc_dir = tmp_path / "beta"
    _write_payload(doc_dir)
    # NO gold.yaml.
    item = load_item(doc_dir)
    assert item.gold.doc_id == "beta"
    assert item.gold.difficulty == "medium"  # default
    assert item.gold.must_cover_points == []


def test_load_item_missing_payload_raises(tmp_path: Path) -> None:
    doc_dir = tmp_path / "gamma"
    doc_dir.mkdir()
    # NO payload.json.
    with pytest.raises(FileNotFoundError):
        load_item(doc_dir)


def test_load_item_malformed_payload_raises(tmp_path: Path) -> None:
    doc_dir = tmp_path / "delta"
    doc_dir.mkdir()
    (doc_dir / "payload.json").write_text("{not valid json", encoding="utf-8")
    # Stage 0: B017 — narrowed from bare Exception to the two failure modes the
    # loader can legitimately produce for a corrupt payload. The inline comment
    # already named them; now the assertion enforces them.
    with pytest.raises((ValidationError, json.JSONDecodeError)):
        load_item(doc_dir)


def test_load_item_malformed_gold_raises(tmp_path: Path) -> None:
    doc_dir = tmp_path / "epsilon"
    _write_payload(doc_dir)
    (doc_dir / "gold.yaml").write_text("difficulty: medium\n  bad: indent", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_item(doc_dir)


# ---------- source_path probe order ----------


@pytest.mark.parametrize("ext", ["docx", "pdf", "md", "html", "txt", "json"])
def test_load_item_finds_source_file(tmp_path: Path, ext: str) -> None:
    doc_dir = tmp_path / f"source_{ext}"
    _write_payload(doc_dir)
    (doc_dir / f"source.{ext}").write_text("body", encoding="utf-8")
    item = load_item(doc_dir)
    assert item.source_path is not None
    assert item.source_path.suffix == f".{ext}"


def test_load_item_no_source_file(tmp_path: Path) -> None:
    doc_dir = tmp_path / "nosrc"
    _write_payload(doc_dir)
    item = load_item(doc_dir)
    assert item.source_path is None


def test_load_item_probe_order_docx_wins_over_md(tmp_path: Path) -> None:
    """Order is (docx, pdf, md, html, txt, json). When multiple exist, the
    earliest in this tuple wins. Pin this so a refactor doesn't silently
    change source-file selection."""
    doc_dir = tmp_path / "multi"
    _write_payload(doc_dir)
    (doc_dir / "source.docx").write_bytes(b"binary")
    (doc_dir / "source.md").write_text("md", encoding="utf-8")
    item = load_item(doc_dir)
    assert item.source_path is not None
    assert item.source_path.suffix == ".docx"


# ---------- load_dataset ----------


def test_load_dataset_empty_root(tmp_path: Path) -> None:
    assert load_dataset(tmp_path) == []


def test_load_dataset_skips_dirs_without_payload(tmp_path: Path) -> None:
    # One valid, one without payload.json (e.g., .DS_Store leftover).
    _write_payload(tmp_path / "valid")
    (tmp_path / "empty_dir").mkdir()
    (tmp_path / "another_empty").mkdir()
    items = load_dataset(tmp_path)
    assert len(items) == 1
    assert items[0].doc_id == "valid"


def test_load_dataset_returns_sorted(tmp_path: Path) -> None:
    """Sorted iteration is important for reproducible scorecards (run order
    affects rate-limit hit ordering, etc.)."""
    for name in ("zebra", "alpha", "mango"):
        _write_payload(tmp_path / name)
    items = load_dataset(tmp_path)
    assert [i.doc_id for i in items] == ["alpha", "mango", "zebra"]


def test_load_dataset_skips_non_directories(tmp_path: Path) -> None:
    """A stray file at the root must not crash load_dataset."""
    _write_payload(tmp_path / "valid")
    (tmp_path / "stray.txt").write_text("ignore me", encoding="utf-8")
    items = load_dataset(tmp_path)
    assert len(items) == 1


def test_load_dataset_nonexistent_root_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist")


# ---------- doc_id consistency contract ----------


def test_load_item_gold_doc_id_drift_is_visible(tmp_path: Path) -> None:
    """When gold.yaml's doc_id differs from the directory name, the
    DatasetItem.doc_id keeps the directory name (used by scorecard
    filenames) while gold.doc_id keeps the authored value. This is an
    authored-data drift — pin the asymmetry so a future loader doesn't
    silently overwrite one with the other."""
    doc_dir = tmp_path / "actual_dir_name"
    _write_payload(doc_dir)
    (doc_dir / "gold.yaml").write_text(
        yaml.safe_dump({"doc_id": "wrong_id_in_gold"}), encoding="utf-8"
    )
    item = load_item(doc_dir)
    assert item.doc_id == "actual_dir_name", "DatasetItem.doc_id derives from directory"
    assert item.gold.doc_id == "wrong_id_in_gold", (
        "GoldSpec.doc_id keeps authored value (drift visible to caller)"
    )
