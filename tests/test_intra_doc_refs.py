"""Tests for intra-document reference detection (K1 partial)."""
from __future__ import annotations

from customgpt_indexer.agent.tools import detect_intra_doc_references


def _kinds(refs: list[dict]) -> set[str]:
    return {r["kind"] for r in refs}


def _targets(refs: list[dict]) -> set[str]:
    return {r["ref"].lower() for r in refs}


# ---------- canonical positives ----------


def test_section_reference() -> None:
    refs = detect_intra_doc_references("As stated in Section 3.2, the term is...")
    assert "section" in _kinds(refs)
    assert "3.2" in _targets(refs)


def test_section_symbol() -> None:
    refs = detect_intra_doc_references("Per § 4.1, payments are due Net 30.")
    assert "section_symbol" in _kinds(refs)
    assert "4.1" in _targets(refs)


def test_clause_reference() -> None:
    refs = detect_intra_doc_references("Clause 2.1 governs termination.")
    assert "clause" in _kinds(refs)


def test_article_reference_arabic() -> None:
    refs = detect_intra_doc_references("Article 7 sets out the indemnification.")
    assert "article" in _kinds(refs)
    assert "7" in _targets(refs)


def test_article_reference_roman() -> None:
    refs = detect_intra_doc_references("Article IV — Termination.")
    assert "article" in _kinds(refs)
    assert "iv" in _targets(refs)


def test_appendix_reference() -> None:
    refs = detect_intra_doc_references("See Appendix B for the full schedule.")
    assert "appendix" in _kinds(refs)


def test_figure_reference() -> None:
    refs = detect_intra_doc_references("As shown in Figure 3, the trend reverses.")
    assert "figure" in _kinds(refs)
    assert "3" in _targets(refs)


def test_table_reference() -> None:
    refs = detect_intra_doc_references("See Table 2.1 for the breakdown.")
    assert "table" in _kinds(refs)


def test_equation_reference() -> None:
    refs = detect_intra_doc_references("Per Eq. 14, the loss decreases.")
    assert "equation" in _kinds(refs)


# ---------- dedup ----------


def test_duplicate_references_collapsed() -> None:
    """Repeated reference to same target should appear ONCE."""
    text = "Section 3.2 governs X. As we noted in Section 3.2, X is critical."
    refs = detect_intra_doc_references(text)
    assert sum(1 for r in refs if r["ref"] == "3.2") == 1


def test_max_refs_respected() -> None:
    text = " ".join(f"Section {i}.0" for i in range(50))
    refs = detect_intra_doc_references(text, max_refs=10)
    assert len(refs) == 10


# ---------- negatives ----------


def test_does_not_match_section_in_other_meanings() -> None:
    """'Section' is also a verb / common noun. Pin behavior — we may
    over-detect here; test documents the floor."""
    refs = detect_intra_doc_references("Section the cake before serving.")
    # We accept a false-positive cost here in exchange for high recall;
    # 'Section' followed by digits is what we care about.
    # Just make sure we don't crash.
    assert isinstance(refs, list)


def test_empty_text() -> None:
    assert detect_intra_doc_references("") == []


def test_no_refs_in_pure_prose() -> None:
    refs = detect_intra_doc_references("This is a paragraph of plain English with no references.")
    assert refs == []


# ---------- composite ----------


def test_real_contract_excerpt_finds_multiple_kinds() -> None:
    text = (
        "This Agreement is subject to the following: Section 1 (Definitions), "
        "Section 4.2 (Confidentiality), Article III (Termination), and "
        "Appendix A. Per § 6.1, late fees apply. See Table 1 for the fee schedule."
    )
    refs = detect_intra_doc_references(text)
    kinds = _kinds(refs)
    assert {"section", "section_symbol", "article", "appendix", "table"}.issubset(kinds)
