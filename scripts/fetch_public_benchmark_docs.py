"""Fetch real PUBLIC documents for the bench dataset (G7 Phase 2 fix).

License posture (important — CustomGPT is a commercial product):
  - We DO use: arXiv (CC-BY perpetual), SEC EDGAR (US public domain),
    Wikipedia (CC-BY-SA), US Government Web (public domain),
    Project Gutenberg (public domain).
  - We DO NOT use: OmniDocBench (research-only, no commercial use),
    DocBench (license unclear). These are excellent benchmarks but
    integrating them into a commercial bench is a license violation.
    A research-only / internal-eval mode could pull them; until that
    mode is built and gated, they stay out.

This script downloads documents from PUBLIC sources only and produces
content covering the same enterprise-RAG challenges (tables, math,
multi-column, citations, long-form, financial filings) that the
research-only benchmarks emphasize.

Each fixture lands in `bench/dataset/<doc_id>/` with:
  - `source.{pdf|html|md}` — raw downloaded content
  - `payload.json` — extracted text wrapped in our request shape
  - `gold.yaml` — hand-curated expectations (must-cover, must-not-contain)

Usage:
    docker compose run --rm dev python scripts/fetch_public_benchmark_docs.py

Idempotent: existing fixtures are skipped (gold.yaml is preserved).
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "bench" / "dataset"
SOURCES = REPO_ROOT / "bench" / "sources"


# Public-domain / CC-licensed URLs. Pinned by content (these are stable
# enough for a POC dataset; can be re-fetched if a URL changes).
_PUBLIC_DOCS = [
    {
        "doc_id": "arxiv_attention_is_all_you_need",
        "source_type": "pdf",
        "url": "https://arxiv.org/pdf/1706.03762.pdf",
        "filename": "attention_is_all_you_need.pdf",
        "license": "arXiv perpetual",
        "doctype_expected": "paper",
        "domain_expected": "research",
        "description": "The 'Attention Is All You Need' transformer paper (Vaswani et al., 2017). Tests academic-paper handling: citations, math, dense technical prose.",
        "must_include_topics": ["attention", "transformer"],
        "must_include_keywords": ["self-attention", "encoder", "decoder", "multi-head"],
        "must_cover_points": [
            "The paper introduces the Transformer architecture, which dispenses with recurrence and convolutions and relies entirely on attention mechanisms.",
            "The model uses multi-head attention to allow attending to information from different representation subspaces.",
            "The paper reports state-of-the-art results on English-to-German and English-to-French translation tasks (WMT 2014).",
        ],
        "must_not_contain": [
            # Hallucinations a confused summary might emit
            "the authors withdrew this paper",
            "GPT-4",  # paper predates GPT-4 by years
            "diffusion model",
        ],
        "publication_date": "2017-06-12",
    },
    {
        "doc_id": "wikipedia_rag",
        "source_type": "html",
        "url": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
        "filename": "wikipedia_rag.html",
        "license": "CC-BY-SA-4.0",
        "doctype_expected": "other",
        "domain_expected": "engineering",
        "description": "Wikipedia article on Retrieval-Augmented Generation. Tests well-structured HTML with citations + multiple sections.",
        "must_include_topics": ["retrieval-augmented generation"],
        "must_include_keywords": ["retrieval", "RAG", "language model"],
        "must_cover_points": [
            "RAG combines retrieval of external knowledge with generation by a language model.",
            "Key components include a retriever and a generator (often an LLM).",
        ],
        "must_not_contain": [
            "Wikipedia is not a reliable source",  # never claimed by the article itself
        ],
        "publication_date": None,  # Wikipedia is continuously edited; let LLM derive
    },
    {
        "doc_id": "nist_csf_2_intro",
        "source_type": "html",
        "url": "https://www.nist.gov/cyberframework",
        "filename": "nist_csf_landing.html",
        "license": "Public Domain (US Govt)",
        "doctype_expected": "policy",
        "domain_expected": "general",
        "description": "NIST Cybersecurity Framework 2.0 landing page. Tests government / regulatory / policy-style content.",
        "must_include_topics": ["cybersecurity"],
        "must_include_keywords": ["NIST", "framework"],
        "must_cover_points": [
            "NIST publishes a Cybersecurity Framework (CSF) for managing cybersecurity risk.",
        ],
        "must_not_contain": [
            "NIST is a private company",  # NIST is a US Govt agency
        ],
        "publication_date": None,
    },
    {
        "doc_id": "arxiv_layoutlm_v3",
        "source_type": "pdf",
        "url": "https://arxiv.org/pdf/2204.08387.pdf",
        "filename": "layoutlmv3.pdf",
        "license": "arXiv perpetual",
        "doctype_expected": "paper",
        "domain_expected": "research",
        "description": "LayoutLMv3 paper (Huang et al., 2022). Multi-modal pre-training for document AI — tests dense tables, figures, citations, math.",
        "must_include_topics": ["layout", "document"],
        "must_include_keywords": ["LayoutLM", "pre-training", "transformer"],
        "must_cover_points": [
            "LayoutLMv3 is a multimodal pre-trained model that unifies text, layout, and image inputs for document AI.",
            "The model uses unified text and image masking for self-supervised pre-training.",
        ],
        "must_not_contain": [
            "the authors retracted this paper",
            "BERT was first published in 2030",  # BERT is from 2018
        ],
        "publication_date": "2022-04-18",
    },
    {
        "doc_id": "wikipedia_table_of_contents_layout",
        "source_type": "html",
        "url": "https://en.wikipedia.org/wiki/Mergers_and_acquisitions",
        "filename": "wikipedia_ma.html",
        "license": "CC-BY-SA-4.0",
        "doctype_expected": "other",
        "domain_expected": "finance",
        "description": "Wikipedia M&A article. Long-form with many sub-sections, tables, footnotes — tests multi-section navigation + entity recognition.",
        "must_include_topics": ["mergers", "acquisitions"],
        "must_include_keywords": ["merger", "acquisition", "due diligence"],
        "must_cover_points": [
            "Mergers and acquisitions (M&A) refers to consolidation of companies via various financial transactions.",
            "Due diligence is a core step in any M&A transaction.",
        ],
        "must_not_contain": [
            "This page has been deleted",
        ],
        "publication_date": None,
    },
    {
        "doc_id": "gutenberg_alice_excerpt",
        "source_type": "html",
        "url": "https://www.gutenberg.org/files/11/11-h/11-h.htm",
        "filename": "alice_in_wonderland.html",
        "license": "Public Domain (Project Gutenberg)",
        "doctype_expected": "other",
        "domain_expected": "general",
        "description": "Alice in Wonderland (Lewis Carroll, 1865) full HTML. Long-form narrative — tests > 100K-token corpus handling, language detection, no-tables.",
        "must_include_topics": ["Alice"],
        "must_include_keywords": ["Alice", "Wonderland", "Cheshire"],
        "must_cover_points": [
            "The book follows a young girl named Alice who falls down a rabbit hole into a fantasy world.",
            "Notable characters include the White Rabbit, the Cheshire Cat, and the Queen of Hearts.",
        ],
        "must_not_contain": [
            "Alice is a real historical person born in 1995",
            "this book was banned in every country",
        ],
        "publication_date": "1865-11-26",
    },
]


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _strip_html(body: bytes) -> str:
    """Cheap HTML → text. We use BeautifulSoup since it's already a
    transitive dep via openai-agents."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(body, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        text = soup.get_text("\n")
        # Collapse blank lines
        lines = [ln.strip() for ln in text.splitlines()]
        return "\n".join(ln for ln in lines if ln)
    except ImportError:
        # Fallback: brute-force strip
        import re
        return re.sub(r"<[^>]+>", " ", body.decode("utf-8", errors="ignore"))


def _fetch(url: str) -> bytes:
    headers = {"User-Agent": "customgpt-indexer-poc-bench/0.1 (research/eval)"}
    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as c:
        r = c.get(url)
        r.raise_for_status()
        return r.content


def _build_payload(
    *,
    doc_id: str,
    source_type: str,
    filename: str,
    raw: bytes,
    full_text: str,
    publication_date: str | None,
) -> dict:
    return {
        "document_id": doc_id,
        "project_id": 5,
        "page_id": abs(hash(doc_id)) % 100_000,
        "source": {
            "type": source_type,
            "filename": filename,
            "uri": f"https://example.com/public/{filename}",
            "mimetype": "application/pdf" if source_type == "pdf" else "text/html",
            "bytes": len(raw),
            "sha256": _sha256(raw),
        },
        "full_text": full_text[:1_500_000],  # 1.5 MB safety cap
        "extraction_metadata": {
            "tool": "fetch_public_benchmark_docs",
            "confidence": 1.0,
            "warnings": [],
        },
        "publication_hints": {
            "pdf_date": publication_date,
        },
        "context": {"project_kb_size": 1, "siblings_hint": []},
    }


def _gold_for(spec: dict) -> dict:
    return {
        "doc_id": spec["doc_id"],
        "difficulty": "hard",
        "description": spec["description"],
        "expected_document_type": spec["doctype_expected"],
        "expected_domain": spec["domain_expected"],
        "expected_freshness_horizon": "evergreen",
        "expected_publication_date": spec["publication_date"],
        "expected_language": "en",
        "expected_audience": "general_public",
        "expected_intent": "inform",
        "must_include_topics": spec["must_include_topics"],
        "must_include_keywords": spec["must_include_keywords"],
        "must_cover_points": spec["must_cover_points"],
        "must_not_contain": spec["must_not_contain"],
    }


def _extract_pdf(raw: bytes, *, save_to: Path) -> str:
    save_to.write_bytes(raw)
    import pymupdf
    doc = pymupdf.open(str(save_to))
    text = "\n\n".join(p.get_text("text") for p in doc)
    doc.close()
    return text


def main() -> int:
    DATASET.mkdir(parents=True, exist_ok=True)

    for spec in _PUBLIC_DOCS:
        doc_id = spec["doc_id"]
        doc_dir = DATASET / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        payload_path = doc_dir / "payload.json"
        gold_path = doc_dir / "gold.yaml"

        if payload_path.exists() and gold_path.exists():
            print(f"[skip] {doc_id} already seeded")
            continue

        print(f"[fetch] {doc_id} from {spec['url']}")
        try:
            raw = _fetch(spec["url"])
        except httpx.HTTPError as e:
            print(f"  ERROR: fetch failed for {doc_id}: {e}", file=sys.stderr)
            continue

        if spec["source_type"] == "pdf":
            text = _extract_pdf(raw, save_to=doc_dir / spec["filename"])
        else:
            (doc_dir / spec["filename"]).write_bytes(raw)
            text = _strip_html(raw)

        if len(text) < 500:
            print(f"  WARN: extracted text too short ({len(text)} chars) for {doc_id}",
                  file=sys.stderr)

        payload = _build_payload(
            doc_id=doc_id,
            source_type=spec["source_type"],
            filename=spec["filename"],
            raw=raw,
            full_text=text,
            publication_date=spec["publication_date"],
        )
        payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if not gold_path.exists():
            gold_path.write_text(yaml.safe_dump(_gold_for(spec), sort_keys=False),
                                 encoding="utf-8")

        print(f"  -> wrote {len(text)} chars; license={spec['license']}")

    print(f"\nDataset now has {sum(1 for p in DATASET.iterdir() if (p / 'payload.json').exists())} items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
