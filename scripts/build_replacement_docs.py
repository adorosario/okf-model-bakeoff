"""Swap the two internal-meeting fixtures for public-domain equivalents.

  <retired internal transcript>  -> hearing_ai_game_changers_2018
  <retired internal meeting notes>-> nac_science_committee_minutes_2024

Both replacements are US Government works (public domain), consistent with the
license posture in `fetch_public_benchmark_docs.py`. Document TYPE is preserved
on both sides: a verbatim multi-speaker transcript, and structured meeting
minutes with an attendee list and findings/recommendations.

Gold strictness is deliberately matched to the fixtures being replaced. The old
transcript gold carried 3 entities / 2 topics / 4 keywords / 4 cover points / 2
landmines; the old meeting-notes gold carried 1 / 1 / 0 / 1 / 1. Authoring
noticeably richer gold would make the documents harder and depress every arm's
score for reasons that have nothing to do with the models, which would destroy
comparability with the published run.

Run `prep_replacement_docs.py` first.

Usage:
    docker compose run --rm dev python scripts/build_replacement_docs.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCES = REPO_ROOT / "bench" / "sources"
DATASET = REPO_ROOT / "bench" / "dataset"

RETIRED = {
    "<retired internal transcript>  ": "hearing_ai_game_changers_2018",
    "<retired internal meeting notes>": "nac_science_committee_minutes_2024",
}


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


GOLD: dict[str, dict] = {
    "hearing_ai_game_changers_2018": {
        "doc_id": "hearing_ai_game_changers_2018",
        "difficulty": "medium",
        "description": (
            "US House Oversight IT Subcommittee hearing on artificial intelligence "
            "(Feb 2018), verbatim multi-speaker transcript. Excerpt covering opening "
            "statements and witness testimony. Tests speaker attribution, long "
            "conversational structure, and attributing claims to the right speaker."
        ),
        "expected_document_type": "transcript",
        "expected_domain": "research",
        "expected_freshness_horizon": "time_sensitive",
        "expected_publication_date": "2018-02-14",
        "expected_language": "en",
        "expected_audience": "general_public",
        "expected_intent": "inform",
        "must_include_entities": [
            {"name": "Will Hurd", "type": "person"},
            {"name": "Oren Etzioni", "type": "person"},
            {"name": "NVIDIA", "type": "org"},
        ],
        "must_include_topics": ["artificial intelligence", "machine learning"],
        "must_include_keywords": [
            "artificial intelligence",
            "machine learning",
            "GPU",
            "bias",
        ],
        "must_cover_points": [
            "This is the first in a series of hearings on artificial intelligence held by "
            "the Subcommittee on Information Technology.",
            "Four witnesses testified: Amir Khosrowshahi of Intel, Charles Isbell of Georgia "
            "Tech, Oren Etzioni of the Allen Institute for Artificial Intelligence, and Ian "
            "Buck of NVIDIA.",
            "Ranking Member Robin Kelly raised the lack of gender and racial diversity in the "
            "AI workforce, citing the National Science and Technology Council.",
            "Ian Buck stated that NVIDIA invented the GPU in 1999 and that America's fastest "
            "supercomputer at Oak Ridge National Labs uses 18,000 NVIDIA GPUs.",
        ],
        # Landmines: plausible, adjacent to what the text says, and FALSE. Kept
        # phrase-length because the matcher is a word-boundary substring test - a
        # full sentence would never fire and the criterion would be decorative.
        "must_not_contain": [
            "the subcommittee voted to regulate",
            "witnesses called for a moratorium",
        ],
    },
    "nac_science_committee_minutes_2024": {
        "doc_id": "nac_science_committee_minutes_2024",
        "difficulty": "medium",
        "description": (
            "NASA Advisory Council Science Committee meeting report, March 2024. "
            "Structured minutes with attendee appendix, per-division briefings, and "
            "findings and recommendations. Tests long structured notes with many "
            "sub-sections and heavy acronym density."
        ),
        "expected_document_type": "meeting_notes",
        "expected_domain": "research",
        "expected_freshness_horizon": "time_sensitive",
        "expected_publication_date": "2024-03-25",
        "expected_language": "en",
        "expected_audience": "general_public",
        "expected_intent": "record",
        "must_include_entities": [
            {"name": "Ellen Williams", "type": "person"},
            {"name": "NASA", "type": "org"},
        ],
        "must_include_topics": ["budget"],
        "must_include_keywords": ["FY25", "Science Mission Directorate"],
        "must_cover_points": [
            "Dr. Nicola Fox, Associate Administrator of the Science Mission Directorate, "
            "presented the FY25 President's Budget Request.",
            "The Heliophysics Division's Geospace Dynamics Constellation mission was "
            "canceled due to outyear budget constraints.",
        ],
        # Dragonfly is SUPPORTED in this budget - a summariser that compresses the
        # cancellation paragraph tends to attach the cancellation to the wrong mission.
        "must_not_contain": [
            "Dragonfly mission was canceled",
            "the Committee voted to approve",
        ],
    },
}

PAYLOAD_META = {
    "hearing_ai_game_changers_2018": {
        "filename": "hearing_ai_game_changers_2018.md",
        "license": "US Government work - public domain",
        "uri": "https://www.govinfo.gov/content/pkg/CHRG-115hhrg30296/html/CHRG-115hhrg30296.htm",
    },
    "nac_science_committee_minutes_2024": {
        "filename": "nac_science_committee_minutes_2024.md",
        "license": "US Government work - public domain",
        "uri": "https://science.nasa.gov/wp-content/uploads/2024/09/nac-science-committee-meeting-minutes-march-2024-signed-tagged.pdf",
    },
}


def main() -> int:
    for old_id, new_id in RETIRED.items():
        old_dir = DATASET / old_id
        new_dir = DATASET / new_id

        # Inherit KB placement from the fixture being replaced so the corpus shape
        # (project_id / page_id / project_kb_size) is unchanged.
        project_id, page_id, context = 1, 100, {"project_kb_size": 1, "siblings_hint": []}
        old_payload = old_dir / "payload.json"
        if old_payload.exists():
            prev = json.loads(old_payload.read_text(encoding="utf-8"))
            project_id = prev.get("project_id", project_id)
            page_id = prev.get("page_id", page_id)
            context = prev.get("context", context)

        meta = PAYLOAD_META[new_id]
        md_path = SOURCES / meta["filename"]
        raw = md_path.read_bytes()
        text = md_path.read_text(encoding="utf-8")

        payload = {
            "document_id": new_id,
            "project_id": project_id,
            "page_id": page_id,
            "source": {
                "type": "md",
                "filename": meta["filename"],
                "uri": meta["uri"],
                "mimetype": "text/markdown",
                "bytes": len(raw),
                "sha256": _sha256(raw),
            },
            "full_text": text,
            # Empty list, NOT null: GenerateRequest.chunks is a required list and
            # rejects None. The fixtures this replaces carried [].
            "chunks": [],
            "existing_labels": [],
            "extraction_metadata": {
                "tool": "build_replacement_docs",
                "confidence": 1,
                "warnings": [],
                "license": meta["license"],
            },
            "publication_hints": {"pdf_date": None},
            "context": context,
        }

        new_dir.mkdir(parents=True, exist_ok=True)
        (new_dir / "payload.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (new_dir / "gold.yaml").write_text(
            yaml.safe_dump(GOLD[new_id], sort_keys=False), encoding="utf-8"
        )

        if old_dir.exists():
            shutil.rmtree(old_dir)

        print(f"{old_id}\n  -> {new_id}  ({len(text):,} chars, {len(text.split()):,} words)")

    remaining = sorted(p.name for p in DATASET.iterdir() if p.is_dir())
    print(f"\ncorpus now {len(remaining)} docs")
    for r in remaining:
        print(f"  {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
