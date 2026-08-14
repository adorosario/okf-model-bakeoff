"""Prepare the two PUBLIC replacement source documents.

Replaces the two internal-meeting fixtures that block open-sourcing the repo:

  <retired internal transcript>  -> hearing_ai_game_changers_2018
  <retired internal meeting notes>-> nac_science_committee_minutes_2024

Both replacements are US Government works and therefore public domain, matching
the license posture already established in `fetch_public_benchmark_docs.py`
("US Government Web (public domain)"). Document TYPE is preserved: a verbatim
multi-speaker transcript, and a set of structured meeting minutes with an
attendee list and findings/recommendations.

Writes normalised markdown into bench/sources/. Payloads and gold are built by
`build_replacement_docs.py`.

Usage:
    docker compose run --rm dev python scripts/prep_replacement_docs.py
"""
from __future__ import annotations

import html
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = REPO_ROOT / "data" / "candidates"
SOURCES = REPO_ROOT / "bench" / "sources"

# The hearing text is ~95K chars. The fixture it replaces was 25,042 chars, so we
# take a contiguous, coherent span rather than the whole record: the excerpt runs
# from the chairman's opening statement through the end of the first full round of
# member questioning. Contiguous (not stitched) so the discourse still reads as a
# real transcript.
HEARING_TARGET_CHARS = 28_000


def strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", "", raw)
    return html.unescape(raw)


def normalise(text: str) -> str:
    """Collapse the whitespace explosion that PDF/HTML extraction leaves behind.

    PyMuPDF emits one line per layout row, so a 20-page PDF arrives with thousands
    of blank lines and trailing spaces. Left in, that inflates the character count
    by ~40% with content that carries no information and that no real ingestion
    path would preserve.
    """
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out: list[str] = []
    for ln in lines:
        if not ln:
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(ln)
    return "\n".join(out).strip() + "\n"


def build_hearing() -> str:
    raw = (CANDIDATES / "chrg_115hhrg30296.htm").read_text(encoding="utf-8", errors="replace")
    text = normalise(strip_html(raw))

    # Start at the chairman's gavel-in, which is where the spoken record begins.
    m = re.search(r"^\s*Mr\. Hurd\.\s", text, flags=re.M)
    start = m.start() if m else 0
    body = text[start:]

    # Cut on a speaker boundary at or after the target length so the excerpt never
    # ends mid-utterance.
    if len(body) > HEARING_TARGET_CHARS:
        tail = body[HEARING_TARGET_CHARS:]
        b = re.search(r"^\s*(Mr|Mrs|Ms|Dr|Chairman|Chairwoman)\. [A-Za-z]+\.\s", tail, flags=re.M)
        body = body[: HEARING_TARGET_CHARS + (b.start() if b else 0)]

    header = (
        "# Game Changers: Artificial Intelligence, Part I\n\n"
        "Hearing before the Subcommittee on Information Technology, Committee on "
        "Oversight and Government Reform, U.S. House of Representatives, One Hundred "
        "Fifteenth Congress, Second Session. February 14, 2018. Serial No. 115-57.\n\n"
        "Source: U.S. Government Publishing Office (public domain). "
        "Excerpt: opening statements through the first round of member questioning.\n\n"
        "## Transcript\n\n"
    )
    return header + body.strip() + "\n"


def build_minutes() -> str:
    text = normalise((CANDIDATES / "nac_science_march2024.txt").read_text(encoding="utf-8", errors="replace"))
    # The running page header repeats on all 20 pages; drop the repeats.
    text = re.sub(r"^NAC Science Committee Meeting, March 25, 2024\s*$\n?", "", text, flags=re.M)
    # Bare page numbers left behind on their own line.
    text = re.sub(r"^\d{1,2}\s*$\n?", "", text, flags=re.M)
    text = normalise(text)

    header = (
        "# NASA Advisory Council, Science Committee - Meeting Report\n\n"
        "March 25, 2024. Virtual meeting. Ellen Williams, Chair. "
        "Nathan Boll, Designated Federal Officer.\n\n"
        "Source: NASA (public domain), published under the Federal Advisory Committee Act.\n\n"
    )
    return header + text.strip() + "\n"


def main() -> int:
    SOURCES.mkdir(parents=True, exist_ok=True)

    hearing = build_hearing()
    minutes = build_minutes()

    (SOURCES / "hearing_ai_game_changers_2018.md").write_text(hearing, encoding="utf-8")
    (SOURCES / "nac_science_committee_minutes_2024.md").write_text(minutes, encoding="utf-8")

    print(f"hearing  : {len(hearing):>7,} chars  {len(hearing.split()):>6,} words")
    print(f"minutes  : {len(minutes):>7,} chars  {len(minutes.split()):>6,} words")
    print("(replacing 25,042 and 42,160 chars respectively)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
