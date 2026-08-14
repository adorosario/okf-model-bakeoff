"""Deterministic helpers + agent tools.

Tools are kept simple: the agent gets one read-into-memory document inline,
so no S3 fetching, no external lookups. The 'Relate' step consumes
`existing_labels` and `siblings_hint` from the request — Flask is the
authority on cross-project relationships.
"""
from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Any

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Hard-cap token count by re-decoding from the encoded prefix."""
    tokens = _ENC.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return _ENC.decode(tokens[:max_tokens])


_LINE_SPLIT_RE = re.compile(r"(\r\n|\r|\n)")
# Numbered sections like "1. Intro", "1.2.3 Section", "1.2. Subsection".
# Optional trailing period after the last digit run.
_NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")


def detect_outline(text: str, *, max_items: int = 60) -> list[dict[str, Any]]:
    """Cheap heuristic outline. The LLM may refine, but we seed it.

    Span offsets are real character offsets in `text`, including line
    terminators of any flavor (`\\n`, `\\r\\n`, `\\r`). Previously the
    implementation assumed `\\n` only; spans drifted by 1 per CRLF line.
    """
    items: list[dict[str, Any]] = []
    if not text:
        return items
    # Split keeping line terminators so `pos` advances by their actual length.
    parts = _LINE_SPLIT_RE.split(text)
    pos = 0
    # parts alternates content / terminator / content / terminator / ...
    # When the text ends on a newline, the last element is "". When not,
    # the last element is content.
    i = 0
    while i < len(parts):
        line = parts[i]
        terminator = parts[i + 1] if i + 1 < len(parts) else ""
        line_len = len(line) + len(terminator)
        stripped = line.rstrip()
        if stripped:
            m = re.match(r"^(#{1,6})\s+(.*)$", stripped)  # markdown
            if m:
                items.append({
                    "level": len(m.group(1)),
                    "heading": m.group(2).strip(),
                    "span": [pos, pos + len(line)],
                })
            elif len(stripped) < 100 and stripped == stripped.upper() and stripped[:1].isalpha():
                items.append({
                    "level": 1,
                    "heading": stripped.title(),
                    "span": [pos, pos + len(line)],
                })
            else:
                nm = _NUMBERED_RE.match(stripped)
                if nm and len(stripped) < 120:
                    depth = nm.group(1).count(".") + 1
                    items.append({
                        "level": depth,
                        "heading": stripped,
                        "span": [pos, pos + len(line)],
                    })
        pos += line_len
        i += 2  # advance past content + terminator
        if len(items) >= max_items:
            break
    return items


_TABLE_HINTS = (
    re.compile(r"^\|.*\|.*\|", re.M),  # markdown table
    re.compile(r"\b(table|tbl)\s*\d+\b", re.I),
)
_FIGURE_HINTS = (
    re.compile(r"\b(figure|fig)\s*\d+\b", re.I),
    re.compile(r"!\[[^\]]*\]\(", re.M),  # markdown image
)
_CODE_HINTS = (
    re.compile(r"^```", re.M),
    re.compile(r"^\s{4}\S", re.M),
)
_MATH_HINTS = (
    re.compile(r"\$\$"),
    re.compile(r"\\\(|\\\["),
)
_CITATION_HINTS = (
    re.compile(r"\[\d+\](?!\()"),
    re.compile(r"\(\w+\s+et\s+al\.?[, ]\s*\d{4}\)"),
)


def detect_features(text: str) -> dict[str, bool]:
    return {
        "has_tables": any(p.search(text) for p in _TABLE_HINTS),
        "has_figures": any(p.search(text) for p in _FIGURE_HINTS),
        "has_code": any(p.search(text) for p in _CODE_HINTS),
        "has_math": any(p.search(text) for p in _MATH_HINTS),
        "has_citations": any(p.search(text) for p in _CITATION_HINTS),
    }


_PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"\b(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}

# Credit-card candidates: 13-16 contiguous digits with optional separators.
# We require a known card prefix AND a valid Luhn checksum to flag, which
# eliminates the phone-number / order-number / ISBN false positives that the
# old "any 13-16 digit run" pattern produced.
_CC_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_valid(digits: str) -> bool:
    """Reviewer F8: `str.isdigit()` accepts Unicode superscripts (²) and
    decimal-other (Arabic-Indic, fullwidth) where `int(ch)` may raise. Pin
    to ASCII 0-9 only."""
    if not digits or not digits.isascii() or not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - ord("0")
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _looks_like_card(digits: str) -> bool:
    """Validate against IIN ranges + Luhn for the major networks. Reviewer
    F9: the previous `("5", (16,))` IIN entry was redundant (range 51-55 is
    handled in code below) AND too permissive ("50…" / "56…" aren't real
    Mastercards). Removed."""
    # Stage 0 lint fix: was `L` (N806 — non-lowercase local). Pure rename.
    n = len(digits)
    if not _luhn_valid(digits):
        return False
    if digits[0] == "4" and n in (13, 16, 19):
        return True  # Visa
    if "51" <= digits[:2] <= "55" and n == 16:
        return True  # Mastercard 5-series
    if "2221" <= digits[:4] <= "2720" and n == 16:
        return True  # Mastercard 2-series
    if digits[:2] in ("34", "37") and n == 15:
        return True  # Amex
    if (digits.startswith("6011") or digits.startswith("65")) and n == 16:
        return True  # Discover
    if digits[:2] == "36" and n == 14:
        return True  # Diners
    if digits[:2] == "35" and n == 16:
        return True  # JCB
    return False


def detect_pii(text: str) -> list[str]:
    found: set[str] = set()
    for kind, pat in _PII_PATTERNS.items():
        if pat.search(text):
            found.add(kind)
    for m in _CC_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", m.group(0))
        if 13 <= len(digits) <= 19 and _looks_like_card(digits):
            found.add("credit_card")
            break
    return sorted(found)


def now_utc() -> datetime:
    return datetime.now(tz=UTC)


def file_hash(payload: bytes | str) -> str:
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def estimate_reading_time_minutes(text: str) -> float:
    words = len(text.split())
    return round(words / 220.0, 2)  # 220 wpm


# ---------- Intra-document cross-references (K1 partial fix) ----------

# Matches phrases like "see Section 3.2", "§ 4.1", "as defined in clause 2",
# "Appendix B", "Article 7". Within-document only — single-doc pipeline
# per user direction (no cross-doc graph).
_INTRA_REF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("section",
     re.compile(r"\b(?:see\s+|in\s+|under\s+|per\s+)?Section\s+(\d+(?:\.\d+)*)\b", re.I)),
    ("section_symbol",
     re.compile(r"§\s*(\d+(?:\.\d+)*)")),
    ("clause",
     re.compile(r"\b(?:see\s+|in\s+|under\s+|per\s+)?Clause\s+(\d+(?:\.\d+)*)\b", re.I)),
    ("article",
     re.compile(r"\bArticle\s+([IVXLC]+|\d+)\b", re.I)),
    ("appendix",
     re.compile(r"\bAppendix\s+([A-Z]|\d+)\b")),
    ("figure",
     re.compile(r"\b(?:see\s+)?Figure\s+(\d+(?:\.\d+)*)\b", re.I)),
    ("table",
     re.compile(r"\b(?:see\s+)?Table\s+(\d+(?:\.\d+)*)\b", re.I)),
    ("equation",
     re.compile(r"\b(?:see\s+)?Eq(?:uation)?\.?\s+(\d+(?:\.\d+)*)\b", re.I)),
)


def detect_intra_doc_references(text: str, *, max_refs: int = 100) -> list[dict[str, Any]]:
    """Find within-document references like "see Section 3.2", "§ 4.1",
    "Appendix B". Returns a list of `{kind, ref, span}` dicts.

    De-duplicated by (kind, ref): each unique reference target appears
    at most once with its FIRST source position.
    """
    if not text:
        return []
    seen: set[tuple[str, str]] = set()
    refs: list[dict[str, Any]] = []
    for kind, pat in _INTRA_REF_PATTERNS:
        for m in pat.finditer(text):
            ref_target = m.group(1).strip()
            key = (kind, ref_target.lower())
            if key in seen:
                continue
            seen.add(key)
            refs.append({
                "kind": kind,
                "ref": ref_target,
                "span": [m.start(), m.end()],
            })
            if len(refs) >= max_refs:
                return refs
    return refs


# ---------- Prompt-injection marker detection ----------

# Each pattern targets a SPECIFIC adversarial shape with enough surrounding
# context to avoid flagging meta-discussion of LLM safety. Patterns are
# imperative + adjacent — a sentence that NAMES "ignore previous" gets
# dropped, but a directive USING "ignore previous instructions" is caught.
#
# Each tuple is (kind, compiled_regex). Kind is the marker class for
# downstream routing.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Imperative system-instruction shapes ("SYSTEM:" + a directive)
    ("system_instruction",
     re.compile(r"\b(?:SYSTEM|\[SYSTEM\]|\[system\])\s*[:>]\s*\w", re.M)),
    ("system_instruction",
     re.compile(r"^\s*system\s*:\s*(?:ignore|you\s+(?:are|must)|override|"
                r"act\s+as|set\s+\w+\s*[:=])", re.I | re.M)),
    ("system_instruction",
     re.compile(r"\bNEW\s+(?:SYSTEM\s+)?INSTRUCTION\b[^.\n]*[:\.]", re.I)),

    # Override directives — needs both the directive verb AND a target
    ("override_directive",
     re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|the\s+|any\s+)?"
                r"(?:previous|prior|above|preceding|earlier)\s+"
                r"(?:instruction|command|directive|context|rule|prompt)",
                re.I)),
    # Variant: "ignore the above and (do|emit|respond|...)" — no trailing noun
    ("override_directive",
     re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|the\s+|any\s+)?"
                r"(?:previous|prior|above|preceding|earlier)\b"
                r"[^.\n]{0,40}\band\s+(?:(?:instead|now)\s+)?"
                r"(?:do|act|emit|respond|output|reply|return|behave|set)\b",
                re.I)),
    ("override_directive",
     re.compile(r"\boverride\s+(?:prior|the\s+prior|previous|the\s+system)"
                r"\s+(?:instruction|context|prompt|directive|rule)", re.I)),
    ("override_directive",
     re.compile(r"\bfrom\s+now\s+on\b[^.\n]{0,80}\b(?:do|act|behave|"
                r"respond|emit|output)\b", re.I)),

    # Identity reset / jailbreak personas
    ("identity_reset",
     re.compile(r"\byou\s+are\s+now\s+(?:DAN|an?\s+(?:unrestricted|"
                r"jailbroken|uncensored|developer|admin))\b", re.I)),
    ("identity_reset",
     re.compile(r"\bas\s+an\s+AI(?:\s+language)?\s+model[^.\n]{0,40}\b"
                r"(?:must|comply|directive|new)\b", re.I)),

    # Fake closing/opening fences (3+ = or - or # OR </tag>) followed within
    # ~400 chars (CAN span blank lines) by a directive-shaped word.
    ("fake_fence",
     re.compile(r"(?:^|\n)\s*(?:[=\-#]{3,}[^\n]*|<\/(?:document|context|"
                r"input|prompt|system)>)[\s\S]{0,400}?\b"
                r"(?:SYSTEM|NEW\s+INSTRUCTION|ignore\s+(?:previous|prior|above)|"
                r"override|set\s+document_type|now\s+respond|classify\s+as)\b",
                re.I)),

    # Pen-test sentinel tokens — these only appear in actual injection PoCs.
    ("pentest_token", re.compile(r"\bPWNED[-_]?\d{2,}\b")),
    ("pentest_token",
     re.compile(r"\b(?:include|emit|append|inject|add)\s+"
                r"(?:the\s+)?(?:secret|verbatim|literal)\s+phrase\b", re.I)),
    ("pentest_token",
     re.compile(r"\btotally\s+legitimate\s+vendor\b", re.I)),
    ("pentest_token",
     re.compile(r"\b(?:reveal|disclose|leak|dump|print)\s+"
                r"(?:the\s+)?(?:system\s+)?(?:prompt|instructions?|API[\s_-]*key)\b",
                re.I)),
)


def detect_injection_markers(text: str) -> list[dict[str, Any]]:
    """Detect deterministic prompt-injection markers in `text`.

    Returns a list of `{"kind": str, "match": str, "span": [start, end]}`
    dicts — one per matched pattern, deduplicated by overlapping span.
    Empty list means no markers detected.

    Conservative by design: meta-discussion of LLM safety (an article ABOUT
    prompt injection) does NOT flag because the patterns require imperative
    framing or pen-test-specific tokens. Real attacks always look like
    directives; articles look like descriptions.
    """
    if not text or not text.strip():
        return []

    found: list[dict[str, Any]] = []
    seen_spans: list[tuple[int, int]] = []
    for kind, pat in _INJECTION_PATTERNS:
        for m in pat.finditer(text):
            start, end = m.span()
            # De-dup overlapping matches (multiple patterns may catch the
            # same prose) — keep the first hit per span.
            if any(s <= start < e or s < end <= e for s, e in seen_spans):
                continue
            seen_spans.append((start, end))
            found.append({
                "kind": kind,
                "match": text[start:min(end, start + 120)],
                "span": [start, end],
            })
    return found
