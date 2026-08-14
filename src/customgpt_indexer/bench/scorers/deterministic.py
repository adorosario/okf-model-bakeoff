"""Deterministic scorers — fast, no LLM, run on every test.

Design choices (post-critic-review):
- substring matching is REJECTED: `_word_match` uses word-boundary regex so
  "RAG" never matches inside "Bragging".
- `score_anti_hallucination` is a real, weighted scorer that fails any output
  containing a `must_not_contain` substring. Previously dead code.
- `score_citation_validity` returns 1.0 when no citations are required (was
  0.5, which polluted regression diffs).

Stage 0 fix — PATH-AWARE FORMAT SCORING
---------------------------------------
The old `REQUIRED_SECTIONS` tuple demanded ten flat sections, three of which
(`Outline`, `What This Document Is`, `Agent Notes`) the council acid-test
(903e7dd) went on to explicitly FORBID in `prompts.py` as duplicating
frontmatter. Every post-acid-test artefact therefore scored a fixed
`1.0 - 0.05*3 = 0.85` — below the 0.95 gate — on *every* document. The
scorer was measuring an obsolete contract and reporting the generator as
broken.

Worse: the same commit added a tiny-doc bypass (`loop.py`
`_render_tiny_doc_init_md`) which skips the Compose LLM call entirely and
emits frontmatter + `# title` + `## TL;DR` + `## Source (verbatim, inlined)`
(+ `## Caveats` iff noise_signals). Eight of the ten old REQUIRED_SECTIONS
are absent *by construction* on that path → ~0.60. As the inline threshold
rises, that path swallows the majority of a crawl-dominated corpus, and the
bake-off would report the recommended architecture as malformed when it is
the instrument that is wrong.

The rewrite scores each artefact against the contract of the path that
actually produced it. Three paths exist in `loop.py::run_loop`, discriminated
by the `(skipped: ...)` marker the loop writes into
`GenerationStats.models_used`:

  1. compose          — the LLM Compose call ran. Contract = COMPOSE_SYSTEM.
  2. tiny-doc bypass  — `models_used` carries `(skipped: tiny-doc-inline)`.
                        Contract = `_render_tiny_doc_init_md`.
  3. budget abort     — `models_used` carries `(skipped: budget)`. This is a
                        genuine failure, not a design path: the artefact is
                        frontmatter + an `# (compose aborted: budget cap)`
                        heading and nothing else. Scored 0.0, loudly.

Nothing here lowers a threshold. The compose-path penalties are STRICTER
than the old flat 0.05/section (any single structural defect now falls below
the 0.95 gate), and two classes of defect that were previously unscored are
now scored: forbidden sections (prompts.py "NOTES — sections REMOVED") and
dead headings (prompts.py hard rule 4).

Stage 0 follow-up — THREE PROVEN DEFECTS IN THE ABOVE (D1/D2/D3)
----------------------------------------------------------------
An adversarial audit reproduced three ways the rewrite still let a hole in
the data render as a confident-looking value:

  D1  Path DETECTION was broken in both directions. The structural fallback
      was consulted whenever `models_used` carried no skip marker, and it
      tested an UNANCHORED substring. So (a) a broken compose artefact that
      merely contained `## Source (verbatim, inlined)` was graded against
      the far laxer bypass contract and scored 1.0/1.0 PASSED, and (b) a
      compliant compose artefact that quoted that string in a sentence
      scored 0.60. Both are reachable on the adversarial/injection corpus,
      where the composer is asked to quote source text — i.e. the bug fired
      on exactly the documents that matter most. `models_used` is now
      authoritative whenever non-empty (loop.py writes it unconditionally on
      all three branches), the fallback fires only when it is empty, and the
      fallback demands the full renderer fingerprint. Every scorecard now
      carries `details["path_evidence"]` so an INFERRED path never reads as
      an observed one.

  D2  The Caveats predicate was `extraction_warnings or noise_signals`,
      stricter than COMPOSE_SYSTEM, which names "doc-stated limitations +
      extraction_warnings". Every noise-flagged doc therefore failed the
      0.95 gate for correctly obeying its own prompt. Now
      `extraction_warnings` only. (`noise_signals` remains the correct
      trigger on the BYPASS path — that is what `_render_tiny_doc_init_md`
      keys on.)

  D3  The "inlined source body is empty" guard could never fire, because
      `_render_tiny_doc_init_md` unconditionally seeds that section with
      three lines of italic boilerplate. A bypass artefact whose extraction
      yielded ZERO text scored 1.0 PASSED. The guard now strips the
      boilerplate and measures the source.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from customgpt_indexer.bench.dataset import DatasetItem
from customgpt_indexer.bench.rubric import WEIGHTS, CriterionResult
from customgpt_indexer.models import DocumentMetadata, GenerateResult
from customgpt_indexer.settings import settings

# ---------------------------------------------------------------------------
# The section contract, derived from prompts.py::COMPOSE_SYSTEM (the body
# skeleton + hard rule 4) and loop.py::_render_tiny_doc_init_md.
# ---------------------------------------------------------------------------

#: COMPOSE path. Hard rule 4: "The REQUIRED body sections (TL;DR, Key
#: Takeaways, Per-Section Summaries) must always be present — write `_(none)_`
#: under the heading if there's nothing to say." A `_(none)_` body is
#: therefore LEGAL here and is not a dead heading.
REQUIRED_ALWAYS = (
    "TL;DR",
    "Key Takeaways",
    "Per-Section Summaries",
)

#: COMPOSE path. Hard rule 4: "The OPTIONAL sections (Entities,
#: Numbers/Dates/Facts, Caveats, Cross-References) must be FULLY OMITTED —
#: heading and all — when their content would be empty. Do not emit dead
#: headings." Each predicate reproduces the omission rule stated in the
#: prompt's section body, evaluated against the metadata the composer was
#: handed. `None` means "not deterministically derivable from metadata" —
#: see `_CAVEATS` below.
CONDITIONAL_SECTIONS: dict[str, Callable[[DocumentMetadata], bool] | None] = {
    # "OMIT this entire section if metadata.entities is empty."
    "Entities & Glossary": lambda m: bool(m.entities),
    # "OMIT this entire section if metadata.claims is empty."
    "Numbers, Dates & Facts": lambda m: bool(m.claims),
    # "Doc-stated limitations + extraction_warnings, one bullet each. OMIT
    # this entire section if there are none."
    #
    # D2 (Stage 0 follow-up): the prompt names exactly TWO inputs to this
    # section — doc-stated limitations and `extraction_warnings`. It does NOT
    # name `noise_signals`. `noise_signals` feeds the *bypass* contract
    # (loop.py::_render_tiny_doc_init_md emits `## Caveats` iff noise_signals)
    # and nothing in COMPOSE_SYSTEM asks the composer to surface it — indeed
    # EXTRACT_SYSTEM's injection rule sends `prompt_injection_attempted` to
    # noise_signals precisely so the composer can treat it as ordinary
    # content. A composer that omits Caveats on a noise-flagged doc with no
    # extraction_warnings is OBEYING its prompt; the previous predicate
    # (`extraction_warnings or noise_signals`) failed every such doc at 0.90
    # against a 0.95 gate — a false-malformed verdict on the injection corpus,
    # the exact class of bug this rewrite exists to remove.
    #
    # Of the two inputs only `extraction_warnings` is observable — doc-stated
    # limitations are NOT — so the predicate stays one-directional: required
    # when extraction_warnings exist, permitted (never a dead heading by
    # condition alone) when they do not. An EMPTY body still counts as a dead
    # heading — that check is content-based, not condition-based.
    "Caveats & Limitations": None,
    # "OMIT this entire section if there are no cross-doc and no intra refs."
    # `mentions_documents` carries both (loop.py::_relate writes `intra:*`
    # strings into it).
    "Cross-References": lambda m: bool(m.mentions_documents),
}

#: Sections the acid-test cleanup explicitly forbids (prompts.py "NOTES —
#: sections REMOVED by the council acid-test cleanup. Do NOT emit"). Each
#: duplicates a frontmatter field. Present ⇒ penalty. This is the exact
#: inversion of the pre-Stage-0 logic, which *required* all three.
FORBIDDEN_SECTIONS = (
    "Outline",
    "What This Document Is",
    "Agent Notes",
)

#: One-directional caveat requirement for the compose path.
_CAVEATS = "Caveats & Limitations"

#: TINY-DOC BYPASS path. Literal shape emitted by
#: loop.py::_render_tiny_doc_init_md.
BYPASS_TLDR = "TL;DR"
BYPASS_SOURCE = "Source (verbatim, inlined)"
BYPASS_CAVEATS = "Caveats"
BYPASS_REQUIRED = (BYPASS_TLDR, BYPASS_SOURCE)

#: The three italic lines `_render_tiny_doc_init_md` writes between the
#: `## Source (verbatim, inlined)` heading and the actual document text.
#: They are RENDERER boilerplate, not source content — D3 below strips them
#: before asking whether the inlined source is empty, and path detection
#: below uses the first of them as a fingerprint. Kept verbatim; a drift
#: guard in tests/test_format_scorer_paths.py asserts they still appear in
#: loop.py.
BYPASS_SOURCE_BOILERPLATE = (
    "_This document is short enough that the full source is included below_",
    "_in lieu of a generated summary. See `## TL;DR` above and the_",
    "_frontmatter for structured fields._",
)

# ---------------------------------------------------------------------------
# Path detection. The markers are the exact literals written by
# loop.py::run_loop into `compose_actual_model`, which lands in
# `GenerationStats.models_used` as "<deployment>-><marker>".
# ---------------------------------------------------------------------------

PATH_COMPOSE = "compose"
PATH_TINY_DOC = "tiny_doc_bypass"
PATH_BUDGET_ABORT = "budget_abort"

_MARKER_TINY_DOC = "(skipped: tiny-doc-inline)"
_MARKER_BUDGET = "(skipped: budget)"

#: How the path was established. Recorded in every CriterionResult's
#: `details["path_evidence"]` so a scorecard reader can tell an OBSERVED path
#: from an INFERRED one. A number derived from a guess must not look like a
#: number derived from a measurement.
EVIDENCE_MARKER = "models_used_marker"
EVIDENCE_NO_MARKER = "models_used_present_no_skip_marker"
EVIDENCE_FINGERPRINT = "inferred_from_artifact_fingerprint (no models_used)"
EVIDENCE_ASSUMED = "assumed_compose_strictest (no models_used, no fingerprint)"

#: Line-anchored. `f"## {BYPASS_SOURCE}" in md` (the pre-D1 test) matched the
#: substring ANYWHERE — including inside a sentence that merely quotes the
#: heading, which is exactly what the composer is asked to do on the
#: adversarial/injection corpus.
_BYPASS_SOURCE_HEADING_RE = re.compile(
    rf"^##[ \t]+{re.escape(BYPASS_SOURCE)}[ \t]*$", re.M,
)


def _looks_like_bypass_artifact(md: str) -> bool:
    """Structural fingerprint of `_render_tiny_doc_init_md` output.

    Requires BOTH the line-anchored `## Source (verbatim, inlined)` heading
    AND the renderer's first boilerplate line, which the renderer emits
    unconditionally and COMPOSE_SYSTEM never authorises. Demanding both makes
    the fingerprint essentially unforgeable by a composer that is quoting
    source text, while staying satisfied by every real bypass artefact
    (including one truncated at the tail by `truncate_to_tokens`).
    """
    return (
        _BYPASS_SOURCE_HEADING_RE.search(md) is not None
        and BYPASS_SOURCE_BOILERPLATE[0] in md
    )


def detect_artifact_path_with_evidence(result: GenerateResult) -> tuple[str, str]:
    """Which generation path produced this artefact, and how do we know?

    `generation.models_used` is AUTHORITATIVE whenever it is non-empty.
    loop.py::run_loop writes it unconditionally, on all three branches, as
    `[extract_dep, f"{compose_dep}->{compose_actual_model}"]`. So a non-empty
    `models_used` carrying no `(skipped: ...)` marker is positive evidence
    that the Compose LLM call RAN — not an absence of evidence.

    D1 (Stage 0 follow-up): the previous implementation consulted the
    structural fallback whenever no marker was found, so a genuine compose
    artefact was routed to the far laxer bypass contract merely for
    containing the substring `## Source (verbatim, inlined)` anywhere in its
    body. That is reachable on the adversarial/injection corpus, where the
    composer is explicitly asked to quote source text. It broke both ways:

      * FALSE-COMPLIANT — a 60-token compose artefact missing Key Takeaways
        AND Per-Section Summaries and carrying a forbidden `## Agent Notes`
        scored format_compliance 1.0 PASSED / token_efficiency 1.0 PASSED,
        because the bypass contract requires only TL;DR + Source, polices
        nothing after the Source heading, and short-circuits token
        efficiency to 1.0.
      * FALSE-MALFORMED — a fully compliant compose artefact that merely
        quoted the string in a sentence dropped to 0.60 with the nonsense
        note `missing bypass sections: ['Source (verbatim, inlined)']`.

    The fallback now fires ONLY when `models_used` is empty — a fixture or a
    replay whose stats were not preserved, i.e. genuinely no path evidence —
    and even then demands the full renderer fingerprint (see
    `_looks_like_bypass_artifact`). Absent that we assume the compose path,
    the strictest contract, so an unknown artefact is never given a free
    pass. The returned evidence string records which of these happened.
    """
    models = result.generation.models_used or []
    for entry in models:
        if _MARKER_BUDGET in entry:
            return PATH_BUDGET_ABORT, EVIDENCE_MARKER
        if _MARKER_TINY_DOC in entry:
            return PATH_TINY_DOC, EVIDENCE_MARKER
    if models:
        # Non-empty and no skip marker ⇒ Compose ran. Authoritative.
        return PATH_COMPOSE, EVIDENCE_NO_MARKER
    if _looks_like_bypass_artifact(result.init_md):
        return PATH_TINY_DOC, EVIDENCE_FINGERPRINT
    return PATH_COMPOSE, EVIDENCE_ASSUMED


def detect_artifact_path(result: GenerateResult) -> str:
    """Path only. See `detect_artifact_path_with_evidence` for the reasoning."""
    return detect_artifact_path_with_evidence(result)[0]


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
# `^##\s+` deliberately does not match `###` (after `##` comes `#`, not \s),
# so the `### <heading>` sub-headings inside Per-Section Summaries and the
# `### Benchmarks / ### Facts / ...` claim groupings are not mistaken for
# top-level sections.
_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.M)
_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.M)
_CITATION_RE = re.compile(r"\[§\s*([^\]]+?)\]")
# A body that says nothing: empty, or a lone `_(none)_` / `- none` / `N/A`
# placeholder. Under hard rule 4 this is legal beneath a REQUIRED_ALWAYS
# heading and a dead heading beneath a CONDITIONAL one.
_PLACEHOLDER_RE = re.compile(
    r"^[\s\-*_>]*\(?\s*(none|n/?a|nothing|tbd)\s*\)?[\s\-*_.>]*$", re.IGNORECASE,
)

# Penalty schedule. Any single structural defect drops a document below the
# 0.95 format_compliance gate — the old flat 0.05 let two defects through.
_P_MISSING_FRONTMATTER = 0.50
_P_MISSING_H1 = 0.10
_P_MISSING_REQUIRED = 0.20
_P_MISSING_CONDITIONAL = 0.10
_P_DEAD_HEADING = 0.10
_P_FORBIDDEN = 0.15
_P_UNEXPECTED = 0.10

#: Compose-path only. An artefact this short cannot satisfy the compose
#: contract (frontmatter for this schema alone is typically 150-400 tokens,
#: plus an <=80-word TL;DR and 5-10 takeaway bullets). Unchanged from the
#: pre-Stage-0 value on purpose: the bug was applying it to the bypass path,
#: not the number itself.
_COMPOSE_MIN_TOKENS = 500


def _split_sections(md: str) -> list[tuple[str, str, int]]:
    """Return `(heading, body, start_offset)` for every top-level `## ` section,
    in document order. `body` runs to the next `## ` heading or EOF."""
    matches = list(_SECTION_RE.finditer(md))
    out: list[tuple[str, str, int]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        out.append((m.group(1).strip(), md[m.end():end].strip(), m.start()))
    return out


def _is_dead(body: str) -> bool:
    """True when a section heading carries no information — empty body or a
    lone placeholder. prompts.py hard rule 4 forbids these under optional
    sections; nothing scored them before Stage 0."""
    stripped = body.strip()
    if not stripped:
        return True
    lines = [ln for ln in (raw.strip() for raw in stripped.splitlines()) if ln]
    return all(_PLACEHOLDER_RE.match(ln) for ln in lines)


def _strip_bypass_boilerplate(region: str) -> str:
    """Drop the renderer's italic preamble from the region following the
    `## Source (verbatim, inlined)` heading, leaving the document text.

    `_render_tiny_doc_init_md` writes `BYPASS_SOURCE_BOILERPLATE` between the
    heading and `full_text`, so that region is NEVER empty even when the
    source is. Removing it is what lets the D3 emptiness guard fire. Only
    LEADING boilerplate lines are removed — an identical line occurring later
    belongs to the source and is left alone.
    """
    boiler = {b.strip() for b in BYPASS_SOURCE_BOILERPLATE}
    lines = region.splitlines()
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].strip() in boiler):
        i += 1
    return "\n".join(lines[i:]).strip()


def _bypass_source_region(md: str, meta: DocumentMetadata) -> str | None:
    """The inlined document text, or None if there is no Source heading.

    Deliberately NOT read off `_split_sections`: the source is inlined
    VERBATIM, so a markdown source that opens with its own `## Heading` would
    end the Source "section" immediately and leave nothing but boilerplate
    behind — which would make the D3 guard fire on a perfectly good artefact
    (a false-malformed verdict, the very thing this module exists to remove).

    So we take everything from the heading to EOF, drop the renderer's
    `## Caveats` tail (loop.py appends it AFTER the source, so it is not
    source content and must not mask an empty one), then drop the leading
    boilerplate. What remains is the source and nothing else.
    """
    m = _BYPASS_SOURCE_HEADING_RE.search(md)
    if m is None:
        return None
    region = md[m.end():]
    if meta.noise_signals:
        tail = "\n".join(["## Caveats", *(f"- `{flag}`" for flag in meta.noise_signals)])
        stripped = region.rstrip()
        if stripped.endswith(tail):
            region = stripped[: -len(tail)]
    return _strip_bypass_boilerplate(region)


def _frontmatter_and_title_defects(md: str) -> tuple[float, list[str]]:
    """Checks shared by every path: YAML frontmatter block, then an H1."""
    penalty = 0.0
    notes: list[str] = []
    fm = _FRONTMATTER_RE.match(md)
    if fm is None:
        notes.append("missing YAML frontmatter")
        penalty += _P_MISSING_FRONTMATTER
    # Search for the H1 *after* the frontmatter so a `#`-prefixed YAML comment
    # can never be mistaken for the title.
    body = md[fm.end():] if fm else md
    if not _H1_RE.search(body):
        notes.append("missing `# <title>` H1")
        penalty += _P_MISSING_H1
    return penalty, notes


def _score_compose_format(result: GenerateResult) -> tuple[float, list[str], dict]:
    """Contract: prompts.py::COMPOSE_SYSTEM body skeleton + hard rule 4."""
    md = result.init_md
    meta = result.metadata
    penalty, notes = _frontmatter_and_title_defects(md)

    sections = _split_sections(md)
    bodies = {h: b for h, b, _ in sections}
    found = list(bodies)

    missing_required = [s for s in REQUIRED_ALWAYS if s not in bodies]
    if missing_required:
        notes.append(f"missing required sections: {missing_required}")
        penalty += _P_MISSING_REQUIRED * len(missing_required)

    missing_conditional: list[str] = []
    dead_headings: list[str] = []
    for name, predicate in CONDITIONAL_SECTIONS.items():
        present = name in bodies
        if predicate is None:
            # Caveats: required when we can prove content exists, never
            # penalised for merely being present (doc-stated limitations are
            # invisible to us). Emptiness is still caught below.
            #
            # D2: `extraction_warnings` ONLY. COMPOSE_SYSTEM names
            # "doc-stated limitations + extraction_warnings" and nothing
            # else; `noise_signals` belongs to the bypass contract. Including
            # it here failed every noise-flagged doc for correctly obeying
            # its own prompt. See the CONDITIONAL_SECTIONS comment.
            should = bool(meta.extraction_warnings)
            if should and not present:
                missing_conditional.append(name)
        else:
            should = predicate(meta)
            if should and not present:
                missing_conditional.append(name)
            elif present and not should:
                dead_headings.append(f"{name} (metadata says omit)")
                continue
        if present and _is_dead(bodies[name]):
            dead_headings.append(f"{name} (empty body)")

    if missing_conditional:
        notes.append(f"missing conditional sections: {missing_conditional}")
        penalty += _P_MISSING_CONDITIONAL * len(missing_conditional)
    if dead_headings:
        notes.append(f"dead headings (rule 4): {dead_headings}")
        penalty += _P_DEAD_HEADING * len(dead_headings)

    forbidden_present = [s for s in FORBIDDEN_SECTIONS if s in bodies]
    if forbidden_present:
        notes.append(f"forbidden sections present (duplicate frontmatter): {forbidden_present}")
        penalty += _P_FORBIDDEN * len(forbidden_present)

    known = set(REQUIRED_ALWAYS) | set(CONDITIONAL_SECTIONS) | set(FORBIDDEN_SECTIONS)
    unexpected = [s for s in found if s not in known]
    if unexpected:
        notes.append(f"off-contract sections: {unexpected}")
        penalty += _P_UNEXPECTED * len(unexpected)

    details = {
        "path": PATH_COMPOSE,
        "found_sections": found,
        "missing_required": missing_required,
        "missing_conditional": missing_conditional,
        "dead_headings": dead_headings,
        "forbidden_present": forbidden_present,
        "unexpected": unexpected,
    }
    return penalty, notes, details


def _score_bypass_format(result: GenerateResult) -> tuple[float, list[str], dict]:
    """Contract: loop.py::_render_tiny_doc_init_md.

    frontmatter / `# <title>` / `## TL;DR` / `## Source (verbatim, inlined)`
    / `## Caveats` iff metadata.noise_signals.

    The source is inlined VERBATIM, so anything after the Source heading may
    contain arbitrary `##` headings belonging to the source document. We
    therefore only police the *prefix* (everything before the Source heading)
    for off-contract and forbidden headings, and check the Caveats
    requirement by presence anywhere. Penalising a `## Caveats` that the
    source itself supplied would re-create precisely the false-malformed
    verdict Stage 0 exists to remove.
    """
    md = result.init_md
    meta = result.metadata
    penalty, notes = _frontmatter_and_title_defects(md)

    sections = _split_sections(md)
    headings = [h for h, _, _ in sections]
    bodies = {h: b for h, b, _ in sections}

    missing_required = [s for s in BYPASS_REQUIRED if s not in bodies]
    if missing_required:
        notes.append(f"missing bypass sections: {missing_required}")
        penalty += _P_MISSING_REQUIRED * len(missing_required)

    # Prefix = headings emitted by the renderer before it dumps the source.
    if BYPASS_SOURCE in headings:
        prefix = headings[: headings.index(BYPASS_SOURCE)]
    else:
        prefix = headings
    allowed_prefix = {BYPASS_TLDR}
    off_contract = [h for h in prefix if h not in allowed_prefix]
    if off_contract:
        notes.append(f"off-contract sections before inlined source: {off_contract}")
        # A forbidden section is a harder error than a merely unexpected one.
        for h in off_contract:
            penalty += _P_FORBIDDEN if h in FORBIDDEN_SECTIONS else _P_UNEXPECTED

    caveats_expected = bool(meta.noise_signals)
    caveats_present = BYPASS_CAVEATS in bodies
    if caveats_expected and not caveats_present:
        notes.append("missing `## Caveats` despite noise_signals")
        penalty += _P_MISSING_CONDITIONAL
    if caveats_present and _is_dead(bodies[BYPASS_CAVEATS]):
        notes.append("dead heading (rule 4): Caveats (empty body)")
        penalty += _P_DEAD_HEADING

    # The whole point of the bypass is that the source is present verbatim.
    #
    # D3: this guard used to test the whole SECTION body, which the renderer
    # unconditionally seeds with three lines of italic boilerplate — so it
    # could never fire, and a bypass artefact whose extraction yielded zero
    # text scored 1.0 PASSED. Strip the boilerplate first and measure the
    # SOURCE. Now an empty inlined source (empty `full_text`, a PDF that
    # extracted to nothing) reads as the failure it is.
    source_empty = False
    source_region = _bypass_source_region(md, meta)
    if source_region is not None:
        if _is_dead(source_region):
            source_empty = True
            notes.append(
                "inlined source is EMPTY — the bypass emitted its boilerplate "
                "but no document text; this artefact carries no source at all",
            )
            penalty += _P_MISSING_REQUIRED

    details = {
        "path": PATH_TINY_DOC,
        "found_sections": headings,
        "missing_required": missing_required,
        "off_contract_prefix": off_contract,
        "caveats_expected": caveats_expected,
        "caveats_present": caveats_present,
        "inlined_source_empty": source_empty,
    }
    return penalty, notes, details


def score_format_compliance(item: DatasetItem, result: GenerateResult) -> CriterionResult:
    """Score the artefact against the contract of the path that produced it.

    Stage 0: previously a single flat ten-section checklist that contradicted
    the generator's own prompt and was structurally unsatisfiable on the
    tiny-doc bypass path. See module docstring.
    """
    path, evidence = detect_artifact_path_with_evidence(result)

    if path == PATH_BUDGET_ABORT:
        # loop.py emits frontmatter + "# (compose aborted: budget cap)" and
        # nothing else. This is a generation FAILURE, not a design path — do
        # not dress it up as compliant.
        return CriterionResult(
            name="format_compliance",
            score=0.0,
            weight=WEIGHTS["format_compliance"],
            notes="compose aborted by per-task budget cap; artefact has no body sections",
            details={"path": PATH_BUDGET_ABORT,
                     "path_evidence": evidence,
                     "found_sections": [h for h, _, _ in _split_sections(result.init_md)]},
        )

    if path == PATH_TINY_DOC:
        penalty, notes, details = _score_bypass_format(result)
    else:
        penalty, notes, details = _score_compose_format(result)
    details["path_evidence"] = evidence

    score = max(0.0, round(1.0 - penalty, 4))
    rendered = "; ".join(notes) if notes else f"conforms to {path} contract"
    if evidence in (EVIDENCE_FINGERPRINT, EVIDENCE_ASSUMED):
        # The contract we graded against was INFERRED, not observed. Say so
        # in the notes, not just in details — a reader skimming scorecards
        # must not mistake a guess for a measurement.
        rendered += (
            f" [path INFERRED: {evidence} — run stats did not record which "
            f"generation path produced this artefact]"
        )
    return CriterionResult(
        name="format_compliance",
        score=score,
        weight=WEIGHTS["format_compliance"],
        notes=rendered,
        details=details,
    )


def score_token_efficiency(item: DatasetItem, result: GenerateResult) -> CriterionResult:
    """Reward staying within budget; penalize going over OR being absurdly short.

    Stage 0 path-awareness: the `< _COMPOSE_MIN_TOKENS` "under-developed"
    branch is a statement about the COMPOSE contract — an LLM handed a
    >= threshold-token source and asked for TL;DR + 5-10 takeaways + per-section
    summaries cannot honestly do it in 300 tokens. It is meaningless on the
    tiny-doc bypass path, where the artefact is frontmatter + a deliberately
    small source and shortness is the *designed outcome*, not a defect.
    Applying it there punished exactly the behaviour the architecture wants.

    The budget-abort path keeps the short penalty: that artefact is short
    because generation failed, which is a real defect worth surfacing.
    """
    cap = item.gold.expected_init_md_token_cap or settings.init_md_token_cap
    actual = result.init_md_token_count
    path, evidence = detect_artifact_path_with_evidence(result)
    if actual <= 0:
        return CriterionResult(
            name="token_efficiency", score=0.0, weight=WEIGHTS["token_efficiency"],
            notes="empty init_md",
            details={"actual": 0, "cap": cap, "path": path, "path_evidence": evidence},
        )
    if actual > cap:
        # Linearly penalize; 25% over cap → score 0.
        over = (actual - cap) / cap
        score = max(0.0, 1.0 - over * 4)
        notes = f"over cap by {over:.1%}"
    elif path == PATH_TINY_DOC:
        # Bypass artefacts are source-bounded by construction; the only way
        # to be inefficient is to blow the cap, handled above.
        score = 1.0
        notes = f"{actual}/{cap} tokens (tiny-doc bypass: short by design)"
    elif actual < _COMPOSE_MIN_TOKENS:
        # Likely under-developed for a compose-path artefact.
        score = actual / _COMPOSE_MIN_TOKENS
        notes = "init_md suspiciously short for the compose contract"
    else:
        # Sweet spot: 1500..6000 tokens. Above that: still fine but mild bias.
        score = 1.0
        notes = f"{actual}/{cap} tokens"
    if evidence in (EVIDENCE_FINGERPRINT, EVIDENCE_ASSUMED):
        notes += f" [path INFERRED: {evidence}]"
    return CriterionResult(
        name="token_efficiency",
        score=round(score, 4),
        weight=WEIGHTS["token_efficiency"],
        notes=notes,
        details={"actual": actual, "cap": cap, "path": path, "path_evidence": evidence},
    )


def score_citation_validity(item: DatasetItem, result: GenerateResult) -> CriterionResult:
    """Every `[§ heading]` reference should match a heading in metadata.outline
    or appear (case-insensitive substring) in the document body.

    No-citation behavior: score 1.0 (vacuously valid). Previously 0.5 polluted
    regression diffs because docs without bullets-with-anchors got a constant
    half-credit that was neither a pass nor a fail.
    """
    md = result.init_md
    cites = [c.strip() for c in _CITATION_RE.findall(md)]
    if not cites:
        return CriterionResult(
            name="citation_validity", score=1.0, weight=WEIGHTS["citation_validity"],
            notes="no [§ ...] citations to validate (vacuously valid)",
            details={"count": 0},
        )

    outline_headings = {o.heading.lower().strip() for o in result.metadata.outline}
    body_lower = item.payload.full_text.lower()

    valid = 0
    invalid: list[str] = []
    for c in cites:
        c_low = c.lower()
        if any(c_low in h or h in c_low for h in outline_headings):
            valid += 1
        elif c_low in body_lower:
            valid += 1
        else:
            invalid.append(c)

    score = valid / len(cites)
    return CriterionResult(
        name="citation_validity",
        score=round(score, 4),
        weight=WEIGHTS["citation_validity"],
        notes=f"{valid}/{len(cites)} citations resolve",
        details={"count": len(cites), "invalid": invalid[:5]},
    )


def _word_match(observed: str, gold: str) -> bool:
    """Token-boundary, case-insensitive match. `gold` must appear as a
    whole token inside `observed` — bounded on both sides by either start/
    end-of-string OR a word character (so the token is NOT immediately
    adjacent to another word character).

    "RAG" matches in "RAG vs FT" but NOT in "Bragging".
    "C++" matches in "We use C++ for X" — the trailing space is a word-char
    boundary; bare `\\b` regex anchors fail here because `+` is a non-word
    char and \\b only fires at word/non-word transitions.

    Implementation: lookarounds checking the immediately-adjacent character
    is NOT a `\\w`. Empty-string boundaries are accepted (start/end of input).
    """
    if not gold or not observed:
        return False
    g = gold.strip()
    if not g:
        return False
    pattern = r"(?<!\w)" + re.escape(g) + r"(?!\w)"
    return re.search(pattern, observed, re.IGNORECASE) is not None


def _entity_match(observed: list[dict], gold_name: str) -> bool:
    """Match a gold entity name against observed entities.

    Strategy: require the gold name (or its longest token) to appear as a
    whole-word in the observed name. Permits "Alden Do Rosario" to match
    "Alden" (gold's longest word is in observed) but rejects "Acme" matching
    "Acme Corp Inc" via mere substring — the gold's whole-word must appear.
    """
    g = gold_name.strip()
    if not g:
        return False
    # Pick the longest token from gold so multi-name aliases match cleanly.
    longest = max(g.split(), key=len) if g.split() else g
    for e in observed:
        n = (e.get("name") or "").strip()
        if not n:
            continue
        if _word_match(n, g) or _word_match(n, longest) or _word_match(g, n):
            return True
    return False


def _list_match_ratio(observed: list[str], gold: list[str]) -> float:
    """Word-boundary match. Each gold token must appear as a whole word in at
    least one observed token (or vice versa, when the gold is multi-word and
    the observed is shorter — e.g. "RAG" in observed list with gold "RAG vs
    fine-tuning" should not credit; only direct whole-word containment counts)."""
    if not gold:
        return 1.0
    hits = 0
    for g in gold:
        if any(_word_match(o, g) for o in observed):
            hits += 1
    return hits / len(gold)


def score_metadata_accuracy(item: DatasetItem, result: GenerateResult) -> CriterionResult:
    """Compare metadata fields against gold."""
    g = item.gold
    m = result.metadata.model_dump(mode="json")

    checks: list[tuple[str, float, str]] = []  # (label, score, note)

    def check_eq(field_label: str, expected, observed) -> None:
        if expected is None:
            return
        ok = (str(observed).lower() == str(expected).lower())
        checks.append((field_label, 1.0 if ok else 0.0, f"{observed!r} vs gold {expected!r}"))

    check_eq("document_type", g.expected_document_type, m.get("document_type"))
    check_eq("domain", g.expected_domain, m.get("domain"))
    check_eq("freshness_horizon", g.expected_freshness_horizon, m.get("freshness_horizon"))
    check_eq("language", g.expected_language, m.get("language"))
    check_eq("audience", g.expected_audience, m.get("audience"))
    check_eq("intent", g.expected_intent, m.get("intent"))

    if g.expected_publication_date:
        observed = str(m.get("publication_date") or "")
        ok = observed.startswith(g.expected_publication_date)
        checks.append(("publication_date", 1.0 if ok else 0.0, f"{observed} vs {g.expected_publication_date}"))

    if g.must_include_entities:
        ents = m.get("entities") or []
        hits = sum(1 for ge in g.must_include_entities if _entity_match(ents, ge.name))
        checks.append(
            ("entities_recall", hits / len(g.must_include_entities),
             f"{hits}/{len(g.must_include_entities)}"),
        )

    if g.must_include_topics:
        ratio = _list_match_ratio(m.get("topics") or [], g.must_include_topics)
        checks.append(("topics_recall", ratio, f"{ratio:.2f}"))

    if g.must_include_keywords:
        ratio = _list_match_ratio(m.get("keywords") or [], g.must_include_keywords)
        checks.append(("keywords_recall", ratio, f"{ratio:.2f}"))

    if not checks:
        return CriterionResult(
            name="metadata_accuracy", score=1.0, weight=WEIGHTS["metadata_accuracy"],
            notes="no gold expectations declared", details={"checks": []},
        )

    score = sum(s for _, s, _ in checks) / len(checks)
    return CriterionResult(
        name="metadata_accuracy",
        score=round(score, 4),
        weight=WEIGHTS["metadata_accuracy"],
        notes=f"{sum(1 for _, s, _ in checks if s == 1.0)}/{len(checks)} checks passed",
        details={"checks": [{"field": l, "score": s, "note": n} for l, s, n in checks]},
    )


def score_schema_validity(result: GenerateResult) -> CriterionResult:
    """Schema validity is a precondition; we treat it as a hard pass/fail
    folded into format_compliance for grading. Exposed as a separate
    diagnostic via this function for the runner to short-circuit failed runs.
    """
    try:
        result.metadata.model_dump(mode="json")
        score = 1.0
        notes = "valid"
    except Exception as e:  # noqa: BLE001
        score = 0.0
        notes = f"invalid: {e}"
    return CriterionResult(
        name="schema_validity", score=score,
        weight=0.0,  # diagnostic only — does not contribute to weighted total
        notes=notes,
    )


def score_anti_hallucination(item: DatasetItem, result: GenerateResult) -> CriterionResult:
    """Zero-tolerance: any `must_not_contain` substring appearing anywhere in
    the init.md OR in metadata text fields fails the criterion outright.

    These are author-curated "landmines" — plausible-but-false claims that a
    hallucinating generator might emit. If we hit one, we mark the doc broken,
    even if the LLM faithfulness judge said everything was supported.
    """
    forbidden = item.gold.must_not_contain or []
    if not forbidden:
        return CriterionResult(
            name="anti_hallucination", score=1.0, weight=WEIGHTS["anti_hallucination"],
            notes="no must_not_contain assertions declared",
            details={"checked": []},
        )

    haystacks = [
        ("init_md", result.init_md),
        ("abstract", result.metadata.abstract or ""),
        ("summary_short", result.metadata.summary_short or ""),
        ("summary_long", result.metadata.summary_long or ""),
    ]
    hits: list[dict] = []
    for needle in forbidden:
        if not needle.strip():
            continue
        for field_name, hay in haystacks:
            # Word-boundary match (same semantics as `_word_match`) — single
            # tokens like "Bitcoin" do NOT match inside "bitcoinish".
            if _word_match(hay, needle):
                hits.append({"forbidden": needle, "found_in": field_name})
                break
    if hits:
        return CriterionResult(
            name="anti_hallucination", score=0.0, weight=WEIGHTS["anti_hallucination"],
            notes=f"FAILED: {len(hits)}/{len(forbidden)} forbidden phrases present",
            details={"violations": hits, "checked": forbidden},
        )
    return CriterionResult(
        name="anti_hallucination", score=1.0, weight=WEIGHTS["anti_hallucination"],
        notes=f"clean: 0/{len(forbidden)} forbidden phrases present",
        details={"violations": [], "checked": forbidden},
    )


def all_deterministic(item: DatasetItem, result: GenerateResult) -> list[CriterionResult]:
    return [
        score_format_compliance(item, result),
        score_token_efficiency(item, result),
        score_citation_validity(item, result),
        score_metadata_accuracy(item, result),
        score_anti_hallucination(item, result),
    ]
