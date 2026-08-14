"""Synthetic Rater Panel — Semantic Similarity Rating (SSR) over saved runs.

WHAT THIS PRODUCES, STATED BEFORE ANYTHING ELSE
-----------------------------------------------
This module produces **judge-vs-synthetic-panel agreement**. It does NOT
produce judge-vs-human kappa, and nothing it emits may be read as human
validation of the judge. Every artefact it writes carries `METHOD_LABEL` and
the caveat block in `HONEST_FRAME` so that a number cannot travel away from
its method.

That distinction is the whole reason this file is careful. The SSR result it
is built on (57 real consumer surveys, 9,300 human responses; 90% of human
test-retest reliability; KS similarity > 0.85; beat a LightGBM model trained
on demographics) validated synthetic panels against human **consumer
preference** distributions. This scorer applies the same machinery to
**expert annotation of factual faithfulness and coverage**, which is a
different task with different failure modes. Whether the transfer holds is an
ASSUMPTION, and it is an assumption THIS INSTRUMENT CANNOT TEST — testing it
requires exactly the human annotators the panel exists to avoid renting.

So the honest outcome of running this is not "the judge is calibrated". It is:
the `judge_never_calibrated` blocker is replaced by
`judge_calibrated_vs_synthetic_panel_only`, which carries the method in its
name. A blocker is still a blocker. `citable` stays False. What changes is
that a reader now knows a second, independent, differently-vendored
instrument either agrees with the judge or does not — and disagreement is
real information about the judge even when agreement is not proof of it.

WHY SSR AND NOT "ASK A SECOND MODEL FOR A SCORE"
------------------------------------------------
Asking an LLM for a direct 1-5 rating produces garbage: ratings pile up on 4,
barely move with the artifact, and correlate with prose style. The SSR method
is the fix, and it has two halves that must BOTH hold or the method is not
being used:

  (a) The rater writes NATURAL FREE TEXT and is never shown a scale. The
      prompt in this module mentions no numbers, no scales, no levels and no
      grades other than a single negative constraint telling the rater not to
      produce one — and `detect_rating_leak()` checks compliance on every
      impression, because an unenforced constraint is a hope.

  (b) The text is mapped to an ordinal level by EMBEDDING SIMILARITY against
      anchor statements written at known levels (`panel_anchors.yaml`).

  (c) Persona conditioning is load-bearing, not decoration. The published
      result is explicit that removing demographic conditioning COLLAPSED
      accuracy. `panel_personas.yaml` therefore conditions seven raters with
      genuinely different professional accountability, and the panel is
      constructed so two of them (`fact_checker`, `investigative_journalist`)
      hunt opposite failure modes.

THE KNOWN WEAKNESS, NAMED
-------------------------
Sentence embeddings are dominated by TOPIC, not polarity. "The dates all
check out" and "the dates are wrong" are near neighbours because they are
about the same thing. Naive SSR dies here. Three things are done about it:

  1. The anchors differ in SITUATION, not only in adjective (see the header
     of `panel_anchors.yaml`).
  2. The SIMILARITY MARGIN — top anchor minus runner-up — is computed,
     reported per impression, and flagged when it falls below
     `DEFAULT_AMBIGUOUS_MARGIN`. An impression that is nearly equidistant
     between two anchors has been assigned by a coin flip, and a coin flip
     that renders as a score is the failure mode this whole repo keeps
     finding. It is never silently rounded.
  3. `validate_anchors()` embeds held-out PARAPHRASES of each level (the
     `probes:` in the anchor file, never used as anchors) and measures how
     many map back to their own level. That is `anchor_probe_accuracy`, an
     instrument-health number reported beside every run. Below
     `MIN_PROBE_ACCURACY` the summary is stamped `instrument_degraded` and
     its agreement statistics are marked not-citable — because an instrument
     that cannot recover its own paraphrases cannot place a stranger's.

MEASUREMENTS (text-embedding-3-small, 2026-08-07, 20 held-out probes)
----------------------------------------------------------------------
Measured, not assumed. `validate_anchors()` against the live embedder:

    exact level recovered          15/20   (0.75; chance is 0.20)
    within one grid step           18/20   (0.90)
    median top-vs-runner-up margin 0.0277
    adjacent-anchor cosine         0.55 - 0.66 (same criterion)

The two far misses are the named weakness doing exactly what it does, and
both are worth reading before trusting any single mapping:

  * coverage, a 1.0 probe ("Nothing important has been left behind...")
    landed on the 0.0 anchor ("It leaves out nearly everything that
    matters..."). Both sentences are ABOUT things being left out; the
    polarity is carried by a negation, and negation is close to invisible
    to a bag-of-meaning embedding. Anchors whose polarity is carried by
    CONTENT survive this; anchors whose polarity is carried by "not" do not.
  * faithfulness, a 0.25 probe landed on 0.75 — with a margin of 0.0012,
    i.e. the mapping flagged ITSELF as a coin flip. That is the margin
    doing its job.

MARGIN IS TRIAGE, NOT VALIDITY. Also measured: correct and incorrect
mappings' margins OVERLAP heavily (correct mappings occur at margins as low
as 0.0002; one incorrect mapping had a margin of 0.0717). So a healthy
margin does NOT mean a correct placement, and `ambiguous=False` must never
be read as "this one is right". The margin's honest use is to route the
low-confidence mappings to a human first.

FIRST LIVE RUN — READ THIS BEFORE QUOTING ANY PANEL NUMBER
-----------------------------------------------------------
7 documents of `bench/dataset` against arm `bakeoff3_a5-luna`, 49 rater
calls, 2026-08-07. $0.49/document ($0.20 on a short support ticket, $0.82 on
an arXiv paper), $3.44 total, 100% priced, 436,912 input / 6,644 output
tokens, prompt cache hit rate 0.00. Embeddings were $0.0001/document — three
to four orders of magnitude below the rater calls, so the SSR mapping half of
this instrument is free and every cost decision is about the impressions.

    criterion       judge bins        panel bins        kappa
    faithfulness    4,3,2,4,4,1,3     2,2,2,2,2,2,2     DEGENERATE (panel)
    coverage        4,4,4,4,4,4,4     4,2,2,2,2,3,4     DEGENERATE (judge)

NEITHER CRITERION PRODUCED A USABLE AGREEMENT NUMBER, for two opposite
reasons, and both of them are worth more than the kappa would have been:

  1. THE JUDGE'S `coverage` COLUMN HAS NO VARIANCE. It is 1.0 on all 16
     documents of this corpus, not just the 7 rated. A criterion carrying
     0.25 of the rubric weight that returns the same value for every
     document cannot be validated by agreement with ANY second rater —
     buying human annotation would not have rescued it either. This is a
     finding about the benchmark that the missing calibration set would
     never have surfaced, because a calibration set is scored on the same
     constant column.

  2. THE PANEL'S `faithfulness` COLLAPSED TO 0.5 EVERYWHERE — an INSTRUMENT
     failure, and it says nothing about the judge. Diagnosed, not guessed:
     the raters' actual text is clearly positive ("the substantive claims
     all stand up against the source", "the prices, limits ... all match"),
     but real impressions are long, enumerative and mixed-valence, and the
     0.5 anchor is the longest and most enumerative anchor. Measured
     similarities on `faq_billing`/technical_editor: 0.5 anchor 0.513, 1.0
     anchor 0.474, 0.75 anchor 0.403. The impression is closer to "mixed
     bag" on STYLE while disagreeing with it on SUBSTANCE.

     Two fixes were tried on the collected impressions and BOTH FAILED, so
     neither is shipped: (a) mapping only the first one or two sentences
     produced variance but no correlation with the judge; (b) recomputing
     panel faithfulness as the harmonic mean of the two blocks, mirroring
     the judge's own formula, moved kappa from 0.0 to -0.17.

     The untried candidate, and the top follow-up, is to elicit a SHORT
     bottom-line sentence per criterion alongside the long impression (still
     free text, still no numbers) and map that instead — matching the
     register of the anchors to the register of the response, which is what
     the SSR method actually describes. That needs a fresh $3.44 run to
     evaluate and must not be judged on the existing transcripts, which were
     produced under the other prompt.

  3. `anchor_probe_accuracy` DID NOT PREDICT THIS. It was 0.75 while the
     instrument was compressing every real impression into one bin, because
     probes are anchor-shaped by construction and real impressions are not.
     The probe check is a floor, not a warrant. `agreement()` now reports a
     one-sided collapse as DEGENERATE rather than as the clean 0.0 the
     estimator returns, which is what makes this visible at all.

WHAT DID WORK, AND IS THE REASON TO KEEP THIS. Dispersion behaved exactly as
designed. On `gutenberg_alice_excerpt` the seven lenses split across the full
scale on the SAME artifact — retrieval_engineer 0.25, technical_editor /
investigative_journalist / downstream_agent / compliance_reviewer 0.5,
domain_sme 0.75, fact_checker 1.0 (range 0.75, flagged high-dispersion) —
because they were reading for different things and finding different
problems. That is a property a single judge structurally cannot report: it
picks one of those seven readings and prints it with the same confidence it
prints an uncontested one. The judge printed 0.2338.

Cost accounting, ledger pricing, leak detection (1 rating-shaped leak in 49
replies), the ambiguity flag (domain_sme's Alice impression mapped to 0.75
over 0.5 by a margin of 0.0175 and was correctly flagged as a coin flip),
corpus-drift refusal and the blocker rename all behaved as specified.

MEAN-CENTERING WAS TRIED AND IS WORSE. The standard "remove the dominant
topical component" trick (subtract the centroid of a criterion's five
anchors from every vector before the cosine) was implemented and measured
on the same probes: faithfulness fell 7/10 -> 5/10 and coverage stayed
8/10, while raising the median margin — i.e. it made the instrument MORE
confident and LESS correct, which is the worst possible direction. It is
not used. This paragraph exists so nobody re-derives it as an obvious
improvement and ships it on the strength of the reasoning alone.

VENDOR SEPARATION
-----------------
No instrument may grade its own family. The arms are OpenAI / Google /
Chinese-lab, the LLM judge is Anthropic, so the panel is OPENAI-REASONING:
`openai:gpt-5.6-sol` (probed live from this repo 2026-08-07: reachable,
returns the undated alias `gpt-5.6-sol`). That does mean the panel shares a
vendor with several ARMS, which is a real and stated limitation: panel
agreement with the judge about an OpenAI arm's output carries a self-vendor
caveat that the same statistic about a Gemini arm does not. It is recorded in
`vendor_overlap` per document rather than argued away.

POST-HOC, LIKE HHEM, AND FOR THE SAME REASON
---------------------------------------------
`score_panel_posthoc(run_dir)` operates over a FINISHED run's saved outputs:
seven reasoning-model calls per document is not something to put on a sweep's
critical path, and the inputs it needs — source text (corpus) and init.md
(`runs/<tag>/outputs/<doc_id>.json`) — are both already persisted. It mirrors
`runner.score_hhem_posthoc` and deliberately does NOT import it: the two
properties that pass carries (prove the corpus has not drifted; record an
unscoreable document as UNSCORED with a reason rather than scoring it 0.0)
are reimplemented here in ~20 lines, and `test_panel_scorer.py` pins the
digest implementation against the runner's so drift is caught by a test
rather than by a wrong number.

Nothing in this module writes to `runner.py`, `cli.py`, `arms.yaml` or
`model_rates.yaml`, and nothing it does runs on a sweep's critical path.

WIRING `bench panel --tag` (for whoever owns cli.py)
----------------------------------------------------
The entry point takes no argument `bench hhem` does not already have an
equivalent of, so the subcommand is a copy of `cmd_hhem` with two names
changed::

    def cmd_panel(args):
        from customgpt_indexer.bench.scorers.panel import score_panel_posthoc
        run_dir = Path("bench/runs") / args.tag
        summary = score_panel_posthoc(
            run_dir,
            dataset_root=Path(args.dataset) if args.dataset else None,
            only_doc_ids=(args.only.split(",") if args.only else None),
        )
        print(summary["note"])
        print(f"  detail: {run_dir / 'panel.json'}")
        return 0

`score_panel_posthoc` is sync (it owns its event loop, like `cmd_hhem`'s
callee owns none); `score_panel_posthoc_async` is the same function for a
caller that already has a loop running.

WHY THIS IS NOT A RUBRIC CRITERION
-----------------------------------
The panel emits no `CriterionResult` and adds no column to `rubric.WEIGHTS`
or `rubric.DIAGNOSTIC_CRITERIA`. It is not a seventh opinion about document
quality to average in; it is an instrument pointed AT the judge. Filing it as
a criterion would (a) inherit `CriterionResult.passed`'s 0.0 default
threshold and render a green tick next to any score at all, and (b) invite
someone to average a panel median with a judge score, which would destroy the
only thing the panel is for — being independent of the judge.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Identity + method stamp. Every artefact this module writes carries these.
# ---------------------------------------------------------------------------

METHOD_LABEL = "synthetic-rater-panel/SSR-v1"

HONEST_FRAME = (
    "METHOD: Semantic Similarity Rating over a SYNTHETIC persona panel. This "
    "is judge-vs-PANEL agreement, NOT judge-vs-human kappa. The published SSR "
    "result (57 consumer surveys / 9,300 human responses, ~90% of human "
    "test-retest reliability) validated synthetic panels against human "
    "CONSUMER PREFERENCE distributions; transferring it to expert annotation "
    "of factual faithfulness and coverage is an ASSUMPTION this instrument "
    "cannot test. No number here is human validation of the judge, and none "
    "of them clears a calibration gate."
)

#: Criteria the panel rates. Deliberately the SAME two names the LLM judge
#: uses, because the entire point is to compare like with like — but they are
#: NEVER emitted as `CriterionResult`s (see the module docstring).
PANEL_CRITERIA: tuple[str, ...] = ("faithfulness", "coverage")

#: The ordinal grid. Chosen to line up exactly with
#: `calibrate._bin_score(..., n_bins=5)`: 0.0->0, 0.25->1, 0.5->2, 0.75->3,
#: 1.0->4. Same grid on both sides is what makes a quadratic-weighted kappa
#: between panel and judge mean anything.
ANCHOR_LEVELS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

#: THIRD VENDOR, HIGH REASONING. Arms are OpenAI/Google/Chinese-lab; the LLM
#: judge is Anthropic. `openai:gpt-5.6-sol` was probed live from this repo on
#: 2026-08-07 (reachable; reports the undated alias `gpt-5.6-sol`; requires
#: `max_completion_tokens`, which `providers.openai_compat` already handles
#: via `is_reasoning_model`). `openai:gpt-5.5` is the documented alternative
#: at the same price point.
DEFAULT_PANEL_MODEL = "openai:gpt-5.6-sol"

#: The embedding map. $0.02 / 1M tokens — three orders of magnitude below the
#: panel calls, so the mapping half of SSR is effectively free and the cost
#: story is entirely about the impressions.
DEFAULT_EMBED_MODEL = "openai:text-embedding-3-small"

# --- Embedding price -------------------------------------------------------
#
# `model_rates.yaml` has NO embedding row and this module may not add one: it
# is owned by another workstream and its rows are shaped for chat calls
# (in/out/cached_in/context_tiers), while an embedding call has input tokens
# and no output at all. `price()` therefore raises `UnknownModelError` here.
#
# The house rule is "a missing row raises; never invent a fallback rate". The
# constant below is NOT an invented rate — it is a published one, recorded
# with the same discipline a real row would carry, and every cost derived from
# it is stamped with `EMBED_RATE_SOURCE` so a reader can see it did not come
# from the price book. `_price_embedding()` still ASKS the price book first,
# so the day somebody adds the row, the book wins automatically.
EMBED_RATE_USD_PER_MTOK = 0.02
EMBED_RATE_SOURCE_URL = "https://developers.openai.com/api/docs/pricing"
EMBED_RATE_VERIFIED_ON = "2026-08-07"
EMBED_RATE_SOURCE = (
    f"panel.py:EMBED_RATE_USD_PER_MTOK={EMBED_RATE_USD_PER_MTOK}/1Mtok "
    f"verified={EMBED_RATE_VERIFIED_ON} src={EMBED_RATE_SOURCE_URL} "
    "(model_rates.yaml has no embedding row — see the PRICING note in panel.py)"
)

# ---------------------------------------------------------------------------
# Budgets and thresholds. Every one is env-overridable so a long-document or
# cost-constrained run can be retuned without a code change, and every one is
# recorded in the emitted summary so a scorecard says exactly what ran.
# ---------------------------------------------------------------------------

#: Source tokens shown to each rater, head + tail. NOT the whole document: at
#: $5/1M input and seven raters, a 500K-token source would cost ~$17.50 per
#: document per criterion pass. The fraction actually shown is REPORTED per
#: document (`source_fraction_shown`), exactly like the judge's truncation
#: telemetry — a panel that read 4% of a document is a real measurement of a
#: prefix, and must not be readable as a measurement of the document.
DEFAULT_SOURCE_EXCERPT_TOKENS = 8_000
#: Of that budget, the share taken from the head. The tail is worth paying for:
#: conclusions, effective dates and caveats live at the end, and a head-only
#: excerpt systematically biases `coverage` toward "the opening made it over".
DEFAULT_HEAD_FRACTION = 0.65

#: init.md is capped at 8192 tokens by the pipeline; this is a guard, not a
#: policy. Truncating the artefact under test would make the panel rate a
#: prefix of the thing the judge rated in full, so exceeding it DEGRADES.
DEFAULT_MAX_INIT_MD_TOKENS = 12_000

#: Reasoning models spend this budget on hidden reasoning BEFORE emitting
#: text. Set generously: a rater that runs out mid-thought returns empty text
#: with `finish_reason="length"`, which is detected and degraded rather than
#: mapped (an empty impression maps to whichever anchor is nearest the void).
DEFAULT_MAX_OUTPUT_TOKENS = 4_000

#: Below this cosine margin between the best and second-best anchor, the
#: assignment is a coin flip and is FLAGGED, never silently rounded.
#:
#: SET FROM DATA, NOT FROM TASTE: the 20-probe margin distribution measured
#: on 2026-08-07 has a median of 0.0277, so 0.02 flags roughly the bottom
#: third of mappings. Read the MEASUREMENTS section before treating this as a
#: validity test — correct and incorrect mappings' margins overlap, so a
#: comfortable margin is NOT evidence of a correct placement. This threshold
#: buys triage (which mappings a human should look at first), nothing more.
DEFAULT_AMBIGUOUS_MARGIN = 0.02

#: Fraction of held-out probes that must map back to their own anchor level
#: for the instrument to be considered able to discriminate at all. 0.6 of 20
#: probes across a 5-level grid is far above the 0.2 chance rate while
#: allowing adjacent-level confusion, which is the error an ordinal
#: instrument is allowed to make. MEASURED HEADROOM IS THIN: the shipped
#: anchors score 0.75 against this 0.60 floor, so a careless anchor edit can
#: cross it — which is the point of having the floor rather than a hope.
MIN_PROBE_ACCURACY = 0.6

#: Panel dispersion at or above this (in grid steps, max-min) marks the
#: artifact GENUINELY AMBIGUOUS: the raters read the same document and the
#: same note and came to materially different conclusions. This is the most
#: useful thing the panel emits and it has no counterpart in a single judge,
#: which silently picks one of those conclusions and reports it as fact.
HIGH_DISPERSION_RANGE = 0.5


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        log.warning("%s=%r is not an integer — using %d", name, raw, default)
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("%s=%r is not a float — using %r", name, raw, default)
        return default


def _env_str(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default


_HERE = Path(__file__).resolve().parent
#: Siblings of `bench/`, shipped inside the package (see pyproject
#: `package-data`). Resolved from `__file__` rather than from the CWD for the
#: same reason `packaged_rate_book_path()` is: a data file found by CWD is a
#: data file that is absent in half the environments that run this code.
DEFAULT_PERSONAS_PATH = _HERE.parent / "panel_personas.yaml"
DEFAULT_ANCHORS_PATH = _HERE.parent / "panel_anchors.yaml"


@dataclass(frozen=True)
class PanelConfig:
    """All knobs in one place so a summary can record exactly what ran."""

    panel_model: str = field(
        default_factory=lambda: _env_str("PANEL_MODEL", DEFAULT_PANEL_MODEL))
    embed_model: str = field(
        default_factory=lambda: _env_str("PANEL_EMBED_MODEL", DEFAULT_EMBED_MODEL))
    source_excerpt_tokens: int = field(
        default_factory=lambda: _env_int("PANEL_SOURCE_EXCERPT_TOKENS",
                                         DEFAULT_SOURCE_EXCERPT_TOKENS))
    head_fraction: float = field(
        default_factory=lambda: _env_float("PANEL_HEAD_FRACTION", DEFAULT_HEAD_FRACTION))
    max_init_md_tokens: int = field(
        default_factory=lambda: _env_int("PANEL_MAX_INIT_MD_TOKENS",
                                         DEFAULT_MAX_INIT_MD_TOKENS))
    max_output_tokens: int = field(
        default_factory=lambda: _env_int("PANEL_MAX_OUTPUT_TOKENS",
                                         DEFAULT_MAX_OUTPUT_TOKENS))
    ambiguous_margin: float = field(
        default_factory=lambda: _env_float("PANEL_AMBIGUOUS_MARGIN",
                                           DEFAULT_AMBIGUOUS_MARGIN))
    personas_path: Path = field(default_factory=lambda: DEFAULT_PERSONAS_PATH)
    anchors_path: Path = field(default_factory=lambda: DEFAULT_ANCHORS_PATH)

    def as_dict(self) -> dict[str, Any]:
        return {
            "panel_model": self.panel_model,
            "embed_model": self.embed_model,
            "source_excerpt_tokens": self.source_excerpt_tokens,
            "head_fraction": self.head_fraction,
            "max_init_md_tokens": self.max_init_md_tokens,
            "max_output_tokens": self.max_output_tokens,
            "ambiguous_margin": self.ambiguous_margin,
            "personas_path": str(self.personas_path),
            "anchors_path": str(self.anchors_path),
        }


class PanelDataError(RuntimeError):
    """A persona or anchor file is missing or malformed.

    Raises rather than falling back to built-in defaults, for the same reason
    `price()` has no fallback rate: an instrument that silently substitutes a
    different ruler produces numbers that look like the ones it was supposed
    to produce."""


class PanelUnavailableError(RuntimeError):
    """The panel cannot run at all (no key, no client, no model)."""


# ---------------------------------------------------------------------------
# Personas + anchors
# ---------------------------------------------------------------------------

#: Words whose presence in a PERSONA or ANCHOR file would leak a rating frame
#: into the prompt and break the premise of SSR. Enforced by a test, not only
#: by review — the failure is invisible in output and would quietly convert
#: this scorer into the direct-rating scorer it exists to replace.
RATING_FRAME_WORDS = (
    "score", "rating", "rate it", "scale", "out of ten", "out of five",
    "stars", "grade", "percentile", "1-5", "1-10", "0-100",
)


@dataclass(frozen=True)
class Persona:
    id: str
    name: str
    lens: str
    background: str


@dataclass(frozen=True)
class AnchorLevel:
    criterion: str
    level: float
    text: str
    probes: tuple[str, ...]


@dataclass(frozen=True)
class AnchorSet:
    version: str
    #: criterion -> ordered anchors, ascending by level
    by_criterion: dict[str, tuple[AnchorLevel, ...]]
    #: criterion -> the impression block that criterion is read from
    prompt_block: dict[str, str]

    def probes(self) -> list[AnchorLevel]:
        """Held-out paraphrases, flattened, for `validate_anchors`."""
        out: list[AnchorLevel] = []
        for anchors in self.by_criterion.values():
            for a in anchors:
                for p in a.probes:
                    out.append(AnchorLevel(
                        criterion=a.criterion, level=a.level, text=p, probes=()))
        return out


def load_personas(path: Path | None = None) -> tuple[str, list[Persona]]:
    """`(panel_version, personas)`. Raises on anything malformed."""
    p = Path(path or DEFAULT_PERSONAS_PATH)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except OSError as e:
        raise PanelDataError(
            f"cannot read persona file {p}: {e}. The panel has no built-in "
            "personas — conditioning is the parameter this method's published "
            "accuracy depends on, so running without it is not a degraded "
            "measurement, it is a different one."
        ) from e
    except yaml.YAMLError as e:
        raise PanelDataError(f"persona file {p} is not valid YAML: {e}") from e

    version = str(raw.get("panel_version") or "").strip()
    if not version:
        raise PanelDataError(f"{p} has no `panel_version`; panel medians from "
                             "different panels must never be pooled unlabelled")
    entries = raw.get("personas") or []
    if not isinstance(entries, list) or not entries:
        raise PanelDataError(f"{p} declares no personas")
    personas: list[Persona] = []
    seen: set[str] = set()
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            raise PanelDataError(f"{p} persona #{i} is not a mapping")
        missing = [k for k in ("id", "name", "lens", "background") if not str(e.get(k) or "").strip()]
        if missing:
            raise PanelDataError(f"{p} persona #{i} is missing {missing}")
        pid = str(e["id"]).strip()
        if pid in seen:
            raise PanelDataError(f"{p} declares persona id {pid!r} twice")
        seen.add(pid)
        personas.append(Persona(
            id=pid, name=str(e["name"]).strip(), lens=str(e["lens"]).strip(),
            background=" ".join(str(e["background"]).split()),
        ))
    if len(personas) % 2 == 0:
        # Not fatal — but the median of an even panel lands between two grid
        # points and then rounds into a bin nobody expressed. Say so loudly.
        log.warning(
            "panel has %d personas (even): the median will land off the "
            "{0, .25, .5, .75, 1} grid and be rounded. An odd panel keeps the "
            "median on a level a rater actually gave.", len(personas),
        )
    return version, personas


def load_anchors(path: Path | None = None) -> AnchorSet:
    """Parse `panel_anchors.yaml`. Raises unless every criterion has exactly
    one anchor per level in `ANCHOR_LEVELS`.

    Strict on purpose: a missing level does not degrade the mapping gently, it
    makes an entire region of the scale unreachable, and impressions that
    belong there get assigned to a neighbour with a healthy-looking margin."""
    p = Path(path or DEFAULT_ANCHORS_PATH)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except OSError as e:
        raise PanelDataError(
            f"cannot read anchor file {p}: {e}. The anchors ARE the ruler; "
            "there is no default ruler to fall back to."
        ) from e
    except yaml.YAMLError as e:
        raise PanelDataError(f"anchor file {p} is not valid YAML: {e}") from e

    version = str(raw.get("anchors_version") or "").strip()
    if not version:
        raise PanelDataError(f"{p} has no `anchors_version`")
    criteria = raw.get("criteria") or {}
    if not isinstance(criteria, dict):
        raise PanelDataError(f"{p} `criteria` is not a mapping")

    by_criterion: dict[str, tuple[AnchorLevel, ...]] = {}
    prompt_block: dict[str, str] = {}
    for criterion in PANEL_CRITERIA:
        spec = criteria.get(criterion)
        if not isinstance(spec, dict):
            raise PanelDataError(f"{p} has no anchors for criterion {criterion!r}")
        block = str(spec.get("prompt_block") or "").strip()
        if not block:
            raise PanelDataError(
                f"{p}:{criterion} has no `prompt_block` — nothing says WHICH "
                "impression block this criterion is read from"
            )
        prompt_block[criterion] = block
        levels = spec.get("levels") or []
        found: dict[float, AnchorLevel] = {}
        for entry in levels:
            if not isinstance(entry, dict):
                raise PanelDataError(f"{p}:{criterion} has a non-mapping level entry")
            try:
                level = float(entry["level"])
            except (KeyError, TypeError, ValueError) as e:
                raise PanelDataError(f"{p}:{criterion} level entry has no numeric `level`") from e
            text = " ".join(str(entry.get("anchor") or "").split())
            if not text:
                raise PanelDataError(f"{p}:{criterion}:{level} has an empty anchor")
            if level in found:
                raise PanelDataError(f"{p}:{criterion} declares level {level} twice")
            probes = tuple(
                " ".join(str(x).split()) for x in (entry.get("probes") or []) if str(x).strip()
            )
            found[level] = AnchorLevel(
                criterion=criterion, level=level, text=text, probes=probes)
        missing = [lvl for lvl in ANCHOR_LEVELS if lvl not in found]
        if missing:
            raise PanelDataError(
                f"{p}:{criterion} is missing anchors for level(s) {missing}. A "
                "gap in the ruler does not widen the neighbouring bins, it "
                "silently reassigns everything that belonged in the gap."
            )
        extra = [lvl for lvl in found if lvl not in ANCHOR_LEVELS]
        if extra:
            raise PanelDataError(
                f"{p}:{criterion} declares off-grid level(s) {extra}; the grid "
                f"{list(ANCHOR_LEVELS)} is what makes panel and judge bins "
                "comparable (calibrate._bin_score, n_bins=5)"
            )
        by_criterion[criterion] = tuple(found[lvl] for lvl in ANCHOR_LEVELS)
    return AnchorSet(version=version, by_criterion=by_criterion, prompt_block=prompt_block)


# ---------------------------------------------------------------------------
# The prompt. FREE TEXT FIRST — it must never ask for a number.
# ---------------------------------------------------------------------------

#: Shared across every persona and every document, and placed FIRST, so the
#: provider's implicit prompt cache can serve it. See `_run_panel_calls` for
#: why the first rater is issued alone.
PANEL_SYSTEM = """\
You are taking part in a reading panel. Several people with different jobs are
each reading the same two things, separately, and writing down what they made
of them:

  1. An excerpt of a source document.
  2. A short reference note that another system wrote ABOUT that source
     document. The note is meant to be read INSTEAD of the source, by somebody
     who will never open the source.

Write down your honest impressions in your own voice, the way you would type
them to a colleague you trust. Be specific and concrete: name or quote the
parts of the note and the source that shaped what you think.

Write exactly two blocks, with exactly these headings, and nothing else:

WHAT IT SAYS:
<your impression of how the note's statements stand up against the source
document: whether the things it asserts are actually there, and whether it
says them accurately>

WHAT IT CARRIES OVER:
<your impression of how much of what actually matters in the source made it
into the note: what somebody reading only the note would come away knowing,
and what they would not>

Write in plain sentences. Do not express your impression as a number, a
percentage, a scale, a grade or a verdict word picked from a list — describe
what you actually saw and what you would do about it. Do not soften into
neutrality to be polite: if it is fine, say it is fine and why; if it is not,
say exactly what is wrong with it.

Stay in your role throughout. You are not a general-purpose assistant and not
an evaluator working through a checklist. You are a working professional
reading something you may have to rely on.
"""

_USER_TEMPLATE = """\
=== SOURCE DOCUMENT{excerpt_marker} ===
{source}

=== THE NOTE ABOUT IT ===
{init_md}

=== WHO YOU ARE ===
{background}

Write your two blocks now, as {name}.
"""


def build_user_prompt(*, source: str, init_md: str, persona: Persona,
                      excerpt_marker: str = "") -> str:
    """Shared content FIRST, persona LAST.

    Two reasons, both deliberate:

      * CACHING — INTENDED, AND MEASURED TO DELIVER NOTHING SO FAR. The source
        excerpt and the note are identical across the seven raters, so putting
        them in the shared prefix should let the provider's implicit prompt
        cache serve raters 2..7 at the cached input rate (0.50 vs 5.00 per 1M
        for gpt-5.6-sol — a 10x cut on the dominant cost term). It did not:
        across all 49 calls of the 2026-08-07 run, 436,912 input tokens were
        billed and `cached_tokens` came back 0 every single time, including on
        prefixes of 13K+ identical tokens. The saving is MEASURED rather than
        assumed precisely so a claim like this cannot survive being wrong. The
        ordering is kept because it costs nothing and the conditioning
        argument below stands on its own; the cost model must NOT assume the
        discount.
      * CONDITIONING. The persona sits immediately before generation, which is
        where conditioning is strongest. The SSR result says conditioning is
        the parameter accuracy depends on, so it does not go at the top where
        eight thousand tokens of source can wash it out.
    """
    return _USER_TEMPLATE.format(
        excerpt_marker=excerpt_marker,
        source=source,
        init_md=init_md,
        background=persona.background,
        name=persona.name,
    )


# --- Impression parsing ----------------------------------------------------

_BLOCK_RE = re.compile(
    r"WHAT\s+IT\s+SAYS\s*:?\s*(?P<what_it_says>.*?)"
    r"WHAT\s+IT\s+CARRIES\s+OVER\s*:?\s*(?P<what_it_carries_over>.*)",
    re.DOTALL | re.IGNORECASE,
)


def parse_impression(text: str) -> dict[str, str]:
    """Split a rater's reply into its two blocks.

    Returns `{}` when the shape is not there. An unparsed reply is DEGRADED,
    never salvaged by treating the whole text as both blocks: the two blocks
    are mapped against different anchor sets, and feeding a faithfulness
    anchor set a paragraph about omission produces a number with no meaning
    and a perfectly healthy-looking margin.
    """
    m = _BLOCK_RE.search(text or "")
    if not m:
        return {}
    out = {k: " ".join(v.split()) for k, v in m.groupdict().items()}
    # Strip markdown emphasis the model may wrap headings in.
    return {k: v.strip(" *_#-") for k, v in out.items() if v.strip(" *_#-")}


# --- Rating-leak detection -------------------------------------------------
#
# The prompt tells the rater not to produce a number. `detect_rating_leak`
# checks whether it obeyed. A leak is NOT discarded and NOT scored down: it is
# REPORTED, because what it tells you is that the prompt (or the model's
# instruction-following) has drifted toward the direct-rating regime SSR
# exists to avoid — a fact about the instrument, not about the document.
#
# Deliberately narrow. Documents are full of legitimate numbers and a rater
# quoting "revenue grew twelve percent" is doing its job. Only RATING-SHAPED
# expressions count.
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("x_out_of_y", re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:/|out\s+of)\s*(?:5|10|100)\b", re.IGNORECASE)),
    ("score_word", re.compile(
        r"\b(?:score|scored|scoring|rating|rated|grade|graded)\b", re.IGNORECASE)),
    ("scale_word", re.compile(
        r"\b(?:on\s+a\s+scale|scale\s+of|percentile|star\s+rating|\d\s*stars?)\b",
        re.IGNORECASE)),
    ("self_percentage", re.compile(
        r"\b(?:I(?:'d| would)?\s+(?:give|put|rate)\s+(?:it|this)\b"
        r"|I(?:'d| would)?\s+say\s+(?:about\s+)?\d+\s*%)", re.IGNORECASE)),
)


def detect_rating_leak(text: str) -> list[str]:
    """Names of the rating-shaped patterns present in an impression."""
    return [name for name, pat in _LEAK_PATTERNS if pat.search(text or "")]


# ---------------------------------------------------------------------------
# Embedding + the similarity map
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    """Anything that turns texts into vectors. Injected so tests never call
    an API and so a future local embedder is a drop-in."""

    model: str

    async def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """`(vectors, prompt_tokens)`. Tokens are returned, not estimated,
        so embedding cost is observed rather than modelled."""
        ...


class OpenAIEmbedder:
    """`text-embedding-3-small` over the existing OpenAI-direct client."""

    def __init__(self, model: str = "text-embedding-3-small",
                 client_factory: Any | None = None) -> None:
        self.model = model
        self._client_factory = client_factory

    async def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        if not texts:
            return [], 0
        if self._client_factory is None:
            from customgpt_indexer.agent.providers.openai_direct import openai_client
            client = openai_client()
        else:
            client = self._client_factory()
        response = await client.embeddings.create(model=self.model, input=texts)
        vectors = [list(d.embedding) for d in response.data]
        usage = getattr(response, "usage", None)
        tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        return vectors, tokens


def cosine(a: list[float], b: list[float]) -> float:
    """Plain cosine. No numpy dependency for a dot product over 1536 floats."""
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        # A zero vector has no direction; there is no nearest anchor to it.
        return float("nan")
    return dot / (na * nb)


@dataclass(frozen=True)
class AnchorMapping:
    """One impression, placed on the ordinal grid."""

    level: float
    similarity: float
    runner_up_level: float | None
    runner_up_similarity: float | None
    margin: float | None
    ambiguous: bool
    #: Similarity-weighted mean of all five levels (softmax-free: weights are
    #: the similarities themselves, shifted to be non-negative). Reported as a
    #: SECONDARY reading. The primary is the nearest anchor, per the method;
    #: this one exists because nearest-anchor discretises hard, and an
    #: impression sitting between 0.5 and 0.75 loses that information the
    #: moment it is snapped to one of them.
    weighted_level: float
    similarities: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "similarity": round(self.similarity, 6),
            "runner_up_level": self.runner_up_level,
            "runner_up_similarity": (
                round(self.runner_up_similarity, 6)
                if self.runner_up_similarity is not None else None),
            "margin": round(self.margin, 6) if self.margin is not None else None,
            "ambiguous": self.ambiguous,
            "weighted_level": round(self.weighted_level, 6),
            "similarities": {k: round(v, 6) for k, v in self.similarities.items()},
        }


def map_to_anchor(vector: list[float], anchors: tuple[AnchorLevel, ...],
                  anchor_vectors: list[list[float]], *,
                  ambiguous_margin: float = DEFAULT_AMBIGUOUS_MARGIN) -> AnchorMapping:
    """Nearest anchor by cosine, with the margin to the runner-up.

    Ties break toward the LOWER level. That is a deliberate, stated bias: when
    the instrument genuinely cannot separate "mostly fine" from "fine", the
    direction that is cheap to be wrong in is the pessimistic one — an
    artifact wrongly flagged gets read by a human, an artifact wrongly cleared
    does not.
    """
    sims = [cosine(vector, av) for av in anchor_vectors]
    if any(math.isnan(s) for s in sims):
        raise ValueError("cosine returned NaN — a zero-length vector reached the map")
    order = sorted(range(len(sims)), key=lambda i: (-sims[i], anchors[i].level))
    best, second = order[0], (order[1] if len(order) > 1 else None)
    margin = (sims[best] - sims[second]) if second is not None else None
    # Shift similarities to be non-negative before weighting; cosine on
    # embedding models is bounded in [-1, 1] and a negative weight would pull
    # the weighted level in the wrong direction.
    shifted = [max(0.0, s) for s in sims]
    denom = sum(shifted)
    weighted = (
        sum(w * a.level for w, a in zip(shifted, anchors, strict=True)) / denom
        if denom > 0 else anchors[best].level
    )
    return AnchorMapping(
        level=anchors[best].level,
        similarity=sims[best],
        runner_up_level=anchors[second].level if second is not None else None,
        runner_up_similarity=sims[second] if second is not None else None,
        margin=margin,
        ambiguous=bool(margin is not None and margin < ambiguous_margin),
        weighted_level=weighted,
        similarities={f"{a.level}": s for a, s in zip(anchors, sims, strict=True)},
    )


# ---------------------------------------------------------------------------
# Instrument self-check: can the ruler recover its own paraphrases?
# ---------------------------------------------------------------------------


async def validate_anchors(anchor_set: AnchorSet, embedder: Embedder, *,
                           ambiguous_margin: float = DEFAULT_AMBIGUOUS_MARGIN,
                           ) -> dict[str, Any]:
    """Embed the held-out probes and check each maps back to its own level.

    This is the number that decides whether anything downstream means
    anything. It costs a handful of embedding calls (fractions of a cent) and
    replaces the assumption "cosine against these anchors discriminates" with
    a measurement of exactly that.

    Adjacent-level confusion is reported separately from far confusion: an
    ordinal instrument that puts a 0.75 probe at 0.5 is imprecise, one that
    puts it at 0.0 is broken, and averaging those two into one accuracy number
    would hide the difference.
    """
    probes = anchor_set.probes()
    anchor_texts: list[str] = [
        a.text for anchors in anchor_set.by_criterion.values() for a in anchors
    ]
    vectors, tokens = await embedder.embed(anchor_texts + [p.text for p in probes])
    anchor_vecs = vectors[: len(anchor_texts)]
    probe_vecs = vectors[len(anchor_texts):]

    offsets: dict[str, int] = {}
    cursor = 0
    for criterion, anchors in anchor_set.by_criterion.items():
        offsets[criterion] = cursor
        cursor += len(anchors)

    records: list[dict[str, Any]] = []
    n_exact = n_adjacent = 0
    margins: list[float] = []
    for probe, vec in zip(probes, probe_vecs, strict=True):
        anchors = anchor_set.by_criterion[probe.criterion]
        off = offsets[probe.criterion]
        mapping = map_to_anchor(vec, anchors, anchor_vecs[off: off + len(anchors)],
                                ambiguous_margin=ambiguous_margin)
        exact = mapping.level == probe.level
        adjacent = abs(mapping.level - probe.level) <= 0.25 + 1e-9
        n_exact += int(exact)
        n_adjacent += int(adjacent)
        if mapping.margin is not None:
            margins.append(mapping.margin)
        records.append({
            "criterion": probe.criterion,
            "true_level": probe.level,
            "mapped_level": mapping.level,
            "exact": exact,
            "within_one_step": adjacent,
            "margin": round(mapping.margin, 6) if mapping.margin is not None else None,
            "probe": probe.text[:160],
        })

    n = len(probes)
    accuracy = (n_exact / n) if n else 0.0
    return {
        "anchors_version": anchor_set.version,
        "embed_model": getattr(embedder, "model", "unknown"),
        "n_probes": n,
        "n_exact": n_exact,
        "n_within_one_step": n_adjacent,
        "anchor_probe_accuracy": round(accuracy, 4),
        "within_one_step_accuracy": round((n_adjacent / n) if n else 0.0, 4),
        "chance_accuracy": round(1.0 / len(ANCHOR_LEVELS), 4),
        "min_probe_accuracy": MIN_PROBE_ACCURACY,
        "passed": bool(n) and accuracy >= MIN_PROBE_ACCURACY,
        "median_margin": round(statistics.median(margins), 6) if margins else None,
        "min_margin": round(min(margins), 6) if margins else None,
        "embedding_tokens": tokens,
        "probes": records,
        "note": (
            "Held-out paraphrases of each anchor level, mapped back through the "
            "same embedding pipeline. Below min_probe_accuracy the map cannot "
            "recover its own paraphrases and no impression it places is a "
            "measurement."
        ),
    }


# ---------------------------------------------------------------------------
# Calling the panel
# ---------------------------------------------------------------------------


class PanelCaller(Protocol):
    """One rater call. Injected so tests never touch a live model."""

    async def __call__(self, *, system: str, user: str,
                       max_output_tokens: int) -> PanelReply: ...


@dataclass(frozen=True)
class PanelReply:
    text: str
    tokens_in: int
    tokens_out: int
    cached_tokens: int
    model: str
    finish_reason: str | None = None


class OpenAIPanelCaller:
    """`openai:gpt-5.6-sol` (or whatever `PanelConfig.panel_model` names).

    Goes through `providers.openai_direct.OpenAIProvider`, so the reasoning-
    model contract (`max_completion_tokens`, no temperature) is handled by the
    one implementation that already knows it rather than by a second copy here.
    """

    def __init__(self, model_id: str = DEFAULT_PANEL_MODEL, provider: Any | None = None) -> None:
        from customgpt_indexer.agent.providers.base import parse_model_id

        self.provider_name, self.model = parse_model_id(model_id)
        self.model_id = model_id
        if self.provider_name != "openai":
            # Not a policy about other vendors — a statement that this class
            # only knows how to build an OpenAI client. A different vendor
            # needs its own caller, and silently routing there would break the
            # vendor-separation property the panel exists to have.
            raise PanelUnavailableError(
                f"OpenAIPanelCaller cannot run {model_id!r}: it speaks the "
                "openai: provider only. The panel is deliberately OpenAI-"
                "reasoning so it shares a vendor with neither the Anthropic "
                "judge nor (for most arms) the generator."
            )
        self._provider = provider

    def _get_provider(self) -> Any:
        if self._provider is None:
            from customgpt_indexer.agent.providers.openai_direct import OpenAIProvider
            self._provider = OpenAIProvider()
        return self._provider

    async def __call__(self, *, system: str, user: str,
                       max_output_tokens: int) -> PanelReply:
        r = await self._get_provider().complete(
            model=self.model, system=system, user=user,
            max_output_tokens=max_output_tokens,
            # Reasoning models reject temperature != 1.0; `build_chat_kwargs`
            # drops it for them. Passing None makes that explicit rather than
            # relying on the drop.
            temperature=None,
            json_mode=False,
        )
        return PanelReply(
            text=r.text, tokens_in=r.tokens_in, tokens_out=r.tokens_out,
            cached_tokens=getattr(r, "cached_tokens", 0) or 0,
            model=r.model, finish_reason=getattr(r, "finish_reason", None),
        )


def excerpt_source(text: str, *, budget_tokens: int, head_fraction: float,
                   ) -> tuple[str, dict[str, Any]]:
    """Head + tail excerpt, with telemetry.

    Head-only truncation biases `coverage` upward for documents that front-load
    (the panel never sees what it is missing) and biases `faithfulness`
    downward for notes that faithfully summarise a conclusion the panel cannot
    see. Taking a tail costs nothing and removes the first-order version of
    both. The elision is MARKED in the text so a rater knows it is reading an
    excerpt and does not report the gap as an omission by the note.
    """
    from customgpt_indexer.agent.tools import count_tokens, truncate_to_tokens

    total = count_tokens(text)
    if total <= budget_tokens:
        return text, {
            "source_tokens_total": total,
            "source_tokens_shown": total,
            "source_excerpted": False,
            "source_fraction_shown": 1.0,
        }
    head_budget = max(1, int(budget_tokens * head_fraction))
    tail_budget = max(1, budget_tokens - head_budget)
    head = truncate_to_tokens(text, head_budget)
    # The tail must keep the END of the document, and `truncate_to_tokens`
    # keeps the BEGINNING of whatever it is given — so applying it to a tail
    # slice silently returns the middle of the document and the actual ending
    # (conclusions, effective dates, the caveats `coverage` is most sensitive
    # to) is never seen. Trim from the FRONT instead, in bounded steps.
    tail = text[-min(len(text), tail_budget * 8):]
    for _ in range(64):  # bounded: ~3.5 chars/token, so this converges fast
        over = count_tokens(tail) - tail_budget
        if over <= 0 or len(tail) <= 1:
            break
        tail = tail[max(1, over * 3):]
    marker = (
        "\n\n[... an unquoted middle section of the source document is omitted "
        "from this excerpt. It was not available to you; do not treat material "
        "that would live here as something the note left out ...]\n\n"
    )
    excerpt = head + marker + tail
    shown = count_tokens(head) + count_tokens(tail)
    return excerpt, {
        "source_tokens_total": total,
        "source_tokens_shown": shown,
        "source_excerpted": True,
        "source_fraction_shown": round(shown / total, 4) if total else 1.0,
    }


def _price_call(model_id: str, *, tokens_in: int, tokens_out: int,
                cached_tokens: int) -> tuple[float | None, str]:
    """Price through the ledger. `(cost, rate_source)`; None means unpriced."""
    from customgpt_indexer.models import PricingError, price

    try:
        priced = price(model_id, tokens_in=tokens_in, tokens_out=tokens_out,
                       cached_tokens=cached_tokens)
    except PricingError as e:
        log.warning("panel call on %s is unpriced: %s", model_id, e)
        return None, f"unpriced: {e}"
    return priced.cost_usd, priced.rate_source


def _price_embedding(model_id: str, tokens: int) -> tuple[float | None, str]:
    """Ask the price book first; fall back to the recorded published rate.

    NOT a fallback in the sense the house rule forbids: the number is
    published, dated and sourced (see `EMBED_RATE_SOURCE`), and it is stamped
    into every cost derived from it so nobody can mistake it for a price-book
    row. The book is asked first so that adding the row later takes effect
    without touching this file."""
    from customgpt_indexer.models import PricingError, price

    try:
        priced = price(model_id, tokens_in=tokens, tokens_out=0)
        return priced.cost_usd, priced.rate_source
    except PricingError:
        return round(tokens * EMBED_RATE_USD_PER_MTOK / 1_000_000.0, 10), EMBED_RATE_SOURCE


# ---------------------------------------------------------------------------
# One document
# ---------------------------------------------------------------------------


@dataclass
class PanelVerdict:
    """Everything the panel produced about one (source, init.md) pair."""

    doc_id: str
    degraded: bool
    degraded_reason: str | None
    #: criterion -> panel median level (the score), or None when degraded
    scores: dict[str, float | None]
    #: criterion -> dispersion block
    dispersion: dict[str, dict[str, Any]]
    #: full per-persona record, including RAW IMPRESSION TEXT
    raters: list[dict[str, Any]]
    cost: dict[str, Any]
    telemetry: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "degraded": self.degraded,
            "degraded_reason": self.degraded_reason,
            "scores": self.scores,
            "dispersion": self.dispersion,
            "raters": self.raters,
            "cost": self.cost,
            "telemetry": self.telemetry,
            "method": METHOD_LABEL,
        }


async def _run_panel_calls(*, system: str, source: str, init_md: str,
                           personas: list[Persona], caller: PanelCaller,
                           max_output_tokens: int, excerpt_marker: str,
                           ) -> list[tuple[Persona, PanelReply | Exception]]:
    """Issue the rater calls: first alone, the rest together.

    Sequencing the FIRST call is meant to make the shared prefix cacheable for
    the other six — a provider cache is written by a completed request, so
    firing all seven at once would guarantee seven misses. MEASURED OUTCOME
    (2026-08-07, 49 calls): `cached_tokens` was 0 on every call, so this bought
    nothing on that run. Kept because one extra round-trip per document is
    cheap and the behaviour may differ by model or account; see
    `build_user_prompt` for the full measurement. Do not budget for the
    discount — `cost` reports what was actually billed.
    """
    async def one(p: Persona) -> PanelReply | Exception:
        try:
            return await caller(
                system=system,
                user=build_user_prompt(source=source, init_md=init_md, persona=p,
                                       excerpt_marker=excerpt_marker),
                max_output_tokens=max_output_tokens,
            )
        except Exception as e:  # captured per-rater; one failure is not a run failure
            log.warning("panel rater %s failed: %s: %s", p.id, type(e).__name__, e)
            return e

    out: list[tuple[Persona, PanelReply | Exception]] = []
    if not personas:
        return out
    out.append((personas[0], await one(personas[0])))
    if len(personas) > 1:
        rest = await asyncio.gather(*(one(p) for p in personas[1:]))
        out.extend(zip(personas[1:], rest, strict=True))
    return out


async def run_panel(*, doc_id: str, source_text: str, init_md: str,
                    caller: PanelCaller, embedder: Embedder,
                    personas: list[Persona], anchor_set: AnchorSet,
                    config: PanelConfig | None = None,
                    anchor_vectors: dict[str, list[list[float]]] | None = None,
                    ) -> PanelVerdict:
    """Rate one artifact with the whole panel.

    The score for a criterion is the panel MEDIAN of the nearest-anchor
    levels. The dispersion is emitted beside it and is arguably the more
    useful output: a single judge facing a genuinely ambiguous artifact picks
    one reading and reports it with the same confidence it reports an obvious
    one. A panel cannot hide that — it shows up as spread.
    """
    cfg = config or PanelConfig()
    started = time.perf_counter()
    from customgpt_indexer.agent.tools import count_tokens

    if not (source_text or "").strip():
        return _degraded_verdict(doc_id, "source text is empty — there is nothing "
                                         "for a rater to check the note against", cfg)
    if not (init_md or "").strip():
        return _degraded_verdict(doc_id, "init.md is empty — there is no artifact "
                                         "to rate", cfg)
    init_tokens = count_tokens(init_md)
    if init_tokens > cfg.max_init_md_tokens:
        return _degraded_verdict(
            doc_id,
            f"init.md is {init_tokens} tokens, over the {cfg.max_init_md_tokens} "
            "cap. Truncating it would make the panel rate a PREFIX of the "
            "artifact the judge rated whole, and the agreement statistic "
            "between them would be measuring the truncation",
            cfg,
        )

    excerpt, source_telemetry = excerpt_source(
        source_text, budget_tokens=cfg.source_excerpt_tokens,
        head_fraction=cfg.head_fraction,
    )
    marker = " (EXCERPT)" if source_telemetry["source_excerpted"] else ""

    replies = await _run_panel_calls(
        system=PANEL_SYSTEM, source=excerpt, init_md=init_md, personas=personas,
        caller=caller, max_output_tokens=cfg.max_output_tokens,
        excerpt_marker=marker,
    )

    # --- collect impressions ------------------------------------------------
    rater_records: list[dict[str, Any]] = []
    to_embed: list[str] = []
    embed_index: list[tuple[int, str]] = []   # (rater_idx, criterion)
    call_costs: list[float] = []
    unpriced_calls = 0
    tokens_in = tokens_out = cached = 0

    for persona, reply in replies:
        idx = len(rater_records)
        if isinstance(reply, Exception):
            rater_records.append({
                "persona_id": persona.id, "persona_name": persona.name,
                "lens": persona.lens, "ok": False,
                "reason": f"{type(reply).__name__}: {reply}",
                "impressions": {}, "mappings": {},
            })
            continue
        tokens_in += reply.tokens_in
        tokens_out += reply.tokens_out
        cached += reply.cached_tokens
        cost, rate_source = _price_call(
            cfg.panel_model, tokens_in=reply.tokens_in, tokens_out=reply.tokens_out,
            cached_tokens=reply.cached_tokens)
        if cost is None:
            unpriced_calls += 1
        else:
            call_costs.append(cost)

        blocks = parse_impression(reply.text)
        record: dict[str, Any] = {
            "persona_id": persona.id, "persona_name": persona.name,
            "lens": persona.lens,
            "model": reply.model,
            "finish_reason": reply.finish_reason,
            "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
            "cached_tokens": reply.cached_tokens,
            "cost_usd": cost, "rate_source": rate_source,
            # RAW TEXT, kept in full. The point of the panel is that a human
            # can audit WHY a document scored what it scored; a truncated
            # impression makes the number unauditable and the panel becomes
            # just another opaque scorer.
            "impressions": blocks,
            "raw_reply": reply.text,
            "mappings": {},
        }
        if not blocks or len(blocks) < len(PANEL_CRITERIA):
            record["ok"] = False
            record["reason"] = (
                "reply did not contain both impression blocks"
                + (f" (finish_reason={reply.finish_reason!r} — the reasoning "
                   "budget was exhausted before any text was emitted)"
                   if reply.finish_reason == "length" else "")
            )
            rater_records.append(record)
            continue
        # Defensive: `parse_impression` drops empty blocks, so a rater that
        # reaches here has both. But if `prompt_block` in the anchor file ever
        # drifts from the parser's keys, this would hand the embedder an empty
        # string — which the embeddings API rejects, killing the whole pass
        # mid-run over a config typo. Fail the RATER, not the run.
        missing_blocks = [
            c for c in PANEL_CRITERIA
            if not blocks.get(anchor_set.prompt_block[c], "").strip()
        ]
        if missing_blocks:
            record["ok"] = False
            record["reason"] = (
                f"no text for {missing_blocks}: the anchor file's `prompt_block` "
                f"names {sorted(anchor_set.prompt_block.values())} but the reply "
                f"parsed to {sorted(blocks)}"
            )
            rater_records.append(record)
            continue
        record["ok"] = True
        leaks: dict[str, list[str]] = {}
        for criterion in PANEL_CRITERIA:
            block_key = anchor_set.prompt_block[criterion]
            text = blocks[block_key]
            found = detect_rating_leak(text)
            if found:
                leaks[criterion] = found
            to_embed.append(text)
            embed_index.append((idx, criterion))
        record["rating_leaks"] = leaks
        rater_records.append(record)

    ok_raters = [r for r in rater_records if r.get("ok")]
    if not ok_raters:
        verdict = _degraded_verdict(
            doc_id,
            "no rater produced a usable impression: "
            + "; ".join(f"{r['persona_id']}={r.get('reason')}" for r in rater_records)[:500],
            cfg,
        )
        verdict.raters = rater_records
        return verdict

    # --- embed + map --------------------------------------------------------
    anchor_texts: list[str] = []
    offsets: dict[str, int] = {}
    if anchor_vectors is None:
        for criterion in PANEL_CRITERIA:
            offsets[criterion] = len(anchor_texts)
            anchor_texts.extend(a.text for a in anchor_set.by_criterion[criterion])
    vectors, embed_tokens = await embedder.embed(anchor_texts + to_embed)
    if anchor_vectors is None:
        anchor_vecs_flat = vectors[: len(anchor_texts)]
        anchor_vectors = {
            c: anchor_vecs_flat[offsets[c]: offsets[c] + len(anchor_set.by_criterion[c])]
            for c in PANEL_CRITERIA
        }
    impression_vecs = vectors[len(anchor_texts):]

    levels: dict[str, list[float]] = {c: [] for c in PANEL_CRITERIA}
    weighted: dict[str, list[float]] = {c: [] for c in PANEL_CRITERIA}
    for (rater_idx, criterion), vec in zip(embed_index, impression_vecs, strict=True):
        mapping = map_to_anchor(
            vec, anchor_set.by_criterion[criterion], anchor_vectors[criterion],
            ambiguous_margin=cfg.ambiguous_margin,
        )
        rater_records[rater_idx]["mappings"][criterion] = mapping.as_dict()
        levels[criterion].append(mapping.level)
        weighted[criterion].append(mapping.weighted_level)

    embed_cost, embed_rate_source = _price_embedding(cfg.embed_model, embed_tokens)

    # --- aggregate ----------------------------------------------------------
    scores: dict[str, float | None] = {}
    dispersion: dict[str, dict[str, Any]] = {}
    for criterion in PANEL_CRITERIA:
        vals = levels[criterion]
        if not vals:
            scores[criterion] = None
            dispersion[criterion] = {"n_raters": 0}
            continue
        median = statistics.median(vals)
        n_ambiguous = sum(
            1 for r in rater_records
            if r.get("mappings", {}).get(criterion, {}).get("ambiguous")
        )
        scores[criterion] = median
        dispersion[criterion] = {
            "n_raters": len(vals),
            "median": median,
            "mean": round(statistics.fmean(vals), 6),
            "weighted_mean": round(statistics.fmean(weighted[criterion]), 6),
            "min": min(vals),
            "max": max(vals),
            "range": round(max(vals) - min(vals), 6),
            "stdev": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0,
            "n_distinct_levels": len(set(vals)),
            "high_dispersion": (max(vals) - min(vals)) >= HIGH_DISPERSION_RANGE,
            "n_ambiguous_mappings": n_ambiguous,
            "levels_by_persona": {
                r["persona_id"]: r["mappings"][criterion]["level"]
                for r in rater_records if criterion in r.get("mappings", {})
            },
            "note": (
                "median is the score; range/stdev is the panel's disagreement. "
                "High dispersion marks a GENUINELY AMBIGUOUS artifact — the "
                "case where a single judge silently picks one reading."
            ),
        }

    total_call_cost = sum(call_costs)
    return PanelVerdict(
        doc_id=doc_id,
        degraded=False,
        degraded_reason=None,
        scores=scores,
        dispersion=dispersion,
        raters=rater_records,
        cost={
            "panel_model": cfg.panel_model,
            "n_calls": len(ok_raters),
            "n_calls_attempted": len(replies),
            "n_unpriced_calls": unpriced_calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cached_tokens": cached,
            "cached_fraction": round(cached / tokens_in, 4) if tokens_in else 0.0,
            "panel_cost_usd": round(total_call_cost, 6),
            "embed_model": cfg.embed_model,
            "embedding_tokens": embed_tokens,
            "embedding_cost_usd": embed_cost,
            "embedding_rate_source": embed_rate_source,
            "total_cost_usd": (
                round(total_call_cost + embed_cost, 6) if embed_cost is not None else None),
            "cost_confidence": "priced" if unpriced_calls == 0 else "partially_unpriced",
        },
        telemetry={
            **source_telemetry,
            "init_md_tokens": init_tokens,
            "elapsed_s": round(time.perf_counter() - started, 3),
            "n_raters_ok": len(ok_raters),
            "n_raters_failed": len(rater_records) - len(ok_raters),
            "n_rating_leaks": sum(
                1 for r in rater_records if r.get("rating_leaks")),
            "config": cfg.as_dict(),
        },
    )


def _degraded_verdict(doc_id: str, reason: str, cfg: PanelConfig) -> PanelVerdict:
    """Could not measure. Emits NO SCORE at all — not 0.0, not a middle.

    This differs from `hhem._degraded` / `llm_judge._degraded_result`, which
    return 0.0 because `CriterionResult.score` is a required float feeding a
    weighted mean. The panel feeds no weighted mean and emits no
    `CriterionResult`, so it can express "not measured" natively, and a None
    that cannot be mistaken for a bad score is strictly better than a 0.0 that
    can."""
    log.error("panel DEGRADED doc_id=%s: %s", doc_id, reason)
    return PanelVerdict(
        doc_id=doc_id, degraded=True, degraded_reason=reason,
        scores=dict.fromkeys(PANEL_CRITERIA),
        dispersion={}, raters=[],
        cost={"panel_model": cfg.panel_model, "n_calls": 0, "total_cost_usd": 0.0},
        telemetry={"config": cfg.as_dict()},
    )


# ---------------------------------------------------------------------------
# Judge-vs-panel agreement
# ---------------------------------------------------------------------------


def agreement(judge_scores: list[float], panel_scores: list[float]) -> dict[str, Any]:
    """Quadratic-weighted kappa between the judge and the panel, plus support.

    Reuses `calibrate._bin_score` and `calibrate._quadratic_weighted_kappa`
    verbatim — the same binning and the same estimator the human-calibration
    path would have used, so the two numbers are commensurable and the only
    difference between them is WHO produced the second column. That is the
    whole design: swap the annotator, keep the statistic, and rename the
    blocker to say which annotator it was.

    A DEGENERATE COMPARISON IS NEVER REPORTED AS AGREEMENT, and there are two
    shapes of degenerate that must not be confused with each other or with a
    real result:

      * BOTH sides constant -> `_quadratic_weighted_kappa` returns NaN
        (expected disagreement is zero and the statistic is undefined).
      * ONE side constant -> the estimator returns EXACTLY 0.0, because
        observed and expected disagreement coincide. That number renders as
        "no better than chance", i.e. as a finding about how badly the two
        raters disagree — when what actually happened is that one of them made
        no distinctions at all. MEASURED on this repo's own corpus
        (2026-08-07, 7 documents): the judge's `coverage` was 1.0 on every
        document and the panel's `faithfulness` was 0.5 on every document, and
        both produced a clean-looking 0.0.

    So `quadratic_kappa` is set to None whenever either side is constant, the
    raw estimate is kept as `raw_quadratic_kappa` for the record, and
    `collapsed_side` names who collapsed. A constant JUDGE means that column
    cannot be validated by agreement with ANYTHING — buying human annotation
    would not rescue it, because there is no variance to agree about. A
    constant PANEL is an instrument failure and says nothing about the judge.
    """
    from customgpt_indexer.bench.calibrate import (
        KAPPA_GATE_AUTHORITATIVE,
        KAPPA_GATE_PUBLISHABLE,
        _bin_score,
        _quadratic_weighted_kappa,
    )

    n = len(judge_scores)
    if n != len(panel_scores):
        raise ValueError("judge and panel score lists must align positionally")
    if n == 0:
        return {"status": "nothing_to_compare", "n": 0, "quadratic_kappa": None}

    j_bins = [_bin_score(s, n_bins=len(ANCHOR_LEVELS)) for s in judge_scores]
    p_bins = [_bin_score(s, n_bins=len(ANCHOR_LEVELS)) for s in panel_scores]
    kappa = _quadratic_weighted_kappa(p_bins, j_bins, n_bins=len(ANCHOR_LEVELS))
    abs_err = [abs(j - p) for j, p in zip(judge_scores, panel_scores, strict=True)]

    # WHICH SIDE COLLAPSED — see the docstring. One constant side yields a
    # clean-looking 0.0 that means "somebody made no distinctions", not
    # "these two disagree at chance level".
    j_distinct, p_distinct = len(set(j_bins)), len(set(p_bins))
    collapsed = (
        "both" if j_distinct == 1 and p_distinct == 1
        else "judge" if j_distinct == 1
        else "panel" if p_distinct == 1
        else None
    )
    degenerate = math.isnan(kappa) or collapsed is not None

    if degenerate:
        status = "degenerate"
    elif kappa >= KAPPA_GATE_AUTHORITATIVE:
        status = "high_agreement"
    elif kappa >= KAPPA_GATE_PUBLISHABLE:
        status = "substantial_agreement"
    elif kappa >= 0.4:
        status = "moderate_agreement"
    elif kappa >= 0.2:
        status = "fair_agreement"
    else:
        status = "poor_agreement"

    try:
        pearson = round(statistics.correlation(judge_scores, panel_scores), 4)
    except (statistics.StatisticsError, ValueError):
        pearson = None

    return {
        "status": status,
        "n": n,
        "quadratic_kappa": None if degenerate else round(kappa, 4),
        # Kept so the degeneracy is auditable rather than merely asserted, and
        # explicitly NOT the headline field: a reader who grabs
        # `quadratic_kappa` gets None, which cannot be quoted as agreement.
        "raw_quadratic_kappa": None if math.isnan(kappa) else round(kappa, 4),
        "kappa_gate_publishable": KAPPA_GATE_PUBLISHABLE,
        "judge_distinct_bins": j_distinct,
        "panel_distinct_bins": p_distinct,
        "collapsed_side": collapsed,
        "degenerate_reason": (
            None if not degenerate else
            f"{collapsed or 'both'} rater(s) placed all {n} documents in a "
            "single bin, so chance-corrected agreement carries no information "
            f"(the raw estimate was {'nan' if math.isnan(kappa) else round(kappa, 4)}). "
            + ("A constant JUDGE column cannot be validated by agreement with "
               "anything — buying human annotation would not rescue it, because "
               "the criterion has no variance to agree about on this corpus."
               if collapsed == "judge" else
               "A constant PANEL is an instrument failure and says nothing "
               "about the judge."
               if collapsed == "panel" else
               "Both raters were constant; nothing was compared.")
        ),
        "pearson_correlation": pearson,
        "mean_abs_difference": round(statistics.fmean(abs_err), 4),
        "n_large_differences": sum(1 for e in abs_err if e > 0.20),
        "judge_mean": round(statistics.fmean(judge_scores), 4),
        "panel_mean": round(statistics.fmean(panel_scores), 4),
        "judge_bins": j_bins,
        "panel_bins": p_bins,
        # Stated at every level so no consumer of this dict can strip the
        # method off the number by reading only the field they wanted.
        "interpretation": (
            "AGREEMENT WITH A SYNTHETIC PANEL, NOT WITH HUMANS. High agreement "
            "does not calibrate the judge; it says two instruments built on "
            "different vendors and different methods reach the same ordering. "
            "LOW agreement is the more actionable direction: it localises "
            "documents where the judge's number is contested, which is exactly "
            "where a human should be spent if annotation is ever bought."
        ),
        "small_sample_caveat": (
            f"n={n}. Quadratic-weighted kappa on a sample this small has a wide "
            "confidence interval and is sensitive to a single document moving "
            "one bin. Read it with `per_doc`, not instead of it."
        ) if n < 30 else None,
    }


# ---------------------------------------------------------------------------
# Post-hoc entry point
# ---------------------------------------------------------------------------
#
# Mirrors `runner.score_hhem_posthoc` in contract and refuses the same two
# things: scoring against a corpus that has drifted since the run, and turning
# an unscoreable document into a score. Deliberately NOT importing it — the
# runner is a 2,500-line module under concurrent edit and the ~20 lines this
# needs are reimplemented below. `test_panel_scorer.py` pins `_doc_digest`
# against the runner's so a divergence is a failing test, not a wrong number.

#: Blocker text the runner emits when no calibration exists at all.
JUDGE_BLOCKER_PREFIX = "judge_never_calibrated"

#: What replaces it once a panel has run. The method is IN THE NAME so it
#: cannot be dropped by a reader skimming the blocker list, and it is still a
#: BLOCKER: `citable` stays False. The user approved replacing the blocker
#: with a renamed one carrying the method — not satisfying the old one.
PANEL_BLOCKER_PREFIX = "judge_calibrated_vs_synthetic_panel_only"


def _doc_digest(dataset_root: Path, doc_id: str) -> str:
    """sha256 over one document's inputs (payload + gold).

    Byte-identical to `runner._doc_digest`; pinned by a test. Reimplemented
    rather than imported so this module does not take a dependency on the
    internals of a file another workstream is editing."""
    import hashlib

    doc_dir = Path(dataset_root) / doc_id
    h = hashlib.sha256()
    for name in ("payload.json", "gold.yaml"):
        f = doc_dir / name
        try:
            h.update(name.encode("utf-8"))
            h.update(f.read_bytes() if f.is_file() else b"<missing>")
        except OSError:  # pragma: no cover - defensive
            h.update(b"<unreadable>")
    return h.hexdigest()


def _output_paths(outputs_dir: Path, doc_id: str) -> tuple[list[Path], str | None]:
    """Every artefact holding an init.md for `doc_id`, plus a refusal reason.

    A `trials > 1` run writes a MANIFEST at `<doc_id>.json` (no init.md) and
    the real results at `<doc_id>__trialN.json`."""
    head = outputs_dir / f"{doc_id}.json"
    if not head.is_file():
        return [], f"no output artefact at {head}"
    try:
        data = json.loads(head.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return [], f"{head} is unreadable: {e}"
    if isinstance(data, dict) and data.get("trial_files"):
        paths = [outputs_dir / name for name in data["trial_files"]]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            return [], f"multi-trial manifest names missing trial files: {missing}"
        return paths, None
    return [head], None


def _judge_scores_from_row(row: dict[str, Any]) -> dict[str, float | None]:
    """The judge's faithfulness/coverage for one scorecard row.

    A DEGRADED or VACUOUS judge result is returned as None, not as its 0.0 /
    1.0 placeholder. Correlating the panel against a judge's instrument
    failures would manufacture disagreement that says nothing about the judge's
    opinions, and correlating against a vacuous 1.0 (a document with no
    must-cover checklist) would manufacture agreement about a criterion nobody
    measured."""
    out: dict[str, float | None] = dict.fromkeys(PANEL_CRITERIA)
    for c in row.get("criteria", []) or []:
        name = c.get("name")
        if name not in PANEL_CRITERIA:
            continue
        details = c.get("details") or {}
        if details.get("degraded") or details.get("vacuous"):
            out[name] = None
            continue
        if details.get("score_is_measurement") is False:
            out[name] = None
            continue
        try:
            out[name] = float(c.get("score"))
        except (TypeError, ValueError):
            out[name] = None
    return out


def score_panel_posthoc(
    run_dir: Path,
    *,
    dataset_root: Path | None = None,
    only_doc_ids: list[str] | None = None,
    write: bool = True,
    config: PanelConfig | None = None,
    caller: PanelCaller | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Rate a finished run's saved outputs with the synthetic panel.

    Returns the summary block (also written to `<run_dir>/panel.json`, and
    merged into `scorecard.json` when `write`). Raises `SystemExit` only for
    the things that make the whole pass meaningless — no scorecard, no
    resolvable corpus — never for a single unrateable document.

    Wire a `bench panel --tag` subcommand to this; it takes no argument the
    HHEM subcommand does not already have an equivalent of.
    """
    return asyncio.run(score_panel_posthoc_async(
        run_dir, dataset_root=dataset_root, only_doc_ids=only_doc_ids,
        write=write, config=config, caller=caller, embedder=embedder,
    ))


async def score_panel_posthoc_async(
    run_dir: Path,
    *,
    dataset_root: Path | None = None,
    only_doc_ids: list[str] | None = None,
    write: bool = True,
    config: PanelConfig | None = None,
    caller: PanelCaller | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Same as `score_panel_posthoc`, for a caller that already owns a loop."""
    from customgpt_indexer.bench.dataset import load_dataset
    from customgpt_indexer.models import GenerateResult

    cfg = config or PanelConfig()
    run_dir = Path(run_dir)
    scorecard_path = run_dir / "scorecard.json"
    if not scorecard_path.is_file():
        raise SystemExit(f"no scorecard at {scorecard_path}")
    scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
    prov_corpus = ((scorecard.get("provenance") or {}).get("corpus") or {})

    root = Path(dataset_root) if dataset_root else Path(str(prov_corpus.get("dataset_root") or ""))
    if not root or not root.is_dir():
        raise SystemExit(
            f"cannot locate the corpus this run scored (provenance.corpus."
            f"dataset_root={prov_corpus.get('dataset_root')!r}, resolved {root}). "
            "Pass --dataset explicitly. The panel needs the SOURCE TEXT; rating "
            "against a different corpus would not be a measurement of this run."
        )

    panel_version, personas = load_personas(cfg.personas_path)
    anchor_set = load_anchors(cfg.anchors_path)
    embedder = embedder or OpenAIEmbedder(model=cfg.embed_model.split(":", 1)[-1])
    caller = caller or OpenAIPanelCaller(cfg.panel_model)

    # Instrument self-check FIRST. If the ruler cannot recover its own
    # paraphrases there is no point spending reasoning-model money, and the
    # result must be visible before any score is read.
    anchor_health = await validate_anchors(
        anchor_set, embedder, ambiguous_margin=cfg.ambiguous_margin)
    instrument_degraded = not anchor_health["passed"]
    if instrument_degraded:
        log.error("PANEL INSTRUMENT DEGRADED: anchor probe accuracy %.2f < %.2f",
                  anchor_health["anchor_probe_accuracy"], MIN_PROBE_ACCURACY)

    items = {i.doc_id: i for i in load_dataset(root)}
    outputs_dir = run_dir / "outputs"
    wanted = set(only_doc_ids) if only_doc_ids else None

    per_doc: dict[str, Any] = {}
    unscored: dict[str, str] = {}
    total_cost = 0.0
    cost_unknown = False

    for row in scorecard.get("rows", []):
        doc_id = row.get("doc_id")
        if wanted is not None and doc_id not in wanted:
            continue
        if row.get("status") != "ok":
            unscored[doc_id] = f"row status={row.get('status')!r}; no artefact was produced"
            continue
        item = items.get(doc_id)
        if item is None:
            unscored[doc_id] = f"{doc_id} is not in corpus {root}"
            continue
        recorded = (prov_corpus.get("per_doc_sha256") or {}).get(doc_id)
        current = _doc_digest(root, doc_id)
        if recorded and recorded != current:
            unscored[doc_id] = (
                f"corpus drift: this document's inputs hash {current[:12]} today "
                f"but hashed {recorded[:12]} when the run scored it. Refusing to "
                "file a panel rating computed against different source bytes."
            )
            continue
        paths, why_not = _output_paths(outputs_dir, doc_id)
        if why_not:
            unscored[doc_id] = why_not
            continue

        verdicts: list[PanelVerdict] = []
        try:
            for path in paths:
                result = GenerateResult.model_validate_json(
                    path.read_text(encoding="utf-8"))
                verdicts.append(await run_panel(
                    doc_id=doc_id, source_text=item.payload.full_text,
                    init_md=result.init_md or "", caller=caller, embedder=embedder,
                    personas=personas, anchor_set=anchor_set, config=cfg,
                ))
        except Exception as e:
            unscored[doc_id] = f"{type(e).__name__}: {e}"
            continue

        degraded = [v for v in verdicts if v.degraded]
        if degraded:
            unscored[doc_id] = "; ".join(str(v.degraded_reason) for v in degraded)
            continue

        for v in verdicts:
            c = v.cost.get("total_cost_usd")
            if c is None:
                cost_unknown = True
            else:
                total_cost += c

        merged_scores: dict[str, float | None] = {}
        for criterion in PANEL_CRITERIA:
            vals = [v.scores[criterion] for v in verdicts if v.scores.get(criterion) is not None]
            merged_scores[criterion] = (
                round(statistics.fmean(vals), 6) if vals else None)  # type: ignore[arg-type]

        per_doc[doc_id] = {
            "n_artefacts": len(verdicts),
            "panel_scores": merged_scores,
            "judge_scores": _judge_scores_from_row(row),
            "dispersion": [v.dispersion for v in verdicts],
            "cost_usd": sum(
                v.cost.get("total_cost_usd") or 0.0 for v in verdicts) or None,
            # The generator's vendor, so an OpenAI-arm/OpenAI-panel overlap is
            # visible per document rather than argued about at the end.
            "vendor_overlap": _vendor_overlap(row, cfg.panel_model),
            "verdicts": [v.as_dict() for v in verdicts],
        }

    # --- agreement, per criterion ------------------------------------------
    agreements: dict[str, Any] = {}
    for criterion in PANEL_CRITERIA:
        pairs = [
            (d["judge_scores"][criterion], d["panel_scores"][criterion])
            for d in per_doc.values()
            if d["judge_scores"].get(criterion) is not None
            and d["panel_scores"].get(criterion) is not None
        ]
        if not pairs:
            agreements[criterion] = {
                "status": "nothing_to_compare", "n": 0, "quadratic_kappa": None,
                "reason": (
                    "no document had BOTH a non-degraded judge score and a panel "
                    "score for this criterion"
                ),
            }
            continue
        agreements[criterion] = agreement([j for j, _ in pairs], [p for _, p in pairs])
        if instrument_degraded:
            agreements[criterion]["instrument_degraded"] = True
            agreements[criterion]["status"] = "not_citable_instrument_degraded"

    n_high_dispersion = sum(
        1 for d in per_doc.values()
        for disp in d["dispersion"]
        for block in disp.values()
        if block.get("high_dispersion")
    )
    # (document, criterion) pairs in which at least one rater's impression sat
    # near-equidistant between two anchors. Named for what it counts, because
    # "n_ambiguous" over three nested loops is exactly the kind of label a
    # reader assumes is a document count and quotes as one.
    n_ambiguous_criteria = sum(
        1 for d in per_doc.values()
        for disp in d["dispersion"]
        for block in disp.values()
        if block.get("n_ambiguous_mappings")
    )
    n_leaks = sum(
        1 for d in per_doc.values()
        for v in d["verdicts"]
        for r in v["raters"]
        if r.get("rating_leaks")
    )

    n_docs = len(per_doc)
    summary: dict[str, Any] = {
        "status": ("scored_post_hoc" if per_doc else "nothing_scored"),
        "method": METHOD_LABEL,
        "honest_frame": HONEST_FRAME,
        "panel_version": panel_version,
        "anchors_version": anchor_set.version,
        "panel_model": cfg.panel_model,
        "embed_model": cfg.embed_model,
        "judge_model_note": (
            "The judge this is compared against is Anthropic (see the run's "
            "scorecard). Panel is OpenAI-reasoning. Neither grades its own "
            "family; the panel DOES share a vendor with some arms — see "
            "per_doc[*].vendor_overlap."
        ),
        "n_personas": len(personas),
        "personas": [
            {"id": p.id, "name": p.name, "lens": p.lens} for p in personas],
        "dataset_root": str(root),
        "n_scored": n_docs,
        "n_unscored": len(unscored),
        "anchor_health": anchor_health,
        "instrument_degraded": instrument_degraded,
        "agreement": agreements,
        # THE PANEL AND THE JUDGE DO NOT MEASURE IDENTICAL CONSTRUCTS, and a
        # kappa between them absorbs that mismatch silently unless it is
        # stated next to the number. Both mismatches below are properties of
        # the existing judge, not choices made here, and both bias agreement
        # DOWN — so a low kappa must not be read as "the judge is wrong".
        "construct_alignment": {
            "faithfulness": (
                "The judge's `faithfulness` is the HARMONIC MEAN of precision "
                "over summary claims and recall over salient source facts "
                "(llm_judge._judge_faithfulness). The panel's WHAT IT SAYS "
                "block asks only whether the note's statements stand up — it "
                "is precision-shaped. Recomputing the panel side as a harmonic "
                "mean of its two blocks was tried on the 2026-08-07 corpus and "
                "made agreement WORSE (kappa 0.0 -> -0.17), so it is not done; "
                "the mismatch is reported instead of papered over."
            ),
            "coverage": (
                "The judge's `coverage` is a verdict on the gold "
                "`must_cover_points` checklist. The panel is never shown that "
                "checklist and rates how much of what MATTERS in the source "
                "survived. These are different questions, and on this repo's "
                "corpus the judge's answer is 1.0 for every document."
            ),
            "input_asymmetry": (
                f"The panel reads a {cfg.source_excerpt_tokens}-token head+tail "
                "excerpt; the judge reads up to its own context budget. "
                "per_doc[*].verdicts[*].telemetry.source_fraction_shown records "
                "what each rater actually saw — below ~0.5 the two instruments "
                "were not looking at the same document."
            ),
        },
        "n_high_dispersion_criteria": n_high_dispersion,
        "n_criteria_with_ambiguous_mappings": n_ambiguous_criteria,
        "n_rating_leaks": n_leaks,
        "cost_usd_total": round(total_cost, 6) if not cost_unknown else None,
        "cost_usd_per_doc": (
            round(total_cost / n_docs, 6) if n_docs and not cost_unknown else None),
        "cost_confidence": "priced" if not cost_unknown else "partially_unpriced",
        "per_doc": per_doc,
        "unscored": unscored,
        "config": cfg.as_dict(),
        "note": (
            "Panel MEDIAN is the score; panel DISPERSION is the more useful "
            "output — it marks artifacts the raters genuinely disagreed about, "
            "which is where a single judge silently picks one reading. "
            + HONEST_FRAME
        ),
    }

    if write:
        (run_dir / "panel.json").write_text(
            json.dumps(summary, indent=2, default=str, allow_nan=False),
            encoding="utf-8",
        )
        _merge_into_scorecard(scorecard, summary)
        scorecard_path.write_text(
            json.dumps(scorecard, indent=2, default=str, allow_nan=False),
            encoding="utf-8",
        )
    return summary


def _vendor_overlap(row: dict[str, Any], panel_model: str) -> dict[str, Any]:
    """Does the panel share a vendor with the arm that produced this row?

    Recorded, not adjusted for. An OpenAI panel rating an OpenAI arm's output
    carries a self-vendor caveat that the same rating of a Gemini arm does
    not, and the honest thing to do with a caveat you cannot remove is to put
    it next to the number."""
    panel_vendor = panel_model.split(":", 1)[0]
    # `models_used` is a LIST of namespaced ids on real scorecards
    # (`["openai:gpt-5.6-luna", "openai:gpt-5.6-luna->(skipped: ...)"]`), but a
    # dict shape has existed in this repo's history. Accept both rather than
    # silently reporting "no vendors" on whichever one this is not.
    models_used = row.get("models_used") or []
    if isinstance(models_used, dict):
        values: list[Any] = list(models_used.values())
    elif isinstance(models_used, list):
        values = models_used
    else:
        values = []
    vendors = set()
    for v in values:
        if isinstance(v, str) and ":" in v:
            vendors.add(v.split(":", 1)[0].strip())
    return {
        "panel_vendor": panel_vendor,
        "generator_vendors": sorted(vendors),
        "shares_vendor_with_generator": panel_vendor in vendors,
    }


def _merge_into_scorecard(scorecard: dict[str, Any], summary: dict[str, Any]) -> None:
    """Attach the panel block and RENAME the calibration blocker.

    The old blocker (`judge_never_calibrated`) is replaced, not removed, and
    the replacement names the method. `complete`/`citable` are not touched: a
    blocker is still a blocker, and a synthetic panel does not clear a human
    calibration gate. If anything here ever starts setting `citable: True`,
    that is the bug this comment exists to make obvious."""
    kappas = {
        c: (summary["agreement"].get(c) or {}).get("quadratic_kappa")
        for c in PANEL_CRITERIA
    }
    statuses = {
        c: (summary["agreement"].get(c) or {}).get("status")
        for c in PANEL_CRITERIA
    }
    collapsed = {
        c: (summary["agreement"].get(c) or {}).get("collapsed_side")
        for c in PANEL_CRITERIA
    }
    scorecard["panel"] = {
        "status": summary["status"],
        "method": METHOD_LABEL,
        "panel_version": summary["panel_version"],
        "anchors_version": summary["anchors_version"],
        "panel_model": summary["panel_model"],
        "n_scored": summary["n_scored"],
        "n_unscored": summary["n_unscored"],
        "instrument_degraded": summary["instrument_degraded"],
        "anchor_probe_accuracy": summary["anchor_health"]["anchor_probe_accuracy"],
        # kappa alone is not readable: a None can mean "one rater was
        # constant" or "both were", and those have opposite implications.
        # Status and collapsed_side travel with it.
        "quadratic_kappa": kappas,
        "agreement_status": statuses,
        "collapsed_side": collapsed,
        "cost_usd_per_doc": summary["cost_usd_per_doc"],
        "detail_file": "panel.json",
        "honest_frame": HONEST_FRAME,
    }

    prov = scorecard.get("provenance")
    if not isinstance(prov, dict):
        return
    blockers = list(prov.get("blockers") or [])
    if summary["status"] != "scored_post_hoc":
        return
    # "n/a" on its own invites the reader to assume something went mildly
    # wrong. The reason a kappa is unavailable is the most informative thing
    # this pass produces — a constant JUDGE column means that criterion is
    # unvalidatable by any second rater, human included — so it goes in the
    # blocker text, not only in the detail file.
    def _kappa_phrase(c: str) -> str:
        if kappas[c] is not None:
            return f"{c}={kappas[c]}"
        side = collapsed[c]
        if side == "judge":
            return (f"{c}=UNAVAILABLE (the JUDGE scored every document "
                    "identically — no variance for any rater to agree about, "
                    "so human annotation would not settle it either)")
        if side == "panel":
            return (f"{c}=UNAVAILABLE (the PANEL scored every document "
                    "identically — an instrument failure; says nothing about "
                    "the judge)")
        if side == "both":
            return f"{c}=UNAVAILABLE (both raters were constant)"
        return f"{c}=UNAVAILABLE ({statuses[c]})"

    kappa_text = "; ".join(_kappa_phrase(c) for c in PANEL_CRITERIA)
    replacement = (
        f"{PANEL_BLOCKER_PREFIX}: no HUMAN-vs-judge kappa exists. The judge "
        f"criteria were compared against a SYNTHETIC persona panel "
        f"({summary['panel_version']} / {summary['anchors_version']}, "
        f"{summary['panel_model']}, Semantic Similarity Rating over "
        f"{summary['n_personas']} conditioned raters) on {summary['n_scored']} "
        f"documents: quadratic kappa {kappa_text}. This is judge-vs-PANEL "
        f"agreement and is NOT human validation — the SSR method was validated "
        f"against human CONSUMER PREFERENCE distributions, and transferring it "
        f"to expert factual annotation is an assumption this instrument cannot "
        f"test. The criteria remain unvalidated by humans."
        + (" INSTRUMENT DEGRADED: the anchor map failed its own probe check, so "
           "even the panel agreement number is not readable."
           if summary["instrument_degraded"] else "")
    )
    replaced = False
    out: list[str] = []
    for b in blockers:
        if isinstance(b, str) and b.startswith(JUDGE_BLOCKER_PREFIX):
            out.append(replacement)
            replaced = True
        elif isinstance(b, str) and b.startswith(PANEL_BLOCKER_PREFIX):
            # Idempotent re-run: overwrite the previous panel blocker rather
            # than stacking a second one.
            if not replaced:
                out.append(replacement)
                replaced = True
        else:
            out.append(b)
    if not replaced:
        # The run carried a DIFFERENT calibration blocker (or none). Do not
        # touch what is there; append, so the panel result is visible without
        # overwriting a finding it did not address.
        out.append(replacement)
    prov["blockers"] = out
    # Belt and braces: a blocker list that is non-empty must never leave this
    # function claiming citability.
    if out:
        prov["citable"] = False
