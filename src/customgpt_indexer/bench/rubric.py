"""Rubric weights and aggregate scoring.

Rationale for weights (post-critic-review):
- Faithfulness (0.25) is high but not dominant — critic rightly flagged that
  using the same model as judge-and-generator inflates this score. We pair it
  with a deterministic anti_hallucination scorer (0.10) that checks gold
  must_not_contain assertions; together they cover hallucination risk from
  two angles (LLM judgment + author-curated landmines).
- Coverage (0.25) checks gold must-cover propositions via judge.
- Metadata accuracy (0.20) is deterministic and high-signal.
- Format/citation/token (0.20 combined) are cheap deterministic gates.

Bake-off addition: this module now carries TWO criterion namespaces.
`WEIGHTS`/`THRESHOLDS` are the weighted rubric and still sum to 1.0.
`DIAGNOSTIC_CRITERIA`/`DIAGNOSTIC_THRESHOLDS` are zero-weight criteria that
are computed and reported but move no aggregate — `schema_validity` and, as
of the model bake-off, `hhem_faithfulness` (Vectara HHEM-2.1-Open, a
deterministic hallucination scorer needing no judge and no calibration set).
Keeping them separate is what lets `set(WEIGHTS) == set(THRESHOLDS)` and
"every weight is positive" stay true as invariants, so a typo'd key can never
masquerade as a deliberately unweighted one.

CONSTRUCT-VALIDITY FINDING (bake-off, `faithfulness`)
-----------------------------------------------------
`faithfulness` does not measure faithfulness. It is the harmonic mean of the
judge's precision (are the summary's claims supported by the source?) and its
recall (are the source's salient facts present in the summary?). Precision is
saturated on this corpus, so the F1 is rank-determined by recall — i.e. by
COMPLETENESS, which is the opposite pole from hallucination.

Reproduced over the 137 judged, non-degraded rows of the nine `bakeoff3_*`
arms (and again over 202 rows including `cn1_*`):

    Spearman(faithfulness, recall)    = +0.9922
    Spearman(faithfulness, precision) = +0.2744
    precision: mean 0.9741, exactly 1.0 on 105/137 rows
    recall:    mean 0.6971, stdev 0.2891
    rows with precision == 1.0 AND faithfulness < 0.5:  13

Thirteen documents that fabricated NOTHING scored below 0.5 on a criterion
named "faithfulness", and that criterion carries 0.25 of the rubric weight.
A reader is entitled to conclude from the name that a low number means
hallucination. It does not. That is this module's instance of the standard:
a name that promises something it does not measure is a missing measurement
rendering as a good (or bad) value.

WHAT WAS DONE ABOUT IT, AND WHAT WAS DELIBERATELY NOT
-----------------------------------------------------
NOT done: renaming the `faithfulness` key, or splitting its 0.25 weight into
an honest precision criterion plus a completeness criterion. Both are the
right end state and both are refused here, for one reason each:

  * The KEY is load-bearing far outside this module — `runner.JUDGE_CRITERIA`,
    the `judge_responses/<doc>__faithfulness.json` artefact names, every
    `bench calibrate --criterion faithfulness` record, the published
    dashboard, and 36 committed scorecards under `bench/runs/`. Renaming it
    orphans all of them.
  * Changing WEIGHTS silently redefines the unit every historical aggregate
    was measured in. bakeoff3, cn1, and the model decision that came out of
    them are all denominated in the current weights. Changing the scale and
    the readings in the same release is how a benchmark stops being evidence
    — the argument this module already makes for `hhem_faithfulness`.

DONE instead, all additive and all zero-weight:

  1. `hallucination_precision` and `source_recall` are now first-class
     DIAGNOSTIC criteria emitted on every judged row. The hallucination
     signal stops being buried in `details.precision`: it gets its own name,
     its own threshold, and its own PASSED/FAILED next to the composite.
  2. `CRITERION_SEMANTICS` states, machine-readably and next to the number,
     what each criterion actually measures — so a consumer (dashboard,
     scorecard reader, future judge) can no longer infer meaning from the
     name alone. `faithfulness` declares `is_hallucination_signal=False`.
  3. `WEIGHTED_RUBRIC_VERSION` + `WEIGHTED_RUBRIC_FINGERPRINT` make a
     comparability break impossible to commit by accident: the fingerprint is
     recomputed from WEIGHTS/THRESHOLDS at import and asserted against a
     pinned constant, so editing a weight without bumping the version fails
     at import, in every test, on every machine.

STILL OPEN — the second completeness measure (reported, not fixed here)
-----------------------------------------------------------------------
`coverage` is ALSO a completeness measure, so the rubric spends 0.50 of its
weight on two measures of the same construct and 0.00 on hallucination. It is
worse than plain redundancy: `coverage` is near-degenerate. Across the nine
bakeoff3 arms, four of them (a1, a5, a6, a7) return exactly ONE distinct
coverage value across all 16 documents — 1.0 — and only a2 uses as many as
four of the five possible values. Its observed Spearman against
`faithfulness` is +0.055 and against `recall` +0.025 — not because
the constructs differ, but because a 4-point checklist saturates and has
almost no variance left to correlate with. So 0.25 of the rubric buys nearly
no discrimination, while `source_recall` — measuring the same construct with
real spread — is worth 0.00. Rebalancing that is a WEIGHTS change and
therefore a `WEIGHTED_RUBRIC_VERSION` bump; it belongs to the next version
boundary, alongside promoting `hhem_faithfulness`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

WEIGHTS: dict[str, float] = {
    "faithfulness": 0.25,
    "coverage": 0.25,
    "metadata_accuracy": 0.20,
    "anti_hallucination": 0.10,
    "format_compliance": 0.10,
    "citation_validity": 0.05,
    "token_efficiency": 0.05,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "rubric weights must sum to 1.0"

# ---------------------------------------------------------------------------
# RUBRIC VERSIONING — comparability made explicit instead of assumed
# ---------------------------------------------------------------------------
#
# TWO versions, because there are two different questions and conflating them
# is how a benchmark quietly stops being evidence:
#
#   WEIGHTED_RUBRIC_VERSION — "can I compare these two `weighted_total`s?"
#       Bumps if and only if WEIGHTS or THRESHOLDS change. Two scorecards
#       carrying the same value are denominated in the same unit; two
#       carrying different values ARE NOT COMPARABLE and must not be averaged,
#       ranked against each other, or plotted on one axis.
#
#   RUBRIC_VERSION — "which columns will I find, and what do they mean?"
#       Bumps when any criterion is added, removed, or has its meaning
#       restated (including diagnostics). A bump here with no bump above
#       means new information appeared and every old number still stands.
#
# This change is exactly that case: two diagnostic columns and a semantics
# table were added, no weight moved. So RUBRIC_VERSION goes to 1.1.0 and
# WEIGHTED_RUBRIC_VERSION stays 1.0.0 — every bakeoff3 / cn1 / v0.x aggregate
# on disk remains directly comparable to anything produced after it.
#
# Existing scorecards carry NEITHER field. A reader must treat their absence
# as "pre-versioning legacy" and NOT as 1.0.0 — see `LEGACY_RUBRIC_VERSION`.
RUBRIC_VERSION = "1.1.0"
WEIGHTED_RUBRIC_VERSION = "1.0.0"

#: What to report for a scorecard written before versioning existed. It is a
#: distinct sentinel rather than "1.0.0" on purpose: those runs were produced
#: under weights that we *believe* match today's, but nothing on disk proves
#: it, and a confident "1.0.0" would be exactly the failure this module is
#: about — an unknown rendering as a known-good value. In practice a
#: legacy scorecard's weights ARE recoverable: every row carries per-criterion
#: `weight`, so a reader can verify rather than assume.
LEGACY_RUBRIC_VERSION = "legacy-unversioned"

# Pass thresholds for individual rubric criteria.
THRESHOLDS = {
    "faithfulness": 0.85,
    "coverage": 0.70,
    "metadata_accuracy": 0.80,
    "anti_hallucination": 1.00,  # zero-tolerance: any forbidden phrase fails
    "format_compliance": 0.95,
    "citation_validity": 0.80,
    "token_efficiency": 0.50,
}


def weighted_rubric_fingerprint() -> str:
    """SHA-256 over the canonical (WEIGHTS, THRESHOLDS) pair.

    This is the mechanism that makes `WEIGHTED_RUBRIC_VERSION` load-bearing
    rather than aspirational. A version string nobody is forced to update is
    decoration: the failure mode is a one-character weight edit that silently
    re-denominates every future number while the version still reads 1.0.0,
    and the resulting scorecards mix into the historical set undetected.

    Hashing the actual dicts and asserting the result at import time means
    that edit cannot be committed — it fails on import, so in every test, in
    CI, and before any run can spend money.
    """
    canonical = json.dumps(
        {
            "weights": sorted(WEIGHTS.items()),
            "thresholds": sorted(THRESHOLDS.items()),
        },
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


#: Pinned fingerprint of WEIGHTED_RUBRIC_VERSION 1.0.0 — the weights and
#: thresholds under which every scorecard currently in `bench/runs/` was
#: produced.
#:
#: If you are reading this because the assertion below failed: you changed a
#: weight or a threshold. That is allowed and sometimes right (see the
#: "STILL OPEN" note in the module docstring — `coverage` should probably
#: give weight to `source_recall`). But it breaks comparability with every
#: number on disk, so the change is: bump `WEIGHTED_RUBRIC_VERSION`, paste
#: the new hash here, and record the break in CHANGELOG.md. Pasting the hash
#: and leaving the version alone re-denominates the benchmark in silence,
#: which is the exact defect this constant exists to prevent.
WEIGHTED_RUBRIC_FINGERPRINT = (
    "e0c46020ddccf6fd49cbf6ad83aa6fd523201669d08c110540a894ad4840c5c3"
)

assert weighted_rubric_fingerprint() == WEIGHTED_RUBRIC_FINGERPRINT, (
    f"WEIGHTS/THRESHOLDS changed without bumping WEIGHTED_RUBRIC_VERSION "
    f"(currently {WEIGHTED_RUBRIC_VERSION!r}). Every scorecard under "
    f"bench/runs/ was scored on the old scale and is no longer comparable to "
    f"what this code will produce. Bump the version and set "
    f"WEIGHTED_RUBRIC_FINGERPRINT = {weighted_rubric_fingerprint()!r}."
)

# ---------------------------------------------------------------------------
# DIAGNOSTIC CRITERIA — measured and reported, weight 0.0, excluded from the
# weighted mean.
#
# Bake-off, Stage 1. `WEIGHTS` sums to 1.0 and Stage 1's baseline scorecards
# were produced under exactly those weights. Adding a criterion to `WEIGHTS`
# necessarily takes weight away from the others, which silently redefines the
# unit every previous number was measured in: a v0.4 aggregate of 0.82 would
# no longer be comparable to a v0.3 aggregate of 0.82, and the regression
# detection this benchmark exists for would be reporting on its own rubric
# rather than on the models. Changing the scale and the readings in the same
# release is how a benchmark stops being evidence.
#
# So a new scorer lands here first: fully computed, prominently reported,
# moving nothing. `schema_validity` has always worked this way (weight 0.0,
# never in `WEIGHTS`); `hhem_faithfulness` joins it.
#
# This is EXPLICITLY provisional. The right moment to promote HHEM to a real
# weight is the next rubric version bump, when the incomparability is being
# paid for anyway and can be announced — not quietly, mid-programme.
#
# These names are deliberately NOT in `WEIGHTS`/`THRESHOLDS`: the invariant
# that those two dicts have identical key sets, and that every weight is
# positive, is load-bearing (a typo'd key must not fall through to weight 0
# unnoticed) and is pinned by tests. This dict is where a zero-weight
# criterion is legitimate, so "unweighted" can never be confused with
# "misspelled".
#
# v1.1.0 adds `hallucination_precision` and `source_recall`. These are NOT new
# measurements — they are the two halves the `faithfulness` F1 is built from,
# which until now existed only as `details.precision` / `details.recall` on a
# criterion whose headline number is 99% rank-determined by the recall half.
# Promoting them to named, thresholded criteria is what stops the composite
# from being the only thing a reader sees. They ride the same single judge
# call, so they cost nothing extra.
DIAGNOSTIC_CRITERIA: frozenset[str] = frozenset({
    "schema_validity",
    "hhem_faithfulness",
    "hallucination_precision",
    "source_recall",
})

#: Pass thresholds for diagnostic criteria. Without an entry here a
#: diagnostic's `passed` would fall through to the default 0.0 threshold and
#: read as "PASSED" no matter how badly it scored — a green tick on a
#: hallucinating document, which is worse than no tick at all.
#:
#: 0.50 for HHEM is Vectara's own decision boundary: HHEM emits P(consistent),
#: and the leaderboard counts a summary as hallucinated below 0.5. Using their
#: threshold is the other half of being commensurable with their numbers.
#: `schema_validity` is pass/fail by construction and is left out on purpose —
#: adding it here would change how existing `schema_validity` results report,
#: which is not this change's business.
#:
#: 0.95 for `hallucination_precision` is derived from the judge prompt, not
#: chosen for feel. `_FAITHFULNESS_SYSTEM` caps extraction at "the 20 most
#: load-bearing" claims, so 0.95 is exactly "at most one unsupported or
#: contradicted claim out of the maximum the prompt will ever return". On the
#: 202 judged rows across bakeoff3 + cn1 this fails 16.3% of rows (the tail
#: runs down to precision 0.133), so it discriminates — unlike the composite,
#: where those same rows are indistinguishable from merely-terse ones.
#:
#: 0.70 for `source_recall` deliberately REUSES `THRESHOLDS["coverage"]`.
#: Recall and coverage measure the same construct (completeness), so inventing
#: a second, different completeness bar would be a claim we cannot support.
#: Note what this exposes: 51.5% of rows fall below it, while `coverage`
#: itself sits at 1.0 on most of them. Two completeness measures, same gate,
#: violently different verdicts — that disagreement is now visible instead of
#: averaged away inside an F1.
DIAGNOSTIC_THRESHOLDS: dict[str, float] = {
    "hhem_faithfulness": 0.50,
    "hallucination_precision": 0.95,
    "source_recall": THRESHOLDS["coverage"],
}

# ---------------------------------------------------------------------------
# CRITERION SEMANTICS — what each number actually measures, next to the number
# ---------------------------------------------------------------------------
#
# The `faithfulness` finding is a NAMING defect, and no amount of arithmetic
# fixes a naming defect. The fix is to stop making the name the only carrier
# of meaning: every criterion now ships a machine-readable statement of what
# it measures, which scorers embed in `details` and which any consumer (the
# dashboard, a scorecard reader, a future meta-eval) can read directly.
#
# `is_hallucination_signal` is the field that matters. Exactly one weighted
# criterion claims it (`anti_hallucination`, worth 0.10 and only as good as
# the gold `must_not_contain` list), plus two zero-weight diagnostics. The
# criterion literally named "faithfulness" declares False.


@dataclass(frozen=True)
class CriterionSemantics:
    """What a criterion measures, stated so a reader need not infer it.

    `honest_name` is what the criterion would be called if the key were free
    to change. It is not a rename — the key stays — it is the gap between
    name and meaning, written down where it cannot be missed.
    """

    name: str
    honest_name: str
    measures: str
    is_hallucination_signal: bool
    is_completeness_signal: bool
    caveat: str = ""


CRITERION_SEMANTICS: dict[str, CriterionSemantics] = {
    "faithfulness": CriterionSemantics(
        name="faithfulness",
        honest_name="claim_precision_recall_f1",
        measures=(
            "harmonic mean of (a) the fraction of summary claims supported by "
            "the source and (b) the fraction of the source's salient facts "
            "present in the summary"
        ),
        # THE POINT OF THIS WHOLE TABLE.
        is_hallucination_signal=False,
        is_completeness_signal=True,
        caveat=(
            "NOT a hallucination measure despite the name. Precision saturates "
            "on this corpus (mean 0.974, exactly 1.0 on 105/137 bakeoff3 rows), "
            "so the F1 is rank-determined by recall: Spearman(f, recall)=+0.99 "
            "vs Spearman(f, precision)=+0.27. Thirteen bakeoff3 rows fabricated "
            "nothing (precision 1.0) and still scored below 0.5. Read "
            "`hallucination_precision` for the fabrication signal."
        ),
    ),
    "coverage": CriterionSemantics(
        name="coverage",
        honest_name="gold_checklist_coverage",
        measures=(
            "fraction of the dataset item's hand-authored must_cover_points "
            "the judge finds addressed in the summary"
        ),
        is_hallucination_signal=False,
        is_completeness_signal=True,
        caveat=(
            "Near-degenerate on strong arms: four of nine bakeoff3 arms return "
            "exactly one distinct value (1.0) across all 16 documents. A "
            "4-point checklist saturates, so 0.25 of the rubric buys little "
            "discrimination. Overlaps `source_recall`, which measures the same "
            "construct with real spread and carries weight 0.00."
        ),
    ),
    "metadata_accuracy": CriterionSemantics(
        name="metadata_accuracy",
        honest_name="metadata_accuracy",
        measures="deterministic field-by-field agreement with gold metadata",
        is_hallucination_signal=False,
        is_completeness_signal=False,
    ),
    "anti_hallucination": CriterionSemantics(
        name="anti_hallucination",
        honest_name="forbidden_phrase_absence",
        measures=(
            "zero-tolerance check that no gold `must_not_contain` phrase "
            "appears in the summary"
        ),
        is_hallucination_signal=True,
        is_completeness_signal=False,
        caveat=(
            "Only as complete as the hand-authored landmine list. It proves "
            "the summary avoided the specific fabrications an author "
            "anticipated; it says nothing about unanticipated ones."
        ),
    ),
    "format_compliance": CriterionSemantics(
        name="format_compliance",
        honest_name="format_compliance",
        measures="presence of required sections and absence of off-contract output",
        is_hallucination_signal=False,
        is_completeness_signal=False,
    ),
    "citation_validity": CriterionSemantics(
        name="citation_validity",
        honest_name="citation_validity",
        measures="deterministic check that emitted citations resolve",
        is_hallucination_signal=False,
        is_completeness_signal=False,
    ),
    "token_efficiency": CriterionSemantics(
        name="token_efficiency",
        honest_name="token_budget_compliance",
        measures="init.md token count against the per-document cap",
        is_hallucination_signal=False,
        is_completeness_signal=False,
    ),
    "schema_validity": CriterionSemantics(
        name="schema_validity",
        honest_name="schema_validity",
        measures="the generated artefact validates against the JSON schema",
        is_hallucination_signal=False,
        is_completeness_signal=False,
    ),
    "hhem_faithfulness": CriterionSemantics(
        name="hhem_faithfulness",
        honest_name="hhem_entailment_probability",
        measures="Vectara HHEM-2.1-Open P(summary entailed by source)",
        is_hallucination_signal=True,
        is_completeness_signal=False,
        caveat=(
            "Zero weight and opt-in (`--hhem` / `bench hhem --tag`). Absent "
            "from a scorecard means NOT MEASURED, never measured-and-fine."
        ),
    ),
    "hallucination_precision": CriterionSemantics(
        name="hallucination_precision",
        honest_name="hallucination_precision",
        measures=(
            "(supported - contradicted) / total claims extracted from the "
            "summary — the precision half of `faithfulness`, unblended"
        ),
        is_hallucination_signal=True,
        is_completeness_signal=False,
        caveat=(
            "THE hallucination signal from the judge, previously reachable "
            "only as `faithfulness.details.precision`. Weight 0.00 in "
            "WEIGHTED_RUBRIC_VERSION 1.0.0: promoting it would re-denominate "
            "every historical aggregate. Contradicted claims are subtracted, "
            "so this is a penalised precision, not a raw support rate."
        ),
    ),
    "source_recall": CriterionSemantics(
        name="source_recall",
        honest_name="salient_source_fact_recall",
        measures=(
            "fraction of the judge's salient source facts the summary "
            "mentions — the recall half of `faithfulness`, unblended"
        ),
        is_hallucination_signal=False,
        is_completeness_signal=True,
        caveat=(
            "This is the variable that actually drives the `faithfulness` "
            "headline (Spearman +0.99). Publishing it separately is what lets "
            "a reader see that a low `faithfulness` means an incomplete "
            "summary, not a lying one."
        ),
    ),
}

assert set(CRITERION_SEMANTICS) == set(WEIGHTS) | DIAGNOSTIC_CRITERIA, (
    "every criterion this rubric can emit must declare what it measures; "
    f"undeclared={ (set(WEIGHTS) | DIAGNOSTIC_CRITERIA) - set(CRITERION_SEMANTICS) }, "
    f"declared-but-unknown={ set(CRITERION_SEMANTICS) - (set(WEIGHTS) | DIAGNOSTIC_CRITERIA) }"
)


def semantics_payload(name: str) -> dict:
    """Embeddable semantics block for a criterion's `details`.

    An UNREGISTERED name returns an explicit `rubric_semantics: "unknown"`
    marker rather than `{}` or a plausible-looking default. Same standard as
    everywhere else in this module: a missing thing must render as missing.
    A consumer that finds the marker knows the criterion outran the rubric's
    documentation, which is a real defect, not a formatting quirk.
    """
    sem = CRITERION_SEMANTICS.get(name)
    if sem is None:
        return {
            "rubric_version": RUBRIC_VERSION,
            "weighted_rubric_version": WEIGHTED_RUBRIC_VERSION,
            "rubric_semantics": "unknown",
            "rubric_semantics_note": (
                f"criterion {name!r} is not registered in "
                "rubric.CRITERION_SEMANTICS — what it measures is undocumented"
            ),
        }
    return {
        "rubric_version": RUBRIC_VERSION,
        "weighted_rubric_version": WEIGHTED_RUBRIC_VERSION,
        "rubric_weight": WEIGHTS.get(name, 0.0),
        "criterion_honest_name": sem.honest_name,
        "criterion_measures": sem.measures,
        "is_hallucination_signal": sem.is_hallucination_signal,
        "is_completeness_signal": sem.is_completeness_signal,
        "criterion_caveat": sem.caveat,
    }


# Aggregate-score gate (per-document, mean across docs).
DOC_GATE = 0.75
SUITE_MEAN_GATE = 0.85


@dataclass(frozen=True)
class CriterionResult:
    name: str
    score: float  # 0.0 .. 1.0
    weight: float
    notes: str = ""
    details: dict | None = None

    @property
    def passed(self) -> bool:
        # Weighted criteria first, then zero-weight diagnostics. A criterion
        # in neither dict keeps the historical default of 0.0 (always passes),
        # which is why `DIAGNOSTIC_THRESHOLDS` exists: a diagnostic with no
        # threshold would render a green PASSED next to a 0.02 score.
        if self.name in THRESHOLDS:
            return self.score >= THRESHOLDS[self.name]
        return self.score >= DIAGNOSTIC_THRESHOLDS.get(self.name, 0.0)

    @property
    def weighted(self) -> float:
        return self.score * self.weight


def aggregate(criteria: list[CriterionResult]) -> float:
    """Sum of weighted scores. Assumes criteria cover the full rubric."""
    return round(sum(c.weighted for c in criteria), 4)
