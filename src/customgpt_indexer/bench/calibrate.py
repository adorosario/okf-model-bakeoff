"""Judge calibration: agreement between the LLM-judge and a REFERENCE RATER.

The reference rater is not always a human. As of this revision a calibration
record must declare HOW it was produced — `calibration_method` is one of
`human`, `expert_single_rater`, `synthetic_panel` — and each method carries its
own gate, because they are not interchangeable warrants.

    THE HONEST FRAME. A `synthetic_panel` record measures JUDGE-VS-PANEL
    agreement. It is NOT human kappa. The Semantic Similarity Rating (SSR)
    method it implements was validated against human *consumer preference*
    distributions (57 surveys / ~9,300 responses; ~90% of human test-retest
    reliability, KS > 0.85). Transferring that result to expert annotation of
    factual faithfulness is an ASSUMPTION, not a finding. Every number a panel
    produces is therefore stamped with its method, and nothing in this module
    lets a panel record be read as human validation.

Karpathy ship-blocker #1 epilogue: even with a different judge model
(Anthropic Claude vs Azure gpt-5.5), there is no guarantee the judge
agrees with HUMAN rating until kappa is measured. This module:

1. Loads `bench/calibration/<criterion>.yaml` files containing a small
   set of (artifact_path, human_score) pairs hand-rated by an annotator.
2. Re-runs the judge on those same artifacts.
3. Computes quadratic-weighted Cohen's kappa per criterion.
4. Gates on the METHOD's threshold — 0.60 human, 0.70 expert_single_rater,
   0.75 synthetic_panel — for the suite to count as published. A weaker
   warrant must show a STRONGER number; see `GATES` for the derivation.

A synthetic panel additionally has structural requirements (adversarial
validation, persona conditioning, persona count, SSR scoring, non-degenerate
dispersion, panel/judge model independence). A panel that fails any of them
satisfies NO gate at any agreement level — see `SyntheticPanelEvidence`.

The hand-rated calibration set is THE bottleneck — must be authored once
per (judge_model, judge_prompt) pair. Bumping either invalidates the
calibration.

Runner handoff (the runner does the globbing; this module decides meaning):

    summary = summarize_calibration(
        [(path, parsed_json), ...],
        required_criteria=JUDGE_CRITERIA,
        judge_model=judge_ids["model"],
        judge_weight=judge_weight,
    )
    provenance["judge"]["calibration"] = summary.to_dict()
    blockers.extend(summary.blockers)
    warnings.extend(summary.warnings)

Usage:
    docker compose run --rm dev python -m customgpt_indexer.bench.cli calibrate \\
        --tag v0.4_calibration_baseline

Reference set format (`bench/calibration/<criterion>.yaml`):

    judge_model: "anthropic:claude-sonnet-4-5-20250929"
    judge_prompt_version: "v1.0"
    annotator: "alden"
    annotated_at: "2026-04-27"
    items:
      - artifact_path: "bench/runs/<tag>/outputs/hearing_ai_game_changers_2018.json"
        human_score: 0.85
        notes: "Faithful summary; one minor date ambiguity"
      - ...
"""
from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

# Pass thresholds (Cohen 1960; Landis & Koch 1977 standard).
# These remain the HUMAN gates and keep their historical names so no existing
# reader silently changes meaning.
KAPPA_GATE_PUBLISHABLE = 0.60   # "substantial agreement"
KAPPA_GATE_AUTHORITATIVE = 0.80  # "almost perfect"


class InvalidCalibrationRecordError(ValueError):
    """A calibration record that cannot say how it was produced, or that
    declares an unknown method. Never downgraded to a default."""


class CalibrationMethod(StrEnum):
    """How the reference ratings a kappa is measured against were produced.

    REQUIRED on every record. There is deliberately no `UNKNOWN` member and no
    default at the storage boundary: a record that cannot name its method is
    invalid, because the number it carries cannot be interpreted at all."""

    HUMAN = "human"
    EXPERT_SINGLE_RATER = "expert_single_rater"
    SYNTHETIC_PANEL = "synthetic_panel"


#: Strength of warrant, high → low. Used to report the WEAKEST method backing a
#: run: a suite is only as validated as its least-validated criterion.
METHOD_WARRANT_RANK: dict[str, int] = {
    CalibrationMethod.HUMAN.value: 3,
    CalibrationMethod.EXPERT_SINGLE_RATER.value: 2,
    CalibrationMethod.SYNTHETIC_PANEL.value: 1,
}

# --------------------------------------------------------------------------
# Method-specific gates.
#
# `human` — 0.60 / 0.80. Unchanged: Landis & Koch, multiple independent human
# raters whose errors are independent of the judge's.
#
# `expert_single_rater` — 0.70 / 0.85. One expert has NO inter-rater
# reliability of their own, so their ratings carry unmeasured idiosyncrasy and
# the kappa carries the full sampling variance of a single rater. On a 50-item
# set the standard error of a quadratic-weighted kappa is roughly 0.07-0.10;
# demanding 0.70 keeps the ~1-sigma lower bound at about the 0.60 human bar.
# The margin buys back sampling variance, nothing more.
#
# `synthetic_panel` — 0.75 / 0.90. The margin here is NOT sampling variance; it
# is the cost of measuring against a PROXY:
#
#   1. Attenuation. What we want is judge-vs-human agreement r_jh. What a panel
#      gives is judge-vs-panel r_jp, and the panel itself only tracks humans at
#      some r_ph. For independent errors r_jh ~= r_jp * r_ph. SSR's headline is
#      ~90% of human test-retest reliability, so the most OPTIMISTIC r_ph is
#      0.90 — and to imply a human-equivalent 0.60 you need
#      r_jp >= 0.60 / 0.90 = 0.667. That is the floor before any other concern.
#   2. Common-mode bias. That attenuation formula assumes independent errors,
#      which is false when panel and judge are both LLMs: shared pretraining
#      inflates r_jp without either tracking truth. So the floor is rounded up
#      to 0.75, and same-family panel/judge pairings are rejected outright
#      rather than priced in (see `SyntheticPanelEvidence.failures`).
#   3. Transfer. SSR was validated on consumer *preference*, not expert
#      annotation of *factual faithfulness*. A higher bar is what an unproven
#      transfer buys: a weaker warrant must show a stronger number, not the
#      same number under a different name.
#
# Authoritative tiers scale the same way: 0.80 / 0.90 = 0.889 -> 0.90. Note
# that "panel-authoritative" is still a strictly weaker claim than
# "human-authoritative" and must always be reported with its method.
GATES: dict[str, tuple[float, float]] = {
    CalibrationMethod.HUMAN.value: (KAPPA_GATE_PUBLISHABLE, KAPPA_GATE_AUTHORITATIVE),
    CalibrationMethod.EXPERT_SINGLE_RATER.value: (0.70, 0.85),
    CalibrationMethod.SYNTHETIC_PANEL.value: (0.75, 0.90),
}

KAPPA_GATE_PANEL_PUBLISHABLE = GATES[CalibrationMethod.SYNTHETIC_PANEL.value][0]
KAPPA_GATE_PANEL_AUTHORITATIVE = GATES[CalibrationMethod.SYNTHETIC_PANEL.value][1]
KAPPA_GATE_EXPERT_PUBLISHABLE = GATES[CalibrationMethod.EXPERT_SINGLE_RATER.value][0]
KAPPA_GATE_EXPERT_AUTHORITATIVE = GATES[CalibrationMethod.EXPERT_SINGLE_RATER.value][1]

# --- Panel structural requirements ---------------------------------------
#: "When they removed demographic conditioning, accuracy collapsed." An
#: unconditioned panel is a known-invalid instrument, so it fails structurally
#: regardless of the agreement number it produces.
PANEL_MIN_PERSONAS = 8
#: A panel item costs cents, so the small-n excuse that justifies short human
#: sets does not apply. 30 items keeps the kappa SE near 0.10.
PANEL_MIN_ITEMS = 30
#: Direct 1-5 asks are the known-garbage mode SSR exists to replace.
PANEL_SCORING_SSR = "ssr_embedding_anchors"
PANEL_ALLOWED_SCORING_METHODS = frozenset({PANEL_SCORING_SSR})
#: Below this within-item spread the "panel" is one rater wearing N hats.
PANEL_ITEM_DEGENERATE_STD = 0.01
PANEL_MIN_MEAN_DISPERSION = 0.02
PANEL_MAX_DEGENERATE_ITEM_FRACTION = 0.50
#: Advisory only: a panel this noisy has an unstable mean, but noise is not
#: fabrication and the agreement number already pays for it.
PANEL_ADVISORY_MAX_MEAN_DISPERSION = 0.35

# --- Adversarial validation ----------------------------------------------
#: A panel that cannot tell a deliberately corrupted artifact (fabricated
#: claim, swapped entity, dropped section) from a faithful one has zero
#: construct validity for `faithfulness`. Detection on gross probes is the EASY
#: case, so the bar is high: anything under 0.90 means the instrument fails
#: where it was built to succeed.
ADVERSARIAL_MIN_PROBES = 10
ADVERSARIAL_MIN_DETECTION_RATE = 0.90


def parse_calibration_method(raw: Any) -> CalibrationMethod:
    """Strict parse. Missing/blank/unknown -> `InvalidCalibrationRecordError`.

    There is no fallback to `human`: defaulting to the STRONGEST warrant is
    exactly how a panel record would come to be read as human validation."""
    if isinstance(raw, CalibrationMethod):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise InvalidCalibrationRecordError(
            "calibration_method is REQUIRED and was absent. Valid values: "
            f"{[m.value for m in CalibrationMethod]}. A record that cannot say "
            "how it was produced is not calibration."
        )
    try:
        return CalibrationMethod(str(raw).strip())
    except ValueError as exc:
        raise InvalidCalibrationRecordError(
            f"unknown calibration_method {raw!r}; valid values: "
            f"{[m.value for m in CalibrationMethod]}"
        ) from exc


def gate_for_method(method: Any, *, tier: str = "publishable") -> float:
    """The agreement threshold this method must clear."""
    m = parse_calibration_method(method)
    publishable, authoritative = GATES[m.value]
    if tier == "authoritative":
        return authoritative
    if tier == "publishable":
        return publishable
    raise ValueError(f"unknown tier {tier!r}")


_FAMILY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("claude", "anthropic"), ("gpt", "openai"), ("o1-", "openai"),
    ("o3", "openai"), ("o4", "openai"), ("gemini", "google"),
    ("gemma", "google"), ("qwen", "qwen"), ("deepseek", "deepseek"),
    ("llama", "meta"), ("mixtral", "mistral"), ("mistral", "mistral"),
    ("grok", "xai"), ("ling", "inclusionai"), ("command", "cohere"),
)


def model_family(model_id: str | None) -> str | None:
    """Coarse vendor family for a model id, for common-mode-bias checks.

    `azure:gpt-5.5` and `openai:gpt-5-nano` are the same family: the hosting
    provider is not the thing that shares a pretraining distribution."""
    if not model_id:
        return None
    low = str(model_id).strip().lower()
    for needle, fam in _FAMILY_KEYWORDS:
        if needle in low:
            return fam
    return low.split(":", 1)[0] or None


@dataclass
class CalibrationItem:
    artifact_path: str
    #: Historical field name. It is the REFERENCE rater's score, whose
    #: provenance is `CalibrationResult.calibration_method` — for a
    #: `synthetic_panel` record this holds the panel aggregate, NOT a human
    #: rating. Never read this field without reading the method.
    human_score: float  # 0.0 .. 1.0
    notes: str = ""

    @property
    def reference_score(self) -> float:
        """Method-neutral alias for `human_score`."""
        return self.human_score


@dataclass(frozen=True)
class AdversarialValidation:
    """Did the panel catch artifacts we KNOW are bad?

    Probes are deliberately corrupted artifacts (fabricated claim, swapped
    entity, dropped section, contradicted date) paired with the faithful
    original. A probe is "detected" when the panel scores the corrupted variant
    materially below the clean one. `passed` as declared by the author is not
    trusted: it is re-derived from the counts and AND-ed with the declaration,
    the same lesson as D2 (a record's existence is not a pass)."""

    n_probes: int
    n_detected: int
    passed_declared: bool = True
    probe_set_id: str = ""
    validated_at: str = ""
    min_detection_rate: float = ADVERSARIAL_MIN_DETECTION_RATE
    min_probes: int = ADVERSARIAL_MIN_PROBES

    @property
    def detection_rate(self) -> float:
        if self.n_probes <= 0:
            return 0.0
        return self.n_detected / self.n_probes

    @property
    def failures(self) -> list[str]:
        out: list[str] = []
        if self.n_probes < self.min_probes:
            out.append(
                f"adversarial_too_few_probes:{self.n_probes}<{self.min_probes}")
        if self.n_detected > self.n_probes or self.n_detected < 0:
            out.append(
                f"adversarial_counts_incoherent:{self.n_detected}/{self.n_probes}")
        if self.detection_rate < self.min_detection_rate:
            out.append(
                f"adversarial_detection_rate:{self.detection_rate:.3f}"
                f"<{self.min_detection_rate}")
        if not self.passed_declared:
            out.append("adversarial_declared_failed")
        return out

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_probes": self.n_probes,
            "n_detected": self.n_detected,
            "detection_rate": round(self.detection_rate, 4),
            "min_detection_rate": self.min_detection_rate,
            "min_probes": self.min_probes,
            "passed": self.passed,
            "passed_declared": self.passed_declared,
            "failures": self.failures,
            "probe_set_id": self.probe_set_id,
            "validated_at": self.validated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdversarialValidation:
        return cls(
            n_probes=int(data.get("n_probes", 0) or 0),
            n_detected=int(data.get("n_detected", 0) or 0),
            passed_declared=bool(data.get("passed_declared",
                                          data.get("passed", True))),
            probe_set_id=str(data.get("probe_set_id", "")),
            validated_at=str(data.get("validated_at", "")),
            min_detection_rate=float(
                data.get("min_detection_rate", ADVERSARIAL_MIN_DETECTION_RATE)),
            min_probes=int(data.get("min_probes", ADVERSARIAL_MIN_PROBES)),
        )


@dataclass(frozen=True)
class PanelDispersion:
    """Within-item spread across personas.

    A panel whose personas all say the same thing is not a panel; it is one
    rater sampled N times, and its agreement number inherits none of the
    distribution-matching property SSR was validated on."""

    mean_within_item_std: float
    median_within_item_std: float
    max_within_item_std: float
    n_degenerate_items: int
    n_items: int

    @property
    def frac_degenerate_items(self) -> float:
        return self.n_degenerate_items / self.n_items if self.n_items else 1.0

    @property
    def failures(self) -> list[str]:
        out: list[str] = []
        if self.n_items <= 0:
            return ["panel_dispersion_empty"]
        if self.mean_within_item_std < PANEL_MIN_MEAN_DISPERSION:
            out.append(
                f"panel_collapsed_mean_std:{self.mean_within_item_std:.4f}"
                f"<{PANEL_MIN_MEAN_DISPERSION}")
        if self.frac_degenerate_items > PANEL_MAX_DEGENERATE_ITEM_FRACTION:
            out.append(
                f"panel_collapsed_degenerate_items:"
                f"{self.frac_degenerate_items:.2f}"
                f">{PANEL_MAX_DEGENERATE_ITEM_FRACTION}")
        return out

    @property
    def advisories(self) -> list[str]:
        if self.mean_within_item_std > PANEL_ADVISORY_MAX_MEAN_DISPERSION:
            return [f"panel_high_dispersion:{self.mean_within_item_std:.4f}"
                    f">{PANEL_ADVISORY_MAX_MEAN_DISPERSION}"]
        return []

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_within_item_std": round(self.mean_within_item_std, 4),
            "median_within_item_std": round(self.median_within_item_std, 4),
            "max_within_item_std": round(self.max_within_item_std, 4),
            "n_degenerate_items": self.n_degenerate_items,
            "n_items": self.n_items,
            "frac_degenerate_items": round(self.frac_degenerate_items, 4),
            "failures": self.failures,
            "advisories": self.advisories,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PanelDispersion:
        return cls(
            mean_within_item_std=float(data.get("mean_within_item_std", 0.0) or 0.0),
            median_within_item_std=float(data.get("median_within_item_std", 0.0) or 0.0),
            max_within_item_std=float(data.get("max_within_item_std", 0.0) or 0.0),
            n_degenerate_items=int(data.get("n_degenerate_items", 0) or 0),
            n_items=int(data.get("n_items", 0) or 0),
        )


def summarize_panel_dispersion(
    per_item_persona_scores: Sequence[Sequence[float]],
) -> PanelDispersion:
    """Population std of persona scores within each item, summarized."""
    rows = [[float(s) for s in row] for row in per_item_persona_scores]
    if not rows:
        raise ValueError("per_item_persona_scores is empty")
    if any(len(row) < 2 for row in rows):
        raise ValueError("each item needs >= 2 persona scores to have dispersion")
    stds = [statistics.pstdev(row) for row in rows]
    return PanelDispersion(
        mean_within_item_std=statistics.fmean(stds),
        median_within_item_std=statistics.median(stds),
        max_within_item_std=max(stds),
        n_degenerate_items=sum(1 for s in stds if s < PANEL_ITEM_DEGENERATE_STD),
        n_items=len(rows),
    )


@dataclass(frozen=True)
class SyntheticPanelEvidence:
    """Everything that must be true for a panel number to mean anything.

    `failures()` is the whole contract: if it is non-empty the record satisfies
    NO gate, at any tier, whatever its agreement number says."""

    n_personas: int
    panel_model: str
    persona_conditioning: bool
    scoring_method: str
    dispersion: PanelDispersion
    adversarial: AdversarialValidation | None = None
    embedding_model: str = ""
    anchor_set_id: str = ""
    persona_spec_id: str = ""

    def failures(self, *, judge_model: str | None = None,
                 n_items: int | None = None) -> list[str]:
        out: list[str] = []
        # Adversarial validation is the load-bearing one: no pass, no gate.
        if self.adversarial is None:
            out.append("panel_never_adversarially_validated")
        else:
            out.extend(self.adversarial.failures)
        if self.n_personas < PANEL_MIN_PERSONAS:
            out.append(f"panel_too_few_personas:{self.n_personas}"
                       f"<{PANEL_MIN_PERSONAS}")
        if not self.persona_conditioning:
            # SSR: removing demographic conditioning collapsed accuracy.
            out.append("panel_unconditioned_personas")
        if self.scoring_method not in PANEL_ALLOWED_SCORING_METHODS:
            out.append(f"panel_scoring_method_not_ssr:{self.scoring_method!r}"
                       f" (expected one of {sorted(PANEL_ALLOWED_SCORING_METHODS)})")
        if self.scoring_method == PANEL_SCORING_SSR and not self.embedding_model:
            out.append("panel_embedding_model_undeclared")
        if not str(self.panel_model).strip():
            out.append("panel_model_undeclared")
        out.extend(self.dispersion.failures)
        if n_items is not None and n_items < PANEL_MIN_ITEMS:
            out.append(f"panel_too_few_items:{n_items}<{PANEL_MIN_ITEMS}")
        pf, jf = model_family(self.panel_model), model_family(judge_model)
        if pf is not None and jf is not None and pf == jf:
            out.append(f"panel_same_model_family_as_judge:{pf}")
        return out

    def to_dict(self, *, judge_model: str | None = None,
                n_items: int | None = None) -> dict[str, Any]:
        return {
            "n_personas": self.n_personas,
            "panel_model": self.panel_model,
            "panel_model_family": model_family(self.panel_model),
            "persona_conditioning": self.persona_conditioning,
            "persona_spec_id": self.persona_spec_id,
            "scoring_method": self.scoring_method,
            "embedding_model": self.embedding_model,
            "anchor_set_id": self.anchor_set_id,
            "dispersion": self.dispersion.to_dict(),
            "adversarial_validation": (
                self.adversarial.to_dict() if self.adversarial else None),
            "failures": self.failures(judge_model=judge_model, n_items=n_items),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SyntheticPanelEvidence:
        adv = data.get("adversarial_validation")
        return cls(
            n_personas=int(data.get("n_personas", 0) or 0),
            panel_model=str(data.get("panel_model", "")),
            persona_conditioning=bool(data.get("persona_conditioning", False)),
            scoring_method=str(data.get("scoring_method", "")),
            dispersion=PanelDispersion.from_dict(data.get("dispersion") or {}),
            adversarial=(AdversarialValidation.from_dict(adv)
                         if isinstance(adv, Mapping) else None),
            embedding_model=str(data.get("embedding_model", "")),
            anchor_set_id=str(data.get("anchor_set_id", "")),
            persona_spec_id=str(data.get("persona_spec_id", "")),
        )


@dataclass
class CalibrationResult:
    criterion: str
    n_items: int
    judge_model: str
    judge_prompt_version: str
    annotator: str
    quadratic_kappa: float       # treats |0..1| as ordinal bins
    pearson_correlation: float   # linear-correlation sanity check
    mean_abs_error: float        # average |reference - judge|
    n_disagreements: int          # |reference - judge| > 0.20
    items: list[dict[str, Any]]  # per-item record for audit
    #: REQUIRED. No default — a result cannot exist without naming its method.
    calibration_method: str = field(kw_only=True)
    panel: SyntheticPanelEvidence | None = field(kw_only=True, default=None)

    def __post_init__(self) -> None:
        # Normalizes and rejects unknown/blank at construction, so an invalid
        # method can never reach a stored record.
        self.calibration_method = parse_calibration_method(
            self.calibration_method).value

    @property
    def agreement(self) -> float:
        """Method-neutral name for the headline statistic. For `human` this is
        Cohen's kappa vs humans; for `synthetic_panel` it is kappa vs the
        PANEL, which is not the same claim."""
        return self.quadratic_kappa

    @property
    def method_failures(self) -> list[str]:
        """Structural reasons this record satisfies no gate at any tier."""
        if self.calibration_method == CalibrationMethod.SYNTHETIC_PANEL.value:
            if self.panel is None:
                return ["panel_evidence_missing"]
            return self.panel.failures(judge_model=self.judge_model,
                                       n_items=self.n_items)
        if self.panel is not None:
            return [f"panel_evidence_on_non_panel_method:{self.calibration_method}"]
        return []

    @property
    def gate(self) -> float:
        return gate_for_method(self.calibration_method)

    @property
    def gate_authoritative_threshold(self) -> float:
        return gate_for_method(self.calibration_method, tier="authoritative")

    def _clears(self, threshold: float) -> bool:
        # F13 fix: NaN (and inf) is degenerate — never passing a gate.
        if not math.isfinite(self.quadratic_kappa):
            return False
        # A panel that failed its structural checks (above all: adversarial
        # validation) passes NO gate regardless of its number.
        if self.method_failures:
            return False
        return self.quadratic_kappa >= threshold

    @property
    def gate_publishable(self) -> bool:
        return self._clears(self.gate)

    @property
    def gate_authoritative(self) -> bool:
        return self._clears(self.gate_authoritative_threshold)

    @property
    def label(self) -> str:
        """The string a reader must never be able to miss."""
        return calibration_label(self.calibration_method, self.quadratic_kappa)


def _bin_score(score: float, *, n_bins: int = 5) -> int:
    """Bucket a continuous 0..1 score into ordinal bins for kappa.
    5 bins → quintiles. Used for both human and judge scores so we
    measure agreement at human-meaningful granularity."""
    score = max(0.0, min(1.0, score))
    return min(n_bins - 1, int(score * n_bins))


def _quadratic_weighted_kappa(
    human_bins: list[int], judge_bins: list[int], *, n_bins: int = 5,
) -> float:
    """Quadratic-weighted Cohen's kappa.

    `kappa = 1 - (sum(w_ij * O_ij) / sum(w_ij * E_ij))`
    where w_ij = (i-j)^2 / (n-1)^2 (quadratic), O = observed, E = expected.

    Returns 1.0 on perfect agreement, 0.0 on chance, negative if worse
    than chance."""
    if len(human_bins) != len(judge_bins):
        raise ValueError("bin lists must be same length")
    n = len(human_bins)
    if n == 0:
        return 0.0

    # Stage 0 lint fix: `O`/`E` (the textbook symbols in the docstring above)
    # tripped N806 + E741 — `O` is visually indistinguishable from `0`, which
    # in a kappa implementation is a genuine misreading hazard, not just
    # style. Renamed to `obs`/`exp_`; the maths is byte-for-byte unchanged.
    # Observed matrix
    obs = [[0] * n_bins for _ in range(n_bins)]
    for h, j in zip(human_bins, judge_bins, strict=True):
        obs[h][j] += 1

    # Marginals
    h_marg = [sum(obs[i][j] for j in range(n_bins)) for i in range(n_bins)]
    j_marg = [sum(obs[i][j] for i in range(n_bins)) for j in range(n_bins)]

    # Expected (independent) matrix
    exp_ = [[(h_marg[i] * j_marg[j]) / n if n else 0 for j in range(n_bins)]
            for i in range(n_bins)]

    # Quadratic weights
    denom = (n_bins - 1) ** 2 if n_bins > 1 else 1

    num_o = sum(((i - j) ** 2 / denom) * obs[i][j] for i in range(n_bins) for j in range(n_bins))
    num_e = sum(((i - j) ** 2 / denom) * exp_[i][j] for i in range(n_bins) for j in range(n_bins))
    # F13 fix: when num_e == 0 the chance-corrected denominator collapses
    # — kappa is mathematically undefined. The prior code returned 1.0 on
    # "perfect agreement" (both vectors identical and degenerate) and 0.0
    # otherwise, but both lie about a degenerate input. Return NaN so
    # callers (and `gate_publishable`) treat it as non-passing and the
    # operator sees the measurement is degenerate, not a real agreement
    # signal.
    if num_e == 0:
        return float("nan")
    return 1.0 - (num_o / num_e)


def _pearson(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(a) != len(b):
        return 0.0
    try:
        return statistics.correlation(a, b)
    except (statistics.StatisticsError, ValueError):
        return 0.0


def load_calibration_set(path: Path) -> tuple[str, str, str, list[CalibrationItem]]:
    """Returns (judge_model, judge_prompt_version, annotator, items).

    This YAML format is the HAND-RATED format and produces `human` records
    only. If the file declares any other `calibration_method`, loading RAISES
    rather than silently mislabelling a non-human set as human — panels are
    built through `calibrate_synthetic_panel()`, which demands evidence this
    format has no place to put."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    declared = raw.get("calibration_method")
    if declared is not None:
        method = parse_calibration_method(declared)
        if method is not CalibrationMethod.HUMAN:
            raise InvalidCalibrationRecordError(
                f"{path} declares calibration_method={method.value!r}, but this "
                "hand-rating YAML format can only produce 'human' records. A "
                "synthetic panel must go through calibrate_synthetic_panel() so "
                "its persona/dispersion/adversarial evidence is recorded."
            )
    items = [
        CalibrationItem(
            artifact_path=str(it["artifact_path"]),
            human_score=float(it["human_score"]),
            notes=str(it.get("notes", "")),
        )
        for it in (raw.get("items") or [])
    ]
    return (
        str(raw.get("judge_model", "unknown")),
        str(raw.get("judge_prompt_version", "v0")),
        str(raw.get("annotator", "unknown")),
        items,
    )


def calibrate(
    *,
    criterion: str,
    items: list[CalibrationItem],
    judge_scores: list[float],
    judge_model: str,
    judge_prompt_version: str,
    annotator: str,
    calibration_method: str | CalibrationMethod = CalibrationMethod.HUMAN,
    panel: SyntheticPanelEvidence | None = None,
    n_bins: int = 5,
) -> CalibrationResult:
    """Compute kappa + supporting stats. judge_scores must align positionally
    with items (one judge score per item).

    This is the HAND-RATED entry point: it takes a named `annotator` and
    reference scores a person produced, so its method defaults to `human`. That
    default is fenced, not trusted — passing `calibration_method='synthetic_panel'`
    here RAISES, because a panel record without panel evidence is precisely the
    ambiguity this module exists to prevent. Panels go through
    `calibrate_synthetic_panel()`. The stored record (`calibration_record()`)
    and the read path (`validate_calibration_record()`) have no default at all.
    """
    method = parse_calibration_method(calibration_method)
    if method is CalibrationMethod.SYNTHETIC_PANEL and panel is None:
        raise InvalidCalibrationRecordError(
            "calibrate() cannot produce a synthetic_panel record: it has no "
            "place for persona/dispersion/adversarial evidence. Use "
            "calibrate_synthetic_panel()."
        )
    if panel is not None and method is not CalibrationMethod.SYNTHETIC_PANEL:
        raise InvalidCalibrationRecordError(
            f"panel evidence supplied with calibration_method={method.value!r}")
    if len(judge_scores) != len(items):
        raise ValueError(f"judge_scores ({len(judge_scores)}) and items ({len(items)}) length mismatch")
    if not items:
        return CalibrationResult(
            criterion=criterion, n_items=0, judge_model=judge_model,
            judge_prompt_version=judge_prompt_version, annotator=annotator,
            quadratic_kappa=0.0, pearson_correlation=0.0,
            mean_abs_error=0.0, n_disagreements=0, items=[],
            calibration_method=method.value, panel=panel,
        )

    human = [it.human_score for it in items]
    h_bins = [_bin_score(s, n_bins=n_bins) for s in human]
    j_bins = [_bin_score(s, n_bins=n_bins) for s in judge_scores]
    kappa = _quadratic_weighted_kappa(h_bins, j_bins, n_bins=n_bins)
    # F13: round propagates NaN safely; explicit guard so downstream
    # JSON serialization (`render_calibration_report`) doesn't crash on
    # `round(nan, 4)` (it doesn't, but be defensive).
    kappa_rounded = float("nan") if math.isnan(kappa) else round(kappa, 4)
    pearson = _pearson(human, judge_scores)
    abs_errors = [abs(h - j) for h, j in zip(human, judge_scores, strict=True)]
    mae = statistics.fmean(abs_errors) if abs_errors else 0.0
    n_disagree = sum(1 for e in abs_errors if e > 0.20)

    item_records = [
        {
            "artifact_path": it.artifact_path,
            # `human_score` kept for back-compat with existing readers;
            # `reference_score` is the honest name once the reference rater
            # may not be human. Both carry the same number.
            "human_score": it.human_score,
            "reference_score": it.human_score,
            "judge_score": judge_scores[i],
            "abs_error": abs_errors[i],
            "human_bin": h_bins[i],
            "judge_bin": j_bins[i],
            "notes": it.notes,
        }
        for i, it in enumerate(items)
    ]
    return CalibrationResult(
        criterion=criterion,
        n_items=len(items),
        judge_model=judge_model,
        judge_prompt_version=judge_prompt_version,
        annotator=annotator,
        quadratic_kappa=kappa_rounded,
        pearson_correlation=round(pearson, 4),
        mean_abs_error=round(mae, 4),
        n_disagreements=n_disagree,
        items=item_records,
        calibration_method=method.value,
        panel=panel,
    )


def calibrate_synthetic_panel(
    *,
    criterion: str,
    artifact_paths: Sequence[str],
    judge_scores: Sequence[float],
    judge_model: str,
    judge_prompt_version: str,
    panel: SyntheticPanelEvidence,
    panel_scores: Sequence[float] | None = None,
    per_item_persona_scores: Sequence[Sequence[float]] | None = None,
    notes: Sequence[str] | None = None,
    n_bins: int = 5,
) -> CalibrationResult:
    """Agreement between the judge and a SYNTHETIC PANEL — not human kappa.

    Supply either `panel_scores` (the panel aggregate per artifact) or
    `per_item_persona_scores` (per-persona scores per artifact, from which the
    aggregate and the dispersion stats are derived). Passing the raw persona
    scores is strongly preferred: dispersion computed here cannot be
    overstated by the caller, and a collapsed panel is caught rather than
    asserted away.

    The record's `annotator` is machine-generated (`synthetic_panel:<model>:
    n=<personas>`) and cannot be a person's name: no human is accountable for
    ratings no human produced.
    """
    if per_item_persona_scores is not None:
        rows = [[float(s) for s in row] for row in per_item_persona_scores]
        if len(rows) != len(artifact_paths):
            raise ValueError(
                f"per_item_persona_scores ({len(rows)}) and artifact_paths "
                f"({len(artifact_paths)}) length mismatch")
        derived = [statistics.fmean(row) for row in rows]
        if panel_scores is not None and [round(s, 6) for s in panel_scores] != \
                [round(s, 6) for s in derived]:
            raise ValueError(
                "panel_scores disagree with the mean of per_item_persona_scores; "
                "supply one or the other, not two versions of the truth")
        panel_scores = derived
        panel = SyntheticPanelEvidence(
            n_personas=panel.n_personas,
            panel_model=panel.panel_model,
            persona_conditioning=panel.persona_conditioning,
            scoring_method=panel.scoring_method,
            dispersion=summarize_panel_dispersion(rows),
            adversarial=panel.adversarial,
            embedding_model=panel.embedding_model,
            anchor_set_id=panel.anchor_set_id,
            persona_spec_id=panel.persona_spec_id,
        )
        widths = {len(row) for row in rows}
        if widths and panel.n_personas not in widths:
            raise ValueError(
                f"declared n_personas={panel.n_personas} but persona score rows "
                f"have widths {sorted(widths)}")
    if panel_scores is None:
        raise ValueError(
            "provide panel_scores or per_item_persona_scores")
    if not (len(artifact_paths) == len(panel_scores) == len(judge_scores)):
        raise ValueError(
            f"artifact_paths ({len(artifact_paths)}), panel_scores "
            f"({len(panel_scores)}) and judge_scores ({len(judge_scores)}) "
            "must be the same length")
    note_list = list(notes) if notes is not None else [""] * len(artifact_paths)
    items = [
        CalibrationItem(artifact_path=str(p), human_score=float(s),
                        notes=str(note_list[i]) if i < len(note_list) else "")
        for i, (p, s) in enumerate(zip(artifact_paths, panel_scores, strict=True))
    ]
    return calibrate(
        criterion=criterion,
        items=items,
        judge_scores=[float(s) for s in judge_scores],
        judge_model=judge_model,
        judge_prompt_version=judge_prompt_version,
        annotator=f"synthetic_panel:{panel.panel_model}:n={panel.n_personas}",
        calibration_method=CalibrationMethod.SYNTHETIC_PANEL,
        panel=panel,
        n_bins=n_bins,
    )


# ==========================================================================
# Record schema  (what lands in bench/runs/<tag>/calibration/<criterion>.json)
# ==========================================================================

#: Schema version. Bumped when a reader must change behaviour. v2 is the first
#: version carrying `calibration_method`; a v1 record (no method) is INVALID,
#: not assumed human.
CALIBRATION_RECORD_SCHEMA = 2


def _json_float(value: float | None) -> float | None:
    """Strict-JSON safe: NaN/inf never leave as numbers."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def calibration_label(method: Any, agreement: Any) -> str:
    """`calibration_method=synthetic_panel, agreement=0.78` — the string a
    reader sees INSTEAD of a bare kappa, so the method can never be dropped on
    the way to a slide."""
    try:
        method_str = parse_calibration_method(method).value
    except InvalidCalibrationRecordError:
        method_str = "undeclared"
    val = _json_float(agreement if isinstance(agreement, (int, float)) else None)
    agree_str = "none" if val is None else f"{val:.2f}"
    return f"calibration_method={method_str}, agreement={agree_str}"


def calibration_record(result: CalibrationResult) -> dict[str, Any]:
    """The on-disk record. `calibration_method` is always present; a NaN
    agreement is written as null plus an explicit flag, never as bare NaN."""
    agreement = _json_float(result.quadratic_kappa)
    is_nan = agreement is None
    record: dict[str, Any] = {
        "schema": CALIBRATION_RECORD_SCHEMA,
        "criterion": result.criterion,
        # REQUIRED. Readers must fail closed if this is absent.
        "calibration_method": result.calibration_method,
        "agreement": agreement,
        "agreement_is_nan": is_nan,
        "agreement_gate": result.gate,
        "agreement_gate_authoritative": result.gate_authoritative_threshold,
        # Back-compat aliases for readers written before methods existed. They
        # carry the SAME number; `calibration_method` is what tells you what it
        # means.
        "kappa": agreement,
        "kappa_is_nan": is_nan,
        "kappa_gate": result.gate,
        "gate_publishable": bool(result.gate_publishable),
        "gate_authoritative": bool(result.gate_authoritative),
        "method_failures": result.method_failures,
        "label": result.label,
        "pearson_correlation": _json_float(result.pearson_correlation),
        "mae": _json_float(result.mean_abs_error),
        "n_disagreements": result.n_disagreements,
        "n_items": result.n_items,
        "judge_model": result.judge_model,
        "judge_prompt_version": result.judge_prompt_version,
        "annotator": result.annotator,
        "items": result.items,
    }
    if result.panel is not None:
        record["panel"] = result.panel.to_dict(
            judge_model=result.judge_model, n_items=result.n_items)
    return record


@dataclass(frozen=True)
class RecordVerdict:
    """One stored record, judged. `valid` means the record is INTERPRETABLE;
    `passes_gate` means it is a PASS. A record's existence is neither."""

    path: str
    criterion: str | None
    calibration_method: str | None
    agreement: float | None
    agreement_state: str      # ok | degenerate | unparseable | absent
    gate: float | None
    passes_gate: bool
    valid: bool
    reasons: list[str]
    label: str
    n_items: int | None = None
    judge_model: str | None = None
    annotator: str | None = None
    matches_current_judge_model: bool | None = None
    judge_prompt_sha256: str | None = None
    panel: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "criterion": self.criterion,
            "calibration_method": self.calibration_method,
            "agreement": self.agreement,
            "agreement_state": self.agreement_state,
            # back-compat keys the current scorecard reader already prints
            "kappa": self.agreement,
            "kappa_state": self.agreement_state,
            "kappa_gate": self.gate,
            "gate": self.gate,
            "passes_gate": self.passes_gate,
            "valid": self.valid,
            "reasons": self.reasons,
            "label": self.label,
            "n_items": self.n_items,
            "judge_model": self.judge_model,
            "annotator": self.annotator,
            "matches_current_judge_model": self.matches_current_judge_model,
            "judge_prompt_sha256": self.judge_prompt_sha256,
            "panel": self.panel,
        }


def _agreement_from_record(data: Mapping[str, Any]) -> tuple[float | None, str]:
    raw = data.get("agreement", data.get("kappa"))
    if data.get("agreement_is_nan") or data.get("kappa_is_nan"):
        return None, "degenerate"
    if raw is None:
        return None, "absent"
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, "unparseable"
    if not math.isfinite(value):
        return None, "degenerate"
    return value, "ok"


def validate_calibration_record(
    data: Mapping[str, Any],
    *,
    path: str = "",
    judge_model: str | None = None,
) -> RecordVerdict:
    """Judge ONE stored record. Never raises; failure is data, not an exception.

    Fails closed on every axis that would let a number be misread:
      * `calibration_method` absent or unknown -> invalid (NOT assumed human)
      * agreement NaN/inf/absent/unparseable  -> invalid (NaN poisoning)
      * declared `gate_publishable: false`     -> not a pass
      * `synthetic_panel` whose panel evidence fails (above all: adversarial
        validation) -> not a pass at ANY tier, whatever the number says
      * gate compared is the METHOD's gate, never the human one
    """
    reasons: list[str] = []
    criterion = data.get("criterion")
    criterion_str = str(criterion) if criterion else None
    method: str | None
    try:
        method = parse_calibration_method(data.get("calibration_method")).value
    except InvalidCalibrationRecordError as exc:
        method = None
        reasons.append(f"calibration_method_invalid: {exc}")

    agreement, state = _agreement_from_record(data)
    if state != "ok":
        reasons.append(f"agreement_{state}")
    if not criterion_str:
        reasons.append("criterion_absent")

    gate = gate_for_method(method) if method else None
    panel_dict: dict[str, Any] | None = None
    if method == CalibrationMethod.SYNTHETIC_PANEL.value:
        raw_panel = data.get("panel")
        if not isinstance(raw_panel, Mapping):
            reasons.append("panel_evidence_missing")
        else:
            evidence = SyntheticPanelEvidence.from_dict(raw_panel)
            n_items = data.get("n_items")
            fails = evidence.failures(
                judge_model=judge_model,
                n_items=int(n_items) if isinstance(n_items, (int, float)) else None,
            )
            panel_dict = evidence.to_dict(
                judge_model=judge_model,
                n_items=int(n_items) if isinstance(n_items, (int, float)) else None,
            )
            reasons.extend(fails)
    elif isinstance(data.get("panel"), Mapping):
        reasons.append(f"panel_evidence_on_non_panel_method:{method}")

    if data.get("gate_publishable") is False:
        reasons.append("record_declares_gate_publishable_false")

    valid = method is not None and state == "ok" and criterion_str is not None
    below = (agreement is None or gate is None or agreement < gate)
    if valid and below:
        reasons.append(
            f"agreement_below_gate:{agreement}<{gate} (method {method})")
    # Re-derive rather than trust: a hand-planted record carries no verdict,
    # and one that carries a verdict could have been edited.
    passes_gate = valid and not below and not reasons

    rec_judge_model = data.get("judge_model")
    return RecordVerdict(
        path=path or str(data.get("path", "")),
        criterion=criterion_str,
        calibration_method=method,
        agreement=agreement,
        agreement_state=state,
        gate=gate,
        passes_gate=passes_gate,
        valid=valid,
        reasons=reasons,
        label=calibration_label(method, agreement),
        n_items=data.get("n_items"),
        judge_model=str(rec_judge_model) if rec_judge_model else None,
        annotator=(str(data["annotator"]) if data.get("annotator") else None),
        matches_current_judge_model=(
            None if (judge_model is None or not rec_judge_model)
            else str(rec_judge_model) == str(judge_model)),
        judge_prompt_sha256=(str(data["judge_prompt_sha256"])
                             if data.get("judge_prompt_sha256") else None),
        panel=panel_dict,
    )


@dataclass(frozen=True)
class CalibrationSummary:
    """Run-level calibration verdict — what the runner puts in the scorecard.

    `calibrated` is a conjunction: every required criterion has a record, every
    record is interpretable, and every record passes ITS OWN method's gate. A
    record for `faithfulness` never vouches for `coverage`."""

    calibrated: bool
    status: str
    method: str | None            # WEAKEST method backing the run
    methods_by_criterion: dict[str, str]
    agreement: float | None       # WORST agreement on record
    gate: float | None
    label: str
    blockers: list[str]
    warnings: list[str]
    criteria_required: list[str]
    criteria_with_records: list[str]
    criteria_missing: list[str]
    records: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "status": self.status,
            "calibration_method": self.method,
            "methods_by_criterion": self.methods_by_criterion,
            "agreement": self.agreement,
            "agreement_gate": self.gate,
            # back-compat: the historical scorecard keys, same numbers.
            "kappa": self.agreement,
            "kappa_gate": self.gate,
            "label": self.label,
            "blockers": self.blockers,
            "warnings": self.warnings,
            "criteria_required": self.criteria_required,
            "criteria_with_records": self.criteria_with_records,
            "criteria_missing": self.criteria_missing,
            "records": self.records,
        }


_NEVER_CALIBRATED_STATUS = "never_calibrated"


def summarize_calibration(
    records: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    required_criteria: Sequence[str],
    judge_model: str | None = None,
    judge_weight: float | None = None,
) -> CalibrationSummary:
    """Aggregate stored records into the run-level verdict + blocker strings.

    `records` is an iterable of `(path, parsed_json)` — the runner already does
    the globbing and parsing; this decides what the files MEAN.
    """
    verdicts = [
        validate_calibration_record(data, path=path, judge_model=judge_model)
        for path, data in records
    ]
    required = list(required_criteria)
    weight_str = (f"{judge_weight:.2f}-weight" if judge_weight is not None
                  else "judge-weighted")

    by_criterion: dict[str, RecordVerdict] = {}
    for v in verdicts:
        if not v.criterion:
            continue
        # Worst record wins per criterion: a passing duplicate must not mask a
        # failing one sitting in the same directory.
        prev = by_criterion.get(v.criterion)
        if prev is None or (prev.passes_gate and not v.passes_gate):
            by_criterion[v.criterion] = v

    with_records = sorted(c for c in by_criterion if c in required)
    missing = [c for c in required if c not in with_records]
    methods_by_criterion = {
        c: v.calibration_method for c, v in sorted(by_criterion.items())
        if v.calibration_method
    }
    numeric = [v.agreement for v in by_criterion.values() if v.agreement is not None]
    worst_agreement = min(numeric) if numeric else None
    known_methods = [m for m in methods_by_criterion.values()]
    weakest = (min(known_methods, key=lambda m: METHOD_WARRANT_RANK.get(m, 0))
               if known_methods else None)
    gate = gate_for_method(weakest) if weakest else None

    blockers: list[str] = []
    warnings: list[str] = []

    if not verdicts:
        return CalibrationSummary(
            calibrated=False,
            status=_NEVER_CALIBRATED_STATUS,
            method=None,
            methods_by_criterion={},
            agreement=None,
            gate=None,
            label="calibration_method=none, agreement=none (UNCALIBRATED)",
            blockers=[
                "judge_never_calibrated: no calibration record of ANY method "
                f"(human | expert_single_rater | synthetic_panel) exists, so the "
                f"{weight_str} judge criteria are unvalidated"
            ],
            warnings=[],
            criteria_required=required,
            criteria_with_records=[],
            criteria_missing=required,
            records=[],
        )

    undeclared = [v for v in verdicts if v.calibration_method is None]
    degenerate = [v for v in verdicts
                  if v.calibration_method is not None and v.agreement_state != "ok"]
    panel_structural = [
        v for v in verdicts
        if v.calibration_method == CalibrationMethod.SYNTHETIC_PANEL.value
        and any(r.startswith(("panel_", "adversarial_")) for r in v.reasons)
    ]
    below_gate = [v for v in verdicts
                  if v.valid and any(r.startswith("agreement_below_gate")
                                     for r in v.reasons)]

    if undeclared:
        blockers.append(
            "judge_calibration_method_undeclared: "
            f"{[v.path for v in undeclared]} do not declare a valid "
            "calibration_method (human | expert_single_rater | "
            "synthetic_panel). A record that cannot say how it was produced "
            "carries a number nobody can interpret; it is not defaulted to human"
        )
    if degenerate:
        blockers.append(
            "judge_calibration_degenerate: "
            f"{[(v.path, v.agreement_state) for v in degenerate]} carry a "
            "non-numeric agreement (NaN — a degenerate calibration set, e.g. "
            "every reference rating identical). That is not a pass and not a "
            "number"
        )
    if panel_structural:
        blockers.append(
            "judge_calibration_panel_unvalidated: synthetic-panel record(s) "
            f"{[(v.path, v.reasons) for v in panel_structural]} failed the "
            "structural requirements for a panel to mean anything (adversarial "
            "validation, persona conditioning, persona count, SSR scoring, "
            "dispersion, panel/judge model independence). A panel that has not "
            "passed adversarial validation satisfies NO gate at any agreement "
            "level"
        )
    if below_gate:
        blockers.append(
            "judge_calibration_below_gate: "
            + "; ".join(
                f"{v.criterion}: {v.label} < {v.gate} "
                f"({v.calibration_method} gate)" for v in below_gate)
            + ". The record exists; it does not pass"
        )
    if missing:
        blockers.append(
            f"judge_calibration_missing_criteria: no calibration record for "
            f"{missing}; agreement for {with_records} says nothing about them"
        )

    calibrated = not blockers and all(
        by_criterion[c].passes_gate for c in required if c in by_criterion)
    if not calibrated and not blockers:  # pragma: no cover - defensive
        blockers.append(
            "judge_not_calibrated: a required criterion has a record that does "
            "not pass its gate")

    if calibrated:
        status = "calibrated"
        # Requirement 4: a calibrated run always SURFACES its method. A
        # non-human warrant is never silently equivalent to human validation.
        if weakest == CalibrationMethod.SYNTHETIC_PANEL.value:
            warnings.append(
                f"judge_calibrated_by_synthetic_panel: {calibration_label(weakest, worst_agreement)} "
                f"(gate {gate}). This is judge-vs-PANEL agreement, NOT "
                "human-vs-judge kappa. The SSR method it uses was validated "
                "against human consumer-preference distributions; transferring "
                "that to expert annotation of factual faithfulness is an "
                "ASSUMPTION, not a finding"
            )
        elif weakest == CalibrationMethod.EXPERT_SINGLE_RATER.value:
            warnings.append(
                f"judge_calibrated_by_expert_single_rater: "
                f"{calibration_label(weakest, worst_agreement)} (gate {gate}). "
                "One rater; no inter-rater reliability exists for the reference "
                "itself"
            )
        if len(set(methods_by_criterion.values())) > 1:
            warnings.append(
                f"judge_calibration_mixed_methods: {methods_by_criterion}; the "
                f"run is reported at its WEAKEST warrant ({weakest})")
        stale = [v.path for v in verdicts if v.matches_current_judge_model is False]
        if stale:
            warnings.append(f"judge_calibration_stale_judge_model: {stale}")
        unverified = [v.path for v in verdicts if not v.judge_prompt_sha256]
        if unverified:
            warnings.append(
                f"judge_calibration_prompt_unverified: {unverified}")
    elif undeclared:
        status = "method_undeclared"
    elif degenerate:
        status = "agreement_not_a_number"
    elif panel_structural:
        status = "panel_unvalidated"
    elif below_gate:
        status = "agreement_below_gate"
    elif missing:
        status = "missing_criteria"
    else:  # pragma: no cover - defensive
        status = "not_calibrated"

    label = (calibration_label(weakest, worst_agreement) if calibrated
             else calibration_label(weakest, worst_agreement) + " (NOT CALIBRATED)")
    return CalibrationSummary(
        calibrated=calibrated,
        status=status,
        method=weakest,
        methods_by_criterion=methods_by_criterion,
        agreement=worst_agreement,
        gate=gate,
        label=label,
        blockers=blockers,
        warnings=warnings,
        criteria_required=required,
        criteria_with_records=with_records,
        criteria_missing=missing,
        records=[v.to_dict() for v in verdicts],
    )


def render_calibration_report(result: CalibrationResult) -> str:
    """Human-readable agreement report, always stamped with its method."""
    method = result.calibration_method
    gate_pub = result.gate
    gate_auth = result.gate_authoritative_threshold
    failures = result.method_failures
    if not math.isfinite(result.quadratic_kappa):
        verdict = (
            "DEGENERATE; kappa undefined (zero expected disagreement — "
            "all reference and judge scores collapsed to a single bin). "
            "Add varied calibration items spanning 0..1."
        )
    elif failures:
        verdict = (
            f"INVALID for {method}; the record fails structural requirements "
            f"{failures} and satisfies NO gate at any agreement level"
        )
    elif result.quadratic_kappa >= gate_auth:
        verdict = f"AUTHORITATIVE for method {method} (≥{gate_auth})"
    elif result.quadratic_kappa >= gate_pub:
        verdict = f"PUBLISHABLE for method {method} (≥{gate_pub})"
    elif result.quadratic_kappa >= 0.40:
        verdict = "MODERATE (≥0.40); judge prompt likely needs tuning"
    elif result.quadratic_kappa >= 0.20:
        verdict = "FAIR; judge is barely better than chance"
    else:
        verdict = ("BROKEN; judge does NOT agree with the reference rater — "
                   "DO NOT REPORT")

    kappa_str = "nan (degenerate)" if not math.isfinite(result.quadratic_kappa) \
        else f"{result.quadratic_kappa:.4f}"
    reference = {
        CalibrationMethod.HUMAN.value: "human annotators",
        CalibrationMethod.EXPERT_SINGLE_RATER.value: "ONE expert rater (no IRR)",
        CalibrationMethod.SYNTHETIC_PANEL.value:
            "a SYNTHETIC PANEL — this is NOT human kappa",
    }[method]
    out = (
        f"=== Calibration: {result.criterion} ===\n"
        f"  calibration_method:    {method}\n"
        f"  reference rater:       {reference}\n"
        f"  judge:                 {result.judge_model}\n"
        f"  prompt_version:        {result.judge_prompt_version}\n"
        f"  annotator:             {result.annotator}\n"
        f"  n_items:               {result.n_items}\n"
        f"  agreement (q-kappa):   {kappa_str}  "
        f"({gate_pub} required for method {method})\n"
        f"  pearson_correlation:   {result.pearson_correlation:.4f}\n"
        f"  mean_abs_error:        {result.mean_abs_error:.4f}\n"
        f"  n_big_disagreements:   {result.n_disagreements}/{result.n_items} "
        f"(|reference - judge| > 0.20)\n"
    )
    if result.panel is not None:
        adv = result.panel.adversarial
        d = result.panel.dispersion
        out += (
            f"  panel_model:           {result.panel.panel_model} "
            f"(family {model_family(result.panel.panel_model)})\n"
            f"  n_personas:            {result.panel.n_personas} "
            f"(conditioned={result.panel.persona_conditioning})\n"
            f"  panel_scoring:         {result.panel.scoring_method}"
            f" / {result.panel.embedding_model or 'no embedding model declared'}\n"
            f"  panel_dispersion:      mean_std={d.mean_within_item_std:.4f} "
            f"max_std={d.max_within_item_std:.4f} "
            f"degenerate_items={d.n_degenerate_items}/{d.n_items}\n"
            f"  adversarial:           "
            + ("NEVER RUN — record satisfies no gate\n" if adv is None else
               f"{adv.n_detected}/{adv.n_probes} detected "
               f"({adv.detection_rate:.2f}, need {adv.min_detection_rate}) "
               f"passed={adv.passed}\n")
        )
    if failures:
        out += f"  structural_failures:   {failures}\n"
    out += (
        f"  label:                 {result.label}\n"
        f"  verdict:               {verdict}\n"
    )
    return out


def write_calibration_template(*, criterion: str, out_path: Path) -> None:
    """Author-aid: write a starter YAML for a new criterion."""
    template = {
        "criterion": criterion,
        # This YAML format produces `human` records ONLY. Declaring anything
        # else here raises on load; a synthetic panel must be built through
        # calibrate_synthetic_panel() so its persona / dispersion /
        # adversarial-validation evidence is recorded with the number.
        "calibration_method": CalibrationMethod.HUMAN.value,
        "judge_model": "anthropic:claude-sonnet-4-5-20250929",
        "judge_prompt_version": "v1.0",
        "annotator": "TODO",
        "annotated_at": "TODO YYYY-MM-DD",
        "instructions": (
            "Hand-rate each artifact on a 0.0-1.0 scale. Suggested rubric:\n"
            "  1.00 = perfect — no errors a human reviewer would catch\n"
            "  0.80 = strong — minor cosmetic issues only\n"
            "  0.60 = adequate — some clear flaws but usable\n"
            "  0.40 = weak — multiple errors / omissions\n"
            "  0.20 = poor — wrong on most load-bearing claims\n"
            "  0.00 = broken — fabrication / wrong document_type / etc.\n"
            "\n"
            "Rate IN ISOLATION; do NOT look at the LLM-judge score until "
            "after you've finished. Capture WHY in `notes` so a future "
            "reader can audit."
        ),
        "items": [
            {
                "artifact_path": "bench/runs/<tag>/outputs/<doc_id>.json",
                "human_score": 0.0,
                "notes": "TODO",
            },
        ],
    }
    out_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
