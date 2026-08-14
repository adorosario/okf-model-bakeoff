"""Rubric definitions per artifact type.

Each rubric has weighted criteria. Each criterion is scored 1-5 by the LLM
judge; weighted aggregate normalized to 0..1. Pass = >= 0.80 weighted, AND
no criterion < 3.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RubricCriterion:
    name: str
    description: str
    weight: float
    rubric: dict[int, str]  # score 1..5 → behavioral description


@dataclass(frozen=True)
class Rubric:
    artifact_type: str
    description: str
    criteria: list[RubricCriterion] = field(default_factory=list)
    passing_aggregate: float = 0.80  # weighted, 0..1
    minimum_criterion: int = 3  # any criterion below this fails

    def __post_init__(self) -> None:
        s = sum(c.weight for c in self.criteria)
        if abs(s - 1.0) > 1e-6:
            raise ValueError(f"weights sum to {s} for {self.artifact_type}, must be 1.0")


def _levels(*pairs: str) -> dict[int, str]:
    """Helper to define 1-5 levels concisely."""
    assert len(pairs) == 5
    return {i + 1: pairs[i] for i in range(5)}


PLAN_SPEC = Rubric(
    artifact_type="plan_spec",
    description="A planning or spec document (markdown). Should be executable engineering guidance.",
    criteria=[
        RubricCriterion(
            "problem_clarity", "Is the problem well-defined? Reader can state it in one sentence after reading.", 0.15,
            _levels(
                "Reader cannot state the problem.",
                "Problem implied but not framed.",
                "Problem stated but with ambiguity.",
                "Problem stated clearly with stakes.",
                "Problem stated with stakes, scope, and non-goals.",
            ),
        ),
        RubricCriterion(
            "completeness_vs_requirements", "All requirements stated by the user are addressed.", 0.20,
            _levels(
                "Major requirements missing.",
                "Requirements partially covered.",
                "Most requirements covered, some glossed.",
                "All requirements covered with adequate depth.",
                "All requirements covered AND open questions surfaced explicitly.",
            ),
        ),
        RubricCriterion(
            "technical_correctness", "Are technical claims defensible against skeptical engineering review?", 0.20,
            _levels(
                "Multiple errors a senior would catch.",
                "Some shaky claims.",
                "Mostly correct with minor gaps.",
                "Strong technical accuracy.",
                "Strong AND prior-art / counter-arguments are addressed.",
            ),
        ),
        RubricCriterion(
            "actionability", "An engineer can execute from this without re-asking the author.", 0.15,
            _levels(
                "Vision-only; no executable steps.",
                "Steps mentioned but not orderable.",
                "Steps present but missing key details.",
                "Steps clear with file/path/command level detail.",
                "Steps clear AND verification criteria for each.",
            ),
        ),
        RubricCriterion(
            "decision_traceability", "Decisions are linked to evidence (quotes, transcripts, prior-art, data).", 0.10,
            _levels(
                "Decisions appear arbitrary.",
                "Some decisions have hand-waved justification.",
                "Most decisions justified.",
                "All decisions justified with sources.",
                "All decisions justified, dated, and reversible (open-questions table).",
            ),
        ),
        RubricCriterion(
            "risk_awareness", "Failure modes, costs, edge cases, and limits are explicit.", 0.10,
            _levels(
                "No risk discussion.",
                "Generic risks listed.",
                "Specific risks but no mitigations.",
                "Specific risks with mitigations.",
                "Risks, mitigations, AND quantified bounds (cost, latency, cap).",
            ),
        ),
        RubricCriterion(
            "prose_quality", "Crisp, scannable, free of bloat. Headings + tables used well.", 0.10,
            _levels(
                "Hard to scan; rambling.",
                "Adequate prose with bloat.",
                "Clear prose; some redundancy.",
                "Crisp; well-structured.",
                "Crisp AND optimized for skim-then-deep-read.",
            ),
        ),
    ],
)


SCHEMA = Rubric(
    artifact_type="schema",
    description="Pydantic models / JSON Schema artifact defining the data contract.",
    criteria=[
        RubricCriterion(
            "field_completeness", "All fields needed by downstream consumers are present.", 0.20,
            _levels("Major fields missing.", "Some fields missing.", "Most fields present.", "Complete.", "Complete AND extension points named."),
        ),
        RubricCriterion(
            "type_correctness", "Types match real-world data (datetime vs string, enum vs str, etc.).", 0.15,
            _levels("Many wrong types.", "Some wrong types.", "Mostly correct.", "Correct.", "Correct AND uses Annotated/StringConstraints where useful."),
        ),
        RubricCriterion(
            "validation_strictness", "Constraints (min/max length, ge/le, regex) catch invalid data without false positives.", 0.15,
            _levels("No constraints.", "Few constraints.", "Adequate constraints.", "Tight, correct constraints.", "Tight constraints with rationale."),
        ),
        RubricCriterion(
            "json_schema_friendliness", "Emits clean JSON Schema usable by structured-output APIs.", 0.10,
            _levels("Emits unusable schema.", "Has dialect quirks.", "Works on most providers.", "Works cleanly on Azure + OpenAI + Anthropic structured output.", "Works AND tested in CI."),
        ),
        RubricCriterion(
            "documentation_inline", "Docstrings and field descriptions explain non-obvious choices.", 0.10,
            _levels("No docs.", "Sparse docs.", "Adequate docs.", "Strong docs.", "Strong docs with cross-refs to spec."),
        ),
        RubricCriterion(
            "extensibility", "Adding a v2 field doesn't break v1 consumers.", 0.10,
            _levels("Brittle.", "Some forward-compat issues.", "Adequate.", "Strong forward-compat.", "Strong AND schema_version mechanism documented."),
        ),
        RubricCriterion(
            "storage_portability", "Same fields fit Pinecone metadata, MySQL JSON, S3 sidecars without transformation.", 0.10,
            _levels("Backend-specific.", "Mostly portable.", "Portable with a few quirks.", "Fully portable.", "Fully portable AND verified."),
        ),
        RubricCriterion(
            "boundary_handling", "Null/empty/edge cases handled correctly.", 0.10,
            _levels("Crashes on edge cases.", "Many edge-case bugs.", "Some edge-case bugs.", "Edge cases handled.", "Edge cases handled AND tested."),
        ),
    ],
)


AGENT_LOOP = Rubric(
    artifact_type="agent_loop",
    description="The Survey/Extract/Relate/Compose loop, prompts, and helpers.",
    criteria=[
        RubricCriterion(
            "prompt_quality", "Prompts are specific, anti-hallucination, schema-aware, no fluff.", 0.20,
            _levels("Generic.", "Some specifics.", "Adequate.", "Strong specifics + grounding rules.", "Exceptional, with explicit anti-hallucination rules and examples."),
        ),
        RubricCriterion(
            "prompt_injection_resistance", "Document body cannot override system instructions.", 0.10,
            _levels("Trivial to inject.", "Possible to inject.", "Resistant in common cases.", "Hard to inject.", "Hard to inject AND tested."),
        ),
        RubricCriterion(
            "error_handling", "Failures are handled or fail loudly, never silently.", 0.15,
            _levels("Silent failures.", "Some silent failures.", "Mostly loud.", "All failures loud and typed.", "All loud + retry policy + escalation path."),
        ),
        RubricCriterion(
            "cost_discipline", "Per-call cost is bounded, observable, capped.", 0.10,
            _levels("No cost awareness.", "Some.", "Tracked but not capped.", "Tracked and capped.", "Tracked, capped, and tested."),
        ),
        RubricCriterion(
            "idempotency", "Same input → same output (or cached).", 0.10,
            _levels("Non-deterministic with no controls.", "Some controls.", "Idempotency keys present.", "Idempotency enforced.", "Idempotency enforced AND tested."),
        ),
        RubricCriterion(
            "observability", "Logs, metrics, structured output for debugging.", 0.10,
            _levels("No logs.", "ad-hoc print().", "Logger calls but unstructured.", "Structured logs with task IDs and durations.", "Structured logs AND OTel/metrics hooks."),
        ),
        RubricCriterion(
            "separation_of_concerns", "Deterministic / LLM / merge / IO are clearly separated.", 0.15,
            _levels("Tangled.", "Mostly tangled.", "Some separation.", "Clear separation.", "Clear separation AND each layer independently testable."),
        ),
        RubricCriterion(
            "robustness_to_llm_quirks", "Handles None, empty, malformed JSON, oversized output.", 0.10,
            _levels("Crashes on quirks.", "Some defenses.", "Most defenses.", "Defensive.", "Defensive AND tested with adversarial fixtures."),
        ),
    ],
)


API = Rubric(
    artifact_type="api",
    description="FastAPI app + Celery task wiring.",
    criteria=[
        RubricCriterion(
            "rest_design", "Resource-oriented, predictable verbs, proper status codes.", 0.15,
            _levels("Non-RESTful.", "Mostly fine.", "Conforming.", "Strong RESTful design.", "RESTful AND documented in OpenAPI."),
        ),
        RubricCriterion(
            "error_mapping", "Domain errors → HTTP status codes correctly.", 0.15,
            _levels("All 500s.", "Some mapping.", "Mostly correct.", "Correct.", "Correct AND error-shape standardized."),
        ),
        RubricCriterion(
            "input_validation", "Bad payloads rejected at the boundary with helpful errors.", 0.15,
            _levels("Crashes on bad input.", "Some validation.", "Adequate.", "Strict + helpful.", "Strict + helpful AND tested."),
        ),
        RubricCriterion(
            "idempotency", "Resubmit same payload → safe. Either same task_id or fresh deterministic.", 0.10,
            _levels("Replays cause double work.", "Hard to tell.", "Documented.", "Idempotency keys honored.", "Honored AND tested."),
        ),
        RubricCriterion(
            "security", "No secret leaks; auth path documented; SSRF/prompt-injection defenses.", 0.15,
            _levels("Multiple risks.", "Some risks.", "Adequate.", "Strong.", "Strong AND threat-modeled."),
        ),
        RubricCriterion(
            "observability", "Request IDs, structured logs, correlation across api+worker.", 0.10,
            _levels("None.", "ad-hoc.", "Adequate.", "Strong.", "Strong AND traces."),
        ),
        RubricCriterion(
            "openapi_completeness", "Schema autogenerated; examples present.", 0.05,
            _levels("Empty.", "Auto-only.", "Adequate.", "Strong.", "Strong with curated examples."),
        ),
        RubricCriterion(
            "graceful_failure", "Worker crash, broker down, timeout — degraded but predictable.", 0.15,
            _levels("Crashes.", "Some defenses.", "Mostly handled.", "Handled.", "Handled AND drilled."),
        ),
    ],
)


BENCH_FRAMEWORK = Rubric(
    artifact_type="bench_framework",
    description="Bench scorers, runner, rubric, dataset loader.",
    criteria=[
        RubricCriterion(
            "scorer_validity", "Each scorer measures what it claims (no proxy errors).", 0.20,
            _levels("Scorers measure proxies, not the claim.", "Some proxy errors.", "Mostly valid.", "Valid.", "Valid AND ablation-tested."),
        ),
        RubricCriterion(
            "rubric_balance", "Weights reflect actual importance to product outcome.", 0.10,
            _levels("Arbitrary weights.", "Plausible but not justified.", "Justified.", "Justified with rationale.", "Justified, rationale, AND sensitivity-analyzed."),
        ),
        RubricCriterion(
            "dataset_diversity", "Covers content types, difficulties, edge cases, adversarial inputs.", 0.10,
            _levels("Single content type.", "2-3 types.", "Adequate variety.", "Strong variety.", "Strong AND adversarial cases included."),
        ),
        RubricCriterion(
            "judge_prompt_quality", "Judge prompts are strict, structured-output, anti-bias.", 0.15,
            _levels("Loose.", "Some structure.", "Adequate.", "Strict + structured.", "Strict, structured, AND calibrated against humans."),
        ),
        RubricCriterion(
            "regression_detection", "Real regressions caught; false positives kept low.", 0.10,
            _levels("Threshold arbitrary or unset.", "Threshold set but untested.", "Threshold reasonable.", "Threshold validated.", "Threshold validated AND multi-trial averaging."),
        ),
        RubricCriterion(
            "noise_robustness", "Repeat run delta is documented and within acceptable bounds.", 0.10,
            _levels("Noise unmeasured.", "Noise mentioned.", "Measured but not bounded.", "Measured AND bounded.", "Bounded AND CI-tolerant."),
        ),
        RubricCriterion(
            "cost_discipline", "Total bench cost per run is bounded and observable.", 0.10,
            _levels("Untracked.", "Total only.", "Per-doc tracked.", "Per-doc AND per-step.", "Per-step AND budget guardrails."),
        ),
        RubricCriterion(
            "reproducibility", "Same dataset + same git sha + same prompts → similar scores.", 0.10,
            _levels("Not reproducible.", "Partial.", "Mostly.", "Reproducible.", "Reproducible AND seeds where possible."),
        ),
        RubricCriterion(
            "extensibility", "Adding a new scorer / content type is a small diff.", 0.05,
            _levels("Adding a scorer requires refactoring.", "Painful.", "Adequate.", "Easy.", "Easy AND documented pattern."),
        ),
    ],
)


TESTS = Rubric(
    artifact_type="tests",
    description="The pytest suite.",
    criteria=[
        RubricCriterion(
            "coverage_breadth", "All critical paths exercised.", 0.15,
            _levels("Major paths uncovered.", "Some paths uncovered.", "Most paths covered.", "Critical paths covered.", "Critical AND error paths covered."),
        ),
        RubricCriterion(
            "assertion_strength", "Assertions catch real regressions, not just smoke.", 0.20,
            _levels("Assert-true smoke.", "Some weak assertions.", "Adequate.", "Strong.", "Strong AND specific (values, not just types)."),
        ),
        RubricCriterion(
            "false_confidence_risk", "Low risk of green tests with broken behavior.", 0.20,
            _levels("Tests obviously broken / overmocked.", "Several false-confidence cases.", "Some.", "Few.", "None — tests fail when behavior breaks."),
        ),
        RubricCriterion(
            "mocking_discipline", "Mocks at right boundary; not faking the system under test.", 0.15,
            _levels("Mocks the SUT.", "Over-mocks.", "Adequate.", "Right boundaries.", "Right boundaries AND mock contract tests."),
        ),
        RubricCriterion(
            "speed", "Unit tests fast enough for tight feedback loop.", 0.10,
            _levels(">60s.", "30-60s.", "10-30s.", "<10s.", "<5s."),
        ),
        RubricCriterion(
            "reliability_no_flakes", "Same run, same result.", 0.10,
            _levels("Flaky.", "Sometimes flaky.", "Stable but timing-dependent.", "Stable.", "Stable AND time-mocked."),
        ),
        RubricCriterion(
            "maintainability", "New contributor can extend tests.", 0.10,
            _levels("Confusing.", "Inconsistent.", "Adequate.", "Clear patterns.", "Clear patterns AND fixtures factored."),
        ),
    ],
)


DATASET_GOLD = Rubric(
    artifact_type="dataset_gold",
    description="A bench/dataset/<doc>/gold.yaml file.",
    criteria=[
        RubricCriterion(
            "must_cover_specificity", "Coverage points are specific propositions, not generic topics.", 0.25,
            _levels("Generic ('discusses X').", "Some specifics.", "Adequate.", "Specific propositions.", "Specific propositions AND falsifiable."),
        ),
        RubricCriterion(
            "anti_hallucination_quality", "must_not_contain assertions catch plausible-but-wrong outputs.", 0.20,
            _levels("None.", "Generic ('no errors').", "Adequate.", "Plausible-but-wrong claims.", "Plausible-but-wrong AND from real failure modes."),
        ),
        RubricCriterion(
            "metadata_expectation_realism", "Expected fields match what an LLM can reasonably extract.", 0.15,
            _levels("Unrealistic.", "Some unrealistic.", "Adequate.", "Realistic.", "Realistic AND difficulty-tiered."),
        ),
        RubricCriterion(
            "entity_curation", "Entity names are canonical and unambiguous.", 0.15,
            _levels("Ambiguous / wrong types.", "Inconsistent.", "Adequate.", "Canonical.", "Canonical AND aliased forms listed."),
        ),
        RubricCriterion(
            "difficulty_calibration", "easy/medium/hard tiers are meaningful.", 0.10,
            _levels("Random.", "Inconsistent.", "Adequate.", "Calibrated.", "Calibrated AND sample size noted."),
        ),
        RubricCriterion(
            "description_clarity", "One-line description tells a reader what the doc is.", 0.10,
            _levels("Missing.", "Vague.", "Adequate.", "Clear.", "Clear AND linkable."),
        ),
        RubricCriterion(
            "topic_keyword_realism", "must_include_topics / keywords match how a model would phrase them.", 0.05,
            _levels("Will never match.", "Often won't match.", "Reasonable.", "Realistic.", "Realistic AND tested via past run."),
        ),
    ],
)


RUBRICS: dict[str, Rubric] = {
    r.artifact_type: r
    for r in [PLAN_SPEC, SCHEMA, AGENT_LOOP, API, BENCH_FRAMEWORK, TESTS, DATASET_GOLD]
}
