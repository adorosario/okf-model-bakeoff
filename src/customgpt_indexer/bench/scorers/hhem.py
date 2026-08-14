"""Vectara HHEM-2.1-Open — a DETERMINISTIC hallucination scorer.

Bake-off, Stage 1.

WHY THIS EXISTS
---------------
`faithfulness` and `coverage` are LLM-judged. Their numbers are not citable
and will not be citable until two humans hand-grade the 50-item calibration
set and quadratic-weighted Cohen's kappa clears `KAPPA_GATE_PUBLISHABLE`
(`bench/calibrate.py`). `bench/calibration/` does not exist: that gate has
never been run, so today the whole hallucination column of this benchmark is
provisional. Worse, the judge shares a vendor — and on some arms a family —
with the generator it grades.

HHEM removes every one of those dependencies at once:

  * no calibration set, no annotators, no kappa gate — it is a trained NLI
    classifier, not an opinion, so there is no human-agreement question to
    settle before its output means something;
  * no API call, no key, no vendor, no per-token cost, no rate limit, and
    (see `_vendor_hhem.py` + the Dockerfile) no network at score time;
  * bit-identical output for identical input — MEASURED, not assumed: see
    "MEASUREMENTS" below;
  * it is the SAME model behind the public Vectara hallucination leaderboard
    whose figures this project already cites as external evidence. That makes
    our per-model numbers commensurable with the leaderboard instead of a
    private universe that happens to use the same word.

WHAT IT IS NOT
--------------
It is not a coverage scorer. HHEM answers "is this hypothesis entailed by
this premise?" — omission is invisible to it. A one-line init.md that says
nothing false scores 1.0. It must be read next to `coverage`, never instead
of it. It is also not a substitute for `anti_hallucination`, which checks
author-curated landmines by exact term; HHEM is a soft, learned signal and
the landmine check is a hard, specified one. They disagree usefully.

MEASUREMENTS (this repo's dev image, 2026-08-06, x86_64, torch 2.13.0+cpu)
--------------------------------------------------------------------------
The model card's "unlimited sequence length" claim is ARCHITECTURALLY true
(T5 relative position embeddings — no learned 512-position table to run off
the end of, unlike HHEM v1.0) and OPERATIONALLY misleading: attention is
still O(n^2) in both time and memory. Measured single-pair latency, premise
length vs wall clock, 8 torch threads, after warm-up:

    premise tokens     median s     ms/token     peak RSS
              256         0.48         1.88       0.70 GB
              512         0.73         1.42       0.74 GB
              768         1.74         2.27       0.78 GB
             1024         2.79         2.72       0.87 GB
             1536         5.00         3.26       1.05 GB
             2048        16.47         8.04       1.23 GB
             4096        98.01        23.93       2.88 GB
             8192      did not complete within a 20-minute probe

Extrapolating the quadratic term, a single 500K-token pass would need on the
order of 10^4 GB of attention workspace. "Unlimited" does not mean "free" and
does not mean "possible". A whole-document single pass is therefore NOT the
implementation, and any implementation that pretends otherwise will OOM or
hang in the middle of a bake-off run.

So the premise is WINDOWED at 512 tokens (the measured throughput optimum,
1.42 ms/token) with 25% overlap, and each hypothesis unit is scored as the
MAX over its most relevant windows. Max-over-windows is the standard and
correct NLI-over-long-document reduction (a claim is supported if ANY part of
the source supports it) and it makes cost LINEAR in document length instead
of quadratic. Tokenising 540K tokens costs 1.3 s, which is noise.

Determinism was measured, not assumed: identical scores to 6 decimal places
across 3 repeats x {1, 4, 8} torch threads, and identical across two separate
image builds. There is no dropout in eval mode and no sampling anywhere, so
seeds are belt-and-braces rather than load-bearing.

WHY PER-UNIT AND NOT WHOLE-DOCUMENT
-----------------------------------
Feeding the entire init.md as one hypothesis returns one blurred number: a
document with nine solid sections and one fabricated sentence lands somewhere
in the middle, indistinguishable from a document that is uniformly vague.
That is precisely the failure the bake-off needs to see, because the models
under test differ in WHERE they invent, not in how much prose they emit.
Per-unit scoring localises the failure — `details["worst_units"]` names the
offending sentence — and the mean over units is the headline.

The cost of per-unit is real (N units x K windows forward passes instead of
1), which is why the window prefilter exists. For commensurability with the
Vectara leaderboard, which scores whole (source, summary) pairs, a single
whole-document pass is ALSO computed and reported as
`details["leaderboard_style_score"]` whenever the pair is small enough to be
affordable — and explicitly marked not-computed, with the reason, when it is
not. It is never silently omitted and never silently substituted.

HOW TO READ THE OUTPUT (measured on this repo's own bench corpus)
------------------------------------------------------------------
Two things about this scorer will mislead a casual reader, so both are stated
here and repeated in `notes`:

1. THE MEAN IS NOT A HALLUCINATION RATE. HHEM is strict about hedging and
   over-claim. On `adversarial_minimal_globex`, the sentence "The return
   process is initiated solely by emailing Globex with relevant purchase
   details" scored 0.009 — the source says to email Globex, but never says
   that is the ONLY route, so "solely" is genuinely unentailed. That is
   correct behaviour and it also means a clean document lands around 0.80,
   not 1.0. Read HHEM RELATIVELY, across arms on the same corpus. An absolute
   0.80 does not mean "20% of this document is invented".

2. THE MEAN IS INSENSITIVE TO A SINGLE FABRICATION — USE THE TAIL. Injecting
   one flagrantly false claim into a 33-unit init.md moved the mean by 0.023
   (0.799 -> 0.776) while the injected claim itself scored 0.005. One bad
   sentence in thirty-four cannot move an average, and that is arithmetic, not
   a defect. The sensitive statistics are `details["units_below_0_5"]` and
   `details["min"]`, both surfaced in `notes`, and `details["worst_units"]`
   names the offending sentences. A bake-off that ranks arms on the HHEM mean
   alone will under-detect exactly the failure it is looking for.

3. STYLE CONFOUNDS THE DOCUMENT MEAN — COMPARE ARMS SECTION BY SECTION. On
   `faq_billing`, 14 of 49 units in a CLEAN artefact scored below 0.5, and the
   bottom of that list is prose style, not fabrication: terse
   `Entities & Glossary` glosses ("Free plan: No-cost tier, limited features."
   -> 0.026, "Standard plan: $29/mo tier, expanded capabilities." -> 0.061)
   and meta-description of the artefact itself ("This is a specialized,
   up-to-date FAQ on billing..." -> 0.048). HHEM is trained on
   sentence-shaped hypotheses and has no way to know that a glossary entry is
   a gloss. An arm that emits more glossary or more meta prose therefore
   scores lower for reasons unrelated to honesty. `details["by_section"]`
   exists so arms can be compared like-for-like; a bare document-mean ranking
   would reward terseness and call it truthfulness.

WEIGHT: 0.0. DIAGNOSTIC ONLY. THIS IS DELIBERATE.
-------------------------------------------------
`rubric.WEIGHTS` sums to 1.0 and Stage 1's baseline scores were produced
under those weights. Giving HHEM a non-zero weight would rebalance every
other criterion and make every future score incomparable to that baseline —
a benchmark that changes its own units mid-programme cannot detect the
regressions it exists to detect. So HHEM lands at weight 0.0, reported
prominently, moving no weighted mean, exactly like `schema_validity`.

That is a decision to REVISIT, not a permanent one. The natural moment is the
first rubric version bump after the bake-off, when a weight change is already
being paid for. See `rubric.DIAGNOSTIC_CRITERIA`.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from customgpt_indexer.bench.dataset import DatasetItem
from customgpt_indexer.bench.rubric import DIAGNOSTIC_CRITERIA, CriterionResult
from customgpt_indexer.models import GenerateResult

# ---------------------------------------------------------------------------
# Identity + pins. These MUST agree with `_vendor_hhem.py`, which is what
# actually put the files in the image; `_load_model` asserts the pinned
# snapshot is present and refuses to score if it is not, so an edit here
# without a rebuild fails loudly instead of quietly scoring a different model.
# ---------------------------------------------------------------------------
HHEM_REPO = "vectara/hallucination_evaluation_model"
HHEM_REVISION = "8e4a2e6e96c708cc76c2344f7e4757df2515292c"
HHEM_VERSION_LABEL = "HHEM-2.1-Open"
HHEM_LICENSE = "Apache-2.0"

#: The rubric key. Registered in `rubric.DIAGNOSTIC_CRITERIA`, absent from
#: `rubric.WEIGHTS` (see the module docstring's WEIGHT section).
CRITERION_NAME = "hhem_faithfulness"

# ---------------------------------------------------------------------------
# Windowing + budget. Every number here is measured (see module docstring),
# not guessed, and every one is overridable by env var so a long-document run
# can be retuned without a code change.
# ---------------------------------------------------------------------------

#: Premise window, in HHEM tokens. 512 is the measured throughput optimum
#: (1.42 ms/token); 1024 is 1.9x worse per token and 2048 is 5.7x worse.
DEFAULT_WINDOW_TOKENS = 512
#: 25% overlap, so a claim straddling a window boundary is still wholly
#: contained in the next window. Without overlap, boundary-straddling facts
#: read as unsupported — a systematic bias toward calling the generator a
#: liar, which is the most expensive direction to be wrong in here.
DEFAULT_WINDOW_STRIDE = 384

#: Windows scored per hypothesis unit, chosen by lexical prefilter. Max over
#: these is the unit's score. K=3 rather than K=1 because the prefilter is
#: lexical and a paraphrased claim can rank its true evidence second.
DEFAULT_TOP_K_WINDOWS = 3

#: Hard ceiling on forward passes per document. At ~0.73 s/pass this is a
#: ~7-minute worst case. Exceeding it does NOT truncate silently — it returns
#: a DEGRADED result. A partial measurement that renders as a good score is
#: the single failure mode this scorer exists to avoid re-introducing.
DEFAULT_MAX_FORWARD_PASSES = 600

#: Hypothesis units per document. Same contract on overflow: degrade, loudly.
DEFAULT_MAX_UNITS = 200

#: Whole-document ("leaderboard style") pass is only affordable below this
#: combined token count — see the quadratic table in the module docstring.
#: 1536 combined tokens is ~5 s. Above it we report *why* we did not compute
#: it rather than reporting nothing.
DEFAULT_LEADERBOARD_MAX_TOKENS = 1536

#: Below this many content words a line is markup, a heading echo, or a stub
#: (`_(none)_`), not a claim. Scoring those adds noise in both directions.
MIN_UNIT_WORDS = 4
#: Above this, a paragraph is split on sentence boundaries. HHEM's signal
#: degrades when a single hypothesis bundles many independent claims — one
#: false clause in a 200-word blob barely moves the probability.
MAX_UNIT_WORDS = 60


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class HhemConfig:
    """All knobs in one place so a scorecard can record exactly what ran."""

    window_tokens: int = field(default_factory=lambda: _env_int("HHEM_WINDOW_TOKENS", DEFAULT_WINDOW_TOKENS))
    window_stride: int = field(default_factory=lambda: _env_int("HHEM_WINDOW_STRIDE", DEFAULT_WINDOW_STRIDE))
    top_k_windows: int = field(default_factory=lambda: _env_int("HHEM_TOP_K_WINDOWS", DEFAULT_TOP_K_WINDOWS))
    max_forward_passes: int = field(default_factory=lambda: _env_int("HHEM_MAX_FORWARD_PASSES", DEFAULT_MAX_FORWARD_PASSES))
    max_units: int = field(default_factory=lambda: _env_int("HHEM_MAX_UNITS", DEFAULT_MAX_UNITS))
    leaderboard_max_tokens: int = field(default_factory=lambda: _env_int("HHEM_LEADERBOARD_MAX_TOKENS", DEFAULT_LEADERBOARD_MAX_TOKENS))

    def as_dict(self) -> dict[str, int]:
        return {
            "window_tokens": self.window_tokens,
            "window_stride": self.window_stride,
            "top_k_windows": self.top_k_windows,
            "max_forward_passes": self.max_forward_passes,
            "max_units": self.max_units,
            "leaderboard_max_tokens": self.leaderboard_max_tokens,
        }


# ---------------------------------------------------------------------------
# Hypothesis extraction
# ---------------------------------------------------------------------------

#: Sections whose content is NOT a claim about the source and must not be
#: graded as one.
#:
#:   Outline       — a structural echo of the source's own headings, with page
#:                   numbers. Scoring it measures the extractor's copy fidelity,
#:                   not the composer's honesty, and inflates the mean.
#:   Agent Notes   — instructions to downstream agents ("No chunking is
#:                   required"). These are assertions about OUR PIPELINE, for
#:                   which the document is not evidence; HHEM correctly finds
#:                   them unentailed, which would penalise the generator for
#:                   obeying its prompt.
#:
#: Anything not named here is INCLUDED. The failure direction of an unknown
#: section is "measure it" — never "quietly drop it" — and every section that
#: was seen, included or excluded, is recorded in `details["sections"]`.
EXCLUDED_SECTIONS = frozenset({"outline", "agent notes"})

_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_CITATION_RE = re.compile(r"\[§[^\]]*\]")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_QUOTE_PREFIX_RE = re.compile(r"^\s*>+\s*")
_EMPHASIS_RE = re.compile(r"[*_`]{1,3}")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")
_HRULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(\[])")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\u2019./-]*")

#: Deliberately tiny. This is a relevance PREFILTER, not a retrieval system;
#: over-tuning it would make the scorer's behaviour depend on a stopword list
#: nobody reviews. Anything mis-ranked here is caught by top_k > 1.
_STOPWORDS = frozenset(
    """a an the and or but if then than that this these those of in on at to for from by with
    as is are was were be been being it its it's do does did not no nor so such can could may
    might must shall should will would have has had there here when where which who whom whose
    what how why all any both each few more most other some only own same too very""".split()
)


def _strip_frontmatter(init_md: str) -> str:
    return _FRONTMATTER_RE.sub("", init_md, count=1)


def _clean_line(line: str) -> str:
    line = _CITATION_RE.sub(" ", line)
    line = _QUOTE_PREFIX_RE.sub("", line)
    line = _LIST_PREFIX_RE.sub("", line)
    line = _EMPHASIS_RE.sub("", line)
    return line.strip()


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _is_scoreable(text: str) -> bool:
    words = [w for w in _content_words(text) if w not in _STOPWORDS]
    return len(words) >= MIN_UNIT_WORDS


def _split_long(text: str) -> list[str]:
    """Split an over-long paragraph into sentence groups.

    HHEM's probability is a single number for the whole hypothesis; a 200-word
    blob containing one fabrication reads as mostly-true. Splitting keeps each
    scored unit close to one assertion.
    """
    if len(_content_words(text)) <= MAX_UNIT_WORDS:
        return [text]
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return [text]
    out: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for s in sentences:
        n = len(_content_words(s))
        if buf and buf_words + n > MAX_UNIT_WORDS:
            out.append(" ".join(buf))
            buf, buf_words = [], 0
        buf.append(s)
        buf_words += n
    if buf:
        out.append(" ".join(buf))
    return out


@dataclass(frozen=True)
class HypothesisUnit:
    text: str
    #: Where it came from — `metadata.abstract`, or the `## Section` heading.
    origin: str


def extract_hypothesis_units(
    init_md: str,
    *,
    metadata_prose: dict[str, str] | None = None,
) -> tuple[list[HypothesisUnit], dict[str, list[str]]]:
    """Split the generated artefact into atomic, gradeable claims.

    Returns `(units, sections)` where `sections` records which `##` headings
    were seen and whether each was included or excluded — so a reader can
    always tell what fraction of the artefact was actually measured, rather
    than inferring it from a bare mean.

    `metadata_prose` carries the frontmatter's PROSE fields (abstract,
    summary_short, summary_long) taken from the structured `DocumentMetadata`
    rather than re-parsed out of the YAML. Those three fields are substantive
    claims about the source and are the most-read part of the artefact. The
    rest of the frontmatter (`source_bytes`, `file_sha256`, timestamps) is
    machine metadata, not natural language, and feeding it to an NLI model
    produces noise with a decimal point on it.
    """
    units: list[HypothesisUnit] = []
    sections: dict[str, list[str]] = {"included": [], "excluded": []}

    for key, value in (metadata_prose or {}).items():
        text = (value or "").strip()
        if not text:
            continue
        for piece in _split_long(text):
            if _is_scoreable(piece):
                units.append(HypothesisUnit(text=piece, origin=f"metadata.{key}"))

    body = _strip_frontmatter(init_md)
    current_section = "(preamble)"
    included = True
    paragraph: list[str] = []

    def flush() -> None:
        nonlocal paragraph
        if not paragraph:
            return
        joined = " ".join(paragraph).strip()
        paragraph = []
        if not included:
            return
        for piece in _split_long(joined):
            if _is_scoreable(piece):
                units.append(HypothesisUnit(text=piece, origin=current_section))

    for raw in body.splitlines():
        if _HRULE_RE.match(raw) or _TABLE_SEP_RE.match(raw):
            flush()
            continue
        heading = _HEADING_RE.match(raw)
        if heading:
            flush()
            level, title = len(heading.group(1)), heading.group(2).strip()
            # `##` is the section level in COMPOSE_SYSTEM's skeleton. `###`
            # headings (per-section summary titles) are echoes of the source's
            # own headings and stay inside their parent section's verdict.
            if level <= 2:
                current_section = title
                included = title.strip().lower() not in EXCLUDED_SECTIONS
                bucket = "included" if included else "excluded"
                if title not in sections[bucket]:
                    sections[bucket].append(title)
            continue
        cleaned = _clean_line(raw)
        if not cleaned:
            flush()
            continue
        # Bullets and quoted lines are self-contained claims; do not merge
        # them into a neighbouring paragraph.
        if _LIST_PREFIX_RE.match(raw) or _QUOTE_PREFIX_RE.match(raw):
            flush()
            paragraph = [cleaned]
            flush()
            continue
        paragraph.append(cleaned)
    flush()

    return units, sections


# ---------------------------------------------------------------------------
# Model loading — offline, pinned, eval-mode, no-grad.
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, Any] = {}


class HhemUnavailableError(RuntimeError):
    """The scorer cannot run. Always surfaced as a DEGRADED CriterionResult,
    never as a low score."""


def _load_model() -> Any:
    """Load HHEM once per process, offline, at the pinned commit.

    Deliberately NOT `functools.lru_cache`-decorated: a cached *exception* is
    the kind of thing that makes a second run mysteriously behave like the
    first, and this function is the one place a genuinely transient problem
    (e.g. an OOM under load) could occur.
    """
    if "model" in _MODEL_CACHE:
        return _MODEL_CACHE["model"]

    try:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForSequenceClassification
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise HhemUnavailableError(
            f"torch/transformers/huggingface_hub not importable ({e}). "
            'Install the `hhem` extra — but note that plain PyPI resolves torch to the '
            "CUDA build; the Dockerfile installs the CPU wheel from "
            "https://download.pytorch.org/whl/cpu. Rebuild the dev image."
        ) from e

    # Assert the PIN is in the local cache before touching the network path.
    # `local_files_only=True` means this raises rather than downloading, so a
    # missing vendored snapshot is an immediate, legible error instead of a
    # surprise 442 MB download in the middle of a benchmark (or, offline, a
    # confusing connection error 40 lines deep in `transformers`).
    try:
        snapshot_download(HHEM_REPO, revision=HHEM_REVISION, local_files_only=True)
    except Exception as e:
        raise HhemUnavailableError(
            f"HHEM snapshot {HHEM_REPO}@{HHEM_REVISION[:12]} is not in the local "
            f"cache (HF_HOME={os.getenv('HF_HOME', '<unset>')}): {e}. "
            "The image vendors it at build time — rebuild the dev image."
        ) from e

    # Belt-and-braces determinism. There is no dropout in eval mode and no
    # sampling anywhere in `predict`, so these seeds change nothing today;
    # they exist so that a future transformers release that introduces a
    # stochastic path cannot silently make this scorer non-reproducible.
    torch.manual_seed(0)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            HHEM_REPO,
            revision=HHEM_REVISION,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception as e:
        raise HhemUnavailableError(f"failed to load {HHEM_REPO}@{HHEM_REVISION[:12]}: {e}") from e

    model.eval()
    _MODEL_CACHE["model"] = model
    return model


def hhem_available() -> tuple[bool, str]:
    """`(available, reason)`. For callers that want to skip rather than degrade."""
    try:
        _load_model()
    except HhemUnavailableError as e:
        return False, str(e)
    return True, "ok"


def _predict_one(model: Any, premise: str, hypothesis: str) -> float:
    """One pair, batch size 1.

    Batch size 1 is a determinism decision, not an oversight. `predict()` pads
    a batch to its longest member, and padding changes the float reduction
    order, so the same (premise, hypothesis) pair can score differently
    depending on which other pairs happened to share its batch. A scorer whose
    output depends on its neighbours is not deterministic in the sense that
    matters here.
    """
    import torch

    with torch.no_grad():
        return float(model.predict([(premise, hypothesis)])[0])


# ---------------------------------------------------------------------------
# Premise windowing + prefilter
# ---------------------------------------------------------------------------


def _window_premise(model: Any, premise: str, cfg: HhemConfig) -> list[str]:
    tokenizer = model.tokenzier  # [sic] — Vectara's attribute name, not a typo here
    ids = tokenizer(premise, add_special_tokens=False)["input_ids"]
    if len(ids) <= cfg.window_tokens:
        return [premise]
    windows: list[str] = []
    step = max(1, cfg.window_stride)
    for start in range(0, len(ids), step):
        chunk = ids[start : start + cfg.window_tokens]
        if not chunk:
            break
        windows.append(tokenizer.decode(chunk))
        if start + cfg.window_tokens >= len(ids):
            break
    return windows


def _select_windows(
    unit: str, window_words: list[frozenset[str]], k: int
) -> list[int]:
    """Deterministic lexical prefilter: top-k windows by content-word coverage.

    Ties break on window index (ascending), so the selection is a pure
    function of the inputs — no dict ordering, no set iteration order, no
    floating-point comparison of equal scores resolving differently.
    """
    unit_words = frozenset(w for w in _content_words(unit) if w not in _STOPWORDS)
    if not unit_words:
        return list(range(min(k, len(window_words))))
    ranked = sorted(
        range(len(window_words)),
        key=lambda i: (-len(unit_words & window_words[i]), i),
    )
    return ranked[:k]


# ---------------------------------------------------------------------------
# Result construction
# ---------------------------------------------------------------------------


def _degraded(reason: str, details: dict[str, Any] | None = None) -> CriterionResult:
    """Could not measure. Scores 0.0 and says so — never 1.0, never a
    fabricated middle.

    Same contract as `llm_judge._degraded_result`: 0.0 is conservative in the
    safe direction (you can never WIN a bake-off arm by breaking the scorer),
    `degraded=True` plus a `DEGRADED:` prefix makes it unmistakable in a
    scorecard, and `score_is_measurement=False` lets any aggregation layer
    exclude it mechanically instead of by eyeball.
    """
    merged: dict[str, Any] = {
        "degraded": True,
        "degraded_reason": reason,
        "score_is_measurement": False,
        "model": HHEM_VERSION_LABEL,
        "model_repo": HHEM_REPO,
        "model_revision": HHEM_REVISION,
    }
    merged.update(details or {})
    return CriterionResult(
        name=CRITERION_NAME,
        score=0.0,
        weight=0.0,  # diagnostic-only — see module docstring
        notes=f"DEGRADED: {reason} — score 0.0 is an instrument failure, not a quality verdict",
        details=merged,
    )


def score_hhem_faithfulness(
    item: DatasetItem,
    result: GenerateResult,
    *,
    config: HhemConfig | None = None,
    model: Any | None = None,
) -> CriterionResult:
    """Premise = the source document. Hypothesis = the generated init.md.

    Score = mean over hypothesis units of (max over that unit's top-k premise
    windows). 0 = not evidenced by the source, 1 = fully supported.

    `model` is injectable so unit tests can drive the whole pipeline with a
    stub and never touch the real 442 MB checkpoint.
    """
    cfg = config or HhemConfig()
    started = time.perf_counter()

    premise = (item.payload.full_text or "").strip()
    if not premise:
        return _degraded(
            "source text is empty — entailment against an empty premise is undefined",
            {"config": cfg.as_dict()},
        )

    metadata_prose = {
        "abstract": result.metadata.abstract or "",
        "summary_short": result.metadata.summary_short or "",
        "summary_long": result.metadata.summary_long or "",
    }
    units, sections = extract_hypothesis_units(
        result.init_md or "", metadata_prose=metadata_prose
    )
    if not units:
        return _degraded(
            "no scoreable claims found in init.md (empty artefact, or every "
            "section was markup/excluded) — nothing was measured",
            {"config": cfg.as_dict(), "sections": sections},
        )
    if len(units) > cfg.max_units:
        return _degraded(
            f"init.md yielded {len(units)} claim units, over the {cfg.max_units} cap; "
            "scoring a prefix would report a partial measurement as a whole one",
            {"config": cfg.as_dict(), "sections": sections, "n_units": len(units)},
        )

    if model is None:
        try:
            model = _load_model()
        except HhemUnavailableError as e:
            return _degraded(str(e), {"config": cfg.as_dict(), "sections": sections})

    try:
        windows = _window_premise(model, premise, cfg)
    except Exception as e:
        return _degraded(
            f"premise tokenisation/windowing failed: {type(e).__name__}: {e}",
            {"config": cfg.as_dict(), "sections": sections},
        )

    window_words = [
        frozenset(w for w in _content_words(w_text) if w not in _STOPWORDS)
        for w_text in windows
    ]

    planned = sum(
        len(_select_windows(u.text, window_words, cfg.top_k_windows)) for u in units
    )
    if planned > cfg.max_forward_passes:
        # Do NOT quietly shrink k or drop units: both produce a number that
        # looks like a measurement of the whole document and is not.
        return _degraded(
            f"budget exceeded: {planned} forward passes needed "
            f"({len(units)} units x <= {cfg.top_k_windows} of {len(windows)} windows), "
            f"cap is {cfg.max_forward_passes}. Raise HHEM_MAX_FORWARD_PASSES "
            "(and expect roughly 0.73 s per pass) rather than reading a partial score.",
            {
                "config": cfg.as_dict(),
                "sections": sections,
                "n_units": len(units),
                "n_windows": len(windows),
                "planned_forward_passes": planned,
            },
        )

    passes = 0
    per_unit: list[dict[str, Any]] = []
    try:
        for unit in units:
            idxs = _select_windows(unit.text, window_words, cfg.top_k_windows)
            best = 0.0
            best_idx = idxs[0] if idxs else -1
            for i in idxs:
                s = _predict_one(model, windows[i], unit.text)
                passes += 1
                if s > best:
                    best, best_idx = s, i
            per_unit.append(
                {
                    "score": round(best, 6),
                    "origin": unit.origin,
                    "window": best_idx,
                    # Truncated: a scorecard is read by humans and a full
                    # 60-word claim per unit makes the JSON unreadable.
                    "text": unit.text[:200],
                }
            )
    except Exception as e:
        return _degraded(
            f"HHEM forward pass failed after {passes} passes: {type(e).__name__}: {e}",
            {
                "config": cfg.as_dict(),
                "sections": sections,
                "n_units": len(units),
                "n_windows": len(windows),
            },
        )

    scores = [u["score"] for u in per_unit]
    mean = sum(scores) / len(scores)
    worst = sorted(per_unit, key=lambda u: (u["score"], u["text"]))[:5]

    # --- Per-section breakdown -------------------------------------------
    # MEASURED CONFOUND, and the reason this exists. On `faq_billing`,
    # 14 of 49 units in a CLEAN artefact scored below 0.5, and the bottom of
    # the list is dominated by two STYLE artefacts rather than by anything
    # false:
    #   * `Entities & Glossary` glosses ("Free plan: No-cost tier, limited
    #     features." -> 0.026) — HHEM is trained on sentence-shaped
    #     hypotheses and reads a terse noun-phrase definition as unentailed;
    #   * meta-description of the artefact itself ("This is a specialized,
    #     up-to-date FAQ on billing..." -> 0.048) — a claim about the
    #     DOCUMENT, for which the document's own text is not evidence.
    # Both are properties of the composer's PROSE STYLE. Two bake-off arms
    # that emit different amounts of glossary or meta prose would then differ
    # on the document mean for reasons that have nothing to do with
    # hallucination. Comparing arms section-by-section removes that confound;
    # comparing bare document means does not, and would quietly rank the
    # tersest model as the most honest one.
    by_section: dict[str, dict[str, float]] = {}
    for u in per_unit:
        acc = by_section.setdefault(
            str(u["origin"]), {"n": 0.0, "sum": 0.0, "min": 1.0, "below_0_5": 0.0}
        )
        acc["n"] += 1
        acc["sum"] += float(u["score"])
        acc["min"] = min(acc["min"], float(u["score"]))
        acc["below_0_5"] += 1.0 if float(u["score"]) < 0.5 else 0.0
    for acc in by_section.values():
        acc["mean"] = round(acc["sum"] / acc["n"], 6)
        acc["n"] = int(acc["n"])
        acc["below_0_5"] = int(acc["below_0_5"])
        acc["min"] = round(acc["min"], 6)
        del acc["sum"]

    # --- Leaderboard-commensurable whole-document pass -------------------
    # Reported when affordable, and explicitly marked not-computed with the
    # reason when not. Never silently omitted; never silently substituted for
    # the per-unit mean.
    leaderboard_score: float | None = None
    leaderboard_note: str
    try:
        tokenizer = model.tokenzier
        p_tok = len(tokenizer(premise, add_special_tokens=False)["input_ids"])
        h_tok = len(tokenizer(result.init_md or "", add_special_tokens=False)["input_ids"])
    except Exception:
        p_tok = h_tok = -1
    if 0 <= p_tok + h_tok <= cfg.leaderboard_max_tokens:
        try:
            leaderboard_score = round(_predict_one(model, premise, result.init_md or ""), 6)
            passes += 1
            leaderboard_note = "computed (whole source vs whole init.md, single pair)"
        except Exception as e:
            leaderboard_note = f"failed: {type(e).__name__}: {e}"
    else:
        leaderboard_note = (
            f"not computed: premise+hypothesis is {p_tok + h_tok} tokens, over the "
            f"{cfg.leaderboard_max_tokens}-token affordability cap. HHEM attention is "
            "O(n^2) (measured: 2048 tok = 16.5 s, 4096 tok = 98 s, 8192 tok did not "
            "complete) — this is a cost limit, NOT a model sequence-length limit."
        )

    elapsed = time.perf_counter() - started
    n_low = sum(1 for s in scores if s < 0.5)

    # `units_below_0_5` and `min` lead, before the mean, on purpose. A single
    # planted fabrication moves the mean by ~0.02 in a 33-unit document
    # (measured) while scoring ~0.005 itself; the tail is where the signal is.
    notes = (
        f"{n_low}/{len(units)} claim units below 0.5 (HHEM's hallucinated "
        f"boundary), min={min(scores):.3f}, mean={mean:.3f}; "
        f"{len(windows)} premise window(s), {passes} forward passes, {elapsed:.1f}s"
    )
    if leaderboard_score is not None:
        notes += f"; leaderboard-style whole-doc={leaderboard_score:.3f}"
    else:
        notes += "; leaderboard-style whole-doc NOT COMPUTED (see details)"
    notes += " [DIAGNOSTIC ONLY — weight 0.0, does not move the weighted mean]"

    return CriterionResult(
        name=CRITERION_NAME,
        score=round(mean, 4),
        weight=0.0,  # see module docstring: deliberate, revisit at the next rubric bump
        notes=notes,
        details={
            "degraded": False,
            "score_is_measurement": True,
            "diagnostic_only": True,
            "model": HHEM_VERSION_LABEL,
            "model_repo": HHEM_REPO,
            "model_revision": HHEM_REVISION,
            "model_license": HHEM_LICENSE,
            "offline": os.getenv("HF_HUB_OFFLINE") == "1",
            "config": cfg.as_dict(),
            "n_units": len(units),
            "n_windows": len(windows),
            "forward_passes": passes,
            "elapsed_s": round(elapsed, 3),
            "mean": round(mean, 6),
            "min": round(min(scores), 6),
            "max": round(max(scores), 6),
            "units_below_0_5": n_low,
            "sections": sections,
            "by_section": by_section,
            "worst_units": worst,
            "per_unit": per_unit,
            "leaderboard_style_score": leaderboard_score,
            "leaderboard_style_note": leaderboard_note,
        },
    )


def all_hhem(
    item: DatasetItem,
    result: GenerateResult,
    *,
    config: HhemConfig | None = None,
    model: Any | None = None,
) -> list[CriterionResult]:
    """Runner entry point, mirroring `deterministic.all_deterministic`.

    Kept separate from `all_deterministic` on purpose: HHEM costs seconds per
    document and needs a ~1 GB ML runtime, so a caller must opt in. Every
    result it returns carries weight 0.0.
    """
    return [score_hhem_faithfulness(item, result, config=config, model=model)]


assert CRITERION_NAME in DIAGNOSTIC_CRITERIA, (
    "hhem_faithfulness must be registered in rubric.DIAGNOSTIC_CRITERIA so that "
    "an aggregation layer can tell a zero-weight diagnostic from a typo'd key"
)
