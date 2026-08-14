"""Pydantic models mirroring schemas/init_v1.json — see plan §1."""
from __future__ import annotations

import os
from datetime import date, datetime
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

# ---------- Enums ----------


class SourceType(str, Enum):
    pdf = "pdf"
    docx = "docx"
    pptx = "pptx"
    xlsx = "xlsx"
    txt = "txt"
    md = "md"
    html = "html"
    webpage = "webpage"
    sitemap_entry = "sitemap_entry"
    audio_transcript = "audio_transcript"
    video_transcript = "video_transcript"
    image_ocr = "image_ocr"
    email = "email"
    structured_data = "structured_data"
    unknown = "unknown"


class FreshnessHorizon(str, Enum):
    evergreen = "evergreen"
    time_sensitive = "time_sensitive"
    dated = "dated"


class DocumentType(str, Enum):
    contract = "contract"
    policy = "policy"
    report = "report"
    blog_post = "blog_post"
    support_ticket = "support_ticket"
    manual = "manual"
    faq = "faq"
    email_thread = "email_thread"
    meeting_notes = "meeting_notes"
    code = "code"
    paper = "paper"
    news_article = "news_article"
    landing_page = "landing_page"
    legal_filing = "legal_filing"
    transcript = "transcript"
    dataset = "dataset"
    slide_deck = "slide_deck"
    other = "other"


class Domain(str, Enum):
    finance = "finance"
    legal = "legal"
    healthcare = "healthcare"
    engineering = "engineering"
    marketing = "marketing"
    hr = "hr"
    operations = "operations"
    research = "research"
    customer_support = "customer_support"
    general = "general"


class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"
    mixed = "mixed"


class Audience(str, Enum):
    internal = "internal"
    customer = "customer"
    developer = "developer"
    executive = "executive"
    legal = "legal"
    general_public = "general_public"


class Intent(str, Enum):
    inform = "inform"
    instruct = "instruct"
    decide = "decide"
    persuade = "persuade"
    record = "record"
    sell = "sell"


class QualityTier(str, Enum):
    canonical = "canonical"
    high = "high"
    medium = "medium"
    low = "low"
    noise = "noise"


class AccessLevel(str, Enum):
    public = "public"
    internal = "internal"
    restricted = "restricted"
    confidential = "confidential"


class Status(str, Enum):
    active = "active"
    archived = "archived"
    superseded = "superseded"
    failed = "failed"
    human_edited = "human-edited"


class ReasoningComplexity(str, Enum):
    simple = "simple"
    moderate = "moderate"
    complex = "complex"


class EntityType(str, Enum):
    person = "person"
    org = "org"
    product = "product"
    location = "location"
    event = "event"
    law = "law"
    metric = "metric"
    date = "date"
    # Bake-off fix: an escape hatch so an unrecognised type DEGRADES instead of
    # killing the document. Both arXiv fixtures crashed the a0 arm with
    # `entities[N].type='dataset'` — a correct extraction the enum had no room
    # for. Without this, an arm that extracts entities MORE thoroughly errors
    # MORE often, and error rows are excluded from the mean: a better extractor
    # scores better by being worse. `other` is deliberately honest — we do not
    # silently relabel a dataset as a `product`. The bench scorer matches
    # entities by NAME only (`_entity_match`), never by type, so this cannot
    # move any score; it only stops the crash.
    other = "other"


# ---------- Sub-models ----------


def _date_from_datetimeish(v: object) -> object:
    """Coerce a datetime (or a datetime-shaped string) to its calendar date.

    CN-SWEEP FIX (defect b). `a12-qwen332b` lost the whole of
    `support_ticket_002_bulk_import_stuck` to pydantic's
    `date_from_datetime_inexact`: the model emitted
    `'2026-04-27T18:44:15Z'` for `publication_date`, which is declared
    `date | None`. Pydantic accepts a datetime string for a `date` field ONLY
    when the time part is exactly midnight; any real timestamp is "inexact"
    and raises, killing the document. An RFC3339 datetime is a defensible
    rendering of a date — the model was not wrong, our contract was too
    narrow. Same class of fix, and the same precedent, as
    `OutlineItem._coerce_span` above: coerce LLM drift rather than crash a
    16-document run on it.

    THREE RULES, because a coercer is exactly where fabrication creeps in:

    1. COERCE, DO NOT FABRICATE. Anything this function cannot parse is
       returned UNTOUCHED so pydantic raises its own error. `''`, `'unknown'`,
       `'sometime in 2026'` still fail. A null invented from an unparseable
       string would be this repo's cardinal sin — a missing thing rendered as
       a good value.

    2. DO NOT SHIFT THE DAY. `.date()` is taken from the timestamp AS WRITTEN,
       never after converting to UTC. `2026-04-27T23:30:00-05:00` is the 27th
       to whoever wrote it; normalising to UTC first would silently publish it
       on the 28th. Dropping a time-of-day is lossless-enough for a
       publication DATE; moving the date is not lossless at all.

    3. A BARE `date` PASSES THROUGH UNCHANGED. `datetime` subclasses `date`,
       so the isinstance order below matters and is deliberate.
    """
    if v is None:
        return None
    if isinstance(v, datetime):          # MUST precede the `date` check
        return v.date()                  # as-written wall clock; no UTC shift
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        s = v.strip()
        # Python's fromisoformat accepts 'Z' from 3.11; normalise anyway so the
        # behaviour does not depend on the interpreter's minor version.
        iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
        try:
            return datetime.fromisoformat(iso).date()
        except ValueError:
            return v                     # unparseable -> pydantic still fails
    return v                             # ints, lists, dicts -> pydantic's error


class ContentDateRange(BaseModel):
    start: date
    end: date

    # Same defect, same costume: `start`/`end` are `date` fields fed by the
    # same extract call that emitted the RFC3339 `publication_date`. Fixing
    # only the field that happened to crash first would leave the identical
    # crash armed two lines away.
    @field_validator("start", "end", mode="before")
    @classmethod
    def _coerce_date(cls, v: object) -> object:
        return _date_from_datetimeish(v)


class OutlineItem(BaseModel):
    level: int = Field(ge=1, le=6)
    heading: str
    anchor: str | None = None
    span: list[int] | None = None  # [start, end] char offsets

    @field_validator("span", mode="before")
    @classmethod
    def _coerce_span(cls, v: object) -> object:
        """Auto-coerce LLM drift: if the model returns a 3-item span (e.g.
        [start, end, length]) keep the first two; if 1-item, accept as-is
        and let pad-to-2 happen below; if empty/None, leave as None.

        Rationale: extract calls are stochastic; a hard ValidationError on
        a 3-item drift fails the whole metadata. Better to coerce than to
        crash the pipeline. Critic flagged this as item #10."""
        if v is None:
            return None
        if not isinstance(v, list):
            return v  # Pydantic will raise the proper type error
        if len(v) >= 2:
            return v[:2]
        # 0- or 1-item span is meaningless; treat as missing.
        return None



class Entity(BaseModel):
    type: EntityType
    name: str
    canonical_id: str | None = None
    mentions: int = Field(ge=1, default=1)
    # Council acid-test (Output Pass 5): the prose
    # `## Entities & Glossary` section gave each entity a one-line
    # description that the agent had to grep for. Folding that one-liner
    # into the Entity record makes it queryable and removes one duplicate
    # body section. Optional — older payloads still validate.
    description: Annotated[str, StringConstraints(max_length=200)] | None = (
        Field(
            default=None,
            description=(
                "One-line description of the entity in the context of THIS "
                "document. Example: 'Daya Guo — Core contributor; led "
                "outcome-based RL emergence work.' Empty for entities the "
                "doc only mentions in passing."
            ),
        )
    )


class RelatedDoc(BaseModel):
    id: str
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class EntityLink(BaseModel):
    entity_canonical_id: str
    role: str
    location: str | None = None  # e.g. "§ 2.1"


class ClaimType(str, Enum):
    """What kind of statement this is, for downstream filtering."""
    fact = "fact"                     # objectively-verifiable statement
    benchmark = "benchmark"           # numeric eval / metric / score
    opinion = "opinion"               # author's view / interpretation
    forward_looking = "forward_looking"  # prediction / guidance / outlook
    definition = "definition"         # "X is defined as Y"


class Claim(BaseModel):
    """One typed fact extracted from the document.

    Replaces the prose ``## Numbers, Dates & Facts`` section. The whole point
    of this field is that a downstream agent can SQL-filter facts across
    10K-doc KBs ("show all docs where any claim has subject containing
    'revenue' AND period='Q1 2026'") instead of grep-ing prose summaries.

    Council acid-test (Karpathy + Benchmark-author both flagged this as the
    single highest-value missing field). Extracted by the LLM's EXTRACT step
    with explicit grounding in source text.
    """
    subject: Annotated[str, StringConstraints(max_length=200)] = Field(
        description="What the claim is about — typically an entity or topic.",
    )
    predicate: Annotated[str, StringConstraints(max_length=200)] = Field(
        description=(
            "The relation or attribute, e.g. 'revenue', 'pass@1', 'expires', "
            "'is defined as', 'headcount'. Lowercase snake-case preferred."
        ),
    )
    value: Annotated[str, StringConstraints(max_length=500)] = Field(
        description=(
            "The value as a string. Preserves units and notation verbatim "
            "from the source ('77.9%', '$5M', '6.2× annualized', 'flat')."
        ),
    )
    unit: str | None = Field(
        default=None, max_length=40,
        description=(
            "Optional canonical unit ('USD', 'tokens', '%', 'GPU-hours'). "
            "Set None when the value is non-numeric or self-describing."
        ),
    )
    period: str | None = Field(
        default=None, max_length=80,
        description=(
            "Time period the claim applies to ('Q1 2026', '2026-04-15', "
            "'FY2026', 'as of 2026-01-04'). None = timeless / unstated."
        ),
    )
    source_section: str | None = Field(
        default=None, max_length=200,
        description=(
            "Heading from metadata.outline where the claim appears, exactly "
            "as it appears in outline[].heading. Lets the agent jump to the "
            "supporting section without re-extracting."
        ),
    )
    claim_type: ClaimType = Field(
        default=ClaimType.fact,
        description="Filter dimension — fact / benchmark / opinion / forward_looking / definition.",
    )
    confidence: float = Field(
        ge=0.0, le=1.0, default=1.0,
        description=(
            "LLM's self-rated confidence in extraction (0.0-1.0). Lower "
            "values flag claims the agent should verify against source."
        ),
    )


# ---------- Provenance shadow (which fields LLM- vs human-authored) ----------


class FieldProvenance(BaseModel):
    """Per-field provenance: 'llm', 'human', 'deterministic'."""

    model_config = ConfigDict(extra="allow")


# ---------- Main metadata model ----------

ShortStr = Annotated[str, StringConstraints(max_length=280)]
SummaryShort = Annotated[str, StringConstraints(max_length=600)]
SummaryLong = Annotated[str, StringConstraints(max_length=2000)]


class DocumentMetadata(BaseModel):
    """Per-document structured metadata. See plan §1."""

    model_config = ConfigDict(use_enum_values=True, extra="forbid")

    # 1.1 Identity & versioning
    document_id: str
    project_id: int
    page_id: int
    schema_version: Literal["v1.0.0"] = "v1.0.0"
    pipeline_version: str
    superseded_by: str | None = None

    # 1.2 Provenance
    source_type: SourceType
    source_uri: str
    source_filename: str | None = None
    source_mimetype: str
    source_bytes: int = Field(ge=0)
    file_sha256: str
    extraction_tool: str
    extraction_confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    original_format: str

    # 1.3 Temporal
    ingest_timestamp: datetime
    publication_date: date | None = None
    content_date_range: ContentDateRange | None = None
    last_modified: datetime | None = None
    freshness_horizon: FreshnessHorizon = FreshnessHorizon.evergreen

    # 1.4 Content semantics
    title: str
    # Council acid-test: `subtitle` was always null in 5/5 sample artefacts.
    # `sentiment` was null in 4/5 (only sometimes useful for support_ticket /
    # news_article). Both removed — agents that want them can re-extract.
    # Council-flagged: 200-author papers were splatting their entire author
    # list into YAML frontmatter, dominating the artefact visually. Cap at 10
    # primary authors (in document order) and surface the total via
    # `authors_count`. Downstream agents who want the full list can fetch the
    # source document.
    authors: list[str] = Field(default_factory=list, max_length=10)
    authors_count: int = Field(
        ge=0, default=0,
        description=(
            "Total author count as stated by the source document. Equals "
            "len(authors) when ≤ 10; > 10 means `authors` is the first 10."
        ),
    )
    language: str = "en"  # ISO 639-1
    abstract: ShortStr
    summary_short: SummaryShort
    summary_long: SummaryLong
    document_type: DocumentType
    domain: Domain
    topics: list[str] = Field(default_factory=list, max_length=8)
    keywords: list[str] = Field(default_factory=list, max_length=20)
    entities: list[Entity] = Field(default_factory=list)
    # Council acid-test: typed claims replace the prose
    # `## Numbers, Dates & Facts` section. The agent SQL-filters across
    # 10K docs on these instead of grep-ing summaries. Cap at 50 per doc
    # to keep the artefact bounded; the LLM is told to keep the most
    # load-bearing claims if there are more.
    claims: list[Claim] = Field(default_factory=list, max_length=50)
    audience: Audience = Audience.general_public
    intent: Intent = Intent.inform

    # 1.5 Structure
    page_count: int = Field(ge=0, default=0)
    word_count: int = Field(ge=0, default=0)
    token_count: int = Field(ge=0, default=0)
    chunk_count: int = Field(ge=0, default=0)
    outline: list[OutlineItem] = Field(default_factory=list)
    has_tables: bool = False
    has_figures: bool = False
    has_code: bool = False
    has_math: bool = False
    has_citations: bool = False
    # Council acid-test: `key_sections` was always a literal subset of
    # `outline[].heading` — pure duplication. Removed.

    # 1.6 Quality & confidence
    quality_tier: QualityTier = QualityTier.medium
    noise_signals: list[str] = Field(default_factory=list)
    pii_flags: list[str] = Field(default_factory=list)
    safety_flags: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    completeness: float = Field(ge=0.0, le=1.0, default=1.0)

    # 1.7 Relationships
    # Council acid-test: parent_document_id, sibling_document_ids,
    # related_document_ids, cited_by_documents, entity_links were all empty
    # in 5/5 sample artefacts because no part of the indexer populates them
    # (they need a separate KB-level graph pass that doesn't exist yet).
    # Removed for now — re-add when the graph pass ships, with the typed
    # fields it actually populates.
    mentions_documents: list[str] = Field(default_factory=list)

    # 1.8 Agent hints
    read_priority: float = Field(ge=0.0, le=1.0, default=0.5)
    reasoning_complexity: ReasoningComplexity = ReasoningComplexity.moderate
    # Council-flagged: `recommended_tools` was a category-error magnet (LLM
    # listed the document's PRODUCTS as "tools"). Replaced with three derived
    # bools that mirror has_math/has_code/has_tables — the agent's tool router
    # can read these directly without an LLM hallucination.
    requires_math_tool: bool = False
    requires_code_exec: bool = False
    requires_table_extraction: bool = False
    time_to_read_minutes: float = Field(ge=0.0, default=0.0)
    do_not_chunk: bool = False
    # Council acid-test: `boost_terms` was a literal subset of `keywords[:8]`
    # in 5/5 samples — no signal beyond what keywords carries. `tags` was a
    # subset of `topics + keywords`. Both removed.

    # 1.9 Operational
    access_level: AccessLevel = AccessLevel.internal
    status: Status = Status.active
    # NOTE: `init_md_token_count` and `cost_to_generate_usd` were removed from
    # DocumentMetadata in the /optimize-artefacts council pass because they're
    # impossible to populate correctly at this stage (metadata is built BEFORE
    # init.md is composed). They live on GenerateResult.init_md_token_count
    # and GenerationStats.cost_usd respectively, where they're accurate.

    # CN-SWEEP FIX (defect b). See `_date_from_datetimeish` for the finding:
    # a12-qwen332b lost the whole of `support_ticket_002_bulk_import_stuck` to
    # `date_from_datetime_inexact` because it answered `'2026-04-27T18:44:15Z'`
    # here. Coerces a datetime to its as-written calendar date; leaves anything
    # unparseable alone so pydantic still rejects it.
    @field_validator("publication_date", mode="before")
    @classmethod
    def _coerce_publication_date(cls, v: object) -> object:
        return _date_from_datetimeish(v)


# ---------- Lambda input/output ----------


class SourceDescriptor(BaseModel):
    type: SourceType
    filename: str | None = None
    uri: str | None = None
    mimetype: str
    bytes: int = Field(ge=0)
    sha256: str


class Chunk(BaseModel):
    chunk_id: str
    ord: int = Field(ge=0)
    text: str
    token_length: int = Field(ge=0)
    page_range: list[int] | None = Field(default=None, min_length=2, max_length=2)
    heading_path: list[str] = Field(default_factory=list)


class ExtractionMetadata(BaseModel):
    tool: str
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    warnings: list[str] = Field(default_factory=list)


class PublicationHints(BaseModel):
    pdf_title: str | None = None
    pdf_author: str | None = None
    pdf_date: str | None = None
    og_title: str | None = None
    og_description: str | None = None
    og_published_time: str | None = None
    sitemap_lastmod: str | None = None
    file_mtime: str | None = None


class TaskContext(BaseModel):
    project_kb_size: int | None = None
    siblings_hint: list[str] = Field(default_factory=list)


class CostTier(str, Enum):
    """Per-request cost/quality lever (D2 fix).

    The agent picks (extract_model, compose_model) per tier. Caller chooses
    based on document-importance / latency-budget / cost-budget. Map lives
    in `loop.COST_TIER_MODELS`."""
    low = "low"
    medium = "medium"
    high = "high"
    xhigh = "xhigh"
    ultrahigh = "ultrahigh"


class GenerateRequest(BaseModel):
    """The inline payload Flask POSTs to the Lambda."""

    document_id: str
    project_id: int
    page_id: int
    source: SourceDescriptor
    # S4 fix: hard cap on body size. 10 MB ≈ ~2.5M tokens → way past the
    # extract budget, but well under any DoS / ReDoS / wallet-drain cliff.
    full_text: Annotated[str, StringConstraints(max_length=10_000_000)]
    chunks: list[Chunk] = Field(default_factory=list)
    # S5 fix: caps on label/hint shapes that previously fed the prompt
    # untrusted, would land verbatim in metadata.topics fallback, and
    # could carry directive-shaped content.
    existing_labels: list[Annotated[str, StringConstraints(max_length=80)]] = Field(
        default_factory=list, max_length=20,
    )
    extraction_metadata: ExtractionMetadata
    publication_hints: PublicationHints = Field(default_factory=PublicationHints)
    context: TaskContext = Field(default_factory=TaskContext)
    # D2 fix: caller-chosen cost/quality lever. None → use server default.
    cost_tier: CostTier | None = None




# =====================================================================
# Model price book + per-call cost ledger  (Stage 0 fix)
# =====================================================================
#
# WHY THIS LIVES IN models.py
# ---------------------------
# The price book is *data* and the ledger entry is a *schema*, so both belong
# in the schema module. It also has to be importable from BOTH `agent/loop.py`
# and `agent/classify.py` — and loop imports classify, so a shared helper
# module under `agent/` would create an import cycle. models.py imports nothing
# from `agent/`, so it is the only cycle-free home.
#
# WHERE THE PRICE BOOK LIVES (and why there is exactly ONE copy of it)
# --------------------------------------------------------------------
# The canonical file is `src/customgpt_indexer/model_rates.yaml`, shipped
# INSIDE the package. `config/model_rates.yaml` is a symlink to it, so the
# human-facing path and the runtime path are the same bytes on the same inode.
#
# The previous arrangement was a hand-copied `_EMBEDDED_MODEL_RATES_YAML`
# string constant in this module plus a separate `config/model_rates.yaml`,
# with a drift test between them. A reviewer proved that arrangement was a
# rot-in-waiting: docker-compose does not bind-mount `./config`, so inside the
# container — the ONLY environment where tests are ever run here — the drift
# test SKIPPED and the canonical file was inert. An edit to
# config/model_rates.yaml could be reviewed, merged and green while every
# container kept charging the old rates. That is the price book silently
# rotting, which is the exact failure the 180-day `verified_on` guard exists
# to prevent.
#
# Two copies + a guard is a weaker design than one copy. So there is now one
# copy, at a path that is ALWAYS reachable at runtime:
#   * `./src` is bind-mounted into api / worker / dev, so an edit is live in
#     the container immediately, with no image rebuild (Stage 0 forbids one);
#   * `pip install` ships it via `[tool.setuptools.package-data]`, so an
#     installed wheel has it too;
#   * `config/model_rates.yaml` still resolves for humans, for
#     `bench/runner.py::_rate_table_provenance`, and for the `./config` mount,
#     because it is a symlink — not a second file that can disagree.
#
# There is deliberately NO fallback text baked into this module. If the price
# book cannot be read, `price()` raises `PriceBookUnavailableError` and every
# call degrades to `cost_usd=None, cost_confidence="unpriced"`, which
# propagates to `GenerationStats.cost_usd=None`. A missing price book makes
# costs UNKNOWN, loudly. It must never make them look free.

_MODEL_RATES_FILENAME = "model_rates.yaml"
_MODEL_RATES_ORIGIN = "src/customgpt_indexer/model_rates.yaml"


class PricingError(RuntimeError):
    """Base class for every failure to price a call.

    Callers that must not crash catch this and record
    `cost_usd=None, cost_confidence="unpriced"` on the ledger entry.
    They must NEVER substitute a number."""


class UnknownModelError(PricingError):
    """No rate row and no acknowledgement in the `unpriced:` section.

    This is the bug class Stage 0 exists to kill: a model reached the pricer
    that nobody has ever costed. Raising is the correct behaviour — the old
    `_estimate_cost` silently used a gpt-4o-class rate here, which produced a
    50x overstatement for gpt-5-nano."""


class PriceBookUnavailableError(PricingError):
    """The price book itself could not be read or parsed.

    Deliberately a `PricingError`, so the ledger degrades to
    `cost_usd=None, cost_confidence="unpriced"` for every call instead of
    falling back to any baked-in numbers. There are no baked-in numbers."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.reason = detail


class UnpricedModelError(PricingError):
    """The model is in the price book's `unpriced:` section: we know about it
    and have deliberately declined to invent a rate. Carries the documented
    reason so it can be surfaced verbatim in the ledger/scorecard."""

    def __init__(self, model_id: str, reason: str) -> None:
        super().__init__(f"{model_id} is deliberately unpriced: {reason}")
        self.model_id = model_id
        self.reason = reason


class PricedCall(BaseModel):
    """Result of pricing one LLM call."""

    model_config = ConfigDict(extra="forbid")

    cost_usd: float
    rate_source: str


class RateBook(BaseModel):
    """Parsed `src/customgpt_indexer/model_rates.yaml`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    origin: str                      # repo-relative path the bytes came from
    source_path: str                 # absolute path actually read
    sha256: str
    azure_billing_tier: str
    azure_tier_multipliers: dict[str, float]
    models: dict[str, dict]
    unpriced: dict[str, dict]
    known_gaps: list[dict] = Field(default_factory=list)

    @property
    def azure_multiplier(self) -> float:
        return self.azure_tier_multipliers[self.azure_billing_tier]


def packaged_rate_book_path() -> Path:
    """The one canonical price-book file: a sibling of this module.

    `CUSTOMGPT_MODEL_RATES_PATH` overrides it, for tests that need to point
    the pricer at a synthetic book. The override is echoed into every
    `rate_source` string, so a run priced off a non-canonical book says so in
    its own artefact."""
    env_override = os.environ.get("CUSTOMGPT_MODEL_RATES_PATH", "").strip()
    if env_override:
        return Path(env_override)
    return Path(__file__).resolve().with_name(_MODEL_RATES_FILENAME)


def _parse_rate_book(text: str, origin: str, source_path: str) -> RateBook:
    import hashlib

    import yaml as _yaml

    raw = _yaml.safe_load(text) or {}
    return RateBook(
        schema_version=int(raw["schema_version"]),
        origin=origin,
        source_path=source_path,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
        azure_billing_tier=str(raw["azure_billing_tier"]),
        azure_tier_multipliers={
            str(k): float(v) for k, v in (raw.get("azure_tier_multipliers") or {}).items()
        },
        models=dict(raw.get("models") or {}),
        unpriced=dict(raw.get("unpriced") or {}),
        known_gaps=list(raw.get("known_gaps") or []),
    )


@lru_cache(maxsize=1)
def rate_book() -> RateBook:
    """Load the one price book, once per process.

    Raises `PriceBookUnavailableError` if it is missing or malformed. There is
    no embedded fallback text and no partially-populated book: the only two
    outcomes are 'the canonical rates' and 'costs are unknown'."""
    path = packaged_rate_book_path()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PriceBookUnavailableError(
            f"price book unreadable at {path}: {exc}. Every cost in this run is "
            "UNKNOWN, not zero."
        ) from exc
    origin = (
        _MODEL_RATES_ORIGIN
        if path == Path(__file__).resolve().with_name(_MODEL_RATES_FILENAME)
        else f"override:{path}"
    )
    try:
        return _parse_rate_book(text, origin, str(path))
    except Exception as exc:  # malformed YAML / missing required keys
        raise PriceBookUnavailableError(
            f"price book at {path} could not be parsed: {exc}"
        ) from exc


def namespaced_model_id(provider: str, model: str) -> str:
    """Build the price-book key. Ids are namespaced so that e.g. an Azure
    `gpt-4.1-mini` deployment and a future Gemini model can never collide,
    and so an unnamespaced id fails loudly rather than matching by luck."""
    return f"{provider}:{model}"


def _select_context_tier(row: dict, tokens_in: int) -> tuple[dict, str]:
    """Pick the rate tier for a context-tiered model (gpt-5.5) by TOTAL input
    tokens. Returns (tier_row, human-readable tier label)."""
    tiers = row["context_tiers"]
    previous_cap: int | None = None
    for tier in tiers:
        cap = tier.get("max_input_tokens")
        if cap is None:
            label = f">{previous_cap}" if previous_cap is not None else "any"
            return tier, label
        if tokens_in <= int(cap):
            return tier, f"<={int(cap)}"
        previous_cap = int(cap)
    # Unreachable when the book has an open-ended top tier; raise rather than
    # silently reusing the last tier if someone removes it.
    raise UnknownModelError(
        f"context_tiers do not cover tokens_in={tokens_in} — the top tier must "
        "have max_input_tokens: null"
    )


def price(
    model_id: str,
    *,
    tokens_in: int,
    tokens_out: int,
    cached_tokens: int = 0,
    batch: bool = False,
) -> PricedCall:
    """Price one LLM call. RAISES on any model without a verified rate row.

    There is deliberately NO fallback rate. `_estimate_cost`'s silent
    gpt-4o-class fallback is the bug this function replaces: it made an
    unpriced model look priced, which is how gpt-5-nano shipped at a 50x
    overstatement and gpt-5.5 at a 3.33x understatement simultaneously.

    Callers that must not crash catch `PricingError` and write
    `cost_usd=None, cost_confidence="unpriced"` — never a substitute number.
    """
    if tokens_in < 0 or tokens_out < 0 or cached_tokens < 0:
        raise ValueError("token counts must be non-negative")
    if cached_tokens > tokens_in:
        raise ValueError(
            f"cached_tokens ({cached_tokens}) exceeds tokens_in ({tokens_in}); "
            "cached tokens are a SUBSET of input tokens"
        )

    book = rate_book()
    row = book.models.get(model_id)
    if row is None:
        acknowledged = book.unpriced.get(model_id)
        if acknowledged is not None:
            raise UnpricedModelError(model_id, str(acknowledged.get("reason", "")).strip())
        raise UnknownModelError(
            f"no rate row for {model_id!r} in {book.origin}. Add a verified row "
            "(with source_url + verified_on), or add it to the `unpriced:` "
            "section with a reason. Do NOT add a fallback rate."
        )

    notes: list[str] = []

    if "context_tiers" in row:
        tier, tier_label = _select_context_tier(row, tokens_in)
        rate_in, rate_out = float(tier["in"]), float(tier["out"])
        cached_rate = tier.get("cached_in", row.get("cached_in"))
        notes.append(f"context_tier={tier_label}")
    else:
        rate_in, rate_out = float(row["in"]), float(row["out"])
        cached_rate = row.get("cached_in")

    if batch:
        if "batch_in" not in row or "batch_out" not in row:
            raise UnknownModelError(
                f"{model_id!r} has no published batch rate; refusing to guess "
                "one from the standard rate."
            )
        rate_in, rate_out = float(row["batch_in"]), float(row["batch_out"])
        cached_rate = None
        notes.append("batch")

    uncached_in = tokens_in - cached_tokens
    if cached_tokens:
        if cached_rate is None:
            # No published cached rate. Charge cached tokens at the FULL input
            # rate (an over-estimate) and say so — visible over-charge beats a
            # silent discount we cannot substantiate.
            cached_cost = cached_tokens * rate_in
            notes.append("cached@full-input-rate(no-published-cached-rate)")
        else:
            cached_cost = cached_tokens * float(cached_rate)
            notes.append("cached@published-cached-rate")
    else:
        cached_cost = 0.0

    multiplier = 1.0
    provider = model_id.split(":", 1)[0]
    if provider == "azure":
        multiplier = book.azure_multiplier
        notes.append(f"azure_tier={book.azure_billing_tier}x{multiplier:g}")

    cost = (uncached_in * rate_in + cached_cost + tokens_out * rate_out) / 1_000_000.0
    cost *= multiplier

    verified_on = row.get("verified_on", "unknown")
    rate_source = " ".join(
        [f"{book.origin}[{book.sha256}]#{model_id}", f"verified={verified_on}", *notes]
    )
    return PricedCall(cost_usd=round(cost, 8), rate_source=rate_source)


# ---------- Per-call ledger ----------

LedgerStep = Literal["survey", "extract", "relate", "compose", "classify"]
CostConfidence = Literal["priced", "unpriced", "not_billable"]


class LedgerEntry(BaseModel):
    """One row per LLM call the pipeline actually made.

    The ledger exists so `GenerationStats.cost_usd` is a SUM OF OBSERVED CALLS
    rather than a re-derivation from two remembered numbers. The classify pass
    (a real third LLM call that was previously invisible to tokens_in /
    tokens_out / cost_usd) now appears BY CONSTRUCTION: the only way to make a
    call is through a helper that appends its entry.

    Deterministic steps (survey, relate, and the tiny-doc / budget-abort
    compose bypasses) also get an entry, with `cost_confidence="not_billable"`
    and `cost_usd=0.0`, so that "no LLM call happened here" is an assertion in
    the artefact rather than an absence a reader has to infer.
    """

    model_config = ConfigDict(extra="forbid")

    step: LedgerStep
    provider: str
    model: str
    rate_id: str | None = Field(
        default=None,
        description="Namespaced price-book key used, e.g. 'azure:gpt-4.1-mini'. "
                    "None for non-billable steps.",
    )
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    input_chars_seen: int = Field(
        default=0, ge=0,
        description="Characters of source text actually sent to the model "
                    "after truncation. Makes silent truncation auditable.",
    )
    input_tokens_dropped: int = Field(
        default=0, ge=0,
        description="Source tokens discarded by the per-step budget before the "
                    "call. Non-zero means the model never saw the whole document.",
    )
    cost_usd: float | None = Field(
        default=None, ge=0.0,
        description="USD for this call. None ONLY when cost_confidence is "
                    "'unpriced' — never a substituted estimate.",
    )
    cost_confidence: CostConfidence = "priced"
    unpriced_reason: str | None = None
    duration_ms: int = Field(default=0, ge=0)
    rate_source: str | None = None


def build_ledger_entry(
    *,
    step: LedgerStep,
    provider: str,
    model: str,
    tokens_in: int,
    tokens_out: int,
    cached_tokens: int = 0,
    input_chars_seen: int = 0,
    input_tokens_dropped: int = 0,
    duration_ms: int = 0,
    batch: bool = False,
) -> LedgerEntry:
    """Price a call and wrap it as a ledger entry.

    This is the ONLY sanctioned way to record an LLM call. It never raises on
    a missing rate: it degrades to `cost_usd=None, cost_confidence="unpriced"`
    with the documented reason attached, because a benchmark that crashes on
    an unpriced model is as useless as one that invents a price. What it never
    does is emit a plausible-looking number.
    """
    rate_id = namespaced_model_id(provider, model)
    try:
        priced = price(
            rate_id,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cached_tokens=cached_tokens,
            batch=batch,
        )
    except PricingError as exc:
        return LedgerEntry(
            step=step, provider=provider, model=model, rate_id=rate_id,
            tokens_in=tokens_in, tokens_out=tokens_out, cached_tokens=cached_tokens,
            input_chars_seen=input_chars_seen,
            input_tokens_dropped=input_tokens_dropped,
            cost_usd=None, cost_confidence="unpriced",
            unpriced_reason=getattr(exc, "reason", None) or str(exc),
            duration_ms=duration_ms, rate_source=None,
        )
    return LedgerEntry(
        step=step, provider=provider, model=model, rate_id=rate_id,
        tokens_in=tokens_in, tokens_out=tokens_out, cached_tokens=cached_tokens,
        input_chars_seen=input_chars_seen,
        input_tokens_dropped=input_tokens_dropped,
        cost_usd=priced.cost_usd, cost_confidence="priced",
        duration_ms=duration_ms, rate_source=priced.rate_source,
    )


def skipped_ledger_entry(
    *,
    step: LedgerStep,
    reason: str,
    duration_ms: int = 0,
) -> LedgerEntry:
    """A step that ran without any billable LLM call (deterministic survey /
    relate, tiny-doc compose bypass, budget abort). Recorded explicitly so the
    artefact asserts 'no call here' instead of leaving a hole."""
    return LedgerEntry(
        step=step, provider="none", model=f"(skipped: {reason})", rate_id=None,
        cost_usd=0.0, cost_confidence="not_billable", duration_ms=duration_ms,
    )


def unaccounted_ledger_entry(
    *,
    step: LedgerStep,
    reason: str,
    duration_ms: int = 0,
) -> LedgerEntry:
    """A step that MAY have made a billable call whose usage we never saw.

    Distinct from `skipped_ledger_entry` (which asserts no call happened) and
    from a priced entry (which knows what the call cost). This is the third,
    previously-unrepresentable state: 'something came back from an LLM helper
    but it did not carry token usage, so its cost is unknown'.

    It is recorded as `cost_confidence="unpriced"`, so it poisons
    `GenerationStats.cost_usd` to None exactly like a missing rate row does.
    That is the point: an untracked call must never be indistinguishable from
    a free one."""
    return LedgerEntry(
        step=step, provider="unknown", model="(unaccounted)", rate_id=None,
        cost_usd=None, cost_confidence="unpriced",
        unpriced_reason=reason, duration_ms=duration_ms,
    )


def unpriced_entries(entries: list[LedgerEntry]) -> list[LedgerEntry]:
    """Ledger rows whose cost is UNKNOWN (no rate row, unreadable price book,
    or usage never reported)."""
    return [e for e in entries if e.cost_confidence == "unpriced"]


def ledger_priced_subtotal_usd(entries: list[LedgerEntry]) -> float:
    """Sum of the rows we CAN price. This is a LOWER BOUND on the true cost
    whenever `unpriced_entries()` is non-empty — it is never the total, and it
    is deliberately named so that no caller can quote it as one."""
    return round(sum(e.cost_usd or 0.0 for e in entries if e.cost_confidence != "unpriced"), 6)


def ledger_cost_usd(entries: list[LedgerEntry]) -> float | None:
    """THE TOTAL, or None when there is no such thing.

    D1 (reviewer-proven). This used to return the priced subtotal, so a run
    whose DOMINANT call was unpriced — e.g. the `high` cost tier, whose compose
    model `gpt-5.4` is deliberately unpriced — reported a confident-looking
    `cost_usd = 0.00552` that silently omitted ~11k input / 4.5k output tokens
    of the most expensive call in the run. Zero is not a conservative estimate
    of an unknown number; it is a wrong one, and it is wrong in the direction
    that makes a model look cheap in the very comparison this repo exists to
    make.

    So: if ANY row is unpriced, the total is None. Not 0.0, not the subtotal,
    not a float. None propagates into `GenerationStats.cost_usd` and makes
    every downstream `sum()` / `%.4f` raise TypeError instead of quietly
    understating. Reach for `ledger_priced_subtotal_usd()` when you explicitly
    want the lower bound, and label it as one."""
    if unpriced_entries(entries):
        return None
    return ledger_priced_subtotal_usd(entries)


def format_cost_usd(cost: float | None, *, unpriced_calls: int = 0) -> str:
    """Render a cost for humans WITHOUT ever turning an unknown into a number.

    Use this instead of `%.4f` anywhere a cost is logged or displayed; `%.4f`
    on None raises, which is correct but unhelpful in a log line."""
    if cost is None:
        return (
            f"UNKNOWN ({unpriced_calls} unpriced call(s); no verified rate)"
            if unpriced_calls
            else "UNKNOWN (unpriced calls present)"
        )
    return f"${cost:.4f}"


class GenerationStats(BaseModel):
    started_at: datetime
    finished_at: datetime
    models_used: list[str]
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    # D1: `float | None`, and None is not an oversight — it is the only honest
    # representation of "this run contains a call nobody can price". A float
    # here is a PROMISE that every call in the run was priced from a verified
    # rate row; the validator below enforces that promise in both directions.
    # Consumers that want a number regardless must reach for
    # `cost_lower_bound_usd` and say the words "lower bound" out loud.
    cost_usd: float | None = Field(
        ge=0.0,
        description=(
            "USD it took to generate this artefact (the historical cost). "
            "None means the total is UNKNOWABLE because >=1 call used a model "
            "with no verified rate — never a substituted or partial number. "
            "On a cache replay this stays equal to the original generation "
            "cost; use billable_cost_usd to know what the *current* request "
            "paid."
        ),
    )
    billable_cost_usd: float | None = Field(
        default=0.0,
        ge=0.0,
        description=(
            "USD the *current* caller paid. Equals cost_usd on a fresh run "
            "(including None when the run has unpriced calls), 0.0 on a cache "
            "hit — a replay genuinely bills nothing, which is a known amount. "
            "Distinguishes 'what does this doc cost to produce' from 'what did "
            "this call cost me'."
        ),
    )
    cost_lower_bound_usd: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Sum of the calls that COULD be priced. Equal to cost_usd when "
            "cost_usd is not None; a strict LOWER BOUND when it is None. "
            "Exists so the partial information survives without ever being "
            "quotable as a total."
        ),
    )
    cache_hit: bool = Field(
        default=False,
        description="True if this result was served from the idempotency cache.",
    )
    # Stage 0 fix: the per-call ledger. `cost_usd` above is now DERIVED from
    # this list (see `ledger_cost_usd`) rather than re-derived from two
    # remembered token counts. Before this, `classify_via_separate_pass` — a
    # real third LLM call on every document — contributed nothing to
    # tokens_in / tokens_out / cost_usd, so the pipeline reported 2 calls
    # while making 3.
    #
    # Default [] keeps old cached Redis payloads (written before Stage 0)
    # loadable; the sum invariant below is therefore only enforced when a
    # ledger is actually present.
    ledger: list[LedgerEntry] = Field(default_factory=list)
    unpriced_calls: int = Field(
        default=0, ge=0,
        description=(
            "Number of ledger entries whose cost is UNKNOWN (no verified rate "
            "row, unreadable price book, or usage never reported). When > 0, "
            "cost_usd is None by construction and cost_lower_bound_usd is a "
            "LOWER BOUND, not a total."
        ),
    )
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _cost_matches_ledger(self) -> GenerationStats:
        """Stage 0 invariant: when a ledger is present, cost_usd IS its sum.

        This is the structural guarantee that replaces "remember to add the
        classify call to the total". A drift here means somebody made an LLM
        call outside `build_ledger_entry`, which is the exact defect class
        Stage 0 removed.

        D1 adds the second half of the guarantee: `unpriced_calls > 0` and
        `cost_usd is not None` is a CONTRADICTION and is rejected, ledger or
        no ledger. That is what makes a float in this field mean "complete"
        rather than "complete-ish". A reader who ignores every flag on this
        object still cannot be misled by the number, because the number is
        not there to mislead them with."""
        # --- Half 1: the flag and the value can never disagree. Enforced even
        # for legacy ledger-free payloads, because this is the invariant that
        # makes `cost_usd: float` self-certifying.
        if self.unpriced_calls > 0 and self.cost_usd is not None:
            raise ValueError(
                f"unpriced_calls={self.unpriced_calls} but cost_usd="
                f"{self.cost_usd!r}; a run containing an unpriceable call has "
                "NO total. Set cost_usd=None and put the partial sum in "
                "cost_lower_bound_usd."
            )
        if self.cost_usd is None and self.unpriced_calls == 0:
            raise ValueError(
                "cost_usd is None but unpriced_calls=0; an unknown total must "
                "name at least one unpriceable call."
            )
        # A cache replay bills nothing — that is a KNOWN 0.0 even when the
        # historical total is unknown. Any other combination must mirror
        # cost_usd's known/unknown-ness rather than inventing certainty.
        if not self.cache_hit and (self.billable_cost_usd is None) != (self.cost_usd is None):
            raise ValueError(
                f"billable_cost_usd={self.billable_cost_usd!r} disagrees with "
                f"cost_usd={self.cost_usd!r} on a fresh run: a run whose total "
                "is unknown cannot have a known billable amount."
            )

        if not self.ledger:
            if self.cost_lower_bound_usd is None:
                self.cost_lower_bound_usd = self.cost_usd
            return self

        # --- Half 2: the ledger is the arithmetic source of truth.
        expected_unpriced = len(unpriced_entries(self.ledger))
        if self.unpriced_calls != expected_unpriced:
            raise ValueError(
                f"unpriced_calls={self.unpriced_calls} but the ledger has "
                f"{expected_unpriced} unpriced entries"
            )
        expected_lower_bound = ledger_priced_subtotal_usd(self.ledger)
        if self.cost_lower_bound_usd is None:
            self.cost_lower_bound_usd = expected_lower_bound
        elif abs(self.cost_lower_bound_usd - expected_lower_bound) > 1e-6:
            raise ValueError(
                f"cost_lower_bound_usd={self.cost_lower_bound_usd!r} does not "
                f"equal the priced-entry subtotal {expected_lower_bound!r}"
            )
        expected = ledger_cost_usd(self.ledger)
        if expected is None:
            if self.cost_usd is not None:
                raise ValueError(
                    f"cost_usd={self.cost_usd!r} but the ledger contains "
                    f"{expected_unpriced} unpriceable call(s); the total does "
                    "not exist. Use cost_usd=None."
                )
        elif self.cost_usd is None or abs(self.cost_usd - expected) > 1e-6:
            raise ValueError(
                f"cost_usd={self.cost_usd!r} does not equal the ledger sum "
                f"{expected!r}; every billable call must go through "
                "models.build_ledger_entry()"
            )
        return self


class GenerateResult(BaseModel):
    """The successful payload returned to Flask."""

    document_id: str
    schema_version: Literal["v1.0.0"] = "v1.0.0"
    metadata: DocumentMetadata
    init_md: str
    init_md_token_count: int
    generation: GenerationStats

    @property
    def ledger(self) -> list[LedgerEntry]:
        """Per-call cost ledger for this document.

        Lives on `generation` so the sum-equals-cost_usd invariant can be
        enforced by a validator on the same model, and so it round-trips
        through the Redis cache payload with the rest of GenerationStats.
        Exposed here because callers think in terms of "the result's ledger".
        NOTE: it is deliberately NOT on DocumentMetadata — that model is
        `extra="forbid"` and is built BEFORE the compose/classify calls
        happen, which is why the council removed cost fields from it as
        guaranteed-wrong-by-construction."""
        return self.generation.ledger


# ---------- Task API ----------


class TaskState(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class TaskSubmitResponse(BaseModel):
    task_id: str
    status: TaskState = TaskState.queued
    result_url: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: TaskState
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: GenerateResult | None = None
    error: str | None = None
