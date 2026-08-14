from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    azure_openai_main_key: str = Field(default="")
    azure_openai_main_api: str = Field(default="https://<your-resource>.openai.azure.com/")
    azure_openai_api_version: str = Field(default="2024-08-01-preview")
    # Defaults are the `medium` cost tier — overridable per-request via
    # `cost_tier` in the GenerateRequest. See COST_TIER_MODELS below.
    azure_openai_deployment_extract: str = Field(default="gpt-4.1-mini")
    azure_openai_deployment_compose: str = Field(default="gpt-5.5")
    default_cost_tier: str = Field(default="xhigh")

    azure_openai_fallback_key: str = Field(default="")
    azure_openai_fallback_api: str = Field(default="")

    # ---- Bake-off (Stage 2): cross-vendor providers ----
    # These make the model bake-off runnable across vendors. Model ids are
    # NAMESPACED ("openai:gpt-5.6-luna", "gemini:gemini-2.5-flash-lite") and
    # the price book (model_rates.yaml) is keyed on exactly those strings, so
    # the id that picks the client is the id that picks the rate row.
    openai_api_key: str = Field(default="")
    #: Optional override for OpenAI-compatible gateways. Empty = api.openai.com.
    openai_base_url: str = Field(default="")

    # ---- Bake-off (Stage 3): OpenRouter, the Chinese-lab tier ----
    # OpenRouter is OpenAI-API-compatible, so `openrouter:*` reuses the exact
    # `AsyncOpenAI` client and `openai_compat.chat_complete` path that
    # `openai:*` uses — only the base_url, the key and two etiquette headers
    # differ. Namespace is `openrouter:<vendor>/<model>`; the model half
    # contains a slash and `parse_model_id` splits on the FIRST colon only, so
    # `openrouter:qwen/qwen3.7-flash` is one provider and one model, never two.
    openrouter_api_key: str = Field(default="")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    #: OpenRouter etiquette: `HTTP-Referer` and `X-Title` identify the calling
    #: app on their dashboards and rankings. Not auth; not optional by policy.
    openrouter_referer: str = Field(
        default="https://github.com/adorosario/customgpt-file-indexer-poc"
    )
    openrouter_title: str = Field(default="customgpt-file-indexer-poc bake-off")

    gemini_api_key: str = Field(default="")
    #: The `google-genai` SDK is not installed and this change does not own
    #: pyproject.toml/Dockerfile, so GeminiProvider speaks REST over httpx
    #: (already a dependency). This is the v1beta root it posts to.
    gemini_api_base: str = Field(default="https://generativelanguage.googleapis.com/v1beta")

    #: Per-request timeout, seconds. Compose against a big reasoning model
    #: routinely runs past 60s; a default-60s client would look like a model
    #: quality difference in the bake-off when it is really a clock.
    llm_request_timeout_s: float = Field(default=300.0)

    #: Bake-off overrides. When non-empty these REPLACE whatever
    #: `loop.COST_TIER_MODELS` resolved for the request's cost tier, so one
    #: arm of the bake-off can be run against any vendor without editing the
    #: tier table (whose values are pinned by tests and by the bench runner's
    #: provenance block). Accepts a namespaced id; a bare name still means
    #: azure, exactly as the tier table does.
    extract_model_id: str = Field(default="")
    compose_model_id: str = Field(default="")

    # Cross-model judge — addresses circular-eval P0 (Karpathy + critic).
    # When set, judge calls route to Anthropic Claude instead of the same
    # Azure deployment that generated the output.
    anthropic_api_key: str = Field(default="")
    anthropic_judge_model: str = Field(default="claude-sonnet-4-5-20250929")
    judge_provider: str = Field(default="auto")  # auto|azure|anthropic

    redis_url: str = Field(default="redis://localhost:6379/0")

    schema_version: str = Field(default="v1.0.0")
    pipeline_version: str = Field(default="indexer-poc@dev")

    init_md_token_cap: int = Field(default=8192)
    per_task_budget_usd: float = Field(default=0.50)
    max_full_text_bytes: int = Field(default=10_000_000)  # 10 MB hard cap (S4)

    # Tiny-doc inline threshold (council acid-test). Docs under this many
    # tokens skip the LLM Compose step entirely — the init.md becomes
    # frontmatter + title + source verbatim. For e.g. a 69-word sales memo,
    # generating a 1,754-token "summary" of a 135-token source is pure
    # restatement; the agent reads the source faster and for free. Empty
    # frontmatter (e.g. failed extract) still gets composed normally.
    tiny_doc_inline_threshold: int = Field(default=500)

    # API auth (S2). Comma-separated; empty = AUTH DISABLED (dev only).
    indexer_api_keys: str = Field(default="")

    # Redis password (S3). Empty = no auth (dev-only fallback).
    redis_password: str = Field(default="")

    # F6 fix: production interlock. When set to "production", the API
    # refuses to start without `INDEXER_API_KEYS` configured. Default
    # "dev" preserves the no-auth dev convenience.
    environment: str = Field(default="dev")

    @property
    def allowed_api_keys(self) -> set[str]:
        return {k.strip() for k in (self.indexer_api_keys or "").split(",") if k.strip()}


settings = Settings()
