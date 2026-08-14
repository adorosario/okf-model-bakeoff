# Changelog

All notable changes to this project follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] — 2026-04-27 — initial private push

First push to a private GitHub repository. Repo went through a full `/optimize-artefacts` excellence cycle (critic + reviewer + meta-eval) before landing here. F1–F13 fixes from that cycle:

### Added
- **F1**: Cohen's quadratic-weighted kappa for judge calibration; gates at ≥0.60 publishable, ≥0.80 authoritative.
- **F2**: Multi-trial averaging in the bench runner — reduces LLM-judge noise.
- **F3**: Anthropic Claude as cross-model judge (`anthropic_judge_model` setting). Closes the circular-eval loop where Azure was both writing and grading.
- **F4**: Real PDF (LayoutLMv3, Attention Is All You Need) in the live E2E suite.
- **F5**: Logging configured at app startup, not module import — fixes silent log loss when `uvicorn --reload` reloads modules.
- **F8**: Cost tiers (`low` / `medium` / `high` / `xhigh` / `ultrahigh`) in `GenerateRequest.cost_tier`. Maps to `(extract_model, compose_model)` pairs probed against the live Sweden deployment list.
- **F9**: Polite-reclassification two-layer defense (title heuristic + separate classifier pass + reconciliation). Prevents adversarial documents from being downgraded to `noise`.
- **F11**: Pluggable parser interface (`DocumentParser` Protocol + registry) with PyMuPDF default. Path open for Docling / LangExtract / Unstructured.
- **F12**: Intra-doc reference detection (Section 3.2, § 4.1, Article VII, Appendix A) surfaced via `mentions_documents`.
- **F13**: OmniDocBench subset adapter — real PDFs across 9 document types in the bench dataset.

### Fixed
- **F6**: `ENVIRONMENT=production` interlock — API refuses to start without `INDEXER_API_KEYS`. Replaces the "silent dev-mode auth disabled" footgun.
- **F7**: Polite-reclass — both classifier layers always run; an override only fires when **both** independently agree. Closes a Layer-1-false-positive corner case.
- **F10**: Redaction patterns narrowed — previous `\b[A-Za-z0-9]{32,}\b` catch-all destroyed legitimate SHA-256 hashes and OpenAI request IDs in error messages, breaking the operator's ability to correlate failures to source docs. Now targets only known secret shapes (Bearer tokens, `sk-`/`sk-ant-` prefixes, key-named hex blobs, URL credentials).

### Security
- **S2**: `X-API-Key` header auth with comma-separated `INDEXER_API_KEYS` allowlist.
- **S3**: Redis bound to localhost + password-required (`REDIS_PASSWORD`).
- **S4**: 10 MB hard cap on `full_text` (`MAX_FULL_TEXT_BYTES`).
- **S5**: Envelope sanitization — control-char strip + injection-hint scrub on `existing_labels`, `publication_hints.*`, `source.filename`, `extraction_metadata.warnings` before they reach the LLM.
- **S5 (extension)**: NFKC body normalization before sentinel mangling — folds Unicode confusables (fullwidth `＝` → ASCII `=`) so forged fences can't slip through code-point spoofing.
- **S6**: PII scrubber on composed `init.md` — replaces email / SSN / phone / credit-card shapes with `[REDACTED:<kind>]` placeholders.
- **S7**: Non-root user in container; source dirs mounted read-only in compose.
- **S8 / Schneier S5**: Pathological-body short-circuit (>500 of same non-word char on a line → reject pre-tokenizer).

### Infrastructure
- **G2**: Per-task USD budget (`PER_TASK_BUDGET_USD`) actually enforced. Compose step skips if Extract has already burned >60% of budget.
- **G3**: `/health` endpoint.
- **G5 / D4**: GitHub Actions CI — pytest, ruff, mypy, pip-audit on every push + PR.
- **D3**: `models_used` in `GenerationStats` now records the actual `response.model` returned by Azure alongside the requested deployment alias. A silent server-side model swap is visible in the scorecard.

### Removed
- The `agents.Agent` SDK wrapper around Compose (Karpathy K2). It added zero value (no tool calls, no streaming surfaced) and made the gpt-5.x reasoning-model param contract awkward. Compose is now a single transparent `client.chat.completions.create` call.

[Unreleased]: https://example.com/compare/v0.1.0...HEAD
[0.1.0]: https://example.com/releases/v0.1.0
