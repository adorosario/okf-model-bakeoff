# Contributing

Small team, opinionated rules.

## Ground rules

1. **Container-first.** All Python runs through Docker Compose. Do not invoke `pytest` or `python` on the host — the host has minimal dev tools and you will get version drift.
2. **TDD-first.** Land a failing test before the fix. The repo currently has 432 unit + 29 live tests; the bar is "tests went up, didn't go down".
3. **No secrets in commits.** `.env` is gitignored; `.env.example` carries placeholders only. Run `git diff --cached` before every commit.
4. **Don't touch frozen artefacts.** Anything under `bench/dataset/`, `bench/runs/*/scorecard.json`, or any `manifest.yaml` is load-bearing for reproducibility. Adding new fixtures is fine; renaming or rewriting old ones breaks every previous scorecard.

## Setup

```bash
cp .env.example .env             # fill in your Azure + Anthropic keys
docker compose build dev
docker compose run --rm dev pytest -q   # ~30s, all green
```

## Running things

| What | Command |
|---|---|
| All offline tests | `docker compose run --rm dev pytest -q` |
| One test file | `docker compose run --rm dev pytest tests/test_loop_merge.py -q` |
| Live E2E (real Azure call) | `LIVE_E2E=1 docker compose run --rm dev pytest tests/test_e2e_real.py -v` |
| Pen tests (real Azure) | `LIVE_E2E=1 docker compose run --rm dev pytest tests/test_security_pen.py -v` |
| Cross-model judge | `LIVE_E2E=1 docker compose run --rm dev pytest tests/test_cross_model_judge.py -v` |
| Lint | `docker compose run --rm dev ruff check src/ tests/` |
| Type-check (best-effort) | `docker compose run --rm dev mypy --ignore-missing-imports src/customgpt_indexer` |
| Bench run | `docker compose run --rm dev python -m customgpt_indexer.bench.cli run --tag <your-tag>` |

## Where new things go

| You are adding... | Put it here |
|---|---|
| A new metadata field | `src/customgpt_indexer/models.py` + regenerate `schemas/init_v1.json` via `scripts/export_schema.py` + bump `schema_version` if it's a break |
| A new parser | `src/customgpt_indexer/parsers/<name>_parser.py` implementing the `DocumentParser` Protocol; see `docs/how-to/add-a-new-parser.md` |
| A new bench dataset entry | `bench/dataset/<id>/` with `payload.json` + `gold.yaml`; do not modify existing entries |
| A new pen test | `tests/test_security_pen.py` — add a separate test function so live runs can target it |
| A new how-to page | `docs/how-to/<task>.md` — Diátaxis "how-to" mode, see `docs/README.md` |

## Commit messages

Conventional Commits-ish, but pragmatic. Examples that landed in this repo:

```
F7: fix polite-reclass two-layer agreement
S5: NFKC-normalize body before sentinel mangling
docs: add Diátaxis tree under docs/
test: cover word-boundary match in injection detector
```

The leading tag is one of: `feat`, `fix`, `S<n>` / `F<n>` / `G<n>` / `D<n>` / `K<n>` (security / fix / Google-Dean / Karpathy waves), `test`, `docs`, `bench`, `chore`. Body is optional but encouraged for any non-trivial change.

## PR review checklist

- [ ] Tests added / updated; offline pytest passes.
- [ ] Lint clean (`ruff check`).
- [ ] No new secrets in `.env.example` or fixtures.
- [ ] If touching `models.py` or prompts: bench re-run with at least 1 trial (no judge OK if you just want quick signal).
- [ ] If touching anything in `agent/loop.py`: pen tests run live (`LIVE_E2E=1`).
- [ ] Docs updated when behaviour changes user-visibly (API shape, env var, CLI flag).

## Questions to ask before "done"

- Does this break a previous scorecard? (If yes, document why in the PR body.)
- Is there a fixture that proves the bug is gone for good?
- Did I leave a redaction pattern intact, or did I broaden one and accidentally swallow useful debug info? (Reviewer P1 burned us once.)
