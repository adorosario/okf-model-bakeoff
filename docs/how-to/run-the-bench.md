# How to run the bench

*How-to — assumes the stack and your `.env` are configured; runs the full benchmark suite, scores it, and saves a scorecard.*

The bench loads every fixture under `bench/dataset/`, runs each through `run_loop()`, applies deterministic + LLM-judge scorers, and writes a tagged scorecard to `bench/runs/<tag>/`.

## Pre-reqs

- `.env` filled in (`AZURE_OPENAI_MAIN_KEY` for generation; `ANTHROPIC_API_KEY` if you want the cross-model judge).
- The `dev` Compose service can build (the bench runs the loop in-process; it does not POST to the API).

## 1. A first dev run (fast)

```bash
docker compose run --rm dev python -m customgpt_indexer.bench.cli \
  run --tag dev-smoke --skip-judge
```

What this does:

- `--skip-judge`: skips the Anthropic LLM-as-judge calls. Cuts cost to ~$0.05 for the whole suite and runtime to ~30–60s.
- Writes `bench/runs/dev-smoke/scorecard.json` plus per-doc `outputs/<doc_id>.json`.
- Exits non-zero if the suite gate fails (`mean_score >= SUITE_MEAN_GATE` and ≥90% per-doc pass rate and 0 errors).

> Note: the CLI flag is spelled `--no-judge` on argparse but the code calls the field `skip_judge`. Either form works in the README; on the command line use **`--no-judge`**.

The aggregate block is printed to stdout:

```json
{
  "n": 13,
  "n_ok": 13,
  "mean_score": 0.83,
  "doc_gate_pass_rate": 1.0,
  "total_cost_usd": 0.0421,
  "mean_duration_seconds": 11.2
}
```

## 2. A noise-tolerant baseline (recommended for any reportable result)

```bash
docker compose run --rm dev python -m customgpt_indexer.bench.cli \
  run --tag v0.1.0 --trials 3 --concurrency 2
```

What this does:

- Runs each doc 3 times. Per-criterion scores are averaged; `trial_stats[*]` records `{mean, std, min, max, n}`.
- Cuts the LLM-judge noise floor by ~1/√N (we measured p99 per-doc ≈ 0.067 between identical re-runs at `--trials 1`; ≈ 0.039 at `--trials 3`).
- Writes per-trial outputs as `outputs/<doc_id>__trial1.json` … `__trialN.json` plus a `<doc_id>.json` manifest pointing at them. Total cost is summed across trials.

For a publication-grade run use `--trials 5`. Cost scales linearly.

## 3. Inspect a scorecard

```bash
docker compose run --rm dev python -m customgpt_indexer.bench.cli show --tag v0.1.0
```

You get the aggregate block followed by one line per doc:

```
=== Scorecard: v0.1.0 ===
  models: extract=gpt-4.1-mini  compose=gpt-5.5
  judge_skipped: False
  ...
doc_id                                   diff   total  per-criterion
faq_short_001                            easy   0.91 ✓  fait=0.92 cove=0.88 ...
contract_msa_001                         hard   0.79 ✗  fait=0.81 cove=0.65 ...
```

`✓` = passed `DOC_GATE`. `✗` = below it (the row still counts toward the suite mean; the gate determines `suite_passed`).

## 4. Diff two runs (regression check)

```bash
docker compose run --rm dev python -m customgpt_indexer.bench.cli \
  diff --a v0.1.0 --b v0.1.1
```

Per-doc threshold defaults to `0.10` and suite-mean threshold to `0.04` — both tuned above the LLM-judge noise floor we measured (`≈ 0.067` p99 per-doc, `≈ 0.022` suite mean at `--trials 1`). With `--trials 3+` you can tighten them: `--threshold 0.05 --suite-threshold 0.02`.

Exit codes:

| Code | Meaning |
|---|---|
| `0` | No regressions. |
| `2` | At least one per-doc regression OR a suite-mean regression. |

## 5. Score-only (gate an existing run in CI)

```bash
docker compose run --rm dev python -m customgpt_indexer.bench.cli \
  gate --tag v0.1.0 --min-mean 0.85 --min-pass-rate 0.90
```

Exit non-zero if `mean_score < 0.85` or `doc_gate_pass_rate < 0.90` or `n_error > 0`. Use this as the CI step after `run`.

## Output paths

```
bench/runs/<tag>/
├── scorecard.json                    headline metrics + per-doc rows (committed)
├── outputs/<doc_id>.json             GenerateResult per doc (gitignored — may echo source text)
├── outputs/<doc_id>__trialN.json     per-trial GenerateResult (multi-trial only)
└── judge_responses/<doc_id>__<crit>.json   raw judge JSON for `faithfulness` / `coverage` (gitignored)
```

`bench/runs/*/outputs/` and `bench/runs/*/judge_responses/` are gitignored on purpose — Compose can echo source text into `init.md`. Only `scorecard.json` is committed.

## Common errors

| Symptom | Cause | Fix |
|---|---|---|
| `no dataset items in /app/bench/dataset` | Working directory wrong, or dataset missing | Run from repo root; check `bench/dataset/` exists |
| Suite mean drops 0.1+ between runs at `--trials 1` | Judge noise; not a real regression | Re-run with `--trials 3+` before reporting |
| `BadRequestError 404 deployment not found` | Cost-tier maps to a deployment your Azure subscription doesn't have | Check `cost-tiers.md`; pin `--only` to docs known to use deployments you have |
| Gate fails on a single doc | The `documents/<doc_id>` rubric expectation diverges from the LLM's output | Look at `outputs/<doc_id>.json`; revisit the gold answer in `bench/dataset/<doc_id>.gold.yaml` |

## Next

- Calibrate the judge against human ratings before treating its scores as authoritative: `calibrate-the-judge.md`.
- Tune cost vs. quality across runs: `tune-cost-tier.md`.
