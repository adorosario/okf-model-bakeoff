# Bench CLI Reference

*Reference — every subcommand of `python -m customgpt_indexer.bench.cli`. Source: `src/customgpt_indexer/bench/cli.py`.*

The CLI is the only entry point to the bench. It runs in-process (no API round-trip), so it needs the same `.env` as the worker. All paths are container-relative; the Compose mount maps `bench/` → `/app/bench/`.

```
docker compose run --rm dev python -m customgpt_indexer.bench.cli <subcommand> [args]
```

Five subcommands: `run`, `show`, `diff`, `gate`, `calibrate-template`, `calibrate`.

## `run` — execute the suite

```
run --tag <tag> [--no-judge] [--only A,B,C] [--concurrency 2] [--trials 1]
```

| Arg | Default | Meaning |
|---|---|---|
| `--tag` | required | Subdirectory of `bench/runs/` to write into. |
| `--no-judge` | `False` | Skip LLM-as-judge scorers (faithfulness, coverage). Cuts cost ~80%. |
| `--only` | `""` | Comma-separated `doc_id`s to limit the run. |
| `--concurrency` | `2` | Asyncio semaphore for `_run_one` calls. Higher = more parallel Azure traffic. |
| `--trials` | `1` | Run each doc N times; aggregate mean+std per criterion. Use 3–5 for noise-tolerant baselines. |

Outputs to `bench/runs/<tag>/`:

- `scorecard.json` — committed; the headline result.
- `outputs/<doc_id>.json` — per-doc `GenerateResult`, gitignored (may echo source text). Multi-trial runs write `outputs/<doc_id>__trialN.json` plus a `<doc_id>.json` manifest.
- `judge_responses/<doc_id>__<criterion>.json` — raw judge JSON for `faithfulness` and `coverage`. Gitignored.

**Exit codes:**

| Code | Meaning |
|---|---|
| `0` | Suite passed: `mean_score >= SUITE_MEAN_GATE (0.85)`, `doc_gate_pass_rate >= 0.90`, `n_error == 0`. |
| `1` | Suite failed any of the above. |

## `show` — pretty-print a scorecard

```
show --tag <tag>
```

| Arg | Default | Meaning |
|---|---|---|
| `--tag` | required | Reads `bench/runs/<tag>/scorecard.json`. |

Prints the deployment metadata, aggregate block, the suite_passed flag, and one row per doc with a check / cross next to its `weighted_total`. Exit 0 if the file loaded.

## `diff` — regression report between two scorecards

```
diff --a <tag-a> --b <tag-b> [--threshold 0.10] [--suite-threshold 0.04]
```

| Arg | Default | Meaning |
|---|---|---|
| `--a` | required | Earlier scorecard tag. |
| `--b` | required | Later scorecard tag. |
| `--threshold` | `0.10` | Per-doc regression threshold. Set above the `--trials 1` LLM-judge p99 noise floor (`≈ 0.067`). With `--trials 3+`, tighten to `~0.05`. |
| `--suite-threshold` | `0.04` | Suite-mean regression threshold. Default is above the measured suite-mean noise floor (`≈ 0.022`). |

Per-doc deltas above `+threshold` are flagged "improved"; below `-threshold` are flagged regressions. Suite-mean delta below `-suite_threshold` flips the global verdict.

**Exit codes:**

| Code | Meaning |
|---|---|
| `0` | No per-doc regressions AND no suite-mean regression. |
| `2` | At least one regression above thresholds. |

## `gate` — pass/fail an existing run for CI

```
gate --tag <tag> [--min-mean 0.85] [--min-pass-rate 0.90]
```

| Arg | Default | Meaning |
|---|---|---|
| `--tag` | required | Scorecard to evaluate. |
| `--min-mean` | `0.85` | Required `aggregate.mean_score`. |
| `--min-pass-rate` | `0.90` | Required `aggregate.doc_gate_pass_rate`. |

Also requires `aggregate.n_error == 0`. Exits **0** on pass, **1** on fail. Use this in CI after `run`.

## `calibrate-template` — emit a starter calibration YAML

```
calibrate-template --criterion <name> --out <path>
```

| Arg | Default | Meaning |
|---|---|---|
| `--criterion` | required | Rubric criterion name (`faithfulness`, `coverage`, `metadata_accuracy`, etc. — see `src/customgpt_indexer/bench/rubric.py:WEIGHTS`). |
| `--out` | required | Where to write the YAML. Convention: `bench/calibration/<criterion>.yaml`. |

Writes a stub with the rubric anchors and a single placeholder item. The annotator fills it in. Exit 0.

## `calibrate` — measure judge ↔ human kappa

```
calibrate --criterion <name> --tag <tag> [--calibration-file <path>]
```

| Arg | Default | Meaning |
|---|---|---|
| `--criterion` | required | Which rubric criterion's judge scores to compare. |
| `--tag` | required | Bench run whose scorecard contains the judge scores. |
| `--calibration-file` | `bench/calibration/<criterion>.yaml` | Override the YAML location. |

Loads the YAML, looks up each item's `criteria[name=<criterion>].score` from `bench/runs/<tag>/scorecard.json`, computes Cohen's quadratic-weighted kappa, prints a verdict, and saves the result to `bench/runs/<tag>/calibration/<criterion>.json`.

**Exit codes:**

| Code | Meaning |
|---|---|
| `0` | `kappa >= 0.60` (publishable) AND `kappa` is not `nan`. |
| `1` | `kappa < 0.60` OR `kappa == nan` (degenerate set; see F13 in `calibrate.py`). |

Items in the YAML whose `doc_id` isn't in the scorecard are skipped (printed at the bottom of the report).

## Constants the CLI uses

From `src/customgpt_indexer/bench/rubric.py`:

```
WEIGHTS:
  faithfulness        0.25
  coverage            0.25
  metadata_accuracy   0.20
  anti_hallucination  0.10
  format_compliance   0.10
  citation_validity   0.05
  token_efficiency    0.05

DOC_GATE         = 0.75   # per-doc passing score
SUITE_MEAN_GATE  = 0.85   # suite-level passing mean
```

From `src/customgpt_indexer/bench/calibrate.py`:

```
KAPPA_GATE_PUBLISHABLE   = 0.60
KAPPA_GATE_AUTHORITATIVE = 0.80
```

## Next

- The recipe: `../how-to/run-the-bench.md`.
- The calibration recipe: `../how-to/calibrate-the-judge.md`.
- Why kappa, why these gates: `../explanation/llm-judge-and-calibration.md`.
