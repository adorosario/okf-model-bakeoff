# Which LLM should generate your OKF / LLM-wiki documents?

Andrej Karpathy published the LLM-wiki pattern as a gist. Google Cloud turned it into
a spec, the Open Knowledge Format. Neither says which model should actually write the
files, and I could not find a published benchmark of that question.

So this is one. **14 models, the same 16 documents, one cross-vendor judge, costs from
a per-call ledger rather than a rate card.** Every number on the
[public results page](https://adorosario.github.io/llm-wiki/) is regenerated from the
scorecards in this repository, and a verifier recomputes all of them — including the
figures inside sentences — before anything publishes.

The result is not the ranking. It is that **six of the fourteen arms are within 0.06 of
each other across a 43.9× price range**, and that the arm most likely to look best on a
leaderboard is the one that failed the most documents.

## The headline

| | mean | doc gate | cost/doc |
|---|---|---|---|
| gpt-5.5 | 0.9073 | 16/16 | $0.2152 |
| gpt-5.6-luna | 0.8953 | 15/16 | **$0.0153** |

Paired over the same 16 documents: **+0.0120, 95% CI [−0.0353, +0.0593]**. The interval
spans zero, so this instrument cannot separate them — at 14× the cost.

At three trials per document (a separate experiment, `r2t3_*`, deliberately not mixed
into the table) the gap is +0.0213 with a 95% CI of [−0.0091, +0.0517]. Still spans zero.

**Read the gate column, not the mean.** `mean_score` averages over the documents an arm
completed, so an arm that fails more can score higher. kimi-k2.6 posts a 0.9023 mean —
over the 5 documents of 16 it did not fail.

## Run it yourself

```bash
cp .env.example .env          # then fill in the keys you actually need (see below)
docker compose build dev

# one arm
docker compose run --rm dev python -m customgpt_indexer.bench.cli \
    run --tag mine_a5 --arm a5-luna --trials 1 --concurrency 4

# the whole sweep
bash scripts/rerun_bakeoff_v2.sh

# regenerate the published claims and check every one against the scorecards
docker compose run --rm --workdir /repo dev python scripts/regen_claim_ledger.py --prefix r2
docker compose run --rm --workdir /repo dev python scripts/verify_public_claims.py
docker compose run --rm --workdir /repo dev python scripts/build_public_dashboard.py --out site/index.html
```

`verify_public_claims.py` exits non-zero if any published figure cannot be recomputed.
That is the gate; there is deliberately no `--force`.

### Credentials

The 14 arms span four providers. You only need keys for the arms you intend to run.

| variable | needed for |
|---|---|
| `AZURE_OPENAI_MAIN_KEY`, `AZURE_OPENAI_MAIN_API` | a0, a1, a3, a6 |
| `OPENAI_API_KEY` | a2, a4, a5 |
| `GEMINI_API_KEY` | a7, a8 |
| `OPENROUTER_API_KEY` | a9, a10, a11, a12, a13 |
| `ANTHROPIC_API_KEY` | **the judge — required for any scored run** |

## What is in here

| path | |
|---|---|
| `bench/dataset/` | the 16 documents: `payload.json` (input) + `gold.yaml` (hand-authored ground truth) |
| `bench/runs/r2_*/scorecard.json` | the 14 arms, one trial per document — the leaderboard |
| `bench/runs/r2t3_*/scorecard.json` | a1 and a5 at three trials — a separate experiment |
| `bench/runs/r1_*` | an earlier sweep, **void from a10 onward**: a DNS outage produced name-resolution errors mid-run. Kept because deleting failed runs is how a benchmark starts lying |
| `config/arms.yaml` | every arm names its models explicitly; the CLI refuses to start a run it cannot prove will use them |
| `social/claim-ledger.json` | every figure cleared for publication. Nothing goes on the page that is not in here |
| `site/index.html` | the generated results page |
| `CORPUS.md` | per-document source and licence |

## What this does not tell you

These are on the results page too, and they are the reason to read it sceptically.

- **The judge has never been calibrated against a human.** It carries 50% of the rubric
  weight, no kappa has ever been computed, and by this project's own gate that makes the
  judged criteria not citable. This is the largest open item in the whole exercise.
- **One trial per document** on the leaderboard. Re-running the same arm moves it by
  more than the gap between the top two.
- **On 4 of the 16 documents the compose model is bypassed** by a tiny-document
  optimisation, and those documents still count in every mean, gate and cost figure.
- **`judge_degraded` fires on a1 and a5** — the two arms the headline compares — meaning
  their faithfulness column is marked non-citable in the scorecards.
- **16 documents, 146,041 source tokens.** Smaller than the enterprise documents this
  pattern is aimed at. Results do not generalise on size without re-measurement.
- **a10-deepseek has no measurement at all.** Its route returned HTTP 404 on all 16
  documents; the model id no longer resolves. It stays in the table as a dead route
  rather than being quietly dropped.

## Provenance

The runs were produced at one commit against a clean tree, judged by
`anthropic:claude-sonnet-4-5-20250929` with a single prompt hash across every arm.

That commit id is **not** in this history: documentation that could not be published was
removed afterwards, which rewrote every commit. The code and corpus were untouched by
that edit, and git tree hashes are content-addressed, so you can check rather than trust:

```bash
git rev-parse HEAD:src            # c822ae57da431e25667d7ad071bf79df5a868e19
git rev-parse HEAD:bench/dataset  # 323cc843ac6656038da7330e52b581414c4ff586
git rev-parse HEAD:config         # f14b58c79ed53a989043c36d7c658850ea2a20c7
```

Because those three trees are the evidence, they are **frozen at the state that produced
the numbers**. One visible consequence: two strings in `settings.py` still carry this
project's pre-publication repo name in an HTTP-Referer header sent to OpenRouter. Fixing
them would change `HEAD:src` and invalidate the anchor above, which is a worse trade than
a cosmetically wrong header. They move on the next re-measurement, not before.

This publication supersedes an earlier one measured on a different corpus. Two documents
in that corpus were internal records that could not be published; they were replaced with
public-domain equivalents and everything was re-measured. The earlier numbers do not
carry over.

## Licence

Apache-2.0 for the code and for the fixtures written here. **The corpus is mixed** — three
US Government public-domain works, two Wikipedia articles under CC BY-SA 4.0, two arXiv
papers under a licence with an open question attached, and eight documents written for
this benchmark. See [CORPUS.md](CORPUS.md). It is not uniformly public domain, and an
earlier version of this work wrongly said it was.
