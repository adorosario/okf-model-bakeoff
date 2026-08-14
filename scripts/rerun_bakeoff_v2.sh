#!/usr/bin/env bash
# Re-run all 14 bake-off arms against the SANITISED corpus.
#
# Why this exists: two of the 16 gold documents were real internal meetings and
# had to be replaced with public-domain equivalents before the repo could be
# open-sourced. Every published scorecard was computed over the tainted 16, so
# every arm has to be re-measured or the public numbers cannot be reproduced
# from the public corpus.
#
# Execution parameters are pinned to the published run so the delta is
# attributable to the corpus swap and nothing else:
#   trials      = 1     (provenance.execution.trials)
#   concurrency = 4     (provenance.execution.concurrency)
#   judge       = anthropic:claude-sonnet-4-5-20250929, prompt 12d7ddaaf799
#
# a4-41nano is `ship: false` and needs --allow-unshippable-arm, exactly as the
# published run did.
#
# Usage:  bash scripts/rerun_bakeoff_v2.sh
set -uo pipefail

cd "$(dirname "$0")/.."

PREFIX="${PREFIX:-v2}"
LOG_DIR="bench/runs/_rerun_logs"
mkdir -p "$LOG_DIR"

ARMS=(
  a0-gpt41mini-gpt41
  a1-shipped-xhigh
  a2-4o-mini
  a3-5nano
  a4-41nano
  a5-luna
  a6-54nano
  a7-gemini25fl
  a8-gemini31fl
  a9-qwen37flash
  a10-deepseekv4flash
  a11-seed16flash
  a12-qwen332b
  a13-kimik26
)

SUMMARY="$LOG_DIR/summary.tsv"
: > "$SUMMARY"
printf 'arm\tstatus\tmean\tdoc_gate\tcost_usd\tmean_sec\tn_ok\tn_err\n' >> "$SUMMARY"

echo "=== bake-off re-run on sanitised corpus: ${#ARMS[@]} arms ==="
date -u +"start %Y-%m-%dT%H:%M:%SZ"

for arm in "${ARMS[@]}"; do
  tag="${PREFIX}_${arm}"
  extra=""
  [ "$arm" = "a4-41nano" ] && extra="--allow-unshippable-arm"

  echo ""
  echo "--- $tag ---"
  date -u +"  begin %H:%M:%SZ"

  docker compose run --rm dev python -m customgpt_indexer.bench.cli run \
      --tag "$tag" --arm "$arm" --trials 1 --concurrency 4 $extra \
      > "$LOG_DIR/${tag}.log" 2>&1
  rc=$?

  card="bench/runs/${tag}/scorecard.json"
  if [ -f "$card" ]; then
    # IFS=tab, NOT default whitespace: `total_cost_usd` is null whenever a row
    # crashed mid-document (the aggregate refuses to claim a precise total it
    # cannot support). Under default IFS an empty field collapses and every
    # later value shifts left, so a null cost silently reprints mean_duration
    # as the cost and n_err as n_ok. That misread a whole sweep once already.
    IFS=$'\t' read -r mean gate cost lb secs nok nerr < <(
      jq -r '[.aggregate.mean_score, .aggregate.doc_gate_pass_rate,
              (.aggregate.total_cost_usd // "null"),
              (.aggregate.total_cost_usd_lower_bound // "?"),
              .aggregate.mean_duration_seconds,
              .aggregate.n_ok, .aggregate.n_error] | @tsv' "$card"
    )
    # A non-zero rc is EXPECTED for arms that fail the suite gate - that is a
    # result, not an infrastructure failure. Record it, do not abort the sweep.
    status="ok"; [ "$rc" -ne 0 ] && status="gate_fail(rc=$rc)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$arm" "$status" "$mean" "$gate" "$cost" "$secs" "$nok" "$nerr" >> "$SUMMARY"
    echo "  $status  mean=$mean gate=$gate cost=\$$cost ${secs}s n_ok=$nok n_err=$nerr"
  else
    printf '%s\tNO_SCORECARD(rc=%s)\t-\t-\t-\t-\t-\t-\n' "$arm" "$rc" >> "$SUMMARY"
    echo "  NO SCORECARD (rc=$rc) - see $LOG_DIR/${tag}.log"
  fi
  date -u +"  end   %H:%M:%SZ"
done

echo ""
echo "=== done ==="
date -u +"finish %Y-%m-%dT%H:%M:%SZ"
column -t -s $'\t' "$SUMMARY"
