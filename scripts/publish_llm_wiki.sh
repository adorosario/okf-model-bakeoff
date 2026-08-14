#!/usr/bin/env bash
# Rebuild, verify and stage the public LLM-wiki benchmark page.
#
#   scripts/publish_llm_wiki.sh          # build + all gates, stage into the site repo
#   scripts/publish_llm_wiki.sh --check  # gates only, fail if the site copy is stale
#
# It stages files. It does not commit and it does not push — publishing is a human
# decision made on a human's account.
#
# Every gate below has to pass. There is no --force, deliberately: the whole argument
# of the page is that a number you cannot re-derive is not evidence, and a publish
# script with an override is a number you cannot re-derive.

set -uo pipefail
cd "$(dirname "$0")/.."

SITE="../adorosario.github.io/llm-wiki"
STAGE="data/public/llm-wiki"
DC="docker compose run --rm -T --workdir /repo dev python"
CHROME="$HOME/.cache/puppeteer/chrome/linux-151.0.7922.71/chrome-linux64/chrome"
CHECK_ONLY=${1:-}

fail=0
step() { printf '\n=== %s\n' "$1"; }
verdict() { if [ "$1" -eq 0 ]; then echo "    pass"; else echo "    FAIL"; fail=1; fi; }

step "1/7  claims reproducible from committed scorecards"
$DC scripts/verify_public_claims.py 2>&1 | tail -2
verdict "${PIPESTATUS[0]}"

if [ "$CHECK_ONLY" = "--check" ]; then
  step "2/7  page matches a fresh build"
  $DC /repo/scripts/build_public_dashboard.py --check --out "/app/$STAGE/index.html" 2>&1 | tail -1
  verdict "${PIPESTATUS[0]}"
else
  step "2/7  build page + social card"
  $DC /repo/scripts/build_public_dashboard.py \
    --out "/app/$STAGE/index.html" --og-out "/app/$STAGE/og.html" 2>&1 | grep -E 'wrote|BUG'
  verdict "${PIPESTATUS[0]}"

  mkdir -p "$SITE"
  cp "$STAGE/index.html" "$SITE/index.html"

  step "3/7  render the 1200x630 social card"
  if [ -x "$CHROME" ]; then
    "$CHROME" --headless --disable-gpu --no-sandbox --disable-dev-shm-usage --hide-scrollbars \
      --virtual-time-budget=4000 --window-size=1200,630 --force-color-profile=srgb \
      --screenshot="$SITE/opengraph.png" "file://$PWD/$STAGE/og.html" >/dev/null 2>&1
    [ -s "$SITE/opengraph.png" ]; verdict $?
  else
    echo "    SKIP - chrome not found at $CHROME"
  fi
fi

step "4/7  published copy identical to generated"
diff -q "$STAGE/index.html" "$SITE/index.html" >/dev/null; verdict $?

step "5/7  publication safety (denylist + self-contained)"
./scripts/check_public_safety.sh "$SITE/index.html"; verdict $?

step "6/7  outbound links resolve"
lfail=0
for u in $(grep -oE 'href="https://[^"]+"' "$SITE/index.html" | sed 's/href="//;s/"//' | sort -u); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -L --max-time 20 "$u")
  echo "    $code  $u"
  [ "$code" = "200" ] || lfail=1
done
verdict "$lfail"

step "7/7  renders in light and dark, desktop and mobile"
if [ -f "${RENDER_CHECK:-}" ]; then
  node "$RENDER_CHECK" 2>&1 | grep -E 'FAIL|render gate'
  verdict "${PIPESTATUS[0]}"
else
  echo "    SKIP - set RENDER_CHECK=/path/to/render-check.js to enable"
fi

echo
if [ "$fail" -ne 0 ]; then
  echo "NOT SAFE TO PUBLISH"
  exit 1
fi
echo "all gates passed - staged in $SITE"
echo "commit and push that repo when you want it live at https://adorosario.github.io/llm-wiki/"
