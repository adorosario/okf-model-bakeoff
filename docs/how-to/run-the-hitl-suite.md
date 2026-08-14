# How to run the HITL verification suite

*How-to — submit a curated set of real documents to a running indexer stack, poll each task to terminal status, and produce a side-by-side `input ⟷ init.md` review report a human can eyeball.*

Use this when you've changed the loop, prompts, or schema and want a "does it still produce sensible artefacts on real documents?" check before shipping. The suite is deliberately not a unit test — it talks to the live API, costs real Azure dollars (unless cached), and asks a human reviewer to render a verdict in `VERDICT.md`. Pair it with the test suite, don't replace it.

The runner is `scripts/hitl_run.py`. Per-run output lands in `hitl/runs/<run_id>/`; that path is gitignored (`hitl/runs/`). The `hitl/templates/` directory is tracked.

## Pre-reqs

- The full stack running locally (`docker compose up -d` brings up API, worker, and Redis).
- `.env` populated with Azure keys and at least one entry in `INDEXER_API_KEYS`.
- `data/documents/` populated with the documents the runner pulls from. The default sample set is built by `build_sample()` in `scripts/hitl_run.py`; check there for the current slugs and source paths.

## Procedure

### 1. Bring the stack up

```bash
docker compose up -d                            # api + worker + redis
curl -fsS http://localhost:8000/health          # → {"status":"ok"}
```

If `/health` doesn't return 200, fix that first — the runner refuses to start otherwise.

### 2. Configure the runner's environment

The runner reads two environment variables:

| Var | Default | What it's for |
|---|---|---|
| `INDEXER_API_BASE` | `http://localhost:8000` | Where to POST `/tasks` and poll `/tasks/{id}`. Inside `docker compose run --rm dev`, set this to `http://api:8000` so the request goes over the compose network. |
| `INDEXER_API_KEY` | `dev-localhost-test-key` | One of the entries in your `INDEXER_API_KEYS` allowlist. Sent as `X-API-Key`. |

### 3. Run the suite

The script needs `python-docx` and `pymupdf` (transitive on the project's dev image) and a route to the API service. The simplest invocation runs it inside the `dev` container, on the compose network, against the live `api` service:

```bash
docker compose run --rm \
  -e INDEXER_API_BASE=http://api:8000 \
  -e INDEXER_API_KEY=dev-localhost-test-key \
  dev python scripts/hitl_run.py
```

Useful flags:

- `--out <dir>` — write reports to a specific directory instead of `hitl/runs/<UTC-timestamp>`.
- `--only <slugs>` — comma-separated substrings of doc slugs to run a subset (e.g. `--only sales-memo,acid-test`).
- `--timeout <s>` — per-doc terminal-poll timeout. Default 240 s.
- `--no-cache` — invalidate the Redis idempotency cache for each submission. Forces a fresh LLM run; costs ~$0.10/doc on the default `xhigh` tier. Use this when you're verifying behavior changes, not when you're iterating on the report renderer.
- `--require-fresh` — treat any cache-replay result as an assertion failure. Pairs naturally with `--no-cache`.

### 4. View the reports

After the run completes, the output directory contains:

```
hitl/runs/<run_id>/
  manifest.json                  run-wide summary (statuses, costs, cache_hit, assertions)
  index.html                     landing page with status table + links
  VERDICT.md                     reviewer template (fill this in)
  <slug>/
    input.txt                    what was submitted
    result.json                  full GenerateResult payload
    report.html                  side-by-side input ⟷ init.md + metadata panel
    assertions.json              programmatic checks evaluated post-poll
```

Open `index.html` in any browser to see the run table; click into a row for the side-by-side report.

#### Serving the reports over HTTP

Browsers refuse to render `file:///…/report.html` correctly when the page references sibling files (the per-doc reports do). Run any static-file server in the run directory:

```bash
cd hitl/runs/<run_id>/
python -m http.server 8000
# open http://localhost:8000/index.html in your browser
```

On a remote VM, port-forward the server's port to your laptop and open `http://<forward-host>:<port>/index.html`. The exact mechanism depends on your VM setup (SSH tunnels, IDE port forwarding, ChromeOS `cr forward`, etc.) — any of them work as long as the browser hits the static-file server, not the file system.

### 5. Render a verdict

Edit `VERDICT.md` in the run directory. The template asks for one verdict per doc (`pass` / `fail` / `flag`) plus a one-paragraph summary of what you saw. This is the human input that complements the programmatic assertions in `assertions.json`. Commit your verdict somewhere durable if the run is one you want to refer back to — the `hitl/runs/` directory itself is gitignored.

## Common failures

### `! API unreachable at http://api:8000`

You're running the script outside the compose network and `INDEXER_API_BASE` still points at `api:8000`. Either run inside `docker compose run --rm dev` or set `INDEXER_API_BASE=http://localhost:8000`.

### `! /health returned 401`

The API has auth on but the runner's key isn't in the allowlist. Check `INDEXER_API_KEYS` in the running API container's environment matches the `INDEXER_API_KEY` you passed to the runner.

### Docs all complete in <1 s with `cache_hit: true`

The idempotency cache is serving the previous run. If you actually wanted fresh LLM calls (e.g. you're verifying a prompt change), re-run with `--no-cache`. If `--require-fresh` was passed, those results are already counted as assertion failures.

### `final_status: failed` with `(redacted)` error

The redaction layer (`tasks._redact_worker_text`) intentionally strips Azure URLs / API keys from the surfaced error. Check the worker log for the unredacted traceback:

```bash
docker compose logs --tail=200 worker
```

## Where to look

- `scripts/hitl_run.py` — the runner. `build_sample()` is where the curated doc set is defined; add new specs there.
- `hitl/templates/` — tracked templates the runner pulls from when shaping the report HTML.
- `hitl/runs/` — gitignored; per-run output lands here.
- `../reference/api.md` — the API contract the runner is exercising.

## Related

- `run-the-ui.md` — the operator console. Useful for one-off submissions; the HITL suite is for batch verification.
- `run-the-bench.md` — the benchmark harness. The bench is the automated grader; the HITL suite is the human-in-the-loop check.
