# How to run the operator UI

*How-to — point a browser at the operator console for an indexer stack you have running locally. Assumes the stack runs already (otherwise see `../tutorials/01-quickstart.md` first).*

The repo ships an operator console at `http://<api>:8000/` that lets you submit documents, watch the 4-step loop run, inspect `init.md` output, and browse benchmark scorecards.

This page covers running it on:

1. The locked-down dev VM (the canonical setup) → `cr forward` to your
   ChromeOS laptop's Chrome
2. A local laptop with full network access
3. A future shared deployment (security posture notes only)

## 1. On the dev VM (recommended)

```bash
# 1. From the VM tmux session, in this repo:
cd ~/repos/customgpt-file-indexer-poc
docker compose up -d            # redis + api + worker

# 2. Confirm the API is healthy:
curl -fsS http://localhost:8000/health      # → {"status":"ok"}

# 3. From your laptop terminal (Crostini / new tab):
cr forward 8000

# 4. In Chrome on ChromeOS:
#    http://penguin.linux.test:8000/
```

The API and the UI are served from the **same port**. The FastAPI app
mounts `frontend/` at `/` via `StaticFiles(html=True)`; the same uvicorn
process serves `/tasks`, `/health`, etc.

To watch logs while clicking around:

```bash
docker compose logs -f api worker
```

To restart after editing `src/`:

```bash
# uvicorn --reload picks up Python changes automatically.
# But when you change frontend/, no restart is needed — it's static.
```

## 2. On a local laptop with network access

Same first three steps, then in your browser open `http://localhost:8000/`.
Skip `cr forward`.

## 3. On a shared deployment — DO NOT do this without a BFF

> **Security gap, documented.** As of v0.1.0 the browser sends the
> `X-API-Key` header directly. For dev-localhost-only this is fine — the
> key (`dev-localhost-test-key`) never leaves the machine. For any
> deployment where multiple humans share the URL, this leaks the API key
> to every browser that hits `/`.
>
> Before sharing the UI beyond a single dev box, add a thin BFF: keep
> `INDEXER_API_KEYS` server-side, expose `/ui-api/*` routes that proxy
> to the real API surface, and authenticate the **user** at the BFF layer
> (OAuth, SSO, or a per-user signed cookie). See `SECURITY.md` for the
> threat-model entry.

## Troubleshooting

### `cr forward 8000` works but the page is blank
- Check that `frontend/` exists in this repo and contains an `index.html`.
  If not, the UI hasn't been generated yet — see
  `design/brief.md` for the Claude Design workflow.

### API returns 401 / 403 from the browser
- Open browser devtools → Network. The UI reads the API key from
  `localStorage.indexerApiKey`. If empty, click the lock icon in the
  top-right and paste your dev key. Default `dev-localhost-test-key`.

### `/tasks` list is empty after submitting
- The history view depends on Redis result keys. Confirm Redis is up:
  `docker compose ps redis` should show `(healthy)`. If you `docker
  compose down -v` you wiped the Redis volume and history along with it.

### Submit hangs at "queued"
- The worker is wedged or the Celery queue is full. Check:
  `docker compose logs worker --tail=100`. A common cause is Azure
  rate-limiting; the worker will retry with exponential backoff.

### CORS errors in the browser console
- You shouldn't see any — the UI is same-origin with the API. If you
  do, you're running the UI from a different host (e.g. you opened
  `frontend/index.html` from the file system). Always reach the UI via
  `http://localhost:8000/` (or `http://penguin.linux.test:8000/`).

## What lives where

| Path                                | What                                            |
|-------------------------------------|-------------------------------------------------|
| `frontend/`                         | Built UI bundle from Claude Design handoff      |
| `frontend/index.html`               | Single-page entry — served at `/`               |
| `src/customgpt_indexer/api.py`      | FastAPI app — mounts `frontend/` at `/`         |
| `design/brand/`                     | Org-level brand pack (uploaded once to claude.ai) |
| `design/brief.md`                   | Project-level prompt for Claude Design          |
| `docs/how-to/run-the-ui.md`         | This file                                        |

## Related docs

- `docs/tutorials/01-quickstart.md` — 60-second backend-only setup
- `docs/reference/api.md` — full API surface
- `SECURITY.md` — threat model, including the BFF gap
- `design/brief.md` — what to paste into Claude Design
