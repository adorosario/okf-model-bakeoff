"""Meta-eval orchestrator: load manifest → judge each artifact → save scorecards."""
from __future__ import annotations

import asyncio
import json
import logging
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from customgpt_indexer.meta_eval.judge import (
    judge_artifact,
    render_scorecard_summary,
)
from customgpt_indexer.meta_eval.rubrics import RUBRICS
from customgpt_indexer.settings import settings

log = logging.getLogger(__name__)


class ManifestEntry(BaseModel):
    """One artifact-to-judge entry from the manifest."""

    path: str
    type: str  # must be a key in RUBRICS
    description: str = ""


class Manifest(BaseModel):
    entries: list[ManifestEntry]


def load_manifest(path: Path) -> Manifest:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Manifest.model_validate({"entries": data.get("artifacts") or []})


def _resolve_artifact(entry: ManifestEntry, repo_root: Path) -> tuple[str, str]:
    """Return (display_path, content). Resolves $REPO and $HOME prefixes."""
    raw = entry.path
    if raw.startswith("$REPO/"):
        full = repo_root / raw[len("$REPO/"):]
    elif raw.startswith("~"):
        full = Path(raw).expanduser()
    else:
        full = Path(raw)

    if not full.exists():
        raise FileNotFoundError(f"manifest entry path not found: {full}")
    return str(full), full.read_text(encoding="utf-8")


async def run_meta_eval(
    *,
    manifest_path: Path,
    out_dir: Path,
    tag: str,
    repo_root: Path,
    only_types: list[str] | None = None,
    only_paths: list[str] | None = None,
    concurrency: int = 3,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    entries = manifest.entries
    if only_types:
        entries = [e for e in entries if e.type in set(only_types)]
    if only_paths:
        entries = [e for e in entries if any(p in e.path for p in only_paths)]
    if not entries:
        raise SystemExit("manifest produced 0 entries after filtering")

    run_dir = out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = run_dir / "scorecards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(concurrency)
    started = datetime.now(tz=UTC)

    async def grade(entry: ManifestEntry) -> dict[str, Any]:
        async with sem:
            try:
                rubric = RUBRICS[entry.type]
            except KeyError:
                return {"path": entry.path, "type": entry.type, "status": "error",
                        "error": f"unknown rubric type {entry.type!r}"}
            try:
                display_path, content = _resolve_artifact(entry, repo_root)
            except FileNotFoundError as e:
                return {"path": entry.path, "type": entry.type, "status": "error", "error": str(e)}
            try:
                card = await judge_artifact(
                    artifact_path=display_path,
                    artifact_text=content,
                    rubric=rubric,
                )
            # Stage 0: dropped a dead BLE001 suppression directive here
            # (RUF100) -- unused under the current ruff config and under the
            # proposed one; the handler calls log.exception(), which is
            # exactly the case BLE001 already exempts.
            except Exception as e:
                log.exception("judge failed for %s", display_path)
                return {"path": entry.path, "type": entry.type, "status": "error", "error": str(e)}

            safe_name = display_path.replace("/", "__").lstrip("_") + ".json"
            (cards_dir / safe_name).write_text(card.model_dump_json(indent=2), encoding="utf-8")
            return {
                "path": entry.path,
                "type": entry.type,
                "status": "ok",
                "weighted_score": card.weighted_score,
                "min_criterion_score": card.minimum_criterion_score,
                "passing": card.passing,
                "cost_usd": card.cost_usd,
                "scorecard_file": str(cards_dir / safe_name),
                "summary": render_scorecard_summary(card),
                "weak_criteria": [
                    {"name": c.name, "score": c.score, "fixes": c.recommended_fixes}
                    for c in card.criteria if c.score < 4
                ],
            }

    rows = list(await asyncio.gather(*(grade(e) for e in entries)))
    finished = datetime.now(tz=UTC)

    ok_rows = [r for r in rows if r["status"] == "ok"]
    summary = {
        "tag": tag,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "judge_model": settings.azure_openai_deployment_compose,
        "n_artifacts": len(rows),
        "n_ok": len(ok_rows),
        "n_failed_to_judge": len(rows) - len(ok_rows),
        "n_passing": sum(1 for r in ok_rows if r["passing"]),
        "n_failing": sum(1 for r in ok_rows if not r["passing"]),
        "mean_weighted": round(
            statistics.fmean(r["weighted_score"] for r in ok_rows), 4
        ) if ok_rows else 0.0,
        "min_weighted": round(min(r["weighted_score"] for r in ok_rows), 4) if ok_rows else 0.0,
        "total_cost_usd": round(sum(r["cost_usd"] for r in ok_rows), 4),
        "rows": rows,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8",
    )
    return summary
