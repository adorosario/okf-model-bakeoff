"""Meta-eval CLI: run / show / fixes."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from customgpt_indexer.meta_eval.runner import run_meta_eval

REPO_ROOT = Path("/app")
MANIFEST = REPO_ROOT / "meta_eval_manifest.yaml"
OUT_ROOT = REPO_ROOT / "meta_eval" / "runs"


def _load_summary(tag: str) -> dict:
    p = OUT_ROOT / tag / "summary.json"
    if not p.exists():
        raise SystemExit(f"no summary at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_run(args: argparse.Namespace) -> int:
    summary = asyncio.run(
        run_meta_eval(
            manifest_path=Path(args.manifest),
            out_dir=OUT_ROOT,
            tag=args.tag,
            repo_root=REPO_ROOT,
            only_types=args.types.split(",") if args.types else None,
            only_paths=args.paths.split(",") if args.paths else None,
            concurrency=args.concurrency,
        )
    )
    print(f"\n=== meta-eval run: {args.tag} ===")
    for k in ("n_artifacts", "n_ok", "n_failed_to_judge", "n_passing", "n_failing",
              "mean_weighted", "min_weighted", "total_cost_usd"):
        print(f"  {k:24s}: {summary[k]}")
    print()
    print(f"{'path':60s} {'type':18s} {'score':>6s} {'min':>4s}  status")
    for r in summary["rows"]:
        if r["status"] != "ok":
            print(f"{r['path']:60s} {r['type']:18s}  ERROR  {r.get('error', '')[:60]}")
            continue
        flag = "PASS" if r["passing"] else "FAIL"
        print(
            f"{r['path']:60s} {r['type']:18s}"
            f"  {r['weighted_score']:.3f} {r['min_criterion_score']:>4d}  {flag}"
        )
    return 0 if (summary["n_failing"] == 0 and summary["n_failed_to_judge"] == 0) else 1


def cmd_show(args: argparse.Namespace) -> int:
    sc = _load_summary(args.tag)
    for r in sc["rows"]:
        if r["status"] == "ok":
            print(r["summary"])
            print()
    return 0


def cmd_fixes(args: argparse.Namespace) -> int:
    """Print all recommended fixes from criteria scoring <4."""
    sc = _load_summary(args.tag)
    print(f"=== Recommended fixes from {args.tag} ===\n")
    any_printed = False
    for r in sc["rows"]:
        if r["status"] != "ok" or not r.get("weak_criteria"):
            continue
        any_printed = True
        print(f"--- {r['path']} (score {r['weighted_score']:.3f}) ---")
        for wc in r["weak_criteria"]:
            print(f"  [{wc['score']}/5] {wc['name']}:")
            for fix in wc["fixes"]:
                print(f"    - {fix}")
        print()
    if not any_printed:
        print("(no criteria below 4/5 — nothing to fix)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="customgpt-indexer-meta-eval")
    sp = p.add_subparsers(dest="cmd", required=True)

    p_run = sp.add_parser("run")
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--manifest", default=str(MANIFEST))
    p_run.add_argument("--types", help="comma-separated rubric types")
    p_run.add_argument("--paths", help="comma-separated path substrings")
    p_run.add_argument("--concurrency", type=int, default=3)
    p_run.set_defaults(func=cmd_run)

    p_show = sp.add_parser("show")
    p_show.add_argument("--tag", required=True)
    p_show.set_defaults(func=cmd_show)

    p_fixes = sp.add_parser("fixes")
    p_fixes.add_argument("--tag", required=True)
    p_fixes.set_defaults(func=cmd_fixes)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
