"""Regenerate schemas/init_v1.json from the Pydantic models.

Run:
    docker compose run --rm dev python scripts/export_schema.py
"""
from __future__ import annotations

import json
from pathlib import Path

from customgpt_indexer.models import DocumentMetadata, GenerateRequest, GenerateResult


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "schemas"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://customgpt.ai/schemas/init_v1.json",
        "title": "CustomGPT.ai per-document init.md schema (v1)",
        "description": "Schema bundle: GenerateRequest (input), DocumentMetadata, GenerateResult (output).",
        "$defs": {
            "GenerateRequest": GenerateRequest.model_json_schema(),
            "DocumentMetadata": DocumentMetadata.model_json_schema(),
            "GenerateResult": GenerateResult.model_json_schema(),
        },
    }

    out = out_dir / "init_v1.json"
    out.write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
