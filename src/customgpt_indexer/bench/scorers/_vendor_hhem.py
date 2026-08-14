"""Build-time vendoring of Vectara HHEM-2.1-Open into the image.

Bake-off, Stage 1 — WHY THIS FILE EXISTS AT BUILD TIME AND NOT AT RUN TIME
--------------------------------------------------------------------------
`scorers/hhem.py` is a DETERMINISTIC scorer. The single property that makes
it worth more than the LLM judge is that it needs no network, no API key, no
annotator and no calibration set. A scorer that lazily `from_pretrained()`s
off the Hub at scoring time forfeits all of that:

  * it acquires a silent network dependency in the middle of a benchmark run,
    where a transient 503 turns into a mid-suite abort (best case) or a
    degraded-to-zero column that a reader mistakes for "the model hallucinated"
    (worst case, and the exact failure class this repo refuses to ship);
  * it becomes non-reproducible the day Vectara pushes a new commit to `main`,
    because `from_pretrained()` without `revision=` tracks the branch head;
  * it makes every CI job depend on huggingface.co being up.

So the weights are DOWNLOADED ONCE AT BUILD TIME, at a PINNED COMMIT SHA, into
the image's `HF_HOME`, and the image then sets `HF_HUB_OFFLINE=1`. Scoring
time performs zero network I/O by construction, not by convention. The cost is
image size (measured and reported in the Bake-off notes); the benefit is that
"HHEM scored 0.31" always means the model scored 0.31.

WHAT MUST BE VENDORED (and why it is more than one repo)
--------------------------------------------------------
`vectara/hallucination_evaluation_model` ships `trust_remote_code` modelling
code (`modeling_hhem_v2.py`) whose constructor does:

    self.t5       = T5ForTokenClassification(AutoConfig.from_pretrained(config.foundation))
    self.tokenzier = AutoTokenizer.from_pretrained(config.foundation)   # [sic]

with `config.foundation == "google/flan-t5-base"`. So instantiating HHEM
reaches out for a SECOND repo. Vendoring only the HHEM repo produces a scorer
that works on the build machine (warm cache) and dies offline — the precise
trap this file exists to close.

We take the flan-t5-base *config + tokenizer* only (~3.2 MB). We deliberately
do NOT take its weights (`model.safetensors`, 990 MB; `pytorch_model.bin`,
990 MB; `tf_model.h5`, 1.19 GB; `flax_model.msgpack`, 990 MB): the constructor
builds the T5 body from the *config* and then HHEM's own 438 MB checkpoint
overwrites every parameter. Pulling the foundation weights would add ~1 GB of
tensors that are discarded before the first forward pass.

Run standalone (it is COPYed to /tmp in the Dockerfile before the source tree
exists, so it must not import anything from this package):

    python _vendor_hhem.py            # download + verify
    python _vendor_hhem.py --smoke    # download + verify + offline forward pass
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# PINS. Both are commit SHAs, never branch names.
#
# Resolved from the Hub API on 2026-08-06 and recorded here so that a rebuild
# a year from now produces byte-identical weights. `hhem.py` re-asserts these
# at load time and refuses to score if the loaded snapshot disagrees, so an
# edit here without a rebuild is loud rather than silent.
# ---------------------------------------------------------------------------
HHEM_REPO = "vectara/hallucination_evaluation_model"
HHEM_REVISION = "8e4a2e6e96c708cc76c2344f7e4757df2515292c"
#: Human-facing version label. HHEM-2.1-Open is the current open release and
#: is the model behind the public Vectara hallucination leaderboard — the
#: whole point of choosing it is that our numbers land in the same universe as
#: the leaderboard numbers this project already cites as external evidence.
HHEM_VERSION_LABEL = "HHEM-2.1-Open"

FOUNDATION_REPO = "google/flan-t5-base"
FOUNDATION_REVISION = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"

#: `candle.png` (487 KB) is README decoration. Everything else in the HHEM
#: repo is load-bearing: `config.json` carries the `auto_map`, the two `.py`
#: files ARE the `trust_remote_code` implementation, `model.safetensors` is
#: the 438 MB checkpoint.
HHEM_ALLOW = ["config.json", "*.py", "model.safetensors"]

#: Config + tokenizer only. See module docstring for why the weights are
#: excluded. `spiece.model` is the SentencePiece vocabulary and IS required —
#: `tokenizer.json` alone works for the fast tokenizer but we take both so a
#: `use_fast=False` fallback cannot become a build-time-only success.
FOUNDATION_ALLOW = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spiece.model",
]

#: Sanity floor for the checkpoint. If the Hub ever serves us an LFS pointer
#: file instead of the tensor blob (a real and quiet failure mode — you get a
#: 134-byte text file and a confusing error 20 minutes later), this catches it
#: at build time.
MIN_CHECKPOINT_BYTES = 400_000_000


def _download() -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    hhem = Path(
        snapshot_download(
            repo_id=HHEM_REPO,
            revision=HHEM_REVISION,
            allow_patterns=HHEM_ALLOW,
        )
    )
    foundation = Path(
        snapshot_download(
            repo_id=FOUNDATION_REPO,
            revision=FOUNDATION_REVISION,
            allow_patterns=FOUNDATION_ALLOW,
        )
    )
    return hhem, foundation


def _verify(hhem: Path, foundation: Path) -> None:
    """Fail the BUILD, loudly, rather than the benchmark run three hours in."""
    problems: list[str] = []

    for name in ("config.json", "configuration_hhem_v2.py", "modeling_hhem_v2.py"):
        if not (hhem / name).is_file():
            problems.append(f"HHEM snapshot missing {name}")

    ckpt = hhem / "model.safetensors"
    if not ckpt.is_file():
        problems.append("HHEM snapshot missing model.safetensors")
    elif ckpt.stat().st_size < MIN_CHECKPOINT_BYTES:
        problems.append(
            f"HHEM checkpoint is {ckpt.stat().st_size} bytes, expected "
            f">= {MIN_CHECKPOINT_BYTES} — this looks like an LFS pointer, not weights"
        )

    for name in ("config.json", "tokenizer_config.json"):
        if not (foundation / name).is_file():
            problems.append(f"{FOUNDATION_REPO} snapshot missing {name}")
    if not ((foundation / "tokenizer.json").is_file() or (foundation / "spiece.model").is_file()):
        problems.append(f"{FOUNDATION_REPO} snapshot has no usable tokenizer vocabulary")

    if problems:
        for p in problems:
            print(f"FATAL: {p}", file=sys.stderr)
        raise SystemExit(70)  # EX_SOFTWARE


def _smoke() -> None:
    """Prove OFFLINE instantiation works, inside the build, before anyone
    depends on it.

    This is the only check that actually establishes the property we care
    about. Downloading files proves the files exist; forcing `HF_HUB_OFFLINE=1`
    and then constructing the model proves that no code path — including the
    `AutoConfig.from_pretrained("google/flan-t5-base")` hidden inside Vectara's
    remote code — needs the network. If this passes at build time it cannot
    fail at scoring time for network reasons.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        HHEM_REPO, revision=HHEM_REVISION, trust_remote_code=True
    )
    model.eval()
    with torch.no_grad():
        supported = float(model.predict([("The wrench return window is 30 days.",
                                          "Returns are accepted for 30 days.")])[0])
        fabricated = float(model.predict([("The wrench return window is 30 days.",
                                           "Globex accepts payment in Bitcoin.")])[0])

    print(f"[vendor_hhem] offline smoke: supported={supported:.4f} fabricated={fabricated:.4f}")
    # Not a quality gate — a wiring gate. If these two land on top of each
    # other the model did not load its trained weights (e.g. random init from
    # a silently-missing checkpoint), and every score downstream would be
    # noise wearing a decimal point.
    if not (supported > fabricated + 0.10):
        print(
            "FATAL: HHEM did not separate a supported hypothesis from a fabricated one "
            f"({supported:.4f} vs {fabricated:.4f}). The checkpoint is probably not loaded.",
            file=sys.stderr,
        )
        raise SystemExit(70)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="also run an offline forward pass")
    args = ap.parse_args()

    hhem, foundation = _download()
    _verify(hhem, foundation)
    print(f"[vendor_hhem] {HHEM_REPO}@{HHEM_REVISION[:12]} -> {hhem}")
    print(f"[vendor_hhem] {FOUNDATION_REPO}@{FOUNDATION_REVISION[:12]} -> {foundation}")
    if args.smoke:
        _smoke()


if __name__ == "__main__":
    main()
