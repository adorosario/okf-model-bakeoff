# vectorlite

A small, fast, embedded vector index for Python. Pure-Python core, optional Rust acceleration via PyO3.

[![PyPI](https://img.shields.io/pypi/v/vectorlite.svg)](https://pypi.org/project/vectorlite)
[![Build](https://github.com/example/vectorlite/actions/workflows/ci.yml/badge.svg)](https://github.com/example/vectorlite/actions)

> **Status:** v0.4.2 (2026-02-28). API stable for 0.x; 1.0 expected Q3 2026. Production-ready for indexes up to ~10M vectors on commodity hardware.

## Why this exists

Most vector databases assume you have a server. Most server-less alternatives (FAISS, Annoy) make embedding management your problem. vectorlite is the smallest thing that gives you:

- A single `.vli` file you can `git lfs`-pin and version.
- A 50-line API.
- Zero external services. No Redis, no Postgres, no Pinecone account.

It is a deliberately small library. If you need 100M+ vectors, multi-tenant isolation, or distributed sharding, use a real vector database.

## Install

```bash
pip install vectorlite          # pure-Python, works everywhere
pip install vectorlite[rust]    # optional Rust core, ~6x faster on x86_64
```

Wheels are published for cpython 3.10–3.13 on linux-x86_64, linux-arm64, macos-x86_64, macos-arm64, and windows-x86_64.

## 60-second quickstart

```python
from vectorlite import Index

idx = Index(path="docs.vli", dim=1536)
idx.add("doc-1", embedding=[0.1, ...], metadata={"title": "intro"})
idx.add("doc-2", embedding=[0.2, ...], metadata={"title": "guide"})
idx.commit()

results = idx.search([0.1, ...], k=5, filter={"title": {"$contains": "intro"}})
for r in results:
    print(r.id, r.score, r.metadata)
```

## Features

- HNSW index with ef_construction / ef_search tunables
- Optional product quantization (PQ) for memory-constrained deployments
- Metadata filters: `$eq`, `$ne`, `$in`, `$contains`, `$gt`, `$lt`, `$exists`
- Atomic commit (`.vli.tmp` → fsync → rename), so a crash never corrupts the index
- Read-only mode for shared deployments
- mmap loading: index opens in milliseconds even at 10M vectors

## What's NOT supported (deliberately)

- Multi-tenant isolation (use a real database)
- Distributed search (one process, one file)
- Real-time concurrent writes (one writer at a time; readers concurrent with one writer is fine)
- Server protocol (no gRPC, no HTTP)

## Performance

On a 2024 M3 MacBook Air, with 100k 1536-dim float32 vectors:

| Operation | Pure Python | Rust core |
|---|---:|---:|
| `add` (1 vec) | 1.2 ms | 0.18 ms |
| `search` k=10, ef=64 | 11 ms | 1.7 ms |
| `commit` (full rewrite) | 920 ms | 140 ms |
| File size | 612 MB | 612 MB |

Run the bench yourself: `python -m vectorlite.bench --n 100000`.

## Versioning and stability

We follow semver strictly. The on-disk format has a version byte. Old format `.vli` files are auto-migrated on first open in a newer version; we have NEVER required a manual migration step in 0.x and we don't intend to.

The Python API for `Index`, `Index.add`, `Index.search`, `Index.commit` is frozen for 0.x. Internal modules (`vectorlite.codec`, `vectorlite.hnsw`) are not stable and you should not import from them.

## Project status and roadmap

- v0.5 (2026-Q2): live-update HNSW (no `commit` required), better filter pushdown
- v0.6 (2026-Q3): scalar quantization (int8) — should cut file size 4x
- v1.0 (2026-Q4): API freeze, long-term-support release

## Contributing

PRs welcome. Please:
- Open an issue first for non-trivial changes.
- Run `make test` and `make lint` (these run in Docker so you don't need a Rust toolchain locally for most changes).
- Add a changelog entry.

## License

Apache 2.0. See LICENSE.

## Credits

Built by Maya Lin, Devraj Rao, and the rest of the vectorlite team. Inspired by FAISS, hnswlib, and a frustration with running production Pinecone bills.
