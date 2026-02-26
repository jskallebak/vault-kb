# Design: Per-Stage Timing Logged Inline

**Date:** 2026-02-26
**Status:** Approved

## Goal

Log how long each pipeline stage takes so it's clear whether latency comes from the embedding model, Qdrant, or the LLM.

## Target output

```
INFO  search done  embed=42ms qdrant=8ms total=50ms
INFO  ask done     embed=42ms qdrant=8ms chat=1240ms total=1290ms
```

## Scope

- `/search` endpoint and `search` CLI command — 2 stages: embed, qdrant
- `/ask` endpoint and `ask` CLI command — 3 stages: embed, qdrant, chat

Sync/index operations are out of scope.

## Approach

Instrument with plain `time.perf_counter()` pairs at the call site inside `search()` and `answer()`. No new abstractions.

## Changes

### `src/retrieve/search.py`

Add two parameters:

- `out_timings: dict | None = None` — mutable dict populated in-place with `embed_ms` and `qdrant_ms`. Callers that want timings pass `{}`.
- `log: bool = True` — when `False`, suppresses the search log line (used when called from `answer()` to avoid a duplicate line).

Wrap each stage:

```python
t0 = time.perf_counter()
vectors = embed_texts(...)
embed_ms = round((time.perf_counter() - t0) * 1000)

t1 = time.perf_counter()
hits = qdrant_client.query_points(...)
qdrant_ms = round((time.perf_counter() - t1) * 1000)

if out_timings is not None:
    out_timings.update(embed_ms=embed_ms, qdrant_ms=qdrant_ms)

if log:
    logger.info("search done", extra={"embed_ms": embed_ms, "qdrant_ms": qdrant_ms, "total_ms": embed_ms + qdrant_ms})
```

### `src/retrieve/answer.py`

Pass a timings dict into `search()` and time the chat call:

```python
timings = {}
chunks = search(..., out_timings=timings, log=False)

t0 = time.perf_counter()
response = chat_client.chat.completions.create(...)
chat_ms = round((time.perf_counter() - t0) * 1000)

total_ms = timings.get("embed_ms", 0) + timings.get("qdrant_ms", 0) + chat_ms
logger.info("ask done", extra={**timings, "chat_ms": chat_ms, "total_ms": total_ms})
```

## Why not a context manager?

Only 4 measurement points across 2 files. A `Timer` utility would add a file and an import for no meaningful benefit at this scale.

## Why not return a tuple from `search()`?

Would break all existing callers (CLI, tests). The mutable out-dict pattern is a minimal-impact alternative that keeps the return type unchanged.
