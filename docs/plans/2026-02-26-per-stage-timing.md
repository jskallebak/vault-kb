# Per-Stage Timing Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Log how long each pipeline stage takes (embed, qdrant, chat) so it's clear where latency comes from.

**Architecture:** Instrument `search()` with `time.perf_counter()` pairs and an `out_timings` mutable-dict parameter. `answer()` passes that dict in, times the chat call itself, then logs one combined line. Direct `/search` calls log their own two-stage line. No new abstractions.

**Tech Stack:** Python stdlib `time.perf_counter`, existing `logger.info()` with `extra={}` dict.

---

### Task 1: Instrument `search()` with per-stage timing

**Files:**
- Modify: `src/retrieve/search.py:73-162`
- Test: `tests/retrieve/test_search_timing.py`

**Background:** `search()` has two network calls: `embed_texts()` (to the embedding model) and `qdrant_client.query_points()` (to Qdrant). We'll time each with `perf_counter` and expose them via an optional `out_timings` dict. A `log` flag lets `answer()` suppress the search log line to avoid double-logging.

**Step 1: Create the test file**

```bash
mkdir -p tests/retrieve
touch tests/retrieve/__init__.py
touch tests/__init__.py
```

Create `tests/retrieve/test_search_timing.py`:

```python
"""Tests for per-stage timing in search()."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.retrieve.search import search


def _make_config():
    cfg = MagicMock()
    cfg.top_k = 3
    cfg.collection_name = "vault"
    cfg.embedding_model = "nomic-embed-text"
    cfg.embedding_base_url = "http://localhost:11434/v1"
    cfg.openai_api_key = "ollama"
    return cfg


def _make_qdrant_client(hits=None):
    client = MagicMock()
    response = MagicMock()
    response.points = hits or []
    client.query_points.return_value = response
    return client


def _make_openai_client():
    return MagicMock()


def test_out_timings_populated():
    """search() populates out_timings with embed_ms and qdrant_ms."""
    with patch("src.retrieve.search.embed_texts", return_value=[[0.1] * 768]):
        timings = {}
        search(
            query="test query",
            qdrant_client=_make_qdrant_client(),
            config=_make_config(),
            openai_client=_make_openai_client(),
            out_timings=timings,
            log=False,
        )
    assert "embed_ms" in timings
    assert "qdrant_ms" in timings
    assert isinstance(timings["embed_ms"], int)
    assert isinstance(timings["qdrant_ms"], int)
    assert timings["embed_ms"] >= 0
    assert timings["qdrant_ms"] >= 0


def test_out_timings_none_does_not_crash():
    """search() works fine when out_timings is not provided."""
    with patch("src.retrieve.search.embed_texts", return_value=[[0.1] * 768]):
        result = search(
            query="test query",
            qdrant_client=_make_qdrant_client(),
            config=_make_config(),
            openai_client=_make_openai_client(),
        )
    assert isinstance(result, list)


def test_log_false_suppresses_log(caplog):
    """search() does not emit a log line when log=False."""
    import logging
    with patch("src.retrieve.search.embed_texts", return_value=[[0.1] * 768]):
        with caplog.at_level(logging.INFO, logger="src.retrieve.search"):
            search(
                query="test query",
                qdrant_client=_make_qdrant_client(),
                config=_make_config(),
                openai_client=_make_openai_client(),
                log=False,
            )
    assert not any("search done" in r.message for r in caplog.records)


def test_log_true_emits_log(caplog):
    """search() emits 'search done' log line when log=True (default)."""
    import logging
    with patch("src.retrieve.search.embed_texts", return_value=[[0.1] * 768]):
        with caplog.at_level(logging.INFO, logger="src.retrieve.search"):
            search(
                query="test query",
                qdrant_client=_make_qdrant_client(),
                config=_make_config(),
                openai_client=_make_openai_client(),
                log=True,
            )
    assert any("search done" in r.message for r in caplog.records)
```

**Step 2: Install pytest if needed and run tests to verify they fail**

```bash
.venv/bin/pip install pytest -q
.venv/bin/pytest tests/retrieve/test_search_timing.py -v
```

Expected: FAIL — `search()` has no `out_timings` or `log` parameters yet.

**Step 3: Implement timing in `search()`**

In `src/retrieve/search.py`, update the function signature at line 73:

```python
def search(
    query: str,
    qdrant_client: QdrantClient,
    config: Config,
    filters: Optional[dict[str, Any]] = None,
    top_k: Optional[int] = None,
    openai_client: Optional[OpenAI] = None,
    out_timings: Optional[dict] = None,
    log: bool = True,
) -> list[dict[str, Any]]:
```

Add `import time` at the top of the file (after `from __future__ import annotations`).

Replace the embed block (lines ~117-121) with:

```python
    _t0 = time.perf_counter()
    try:
        vectors = embed_texts([query], client=openai_client, model=config.embedding_model)
    except Exception as exc:
        logger.error("Failed to embed query", extra={"query": query, "error": str(exc)})
        return []
    _embed_ms = round((time.perf_counter() - _t0) * 1000)
```

Replace the qdrant block (lines ~126-140) with:

```python
    _t1 = time.perf_counter()
    try:
        response = qdrant_client.query_points(
            collection_name=config.collection_name,
            query=query_vector,
            limit=k,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        hits = response.points
    except Exception as exc:
        logger.error(
            "Qdrant search failed",
            extra={"query": query, "error": str(exc)},
        )
        return []
    _qdrant_ms = round((time.perf_counter() - _t1) * 1000)
```

Replace the final `logger.debug(...)` block (lines ~158-161) with:

```python
    if out_timings is not None:
        out_timings["embed_ms"] = _embed_ms
        out_timings["qdrant_ms"] = _qdrant_ms

    if log:
        logger.info(
            "search done",
            extra={
                "embed_ms": _embed_ms,
                "qdrant_ms": _qdrant_ms,
                "total_ms": _embed_ms + _qdrant_ms,
            },
        )
```

**Step 4: Run tests to verify they pass**

```bash
.venv/bin/pytest tests/retrieve/test_search_timing.py -v
```

Expected: 4 PASS.

**Step 5: Commit**

```bash
git add src/retrieve/search.py tests/retrieve/test_search_timing.py tests/retrieve/__init__.py tests/__init__.py
git commit -m "feat: add per-stage timing to search() with out_timings and log params"
```

---

### Task 2: Instrument `answer()` with chat timing and combined log line

**Files:**
- Modify: `src/retrieve/answer.py:55-62` (search call) and `~80-98` (chat call)
- Test: `tests/retrieve/test_answer_timing.py`

**Background:** `answer()` calls `search()` then calls the chat LLM. We pass `out_timings={}` and `log=False` to `search()`, time the chat call ourselves, then emit one combined INFO line. The existing "Answer generated" log line is replaced by the new timing line.

**Step 1: Write the failing test**

Create `tests/retrieve/test_answer_timing.py`:

```python
"""Tests for per-stage timing in answer()."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.retrieve.answer import answer


def _make_config():
    cfg = MagicMock()
    cfg.top_k = 3
    cfg.collection_name = "vault"
    cfg.embedding_model = "nomic-embed-text"
    cfg.embedding_base_url = "http://localhost:11434/v1"
    cfg.chat_base_url = "http://localhost:11434/v1"
    cfg.chat_model = "llama3"
    cfg.openai_api_key = "ollama"
    return cfg


def _make_chunk():
    return {
        "score": 0.9,
        "file_path": "notes/foo.md",
        "title": "Foo",
        "heading": "Bar",
        "chunk_text": "some content",
        "tags": [],
        "chunk_index": 0,
    }


def _make_chat_client(content="the answer"):
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    client.chat.completions.create.return_value = MagicMock(choices=[choice])
    return client


def test_ask_done_log_emitted(caplog):
    """answer() emits 'ask done' with embed_ms, qdrant_ms, chat_ms, total_ms."""
    import logging

    fake_chunks = [_make_chunk()]

    with patch("src.retrieve.answer.search", return_value=fake_chunks) as mock_search:
        # Make search populate out_timings
        def side_effect(*args, **kwargs):
            if kwargs.get("out_timings") is not None:
                kwargs["out_timings"]["embed_ms"] = 10
                kwargs["out_timings"]["qdrant_ms"] = 5
            return fake_chunks

        mock_search.side_effect = side_effect

        with caplog.at_level(logging.INFO, logger="src.retrieve.answer"):
            answer(
                query="what is foo?",
                qdrant_client=MagicMock(),
                openai_client=MagicMock(),
                config=_make_config(),
                chat_client=_make_chat_client(),
            )

    ask_records = [r for r in caplog.records if "ask done" in r.message]
    assert len(ask_records) == 1
    rec = ask_records[0]
    assert hasattr(rec, "embed_ms")
    assert hasattr(rec, "qdrant_ms")
    assert hasattr(rec, "chat_ms")
    assert hasattr(rec, "total_ms")
    assert rec.total_ms == rec.embed_ms + rec.qdrant_ms + rec.chat_ms


def test_search_called_with_log_false():
    """answer() calls search() with log=False to suppress duplicate log line."""
    fake_chunks = [_make_chunk()]

    with patch("src.retrieve.answer.search", return_value=fake_chunks) as mock_search:
        answer(
            query="what is foo?",
            qdrant_client=MagicMock(),
            openai_client=MagicMock(),
            config=_make_config(),
            chat_client=_make_chat_client(),
        )

    call_kwargs = mock_search.call_args.kwargs
    assert call_kwargs.get("log") is False
    assert call_kwargs.get("out_timings") is not None


def test_no_chunks_skips_chat_log(caplog):
    """answer() with no chunks does not emit 'ask done' (no chat was called)."""
    import logging

    with patch("src.retrieve.answer.search", return_value=[]):
        with caplog.at_level(logging.INFO, logger="src.retrieve.answer"):
            answer(
                query="what is foo?",
                qdrant_client=MagicMock(),
                openai_client=MagicMock(),
                config=_make_config(),
            )

    assert not any("ask done" in r.message for r in caplog.records)
```

**Step 2: Run tests to verify they fail**

```bash
.venv/bin/pytest tests/retrieve/test_answer_timing.py -v
```

Expected: FAIL — `answer()` doesn't pass `out_timings`/`log` to `search()` yet, and doesn't log "ask done".

**Step 3: Implement timing in `answer()`**

In `src/retrieve/answer.py`, add `import time` after `from __future__ import annotations`.

Replace the `search()` call (lines ~55-62):

```python
    _timings: dict = {}
    chunks = search(
        query=query,
        qdrant_client=qdrant_client,
        config=config,
        filters=filters,
        top_k=top_k,
        openai_client=openai_client,
        out_timings=_timings,
        log=False,
    )
```

Replace the chat completion block and the final `logger.info("Answer generated", ...)` with:

```python
    _t0 = time.perf_counter()
    try:
        response = chat_client.chat.completions.create(
            model=config.chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
        )
    except Exception as exc:
        logger.error(
            "Chat completion failed",
            extra={"query": query[:80], "error": str(exc)},
        )
        return {
            "answer": "An error occurred while generating the answer.",
            "citations": [],
            "chunks_used": len(chunks),
        }
    _chat_ms = round((time.perf_counter() - _t0) * 1000)

    answer_text = response.choices[0].message.content or ""

    citations: list[dict[str, Any]] = [
        {
            "file_path": c["file_path"],
            "heading": c.get("heading", ""),
            "title": c.get("title", ""),
            "score": c.get("score", 0.0),
        }
        for c in chunks
    ]

    _embed_ms = _timings.get("embed_ms", 0)
    _qdrant_ms = _timings.get("qdrant_ms", 0)
    logger.info(
        "ask done",
        extra={
            "embed_ms": _embed_ms,
            "qdrant_ms": _qdrant_ms,
            "chat_ms": _chat_ms,
            "total_ms": _embed_ms + _qdrant_ms + _chat_ms,
        },
    )
```

**Step 4: Run all tests**

```bash
.venv/bin/pytest tests/ -v
```

Expected: all tests PASS.

**Step 5: Commit**

```bash
git add src/retrieve/answer.py tests/retrieve/test_answer_timing.py
git commit -m "feat: add per-stage timing to answer() — logs embed/qdrant/chat/total ms"
```

---

### Verification

Manually confirm the log output looks right:

```bash
# Start the server
.venv/bin/python -m src.main serve &

# Hit /search — expect one log line: search done embed=Xms qdrant=Yms total=Zms
curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "active projects"}'

# Hit /ask — expect one log line: ask done embed=Xms qdrant=Yms chat=Zms total=Wms
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "active projects"}'

# CLI search — same search done line
.venv/bin/python -m src.main search "active projects"

# CLI ask — same ask done line
.venv/bin/python -m src.main ask "active projects"
```
