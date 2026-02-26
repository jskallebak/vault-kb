"""Tests for per-stage timing in answer()."""
from __future__ import annotations

import logging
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
    fake_chunks = [_make_chunk()]

    with patch("src.retrieve.answer.search", return_value=fake_chunks) as mock_search:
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
    with patch("src.retrieve.answer.search", return_value=[]):
        with caplog.at_level(logging.INFO, logger="src.retrieve.answer"):
            answer(
                query="what is foo?",
                qdrant_client=MagicMock(),
                openai_client=MagicMock(),
                config=_make_config(),
            )

    assert not any("ask done" in r.message for r in caplog.records)
