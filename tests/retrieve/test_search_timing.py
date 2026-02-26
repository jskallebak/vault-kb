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
