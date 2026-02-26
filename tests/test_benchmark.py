"""Tests for the benchmark CLI command."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from src.main import cli


def _make_answer_result(embed_ms=100, qdrant_ms=5, chat_ms=500):
    def _answer(*args, **kwargs):
        out = kwargs.get("_out_timings")
        if out is not None:
            out["embed_ms"] = embed_ms
            out["qdrant_ms"] = qdrant_ms
            out["chat_ms"] = chat_ms
            out["total_ms"] = embed_ms + qdrant_ms + chat_ms
        return {
            "answer": "Test answer text.",
            "citations": [],
            "chunks_used": 3,
        }
    return _answer


def test_benchmark_runs_each_model(tmp_path):
    """benchmark command runs queries for each model and prints a table."""
    queries_file = tmp_path / "q.jsonl"
    queries_file.write_text('{"query": "test question"}\n')

    runner = CliRunner()
    with patch("src.main._make_qdrant", return_value=MagicMock()), \
         patch("src.main._make_openai", return_value=MagicMock()), \
         patch("src.main.rag_answer", side_effect=_make_answer_result()), \
         patch("src.main.judge_answer", return_value=(4, "Good answer.")):
        result = runner.invoke(cli, [
            "benchmark",
            "--models", "phi4:14b,llama3.2:1b",
            "--judge", "kimi-k2.5:cloud",
            "--queries", str(queries_file),
        ])

    assert result.exit_code == 0
    assert "phi4:14b" in result.output
    assert "llama3.2:1b" in result.output
    assert "4.0" in result.output  # quality score


def test_benchmark_uses_default_queries(tmp_path):
    """benchmark uses eval/questions.jsonl when --queries not provided."""
    runner = CliRunner()
    with patch("src.main._make_qdrant", return_value=MagicMock()), \
         patch("src.main._make_openai", return_value=MagicMock()), \
         patch("src.main.rag_answer", side_effect=_make_answer_result()), \
         patch("src.main.judge_answer", return_value=(3, "Okay.")), \
         patch("src.main._DEFAULT_QUESTIONS_PATH", str(tmp_path / "q.jsonl")):
        # Write a minimal questions file
        (tmp_path / "q.jsonl").write_text('{"query": "what is my routine?"}\n')
        result = runner.invoke(cli, [
            "benchmark",
            "--models", "phi4:14b",
            "--judge", "kimi-k2.5:cloud",
            "--n", "1",
        ])

    assert result.exit_code == 0
    assert "phi4:14b" in result.output
