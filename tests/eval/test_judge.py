"""Tests for the LLM judge."""
from __future__ import annotations

from unittest.mock import MagicMock

from src.eval.judge import judge_answer


def _make_chat_client(content: str) -> MagicMock:
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    client.chat.completions.create.return_value = MagicMock(choices=[choice])
    return client


def test_parses_integer_rating():
    """judge_answer() extracts the first integer from the model response."""
    client = _make_chat_client("Rating: 4\nThe answer is accurate.")
    score, reason = judge_answer(
        query="What is my morning routine?",
        answer="You wake at 6am and exercise.",
        chat_client=client,
        model="kimi-k2.5:cloud",
    )
    assert score == 4
    assert isinstance(reason, str)


def test_parses_bare_integer():
    """judge_answer() handles a response that is just a number."""
    client = _make_chat_client("3")
    score, reason = judge_answer(
        query="test query",
        answer="test answer",
        chat_client=client,
        model="kimi-k2.5:cloud",
    )
    assert score == 3


def test_invalid_response_returns_zero():
    """judge_answer() returns score=0 when no integer is found."""
    client = _make_chat_client("I cannot rate this.")
    score, reason = judge_answer(
        query="test query",
        answer="test answer",
        chat_client=client,
        model="kimi-k2.5:cloud",
    )
    assert score == 0
    assert "parse" in reason.lower()


def test_prompt_contains_query_and_answer():
    """judge_answer() includes query and answer in the prompt sent to the model."""
    client = _make_chat_client("5")
    judge_answer(
        query="unique-query-string",
        answer="unique-answer-string",
        chat_client=client,
        model="kimi-k2.5:cloud",
    )
    call_args = client.chat.completions.create.call_args
    messages = call_args.kwargs["messages"]
    full_text = " ".join(m["content"] for m in messages)
    assert "unique-query-string" in full_text
    assert "unique-answer-string" in full_text
