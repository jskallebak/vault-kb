"""Grounded answer generation for vault-kb."""

from __future__ import annotations

import time
from typing import Any, Optional

from openai import OpenAI
from qdrant_client import QdrantClient

from src.config import Config
from src.retrieve.prompts import SYSTEM_PROMPT, build_context_prompt
from src.retrieve.search import search
from src.utils.logging import get_logger

logger = get_logger(__name__)


def answer(
    query: str,
    qdrant_client: QdrantClient,
    openai_client: OpenAI,
    config: Config,
    filters: Optional[dict[str, Any]] = None,
    top_k: Optional[int] = None,
    chat_client: Optional[OpenAI] = None,
    _out_timings: Optional[dict] = None,
) -> dict[str, Any]:
    """Retrieve relevant chunks and generate a grounded answer.

    Parameters
    ----------
    query:
        The user's natural-language question.
    qdrant_client:
        Initialised Qdrant client.
    openai_client:
        Initialised OpenAI client (used for embeddings).
    config:
        Runtime configuration (chat model, top_k, …).
    filters:
        Optional metadata filters forwarded to :func:`search`.
    top_k:
        Override the default ``config.top_k`` for the retrieval step.
    chat_client:
        Optional pre-built OpenAI client for chat completions. When provided,
        avoids creating a new client on every call. Falls back to constructing
        one from config if not supplied.

    Returns
    -------
    dict with keys:
        ``answer``      – the model's answer string.
        ``citations``   – list of citation dicts (file_path, heading, title, score).
        ``chunks_used`` – number of context chunks provided to the model.
    """
    _timings: dict[str, Any] = {}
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

    if not chunks:
        logger.warning("No chunks retrieved for query", extra={"query": query[:80]})
        return {
            "answer": "I don't know based on my knowledge base.",
            "citations": [],
            "chunks_used": 0,
        }

    user_message = build_context_prompt(chunks, query)

    if chat_client is None:
        chat_client = OpenAI(
            base_url=config.chat_base_url,
            api_key=config.openai_api_key or "ollama",
        )

    _chat_start = time.perf_counter()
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
    _chat_ms = round((time.perf_counter() - _chat_start) * 1000)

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
    if _out_timings is not None:
        _out_timings["embed_ms"] = _embed_ms
        _out_timings["qdrant_ms"] = _qdrant_ms
        _out_timings["chat_ms"] = _chat_ms
        _out_timings["total_ms"] = _embed_ms + _qdrant_ms + _chat_ms
    logger.info(
        "ask done",
        extra={
            "embed_ms": _embed_ms,
            "qdrant_ms": _qdrant_ms,
            "chat_ms": _chat_ms,
            "total_ms": _embed_ms + _qdrant_ms + _chat_ms,
        },
    )
    return {
        "answer": answer_text,
        "citations": citations,
        "chunks_used": len(chunks),
    }
