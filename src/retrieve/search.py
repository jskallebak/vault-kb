"""Vector search against Qdrant for vault-kb."""

from __future__ import annotations

import time
from typing import Any, Optional

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.config import Config
from src.ingest.embeddings import embed_texts
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _build_filter(filters: dict[str, Any]) -> Optional[qmodels.Filter]:
    """Translate a simple filter dict into a Qdrant :class:`Filter`.

    Supported keys
    --------------
    ``tags`` : list[str]
        Match chunks that have ANY of these tags (OR logic).
    ``folder`` : str
        Match chunks whose ``file_path`` starts with this prefix.
    ``file_path`` : str
        Exact match on the ``file_path`` payload field.
    """
    if not filters:
        return None

    conditions: list[qmodels.Condition] = []

    if "tags" in filters and filters["tags"]:
        tag_list = filters["tags"]
        if isinstance(tag_list, str):
            tag_list = [tag_list]
        tag_conditions = [
            qmodels.FieldCondition(
                key="tags",
                match=qmodels.MatchValue(value=tag),
            )
            for tag in tag_list
        ]
        if len(tag_conditions) == 1:
            conditions.append(tag_conditions[0])
        else:
            conditions.append(qmodels.Filter(should=tag_conditions))

    if "folder" in filters and filters["folder"]:
        conditions.append(
            qmodels.FieldCondition(
                key="file_path",
                match=qmodels.MatchText(text=filters["folder"]),
            )
        )

    if "file_path" in filters and filters["file_path"]:
        conditions.append(
            qmodels.FieldCondition(
                key="file_path",
                match=qmodels.MatchValue(value=filters["file_path"]),
            )
        )

    if not conditions:
        return None

    return qmodels.Filter(must=conditions)


def search(
    query: str,
    qdrant_client: QdrantClient,
    config: Config,
    filters: Optional[dict[str, Any]] = None,
    top_k: Optional[int] = None,
    openai_client: Optional[OpenAI] = None,
    out_timings: Optional[dict[str, Any]] = None,
    log: bool = True,
) -> list[dict[str, Any]]:
    """Embed *query* and retrieve the top-k most similar chunks from Qdrant.

    Parameters
    ----------
    query:
        The natural-language search query.
    qdrant_client:
        Initialised Qdrant client.
    config:
        Runtime configuration (embedding model, collection name, top_k).
    filters:
        Optional metadata filters (see :func:`_build_filter`).
    top_k:
        Override the default ``config.top_k`` for this call.
    openai_client:
        Optional pre-built OpenAI client (for dependency injection).
    out_timings:
        Optional dict to receive per-stage timing data. When provided,
        populated with ``embed_ms`` and ``qdrant_ms`` (int, milliseconds).
        Initialised to 0 before each stage; updated with real values on
        the success path. Partial values (embed_ms set, qdrant_ms=0) are
        possible if Qdrant fails.
    log:
        When ``True`` (default), emit a structured ``INFO`` log line with
        ``embed_ms``, ``qdrant_ms``, and ``total_ms``. Pass ``False`` when
        calling from ``answer()`` to avoid a duplicate log line.

    Returns
    -------
    List of result dicts, each containing:
        ``score``     – cosine similarity score (0–1).
        ``file_path`` – source file path.
        ``title``     – document title.
        ``heading``   – section heading.
        ``chunk_text``– the chunk text.
        ``tags``      – list of tags.
        ``chunk_index``– position of the chunk within the file.
    """
    if openai_client is None:
        openai_client = OpenAI(
            base_url=config.embedding_base_url,
            api_key=config.openai_api_key or "ollama",
        )

    k = top_k if top_k is not None else config.top_k

    if out_timings is not None:
        out_timings["embed_ms"] = 0
        out_timings["qdrant_ms"] = 0

    _t0 = time.perf_counter()
    try:
        vectors = embed_texts([query], client=openai_client, model=config.embedding_model)
    except Exception as exc:
        logger.error("Failed to embed query", extra={"query": query, "error": str(exc)})
        return []
    _embed_ms = round((time.perf_counter() - _t0) * 1000)

    query_vector = vectors[0]
    qdrant_filter = _build_filter(filters or {})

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

    results: list[dict[str, Any]] = []
    for hit in hits:
        payload = hit.payload or {}
        results.append(
            {
                "score": hit.score,
                "file_path": payload.get("file_path", ""),
                "title": payload.get("title", ""),
                "heading": payload.get("heading", ""),
                "chunk_text": payload.get("chunk_text", ""),
                "tags": payload.get("tags", []),
                "chunk_index": payload.get("chunk_index", 0),
                "content_hash": payload.get("content_hash", ""),
            }
        )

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

    return results
