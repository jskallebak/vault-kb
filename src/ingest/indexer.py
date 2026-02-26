"""Qdrant indexing operations for vault-kb."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.config import Config
from src.ingest.chunker import chunk_document
from src.ingest.embeddings import embed_texts
from src.ingest.parser import parse_file
from src.sync.state_store import StateStore
from src.utils.hashing import chunk_id, file_hash
from src.utils.logging import get_logger

logger = get_logger(__name__)


def ensure_collection(client: QdrantClient, config: Config) -> None:
    """Create the Qdrant collection if it does not already exist."""
    existing = {c.name for c in client.get_collections().collections}
    if config.collection_name not in existing:
        client.create_collection(
            collection_name=config.collection_name,
            vectors_config=qmodels.VectorParams(
                size=config.vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        )
        logger.info(
            "Created Qdrant collection",
            extra={"collection": config.collection_name},
        )
    else:
        logger.debug(
            "Qdrant collection already exists",
            extra={"collection": config.collection_name},
        )


def index_file(
    path: str,
    qdrant_client: QdrantClient,
    state_store: StateStore,
    config: Config,
    openai_client: OpenAI | None = None,
) -> None:
    """Parse, chunk, embed and upsert all chunks for *path* into Qdrant.

    On success the sync state is updated in SQLite.  On any error the
    exception is logged and the file is skipped (no state is written).

    Parameters
    ----------
    path:
        Absolute path to the ``.md`` file.
    qdrant_client:
        Initialised Qdrant client.
    state_store:
        Open SQLite state store.
    config:
        Runtime configuration.
    openai_client:
        Optional pre-built OpenAI client (used for testing / dependency
        injection).  If ``None`` a new one is created from the environment.
    """
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        logger.warning("File disappeared before indexing", extra={"path": path})
        return

    # Check file size limit.
    max_bytes = config.max_file_mb * 1024 * 1024
    if stat.st_size > max_bytes:
        logger.warning(
            "File exceeds size limit — skipping",
            extra={"path": path, "size_mb": stat.st_size / 1024 / 1024},
        )
        return

    try:
        content_hash = file_hash(path)
    except Exception as exc:
        logger.warning(
            "Could not hash file", extra={"path": path, "error": str(exc)}
        )
        return

    doc = parse_file(path)
    if doc is None:
        state_store.upsert(
            path=path,
            mtime=stat.st_mtime,
            size=stat.st_size,
            content_hash=content_hash,
            status="error",
        )
        return

    chunks = chunk_document(
        doc,
        file_path=path,
        chunk_tokens=config.chunk_tokens,
        chunk_overlap=config.chunk_overlap,
    )

    if not chunks:
        logger.debug("No chunks produced — skipping", extra={"path": path})
        state_store.upsert(
            path=path,
            mtime=stat.st_mtime,
            size=stat.st_size,
            content_hash=content_hash,
            status="empty",
        )
        return

    # Embed all chunk texts in one batched call.
    texts = [c["chunk_text"] for c in chunks]
    try:
        if openai_client is None:
            openai_client = OpenAI(
                base_url=config.embedding_base_url,
                api_key=config.openai_api_key or "ollama",
            )
        vectors = embed_texts(texts, client=openai_client, model=config.embedding_model)
    except Exception as exc:
        logger.error(
            "Embedding failed — skipping file",
            extra={"path": path, "error": str(exc)},
        )
        return

    # Build Qdrant points.
    points: list[qmodels.PointStruct] = []
    for chunk, vector in zip(chunks, vectors):
        point_id = chunk_id(
            file_path=chunk["file_path"],
            heading=chunk["heading"],
            chunk_index=chunk["chunk_index"],
            chunk_text=chunk["chunk_text"],
        )
        payload: dict[str, Any] = {
            "file_path": chunk["file_path"],
            "title": chunk["title"],
            "heading": chunk["heading"],
            "chunk_index": chunk["chunk_index"],
            "chunk_text": chunk["chunk_text"],
            "tags": chunk["tags"],
            "content_hash": chunk["content_hash"],
        }
        points.append(
            qmodels.PointStruct(id=point_id, vector=vector, payload=payload)
        )

    # First remove any stale vectors for this file, then upsert fresh ones.
    # This handles the case where the number of chunks has changed.
    _delete_vectors_for_file(path, qdrant_client, config)

    try:
        qdrant_client.upsert(
            collection_name=config.collection_name,
            points=points,
            wait=True,
        )
    except Exception as exc:
        logger.error(
            "Qdrant upsert failed",
            extra={"path": path, "num_points": len(points), "error": str(exc)},
        )
        return

    state_store.upsert(
        path=path,
        mtime=stat.st_mtime,
        size=stat.st_size,
        content_hash=content_hash,
        status="indexed",
    )
    logger.info(
        "Indexed file",
        extra={"path": path, "chunks": len(chunks)},
    )


def _delete_vectors_for_file(
    path: str,
    qdrant_client: QdrantClient,
    config: Config,
) -> None:
    """Delete all Qdrant points whose ``file_path`` payload matches *path*."""
    try:
        qdrant_client.delete(
            collection_name=config.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="file_path",
                            match=qmodels.MatchValue(value=path),
                        )
                    ]
                )
            ),
            wait=True,
        )
    except Exception as exc:
        # Log but don't abort — the upsert will overwrite duplicates anyway.
        logger.warning(
            "Could not delete old vectors for file",
            extra={"path": path, "error": str(exc)},
        )


def delete_file(
    path: str,
    qdrant_client: QdrantClient,
    state_store: StateStore,
    config: Config,
) -> None:
    """Remove all Qdrant vectors and sync state for a deleted file.

    Parameters
    ----------
    path:
        Absolute path of the file that was deleted from the vault.
    """
    _delete_vectors_for_file(path, qdrant_client, config)
    state_store.mark_deleted(path)
    logger.info("Deleted file from index", extra={"path": path})
