"""OpenAI embedding helpers for vault-kb."""

from __future__ import annotations

import time
from typing import List

import openai
from openai import OpenAI

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Maximum texts per API call (OpenAI limit is 2048, keep conservative).
_BATCH_SIZE = 512

# Exponential backoff settings (manual implementation — avoids extra dep).
_MAX_RETRIES = 6
_BASE_DELAY = 1.0  # seconds
_MAX_DELAY = 64.0  # seconds


def _embed_batch_with_retry(
    client: OpenAI,
    texts: list[str],
    model: str,
) -> list[list[float]]:
    """Call the OpenAI embeddings endpoint for a single batch with retries."""
    delay = _BASE_DELAY
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = client.embeddings.create(input=texts, model=model)
            # Sort by index to guarantee ordering (API does not guarantee it).
            items = sorted(response.data, key=lambda e: e.index)
            return [item.embedding for item in items]
        except openai.RateLimitError as exc:
            if attempt == _MAX_RETRIES:
                raise
            logger.warning(
                "Rate limited by OpenAI — backing off",
                extra={"attempt": attempt, "delay": delay, "error": str(exc)},
            )
            time.sleep(delay)
            delay = min(delay * 2, _MAX_DELAY)
        except openai.APIStatusError as exc:
            # Retry on 5xx server errors.
            if exc.status_code and exc.status_code >= 500 and attempt < _MAX_RETRIES:
                logger.warning(
                    "OpenAI server error — retrying",
                    extra={
                        "attempt": attempt,
                        "status": exc.status_code,
                        "delay": delay,
                    },
                )
                time.sleep(delay)
                delay = min(delay * 2, _MAX_DELAY)
            else:
                raise
    # Should never reach here.
    raise RuntimeError("Exhausted retries calling OpenAI embeddings API")


def embed_texts(
    texts: List[str],
    *,
    client: OpenAI | None = None,
    model: str = "mxbai-embed-large:latest",
    base_url: str | None = None,
) -> List[List[float]]:
    """Embed *texts* via an OpenAI-compatible embeddings endpoint.

    Parameters
    ----------
    texts:
        List of strings to embed.  Empty strings are replaced with a single
        space to avoid API errors.
    client:
        An already-constructed :class:`openai.OpenAI` instance.  If ``None``,
        a new client is created pointing at *base_url*.
    model:
        Embedding model name (e.g. ``mxbai-embed-large:latest`` for Ollama).
    base_url:
        Base URL for the embeddings endpoint.  Defaults to
        ``http://localhost:11434/v1`` (Ollama).  Ignored when *client* is
        provided.

    Returns
    -------
    A list of float vectors in the same order as *texts*.
    """
    if not texts:
        return []

    if client is None:
        client = OpenAI(
            base_url=base_url or "http://localhost:11434/v1",
            api_key="ollama",  # Ollama ignores the key but the field is required
        )

    # Replace empty strings — the API rejects them.
    sanitised = [t if t.strip() else " " for t in texts]

    all_embeddings: list[list[float]] = []
    for batch_start in range(0, len(sanitised), _BATCH_SIZE):
        batch = sanitised[batch_start : batch_start + _BATCH_SIZE]
        logger.debug(
            "Embedding batch",
            extra={
                "batch_start": batch_start,
                "batch_size": len(batch),
                "model": model,
            },
        )
        embeddings = _embed_batch_with_retry(client, batch, model)
        all_embeddings.extend(embeddings)

    return all_embeddings
