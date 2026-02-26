"""Hashing utilities for vault-kb."""

from __future__ import annotations

import hashlib
import uuid


def file_hash(path: str) -> str:
    """Return the SHA-256 hex digest of the file at *path*.

    Reads the file in 64 KiB chunks to keep memory usage bounded even for
    large Markdown files.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(65536)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def chunk_id(
    file_path: str,
    heading: str,
    chunk_index: int,
    chunk_text: str,
) -> str:
    """Return a stable, deterministic UUID-v5 for a chunk.

    The UUID is derived from the SHA-256 of the concatenation of the four
    identifying fields so that the same chunk always gets the same ID,
    enabling idempotent upserts into Qdrant.
    """
    raw = "\x00".join(
        [
            file_path,
            heading,
            str(chunk_index),
            chunk_text,
        ]
    )
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    # Fold the 32-byte digest into a UUID-like 16-byte value.
    folded = bytes(a ^ b for a, b in zip(digest[:16], digest[16:]))
    return str(uuid.UUID(bytes=folded))
