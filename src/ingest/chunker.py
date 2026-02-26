"""Text chunker for vault-kb.

Strategy
--------
1. Split the document body by headings (## and ###) to produce *sections*.
   Each section carries its heading label.
2. Within each section, further split by token count using a sliding window
   approach (target ``chunk_tokens`` with ``chunk_overlap`` overlap).
3. Assign a stable ``content_hash`` to each chunk so the indexer can detect
   unchanged chunks without re-embedding.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import tiktoken

from src.utils.logging import get_logger

logger = get_logger(__name__)

# The tokeniser used by all OpenAI embedding models we support.
_ENCODING_NAME = "cl100k_base"

# Regex that matches a Markdown heading of level 2 or 3 at the start of a line.
_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)


def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(_ENCODING_NAME)


def _token_count(text: str, enc: tiktoken.Encoding) -> int:
    return len(enc.encode(text))


def _split_by_tokens(
    text: str,
    target: int,
    overlap: int,
    enc: tiktoken.Encoding,
) -> list[str]:
    """Split *text* into overlapping token-bounded windows.

    Returns a list of text strings.  Each window has at most *target* tokens.
    Consecutive windows share *overlap* tokens at the boundary.
    """
    tokens = enc.encode(text)
    if not tokens:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + target, len(tokens))
        window_tokens = tokens[start:end]
        chunk_text = enc.decode(window_tokens)
        if chunk_text.strip():
            chunks.append(chunk_text)
        if end >= len(tokens):
            break
        start += target - overlap
    return chunks


def _split_into_sections(body: str) -> list[tuple[str, str]]:
    """Split the Markdown body by H2/H3 headings.

    Returns a list of ``(heading_label, section_text)`` tuples.
    The leading section before any heading gets the label ``""`` (document
    root) and is included only if it contains non-whitespace content.
    """
    sections: list[tuple[str, str]] = []
    matches = list(_HEADING_RE.finditer(body))

    if not matches:
        # No headings — treat the entire body as one section.
        return [("", body)]

    # Text before the first heading.
    pre = body[: matches[0].start()].strip()
    if pre:
        sections.append(("", pre))

    for i, match in enumerate(matches):
        heading_label = match.group(2).strip()
        section_start = match.end()
        section_end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        section_text = body[section_start:section_end].strip()
        sections.append((heading_label, section_text))

    return sections


def chunk_document(
    doc: dict[str, Any],
    file_path: str,
    chunk_tokens: int = 700,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """Split *doc* into overlapping token-bounded chunks.

    Parameters
    ----------
    doc:
        The parsed document dict returned by :func:`src.ingest.parser.parse_file`.
    file_path:
        Absolute path to the source file (stored in each chunk payload).
    chunk_tokens:
        Target maximum token count per chunk.
    chunk_overlap:
        Number of tokens shared between adjacent chunks within a section.

    Returns
    -------
    List of chunk dicts with keys:
        ``file_path``, ``title``, ``heading``, ``chunk_index``,
        ``chunk_text``, ``tags``, ``content_hash``.
    """
    body: str = doc.get("body", "")
    title: str = doc.get("title", "")
    tags: list[str] = doc.get("tags", [])

    if not body.strip():
        logger.debug("Skipping empty body", extra={"file_path": file_path})
        return []

    enc = _get_encoding()
    sections = _split_into_sections(body)

    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for heading, section_text in sections:
        if not section_text.strip():
            continue

        # Prepend the heading into the first token window so that the text
        # carries semantic context even when sections are read in isolation.
        prefixed = f"{heading}\n\n{section_text}" if heading else section_text

        windows = _split_by_tokens(prefixed, chunk_tokens, chunk_overlap, enc)
        if not windows:
            continue

        for window in windows:
            content_hash = hashlib.sha256(window.encode("utf-8")).hexdigest()
            chunks.append(
                {
                    "file_path": file_path,
                    "title": title,
                    "heading": heading,
                    "chunk_index": chunk_index,
                    "chunk_text": window,
                    "tags": tags,
                    "content_hash": content_hash,
                }
            )
            chunk_index += 1

    logger.debug(
        "Chunked document",
        extra={"file_path": file_path, "num_chunks": len(chunks)},
    )
    return chunks
