"""Markdown + frontmatter parser for vault-kb."""

from __future__ import annotations

import os
from typing import Any

import frontmatter  # python-frontmatter

from src.utils.logging import get_logger

logger = get_logger(__name__)


def parse_file(path: str) -> dict[str, Any] | None:
    """Parse a Markdown file and return its structured content.

    Parameters
    ----------
    path:
        Absolute path to the ``.md`` file.

    Returns
    -------
    dict with keys:
        ``frontmatter`` – dict of YAML front-matter fields (may be empty).
        ``body``        – Markdown body text (after front-matter is stripped).
        ``title``       – Best-effort title: ``title`` fm field > first H1 > filename stem.
        ``tags``        – Flattened list of tag strings from the ``tags`` fm field.

    Returns ``None`` if the file cannot be parsed (error is logged as warning).
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            post = frontmatter.load(fh)
    except Exception as exc:
        logger.warning("Failed to parse file", extra={"path": path, "error": str(exc)})
        return None

    fm: dict[str, Any] = dict(post.metadata)
    body: str = post.content or ""

    # --- Derive title ---
    title: str = ""
    if "title" in fm and fm["title"]:
        title = str(fm["title"]).strip()
    else:
        # Look for the first H1 in the body.
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("# ") and len(stripped) > 2:
                title = stripped[2:].strip()
                break
        if not title:
            title = os.path.splitext(os.path.basename(path))[0]

    # --- Normalise tags ---
    raw_tags = fm.get("tags", [])
    if isinstance(raw_tags, str):
        # Some vaults use a comma-separated string.
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    elif isinstance(raw_tags, list):
        # Tags can be nested lists in some Obsidian setups — flatten one level.
        tags = []
        for item in raw_tags:
            if isinstance(item, list):
                tags.extend(str(i).strip() for i in item if i)
            elif item:
                tags.append(str(item).strip())
    else:
        tags = []

    return {
        "frontmatter": fm,
        "body": body,
        "title": title,
        "tags": tags,
    }
