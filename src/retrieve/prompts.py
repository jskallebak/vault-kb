"""Prompt templates for grounded RAG answers in vault-kb."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """\
You are a knowledgeable assistant that answers questions strictly based on the
context retrieved from the user's personal knowledge base (an Obsidian vault).

Rules you MUST follow:
1. Answer ONLY using information explicitly present in the numbered context
   blocks provided below.  Do NOT use any prior knowledge or facts not found
   in the context.
2. For every claim you make, cite the source using the format
   [source: <file_path>, heading: "<heading>"].  Include the citation
   immediately after the sentence it supports.
3. If the context does not contain enough information to answer the question,
   respond with exactly:
   "I don't know based on my knowledge base."
   Do not speculate, guess, or add qualifiers like "possibly" or "I think".
4. Do not reveal that you are working from retrieved context snippets — just
   answer naturally while obeying the citation requirement.
5. Be concise.  Prefer bullet points for lists.  Do not pad the answer.
"""


def build_context_prompt(chunks: list[dict[str, Any]], query: str) -> str:
    """Format retrieved *chunks* and *query* into the user message.

    Each chunk is rendered as a numbered block so the model can reference
    context items unambiguously.

    Parameters
    ----------
    chunks:
        List of chunk dicts as returned by :func:`src.retrieve.search.search`.
        Required keys: ``chunk_text``, ``file_path``, ``heading``, ``title``.
    query:
        The user's original question.

    Returns
    -------
    A formatted string to be sent as the ``user`` message.
    """
    context_blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        heading = chunk.get("heading") or "(no heading)"
        file_path = chunk.get("file_path", "unknown")
        title = chunk.get("title", "")
        text = chunk.get("chunk_text", "")
        block = (
            f"[{i}] File: {file_path}\n"
            f"    Title: {title}\n"
            f"    Heading: {heading}\n"
            f"    ---\n"
            f"    {text.strip()}"
        )
        context_blocks.append(block)

    context_str = "\n\n".join(context_blocks)
    return (
        f"Context from knowledge base:\n\n"
        f"{context_str}\n\n"
        f"---\n"
        f"Question: {query}"
    )
