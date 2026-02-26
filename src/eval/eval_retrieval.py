"""Retrieval relevance evaluation for vault-kb.

For each query in the dataset, this script checks whether any of the
``expected_sources`` appear in the top-5 retrieved results.

Dataset format (JSONL, one JSON object per line):
    {"query": "...", "expected_sources": ["relative/path.md", ...]}

Usage:
    python -m src.eval.eval_retrieval
    python -m src.eval.eval_retrieval --dataset eval/questions.jsonl --top-k 5
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click
from openai import OpenAI
from qdrant_client import QdrantClient

from src.config import load_config
from src.retrieve.search import search as rag_search
from src.utils.logging import configure_logging, get_logger

_DEFAULT_DATASET = "eval/questions.jsonl"

logger = get_logger(__name__)


def _load_dataset(path: str) -> list[dict]:
    """Load evaluation examples from a JSONL file."""
    examples: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def _source_match(expected_sources: list[str], results: list[dict]) -> bool:
    """Return True if any expected source appears in the result file_paths."""
    result_paths = {r["file_path"] for r in results}
    for expected in expected_sources:
        # Support partial matches (relative path within absolute result path).
        for result_path in result_paths:
            if expected in result_path or result_path.endswith(expected):
                return True
    return False


@click.command("eval-retrieval")
@click.option(
    "--dataset",
    default=_DEFAULT_DATASET,
    show_default=True,
    type=click.Path(),
    help="Path to the JSONL evaluation dataset.",
)
@click.option(
    "--top-k",
    default=5,
    show_default=True,
    type=int,
    help="Number of results to retrieve per query.",
)
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=False),
    help="Optional path to a custom config.yaml.",
)
def main(dataset: str, top_k: int, config_path: Optional[str]) -> None:
    """Evaluate retrieval relevance against a labelled dataset."""
    cfg = load_config(config_path)
    configure_logging(cfg.log_level)

    dataset_path = Path(dataset)
    if not dataset_path.exists():
        click.echo(f"Dataset file not found: {dataset}", err=True)
        sys.exit(1)

    examples = _load_dataset(str(dataset_path))
    if not examples:
        click.echo("Dataset is empty.", err=True)
        sys.exit(1)

    qdrant = QdrantClient(url=cfg.qdrant_url)
    openai = OpenAI(api_key=cfg.openai_api_key)

    hits = 0
    total = len(examples)

    click.echo(f"\nEvaluating {total} queries  (top-k={top_k})\n")
    click.echo(f"{'#':<4} {'Hit':<5} {'Query':<55} Expected sources")
    click.echo("-" * 100)

    for i, example in enumerate(examples, 1):
        query = example["query"]
        expected = example.get("expected_sources", [])

        try:
            results = rag_search(
                query=query,
                qdrant_client=qdrant,
                config=cfg,
                top_k=top_k,
                openai_client=openai,
            )
        except Exception as exc:
            logger.error("Search failed", extra={"query": query, "error": str(exc)})
            results = []

        is_hit = _source_match(expected, results) if expected else False
        if expected:
            hits += (1 if is_hit else 0)

        hit_str = "YES" if is_hit else ("N/A" if not expected else "NO")
        query_display = query[:53] + ".." if len(query) > 55 else query
        sources_display = ", ".join(expected) if expected else "(none)"
        click.echo(f"{i:<4} {hit_str:<5} {query_display:<55} {sources_display}")

        # Show what was actually retrieved for debugging.
        for j, r in enumerate(results[:top_k], 1):
            click.echo(
                f"     [{j}] score={r['score']:.3f}  {r['file_path']}"
            )

    click.echo("\n" + "=" * 100)
    labelled = sum(1 for e in examples if e.get("expected_sources"))
    if labelled > 0:
        relevance_pct = hits / labelled * 100
        click.echo(
            f"Top-{top_k} relevance: {hits}/{labelled} = {relevance_pct:.1f}%"
        )
    else:
        click.echo("No labelled examples with expected_sources — cannot compute relevance.")


if __name__ == "__main__":
    main()
