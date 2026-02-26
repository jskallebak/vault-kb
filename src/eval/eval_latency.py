"""Latency evaluation for the vault-kb search and ask endpoints.

Usage (against a running API server):
    python -m src.eval.eval_latency --url http://localhost:8000 --n 20
    python -m src.eval.eval_latency --url http://localhost:8000 --queries eval/questions.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

import click
import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# Default test queries (used when no JSONL file is supplied)
# ---------------------------------------------------------------------------

_DEFAULT_QUERIES = [
    "What is my morning routine?",
    "How do I take effective meeting notes?",
    "What are my long-term goals for this year?",
    "Explain the Zettelkasten method",
    "What books am I currently reading?",
    "How do I manage my tasks in Obsidian?",
    "What is my weekly review process?",
    "Summarise my notes on time management",
    "What projects am I working on?",
    "How do I use templates in my vault?",
]


def _post_json(url: str, payload: dict, timeout: int = 30) -> dict:
    """Send a JSON POST request and return the parsed response body."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _measure(
    url: str,
    queries: list[str],
    endpoint: str,
    timeout: int,
) -> list[float]:
    """Run *queries* against *endpoint* and return latencies in seconds."""
    latencies: list[float] = []
    full_url = f"{url.rstrip('/')}/{endpoint.lstrip('/')}"

    for query in queries:
        payload = {"query": query}
        t0 = time.perf_counter()
        try:
            _post_json(full_url, payload, timeout=timeout)
        except Exception as exc:
            click.echo(f"  ERROR [{endpoint}] '{query[:50]}': {exc}", err=True)
            continue
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

    return latencies


def _percentile(data: list[float], pct: float) -> float:
    """Return the *pct*-th percentile of *data* (0–100)."""
    if not data:
        return float("nan")
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)


def _print_table(endpoint: str, latencies: list[float]) -> None:
    if not latencies:
        click.echo(f"  {endpoint}: no successful calls.")
        return
    p50 = _percentile(latencies, 50)
    p95 = _percentile(latencies, 95)
    mean = statistics.mean(latencies)
    click.echo(
        f"  {endpoint:<12}  n={len(latencies):>3}  "
        f"mean={mean:.3f}s  p50={p50:.3f}s  p95={p95:.3f}s"
    )


@click.command("eval-latency")
@click.option(
    "--url",
    default="http://localhost:8000",
    show_default=True,
    help="Base URL of the running vault-kb API.",
)
@click.option(
    "--queries",
    "queries_file",
    default=None,
    type=click.Path(exists=False),
    help="Path to a JSONL file with {query, ...} objects.  Uses built-in queries if omitted.",
)
@click.option(
    "--n",
    default=None,
    type=int,
    help="Limit to the first N queries.",
)
@click.option(
    "--skip-ask",
    is_flag=True,
    default=False,
    help="Skip the /ask endpoint (it calls the LLM and is slower).",
)
@click.option(
    "--timeout",
    default=60,
    show_default=True,
    type=int,
    help="Per-request timeout in seconds.",
)
def main(
    url: str,
    queries_file: Optional[str],
    n: Optional[int],
    skip_ask: bool,
    timeout: int,
) -> None:
    """Measure p50/p95 latency for /search and /ask endpoints."""
    # Load queries.
    if queries_file and Path(queries_file).exists():
        queries: list[str] = []
        with open(queries_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    queries.append(obj["query"])
        click.echo(f"Loaded {len(queries)} queries from {queries_file}")
    else:
        queries = _DEFAULT_QUERIES
        click.echo(f"Using {len(queries)} built-in test queries")

    if n:
        queries = queries[:n]

    click.echo(f"Target: {url}   requests: {len(queries)}\n")

    search_latencies = _measure(url, queries, "/search", timeout)
    click.echo("Results:")
    _print_table("/search", search_latencies)

    if not skip_ask:
        ask_latencies = _measure(url, queries, "/ask", timeout)
        _print_table("/ask", ask_latencies)


if __name__ == "__main__":
    main()
