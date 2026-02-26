"""vault-kb entry point: CLI (click) + FastAPI application.

Usage examples
--------------
CLI:
    python -m src.main sync --full
    python -m src.main sync --incremental
    python -m src.main watch
    python -m src.main search "how do I set up a daily note?"
    python -m src.main ask "What is my morning routine?"

API server:
    python -m src.main serve          # starts uvicorn on API_HOST:API_PORT
"""

from __future__ import annotations

import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import click
import uvicorn
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel
from qdrant_client import QdrantClient

from src.config import load_config
from src.ingest.indexer import delete_file, ensure_collection, index_file
from src.retrieve.answer import answer as rag_answer
from src.retrieve.search import search as rag_search
from src.sync.scanner import find_changes, scan_vault
from src.sync.state_store import StateStore
from src.sync.watcher import VaultWatcher
from src.utils.logging import configure_logging, get_logger

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

_cfg = load_config()
configure_logging(_cfg.log_level)
logger = get_logger(__name__)


def _make_qdrant() -> QdrantClient:
    return QdrantClient(url=_cfg.qdrant_url)


def _make_openai() -> OpenAI:
    return OpenAI(
        base_url=_cfg.embedding_base_url,
        api_key=_cfg.openai_api_key or "ollama",
    )


def _make_state_store() -> StateStore:
    return StateStore(_cfg.sqlite_path)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

_qdrant: QdrantClient | None = None
_embed_client: OpenAI | None = None
_chat_client: OpenAI | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _qdrant, _embed_client, _chat_client
    _qdrant = _make_qdrant()
    _embed_client = _make_openai()
    _chat_client = OpenAI(
        base_url=_cfg.chat_base_url,
        api_key=_cfg.openai_api_key or "ollama",
    )
    yield


app = FastAPI(
    title="vault-kb",
    description="Local Obsidian vault RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 8
    filters: Optional[dict[str, Any]] = None


class SearchResult(BaseModel):
    score: float
    file_path: str
    title: str
    heading: str
    chunk_text: str
    tags: list[str]
    chunk_index: int


class SearchResponse(BaseModel):
    results: list[SearchResult]
    query: str
    total: int


class AskRequest(BaseModel):
    query: str
    filters: Optional[dict[str, Any]] = None


class Citation(BaseModel):
    file_path: str
    heading: str
    title: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    chunks_used: int
    query: str


class HealthResponse(BaseModel):
    status: str
    collection: str
    qdrant_url: str


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health status."""
    try:
        _qdrant.get_collections()
        status = "ok"
    except Exception as exc:
        logger.warning("Health check: Qdrant unavailable", extra={"error": str(exc)})
        status = "qdrant_unavailable"
    return HealthResponse(
        status=status,
        collection=_cfg.collection_name,
        qdrant_url=_cfg.qdrant_url,
    )


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest) -> SearchResponse:
    """Embed the query and return the top-k most relevant chunks."""
    try:
        results = rag_search(
            query=req.query,
            qdrant_client=_qdrant,
            config=_cfg,
            filters=req.filters,
            top_k=req.top_k,
            openai_client=_embed_client,
        )
    except Exception as exc:
        logger.error("Search endpoint error", extra={"error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc))

    return SearchResponse(
        results=[SearchResult(**r) for r in results],
        query=req.query,
        total=len(results),
    )


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    """Return a grounded answer with citations."""
    try:
        result = rag_answer(
            query=req.query,
            qdrant_client=_qdrant,
            openai_client=_embed_client,
            chat_client=_chat_client,
            config=_cfg,
            filters=req.filters,
        )
    except Exception as exc:
        logger.error("Ask endpoint error", extra={"error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc))

    return AskResponse(
        answer=result["answer"],
        citations=[Citation(**c) for c in result["citations"]],
        chunks_used=result["chunks_used"],
        query=req.query,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.group()
def cli() -> None:
    """vault-kb: local Obsidian vault RAG system."""


# ---- sync ----------------------------------------------------------------


@cli.command("sync")
@click.option("--full", "mode", flag_value="full", default=True, help="Full vault scan.")
@click.option("--incremental", "mode", flag_value="incremental", help="Only new/changed files.")
def sync_command(mode: str) -> None:
    """Sync the vault into Qdrant."""
    qdrant = _make_qdrant()
    openai = _make_openai()
    store = _make_state_store()

    ensure_collection(qdrant, _cfg)
    files = scan_vault(_cfg.vault_path, _cfg.exclude_folders)

    if mode == "full":
        to_index = files
        click.echo(f"Full sync: {len(to_index)} files found.")
        for path in to_index:
            index_file(path, qdrant, store, _cfg, openai)
    else:
        new_files, modified_files, deleted_files = find_changes(files, store)
        click.echo(
            f"Incremental sync: {len(new_files)} new, "
            f"{len(modified_files)} modified, {len(deleted_files)} deleted."
        )
        for path in deleted_files:
            delete_file(path, qdrant, store, _cfg)
        for path in new_files + modified_files:
            index_file(path, qdrant, store, _cfg, openai)

    store.close()
    click.echo("Sync complete.")


# ---- watch ---------------------------------------------------------------


@cli.command("watch")
def watch_command() -> None:
    """Watch the vault for changes and incrementally re-index."""
    qdrant = _make_qdrant()
    openai = _make_openai()
    store = _make_state_store()

    ensure_collection(qdrant, _cfg)

    # Run an incremental sync on startup.
    files = scan_vault(_cfg.vault_path, _cfg.exclude_folders)
    new_files, modified_files, deleted_files = find_changes(files, store)
    for path in deleted_files:
        delete_file(path, qdrant, store, _cfg)
    for path in new_files + modified_files:
        index_file(path, qdrant, store, _cfg, openai)

    def _on_create(path: str) -> None:
        index_file(path, qdrant, store, _cfg, openai)

    def _on_modify(path: str) -> None:
        index_file(path, qdrant, store, _cfg, openai)

    def _on_delete(path: str) -> None:
        delete_file(path, qdrant, store, _cfg)

    watcher = VaultWatcher(
        vault_path=_cfg.vault_path,
        exclude_folders=_cfg.exclude_folders,
        on_create=_on_create,
        on_modify=_on_modify,
        on_delete=_on_delete,
        debounce_seconds=_cfg.debounce_seconds,
    )

    watcher.start()
    click.echo(
        f"Watching vault at: {_cfg.vault_path}  (Ctrl-C to stop)"
    )

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        click.echo("\nShutting down watcher...")
    finally:
        watcher.stop()
        store.close()


# ---- search --------------------------------------------------------------


@cli.command("search")
@click.argument("query")
@click.option("--top-k", default=None, type=int, help="Number of results to return.")
def search_command(query: str, top_k: Optional[int]) -> None:
    """Search the knowledge base for QUERY."""
    qdrant = _make_qdrant()
    openai = _make_openai()

    results = rag_search(
        query=query,
        qdrant_client=qdrant,
        config=_cfg,
        top_k=top_k,
        openai_client=openai,
    )

    if not results:
        click.echo("No results found.")
        return

    for i, r in enumerate(results, 1):
        heading = r.get("heading") or "(no heading)"
        click.echo(
            f"\n[{i}] score={r['score']:.4f}  {r['file_path']}\n"
            f"    Heading: {heading}\n"
            f"    {r['chunk_text'][:200].strip()}…"
        )


# ---- ask -----------------------------------------------------------------


@cli.command("ask")
@click.argument("query")
def ask_command(query: str) -> None:
    """Ask a question and get a grounded answer with citations."""
    qdrant = _make_qdrant()
    openai = _make_openai()

    result = rag_answer(
        query=query,
        qdrant_client=qdrant,
        openai_client=openai,
        config=_cfg,
    )

    click.echo(f"\nAnswer:\n{result['answer']}\n")
    if result["citations"]:
        click.echo("Citations:")
        for c in result["citations"]:
            heading = c.get("heading") or "(no heading)"
            click.echo(f"  - {c['file_path']} [{heading}]  (score={c['score']:.4f})")


# ---- serve ---------------------------------------------------------------


@cli.command("serve")
def serve_command() -> None:
    """Start the FastAPI server with uvicorn."""
    click.echo(f"Starting API server on {_cfg.api_host}:{_cfg.api_port}")
    uvicorn.run(
        "src.main:app",
        host=_cfg.api_host,
        port=_cfg.api_port,
        reload=False,
        log_level=_cfg.log_level.lower(),
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli()
