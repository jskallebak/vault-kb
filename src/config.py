"""Configuration loader for vault-kb.

Priority (highest to lowest):
  1. Environment variables (or .env file via python-dotenv)
  2. config.yaml values
  3. Hard-coded defaults

All settings are exposed as a single :class:`Config` dataclass instance
returned by :func:`load_config`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml
from dotenv import load_dotenv

# Load .env from the project root (parent of src/).
_PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(_PROJECT_ROOT / ".env", override=False)


@dataclass
class Config:
    # --- Vault ---
    vault_path: str = "/home/je/obsidian/My vault"
    exclude_folders: List[str] = field(
        default_factory=lambda: [".obsidian", "Templates", "attachments"]
    )
    max_file_mb: float = 5.0

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "vault_chunks"
    vector_size: int = 1024  # mxbai-embed-large

    # --- Embeddings (Ollama) ---
    openai_api_key: str = ""
    embedding_model: str = "mxbai-embed-large:latest"
    embedding_base_url: str = "http://localhost:11434/v1"

    # --- Chat (Ollama) ---
    chat_model: str = "phi4:14b"
    chat_base_url: str = "http://localhost:11434/v1"

    # --- Chunking ---
    chunk_tokens: int = 700
    chunk_overlap: int = 100

    # --- Retrieval ---
    top_k: int = 8

    # --- Sync ---
    debounce_seconds: float = 1.5
    poll_fallback_seconds: int = 60

    # --- SQLite ---
    sqlite_path: str = "./.state/sync_state.db"

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # --- Logging ---
    log_level: str = "INFO"


def _load_yaml(path: Path) -> dict:
    """Load a YAML file, returning an empty dict on failure."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return data
    except FileNotFoundError:
        return {}


def load_config(config_yaml: str | None = None) -> Config:
    """Load and merge configuration from YAML and environment.

    Parameters
    ----------
    config_yaml:
        Path to the YAML config file.  Defaults to ``config.yaml`` in the
        project root.
    """
    yaml_path = Path(config_yaml) if config_yaml else _PROJECT_ROOT / "config.yaml"
    yml = _load_yaml(yaml_path)

    vault_section = yml.get("vault", {})
    index_section = yml.get("index", {})
    sync_section = yml.get("sync", {})
    sqlite_section = yml.get("sqlite", {})

    cfg = Config(
        # Vault
        vault_path=os.environ.get(
            "VAULT_PATH",
            vault_section.get("path", Config.vault_path),
        ),
        exclude_folders=vault_section.get(
            "exclude_folders", Config.__dataclass_fields__["exclude_folders"].default_factory()  # type: ignore[attr-defined]
        ),
        max_file_mb=float(vault_section.get("max_file_mb", Config.max_file_mb)),
        # Qdrant
        qdrant_url=os.environ.get(
            "QDRANT_URL",
            "http://localhost:6333",
        ),
        collection_name=os.environ.get(
            "QDRANT_COLLECTION",
            index_section.get("collection", Config.collection_name),
        ),
        # Embeddings
        openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        embedding_model=os.environ.get("EMBEDDING_MODEL", Config.embedding_model),
        embedding_base_url=os.environ.get("EMBEDDING_BASE_URL", Config.embedding_base_url),
        # Chat
        chat_model=os.environ.get("CHAT_MODEL", Config.chat_model),
        chat_base_url=os.environ.get("CHAT_BASE_URL", Config.chat_base_url),
        # Chunking
        chunk_tokens=int(index_section.get("chunk_tokens", Config.chunk_tokens)),
        chunk_overlap=int(index_section.get("chunk_overlap", Config.chunk_overlap)),
        # Retrieval
        top_k=int(index_section.get("top_k", Config.top_k)),
        # Sync
        debounce_seconds=float(
            sync_section.get("debounce_seconds", Config.debounce_seconds)
        ),
        poll_fallback_seconds=int(
            sync_section.get("poll_fallback_seconds", Config.poll_fallback_seconds)
        ),
        # SQLite
        sqlite_path=sqlite_section.get("path", Config.sqlite_path),
        # API
        api_host=os.environ.get("API_HOST", Config.api_host),
        api_port=int(os.environ.get("API_PORT", Config.api_port)),
        # Logging
        log_level=os.environ.get("LOG_LEVEL", Config.log_level),
    )
    return cfg
