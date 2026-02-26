# vault-kb

A local Obsidian vault-following RAG system that continuously syncs your vault into a vector database and provides grounded search and Q&A with citations.

## Architecture

```
Obsidian vault (.md files)
        │
        ▼
  File watcher / scanner
        │  parse → chunk → embed
        ▼
   Qdrant (vector DB)
        │
        ▼
  FastAPI / CLI  →  OpenAI chat  →  Grounded answers
```

- **Vector DB**: Qdrant (runs in Docker)
- **Embeddings**: OpenAI `text-embedding-3-small` (1536-dim, configurable)
- **Chat**: OpenAI `gpt-4.1-mini` (configurable)
- **Sync state**: SQLite (`/.state/sync_state.db`)
- **Chunking**: heading-based split + 700-token sliding window with 100-token overlap

## Prerequisites

- Docker and Docker Compose
- Python 3.11+
- An OpenAI API key

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo>
cd vault-kb
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set at minimum:

```env
VAULT_PATH=/path/to/your/obsidian/vault
OPENAI_API_KEY=sk-...
```

Other settings (all optional, defaults shown):

```env
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=vault_chunks
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4.1-mini
API_HOST=0.0.0.0
API_PORT=8000
LOG_LEVEL=INFO
```

### 3. Start Qdrant

```bash
docker compose up -d
```

Qdrant REST API will be available at `http://localhost:6333`.

## Running the CLI

All CLI commands are run as:

```bash
python -m src.main <command> [options]
```

### Full vault sync

Index every `.md` file in the vault:

```bash
python -m src.main sync --full
```

### Incremental sync

Only index files that are new or have changed since the last run:

```bash
python -m src.main sync --incremental
```

### Watch mode

Perform an incremental sync on startup, then watch for file system changes and re-index affected files automatically:

```bash
python -m src.main watch
```

Press `Ctrl-C` to stop.

### Search

Return the top matching chunks for a query:

```bash
python -m src.main search "What is my morning routine?"
python -m src.main search "Zettelkasten" --top-k 5
```

### Ask

Return a grounded answer with citations:

```bash
python -m src.main ask "How do I conduct a weekly review?"
```

## Running the API server

```bash
python -m src.main serve
```

Or launch directly with uvicorn:

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### API endpoints

#### `GET /health`

Returns service health status.

```json
{"status": "ok", "collection": "vault_chunks", "qdrant_url": "http://localhost:6333"}
```

#### `POST /search`

```json
{
  "query": "What is my morning routine?",
  "top_k": 8,
  "filters": {"tags": ["habits"]}
}
```

Response:

```json
{
  "results": [
    {
      "score": 0.92,
      "file_path": "/path/to/vault/Morning Routine.md",
      "title": "Morning Routine",
      "heading": "Daily Schedule",
      "chunk_text": "...",
      "tags": ["habits", "productivity"],
      "chunk_index": 0
    }
  ],
  "query": "What is my morning routine?",
  "total": 1
}
```

#### `POST /ask`

```json
{
  "query": "What books am I currently reading?"
}
```

Response:

```json
{
  "answer": "Based on your notes, you are currently reading ...",
  "citations": [
    {
      "file_path": "/path/to/vault/Reading List.md",
      "heading": "Currently Reading",
      "title": "Reading List",
      "score": 0.89
    }
  ],
  "chunks_used": 4,
  "query": "What books am I currently reading?"
}
```

### Filter options

Both `/search` and `/ask` accept an optional `filters` object:

| Key         | Type       | Description                                  |
|-------------|------------|----------------------------------------------|
| `tags`      | `str[]`    | Match any chunk tagged with these values      |
| `folder`    | `str`      | Match chunks whose file path contains this string |
| `file_path` | `str`      | Exact match on file path                     |

## Evaluation

### Latency benchmark

Measures p50/p95 latency for `/search` and `/ask` (requires a running server):

```bash
python -m src.eval.eval_latency --url http://localhost:8000 --n 10
python -m src.eval.eval_latency --url http://localhost:8000 --queries eval/questions.jsonl --skip-ask
```

### Retrieval relevance

Checks how often the expected source document appears in the top-5 results:

```bash
python -m src.eval.eval_retrieval
python -m src.eval.eval_retrieval --dataset eval/questions.jsonl --top-k 5
```

The dataset format is JSONL with one object per line:

```json
{"query": "What is my morning routine?", "expected_sources": ["Morning Routine.md"]}
```

## Project structure

```
vault-kb/
├── config.yaml              # Vault, index and sync settings
├── docker-compose.yml       # Qdrant service
├── .env.example             # Environment variable template
├── requirements.txt
├── eval/
│   └── questions.jsonl      # Evaluation dataset
└── src/
    ├── config.py            # Config loader (YAML + .env)
    ├── main.py              # CLI (click) + FastAPI app
    ├── eval/
    │   ├── eval_latency.py  # p50/p95 latency benchmarks
    │   └── eval_retrieval.py# Retrieval relevance evaluation
    ├── ingest/
    │   ├── chunker.py       # Heading + token-based chunking
    │   ├── embeddings.py    # OpenAI batch embedding with retry
    │   ├── indexer.py       # Qdrant upsert / delete
    │   └── parser.py        # Markdown + frontmatter parsing
    ├── retrieve/
    │   ├── answer.py        # Grounded answer generation
    │   ├── prompts.py       # System prompt + context formatting
    │   └── search.py        # Vector search with optional filters
    ├── sync/
    │   ├── scanner.py       # Vault walker + change detection
    │   ├── state_store.py   # SQLite sync state
    │   └── watcher.py       # watchdog-based file watcher
    └── utils/
        ├── hashing.py       # SHA-256 file hash + deterministic chunk ID
        └── logging.py       # JSON structured logging
```

## Configuration reference

`config.yaml` settings (all overridable via environment variables):

| YAML key                      | Env var              | Default                     |
|-------------------------------|----------------------|-----------------------------|
| `vault.path`                  | `VAULT_PATH`         | `/home/je/obsidian/My vault`|
| `vault.exclude_folders`       | —                    | `.obsidian`, `Templates`, `attachments` |
| `vault.max_file_mb`           | —                    | `5`                         |
| `index.collection`            | `QDRANT_COLLECTION`  | `vault_chunks`              |
| `index.top_k`                 | —                    | `8`                         |
| `index.chunk_tokens`          | —                    | `700`                       |
| `index.chunk_overlap`         | —                    | `100`                       |
| `sync.debounce_seconds`       | —                    | `1.5`                       |
| `sync.poll_fallback_seconds`  | —                    | `60`                        |
| `sqlite.path`                 | —                    | `./.state/sync_state.db`    |
| —                             | `QDRANT_URL`         | `http://localhost:6333`     |
| —                             | `OPENAI_API_KEY`     | *(required)*                |
| —                             | `EMBEDDING_MODEL`    | `text-embedding-3-small`    |
| —                             | `CHAT_MODEL`         | `gpt-4.1-mini`              |
| —                             | `API_HOST`           | `0.0.0.0`                   |
| —                             | `API_PORT`           | `8000`                      |
| —                             | `LOG_LEVEL`          | `INFO`                      |
