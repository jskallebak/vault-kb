# Vault-Following AI Knowledge Base — Implementation Plan

## Objective
Build a system that continuously syncs an Obsidian vault into a vectorized knowledge base, enabling reliable semantic search and RAG Q&A with citations.

## Success Criteria
- New/edited/deleted vault notes reflected in index within 60 seconds (or on scheduled sync).
- Q&A responses include source citations (`file path + heading/chunk`).
- Retrieval quality is measurably good on a small test set (>=70% relevant top-5 initially).
- System runs locally and can be restarted without data loss.

## Scope (V1)

### In Scope
1. Vault file discovery and incremental sync.
2. Markdown parsing + chunking.
3. Embedding generation.
4. Vector storage and metadata filtering.
5. Query endpoint (retrieve top-k chunks).
6. RAG answer endpoint with citations.
7. Basic eval script (latency + relevance checks).

### Out of Scope (V1)
- Full ontology reasoning engine.
- Multi-modal embeddings (images/audio).
- Advanced rerankers.
- Distributed scaling.

## Recommended Tech Stack (V1)
- Language: Python 3.11+
- Vector DB: Qdrant (local Docker)
- Embeddings: OpenAI text-embedding model (or local alternative)
- API: FastAPI
- Watcher: watchdog + fallback periodic scan
- Config: `.env` + YAML
- Sync state: SQLite (checksums, mtime, indexed version)

## Data Model

### Collection: `vault_chunks`
Each vector point contains:
- `id`: stable hash (path + heading + chunk_index + chunk_text_hash)
- `vector`: embedding
- `payload`:
  - `vault_path`
  - `file_path`
  - `title`
  - `heading`
  - `chunk_index`
  - `chunk_text`
  - `tags`
  - `created_at` / `updated_at`
  - `file_mtime`
  - `content_hash`
  - `source_type`

### Sync State Table (SQLite)
- `file_path`
- `mtime`
- `size`
- `content_hash`
- `last_indexed_at`
- `status` (`indexed`, `error`, `deleted`)

## Retrieval + Answering Flow
1. User query received.
2. Embed query.
3. Query Qdrant top-k (k=8 suggested).
4. Optional metadata filters (tags/folder/date).
5. Build context from top chunks.
6. Generate answer with strict grounding prompt.
7. Return answer + citations.

## Sync Strategy

### Initial Index
- Full scan vault.
- Parse markdown/frontmatter.
- Chunk and embed.
- Upsert all chunks.

### Incremental Sync
- Watch create/modify/delete events.
- Re-index only changed files.
- Delete vectors for deleted files.
- Debounce rapid edits (1–2s).

### Safety
- Exclude folders configurable (`.obsidian`, templates, attachments).
- Max file size guardrail.
- Log and skip corrupted files.

## Milestones

### M1 — Core Indexing
- Qdrant running.
- Full vault scan + index works.
- CLI: `python -m src.main sync --full`

### M2 — Incremental Follow
- Watcher detects changes.
- Delete propagation works.
- CLI: `python -m src.main watch`

### M3 — Query API
- `/search` returns relevant chunks.
- `/ask` returns grounded answer + citations.

### M4 — Evaluation + Hardening
- Add eval set (20–50 queries).
- Track relevance + latency.
- Add retries/logging/graceful restart.

## Evaluation Plan

### Metrics
- Top-5 relevance
- p50/p95 latency
- Index freshness lag
- Citation coverage

### Acceptance Thresholds
- Top-5 relevance >= 70%
- Search p95 < 500ms (local rough target)
- Freshness lag < 60s in watcher mode

## Operational Commands (Target UX)
- `sync --full`
- `sync --incremental`
- `watch`
- `search "query"`
- `ask "question"`
- `eval --dataset eval/questions.jsonl`
