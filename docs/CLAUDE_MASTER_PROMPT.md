# Claude Master Prompt — vault-kb (Production-minded V1)

Copy everything below into Claude Code/Codex.

---

You are implementing a Python project named `vault-kb` in the current folder.

## Mission
Build a local, production-minded V1 system that continuously syncs an Obsidian vault into a vector database and provides grounded search + Q&A with citations.

## Product Requirements
1. Sync Obsidian markdown notes from a configurable vault path.
2. Support full sync and incremental sync (create/modify/delete).
3. Parse frontmatter and markdown headings.
4. Chunk text by heading and token budget (target 700 tokens, overlap 100).
5. Generate embeddings and upsert vectors with rich metadata.
6. Store sync state in SQLite (hash/mtime/version/status).
7. Expose FastAPI endpoints:
   - `POST /search`
   - `POST /ask`
   - `GET /health`
8. Grounding rule for `/ask`: use only retrieved context; if insufficient, return “I don’t know based on the indexed vault.”
9. Return citations for every factual claim where possible.
10. Include a minimal evaluation harness for retrieval quality and latency.

## Non-Functional Requirements
- Clean modular architecture.
- Type hints on public functions/classes.
- Structured logging.
- Clear error handling and retries for external calls.
- Deterministic IDs for chunks (stable across re-index if content unchanged).
- No dead code, no TODO placeholders in critical paths.
- README must be runnable by a new developer.

## Tech Constraints
- Python 3.11+
- FastAPI + Uvicorn
- Qdrant (`qdrant-client`)
- Watchdog for filesystem watch
- SQLite for sync state
- OpenAI embeddings/chat by default (configurable)
- Config from `.env` + `config.yaml`

## Existing Files to Use
- `docs/IMPLEMENTATION_PLAN.md`
- `config.yaml`
- `.env.example`
- `docker-compose.yml`
- scaffold under `src/`

## Expected Project Structure
Implement within this tree (add files as needed):

- `src/main.py` (CLI + app bootstrap)
- `src/config.py` (settings loader/validation)
- `src/sync/watcher.py`
- `src/sync/scanner.py`
- `src/sync/state_store.py`
- `src/ingest/parser.py`
- `src/ingest/chunker.py`
- `src/ingest/embeddings.py`
- `src/ingest/indexer.py`
- `src/retrieve/search.py`
- `src/retrieve/answer.py`
- `src/retrieve/prompts.py`
- `src/eval/eval_retrieval.py`
- `src/eval/eval_latency.py`
- `src/utils/hashing.py`
- `src/utils/logging.py`

Also add:
- `src/models.py` (Pydantic request/response schemas)
- `src/db/qdrant_client_factory.py`
- `src/constants.py`
- `tests/` with focused tests

## Data Model (Qdrant payload)
Each indexed chunk must include:
- `vault_path`
- `file_path`
- `title`
- `heading`
- `chunk_index`
- `chunk_text`
- `tags`
- `created_at`
- `updated_at`
- `file_mtime`
- `content_hash`
- `source_type`

Point ID: stable hash of (`file_path`, `heading`, `chunk_index`, `chunk_text_hash`).

## Sync Semantics
### Full sync
- Scan all markdown files (respect exclusions).
- Parse/chunk/embed/upsert.
- Mark state as indexed.

### Incremental sync
- On file create/modify:
  - recalc hash; if changed, delete prior file chunks then re-index.
- On delete:
  - remove vectors for file and mark state deleted.

### Debounce
- Debounce rapid edits (configurable, default 1.5s).

### Idempotency
- Re-running sync should not duplicate vectors.

## API Contract
### POST /search
Input:
- `query: str`
- `top_k: int = 8`
- optional filters (`tags`, `path_prefix`, `date_from`, `date_to`)

Output:
- ranked results with score + metadata + snippet

### POST /ask
Input:
- `question: str`
- `top_k: int = 8`
- optional filters

Output:
- `answer`
- `citations[]` with `file_path`, `heading`, `chunk_index`, `quote`
- `used_context_count`

### GET /health
Output includes:
- app status
- qdrant connectivity
- indexed file/chunk counts (best effort)

## Prompting Rules (`src/retrieve/prompts.py`)
System prompt must enforce:
1. Use only retrieved context.
2. If evidence is missing/weak, say not enough info.
3. Prefer concise answers.
4. Attach citations for claims.
5. Never fabricate sources.

## Evaluation Harness
Implement:
- `src/eval/eval_retrieval.py`
  - input: JSONL with `query`, `expected_paths`.
  - outputs: Recall@k and report.
- `src/eval/eval_latency.py`
  - run N queries; output p50/p95/p99.

Add small sample dataset:
- `eval/questions.sample.jsonl`

## Testing Requirements
Create targeted tests for:
- markdown parsing/frontmatter extraction
- chunking boundaries/overlap
- stable hash ID generation
- sync state transitions
- filter building for search

Use lightweight mocks for external APIs.

## DX / Commands
Provide CLI commands via `python -m src.main ...`:
- `sync --full`
- `sync --incremental`
- `watch`
- `serve`
- `search "..."`
- `ask "..."`
- `eval --dataset eval/questions.sample.jsonl`

## Implementation Order (important)
1. Config + models + logging
2. Parser/chunker/hashing
3. SQLite state store
4. Qdrant indexer + search
5. Full sync command
6. Incremental sync + watcher
7. API endpoints
8. Ask pipeline + citations
9. Eval scripts
10. Tests + README polish

## Definition of Done
- App runs locally end-to-end.
- Can index vault and return grounded answers with citations.
- Incremental updates work for create/modify/delete.
- Eval scripts run and output metrics.
- README provides exact setup + run steps.

## Final Output Format
When finished, provide:
1. Summary of what was implemented.
2. Exact commands to run.
3. Known limitations.
4. Suggested V2 upgrades (reranker, hybrid search, ontology layer).

---

Work directly in this project folder and implement now.
