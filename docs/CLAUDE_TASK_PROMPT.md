# Claude Task Prompt

Use this prompt with Claude Code/Codex agent:

```text
Build a Python project named `vault-kb` implementing a local Obsidian vault-following RAG system.

Requirements:
1. Use Qdrant as vector DB (docker-compose).
2. Parse Markdown + frontmatter from a configurable vault path.
3. Chunk text by headings and token length (target 700 tokens, overlap 100).
4. Generate embeddings and upsert chunks with metadata payload.
5. Maintain incremental sync state in SQLite using file hash/mtime.
6. Implement file watcher for create/modify/delete and reindex affected files.
7. Expose FastAPI endpoints:
   - `POST /search` -> returns top-k chunks with scores and metadata
   - `POST /ask` -> grounded answer with citations
8. Add strict prompt so answer says “I don’t know” if context insufficient.
9. Add minimal eval scripts for retrieval relevance and latency.
10. Include README with setup/run commands and `.env.example`.

Keep code modular, typed where practical, and production-clean for a v1 local system.
```
