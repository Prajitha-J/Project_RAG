# Project RAG

Question answering over a multi-corpus document library: search across several document collections, a pipeline that
understands the question, retrieves and writes a grounded answer, a web app, and a worker that ingests uploaded documents.

## Layout

| Folder | What is in it |
|---|---|
| `backend/` | All Python. The application package is `backend/ragcore/` (module map in `backend/ragcore/README.md`); `ingestion/` is the upload worker. |
| `frontend/` | The React + Vite web app. `npm run build` writes `frontend/dist`, which the server serves. |
| `deploy/` | Dockerfiles for the web app and the ingestion worker, their requirements files, and `deploy/DEPLOY.md` (build, run, deploy, roll back). |

## Database design

The retrieval layer is **Postgres + pgvector**, not a dedicated vector database — one store for both the vector and
keyword legs, which keeps joins against document metadata cheap and avoids syncing two systems.

- **Embeddings:** every chunk is embedded with `bge-m3` (1024-dim) and stored in a pgvector column (`vector(1024)`),
  alongside the chunk's text, document id and metadata in the same row.
- **Hybrid ranking:** each query is embedded the same way and compared by cosine similarity (pgvector, HNSW-indexed)
  for the semantic leg, fused with Postgres full-text search (IDF-weighted BM25-style scoring) for the keyword leg.
  The two rankings are combined by rank fusion rather than trusting either score alone — semantic search alone misses
  exact codes/identifiers a question names, and keyword search alone misses paraphrased questions.
- **No reranker.** Fusion of the two rankings is treated as enough; a reranker was evaluated but added latency without
  a clear quality win on this corpus.
- **Multiple corpora, one schema shape:** each document collection (the default corpus, a standards corpus, a
  secondary audit corpus, a manuals corpus, and several topic-specific working-group corpora) gets its own chunk table
  and its own thin client module, but all follow the same table shape and the same retrieval call signature — the
  pipeline picks a corpus by name and calls the same interface regardless of which one it hits.
- **Chunk size vs. retrieval granularity:** raw chunks range from a few hundred to several thousand characters, which
  is too coarse for passage-level citation. A second, LLM-generated "key summary" per chunk is stored alongside the
  full chunk and used as the retrieval unit by default; the pipeline only falls back to the full chunk text for
  top-ranked hits, where the extra detail is worth the extra tokens.
- **Live/uploaded documents** get their own tables (vectors on the same Postgres database, keyword search via
  Elasticsearch) so a user's own upload is searchable immediately without touching the curated corpora.
- **Assets** (images, HTML tables extracted from PDFs) are stored in object storage (MinIO/S3-compatible); only their
  generated text descriptions and embeddings live in Postgres, keyed back to the asset.

## Evaluation Benchmarks

End-to-end answer-accuracy evaluation against a 95-question labeled test set, scored automatically against
reference answers (deterministic string/number matching, not an LLM judge), broken down by question category:

| Category | n | Accuracy |
|---|---|---|
| **Overall** | 95 | **85%** |
| Count questions (L1–L3 complexity) | 30 | 92–100% |
| Honesty — should abstain (answer not in corpus) | 12 | 100% |
| Honesty — should ask a clarifying question | 6 | 83% |
| Content — single-source lookup | 20 | 82% |
| Content — multi-hop reasoning (synthesis + calculation across ≥2 sources) | 7 | 36% (2–3/7) |
| Data-quality questions about the registry's own metadata | 20 | 78% |

**The multi-hop category (36%) is the known weak point.** These are questions that require pulling numeric
values from two or more different retrieved passages and computing something from them (e.g. a percentage
change between a baseline year and a reporting year drawn from separate parts of a document). Failures here
were the model using the wrong year/baseline value out of the sources it *did* retrieve, or claiming a figure
wasn't available when it was — a cross-document aggregation/reasoning gap, not a retrieval miss: the correct
source passages were present in context in every failing case. The pipeline's hard grounding gate (every number
in an answer must trace to a retrieved source) still held — wrong answers were wrong about *which* retrieved
number to use, not fabricated outright.

## Where to start

- How the answering pipeline works: `backend/ragcore/README.md`.
- `backend/ragcore/web/server.py` — the ASGI app (Starlette + Uvicorn), routes, auth, streaming chat endpoint.
- `backend/ragcore/pipeline/` — the agent pipeline: classify → understand → retrieve → execute → write → check.
- `backend/ragcore/db/` — the hybrid pgvector + full-text retrieval clients, one per corpus.
- `backend/ingestion/` — the upload worker: render, convert, chunk, describe, embed.
- How to build and run it: `deploy/DEPLOY.md`.

## Note

This is a sanitized portfolio copy of a larger private project, published for review purposes with client/organization
names and internal infrastructure details removed. It is not intended to be run as-is.
