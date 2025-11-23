# Database Schema & Ingestion Plan — Indian Legal RAG (Task 4)

This document defines concrete database/table/collection schemas, vector-store mappings, chunk metadata, embedding pipeline, and a robust ingestion plan with idempotence, monitoring, and error handling. Use these artifacts for implementing the ingestion and storage layer for your RAG system.

---

## Design goals
- Preserve provenance (original URL + archived raw file + checksum).
- Enable chunk-level retrieval and precise citations (document + offset/paragraph).
- Support hybrid retrieval (vector store + keyword search).
- Be idempotent: repeated ingestion attempts should not create duplicates.
- Keep metadata searchable and small (avoid storing full text twice unnecessarily).

---

## Storage components
- Document store (PostgreSQL or MongoDB) — store document-level metadata, chunk metadata, and pointers to raw/processed files.
- Full-text search index (ElasticSearch / OpenSearch) — for BM25 keyword retrieval.
- Vector store (FAISS / Milvus / Weaviate / Pinecone) — for semantic retrieval of chunk embeddings.
- Archive storage (local disk or cloud blob storage) — original PDFs/HTML.

---

## Recommended schema (PostgreSQL)

Assumptions: use `uuid-ossp` extension for UUIDs. Use `pgvector` extension if storing vectors in Postgres (small prototypes), or store vectors in FAISS and only store vector ids in Postgres.

SQL: create tables

```sql
-- Enable extensions (run as superuser)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pg_trgm; -- for better text search if needed
-- (Optional) pgvector if you want vectors in Postgres
-- CREATE EXTENSION IF NOT EXISTS vector;

-- Documents table: one row per source document (full judgment, statute, report)
CREATE TABLE documents (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  title TEXT,
  type TEXT,
  jurisdiction TEXT,
  court_or_source TEXT,
  date DATE,
  citation TEXT,
  judges_or_authors JSONB,
  tags TEXT[],
  source_url TEXT,
  raw_path TEXT,
  checksum TEXT,
  language TEXT,
  extracted_text_path TEXT,
  processed_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
  extraction_notes TEXT
);

-- Chunks table: chunk-level metadata; text stored here or in a blob store
CREATE TABLE chunks (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  doc_id UUID REFERENCES documents(id) ON DELETE CASCADE,
  chunk_index INT,
  start_char INT,
  end_char INT,
  text TEXT,
  tokens_estimate INT,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
  embedding_id TEXT -- id of vector in vectorstore
);

-- Optional: small table to track ingestion jobs and status
CREATE TABLE ingestion_jobs (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  source_url TEXT,
  doc_id UUID,
  status TEXT, -- pending | processing | success | failed
  started_at TIMESTAMP WITH TIME ZONE,
  finished_at TIMESTAMP WITH TIME ZONE,
  error TEXT
);
```

Notes:
- The `chunks.text` column stores the chunk text for rapid retrieval; for very large datasets you can store only pointers and keep full text in object storage.
- `embedding_id` is the pointer used to join to vector store entries. For FAISS this can be the chunk UUID or an integer id; for managed vector DBs it is the returned vector-id.

---

## Alternative schema (MongoDB)

Collections:

- `documents` (one document per judgment/statute) — fields as above.
- `chunks` — each document chunk as a document. Example document:

```json
{
  "_id": "uuid-chunk-1",
  "doc_id": "uuid-0001",
  "chunk_index": 0,
  "start_char": 1020,
  "end_char": 1420,
  "text": "...",
  "tokens_estimate": 520,
  "embedding_id": "vec-12345"
}
```

Index recommendations: index `doc_id`, `chunk_index`, text fields for search; create TTL or retention policies if necessary for temporary data.

---

## Vector store mapping

Option A — FAISS (local):
- Build an index (IVFFlat/HNSW depending on scale) and persist mapping file that maps `embedding_index` -> `chunk_id` (UUID). Keep a separate metadata store (Postgres/Mongo) mapping `chunk_id` to doc metadata and chunk text.

Option B — Managed (Pinecone / Weaviate / Milvus):
- Create a collection/index with following metadata fields per vector:
  - `chunk_id` (string/UUID)
  - `doc_id` (string/UUID)
  - `title` (string)
  - `court_or_source` (string)
  - `date` (ISO)
  - `url` (string)
  - `chunk_index` (int)
  - `start_char` (int)

- When retrieving, return vector ids and the metadata; use `chunk_id` to fetch full `chunks.text` from document DB if vectors don't store full text.

Note: Managed vectorstores often allow metadata filters to limit search by `jurisdiction` or `court` which is useful for narrowing domain.

---

## Ingestion pipeline — components

1. Fetcher: downloads raw HTML/PDF and archives it with checksum.
2. Extractor: converts PDF/HTML -> raw text, extracts metadata heuristics (title, date, judges, citation).
3. Normalizer: cleans text, standardizes dates, normalizes citations.
4. Chunker: splits into overlapping chunks and emits chunk metadata.
5. Embedder: computes embeddings for chunks in batches.
6. Indexer:
   - Save chunk metadata + text to document DB
   - Insert vectors into vector store with metadata
   - Optional: index full text to ElasticSearch
7. Post-ingest QA job: sample checks and health metrics.

Flow diagram (linear):

Fetcher -> Extractor -> Normalizer -> Chunker -> Embedder -> Indexer -> QA

---

## Ingestion design patterns (idempotence & reliability)

- Idempotence by `source_url` and `checksum`:
  - Before ingestion, check `documents` table for `source_url` or checksum; if exists and checksum unchanged, skip ingest.
  - If checksum changed, create new version (add `version` column) or overwrite depending on policy.

- Job queue and worker model:
  - Use a lightweight queue (Redis/RQ, Celery, or simple DB-based queue) to manage ingestion jobs.
  - Workers pop a job, set `ingestion_jobs.status = processing`, and at end set `success` or `failed` with `finished_at` and `error`.

- Atomicity and partial failure handling:
  - Persist raw file and extracted JSON before starting embedding.
  - If embedding fails for some chunks, retry embedding for those chunks; do not delete successful vectors.
  - If indexing to vector store succeeds but DB insertion fails, have reconciliation job that removes orphan vectors (or vice versa).

- Backpressure and batching:
  - Batch embeddings (e.g., 64–128 chunks per API call) to reduce API overhead.
  - Respect rate limits of embedding providers; use client-side throttling.

---

## Embedding pipeline details

- Batch size: 32–128 chunks depending on model latency and cost.
- Deduplication: compute a fast text-hash (e.g., sha1 of the chunk) and skip embedding if identical chunk already exists.
- Caching: store last embedding request fingerprint so repeated runs do not recompute.
- Model selection: choose one embedding model for consistency; log model name, version, and parameters in `ingestion_jobs`.

---

## Searching & hybrid retrieval setup

- Write chunks to ElasticSearch (index `chunk.text`, `doc_id`, `title`, `jurisdiction`) with analyzers tuned for legal terms (ngram for citations, stop-word customization).
- For a query, run ElasticSearch BM25 query and vector similarity in parallel, then merge results by score.

Merging heuristic example:
- Retrieve top 8 vector results and top 8 BM25 results.
- Normalize scores to [0,1]; final score = alpha * vector_score + (1-alpha) * bm25_score (alpha tuned, e.g., 0.6).
- Deduplicate results by `doc_id` + `chunk_index` and return top-k.

---

## Example ingestion pipeline outline (pseudo-steps)

1. Admin / scheduler seeds `ingestion_jobs` with `source_url`.
2. Worker picks job; downloads raw file to `archive/` and computes checksum.
3. If `documents` already contains the same checksum, mark job `success` (no-op).
4. Extract text + metadata; save extracted JSON to `data/processed/`.
5. Run `preprocess.py` (cleaning + chunking) to produce chunk JSON files.
6. For each chunk batch:
   - Compute embeddings via embedding API.
   - Insert vectors into vector store with metadata.
   - Save chunk rows in `chunks` table and update `documents` record.
7. Index full text chunks into ElasticSearch.
8. Mark job `success` and write ingestion metrics.

---

## Example code snippets

- Insert chunk metadata (Postgres, psycopg2 example):

```python
# pseudocode
conn.execute(
  "INSERT INTO chunks (id, doc_id, chunk_index, start_char, end_char, text, tokens_estimate, embedding_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
  (chunk_id, doc_id, idx, start, end, text, tokens, vector_id)
)
```

- FAISS mapping: keep a `faiss_map.json` that maps integer index -> `chunk_id` and saves it alongside the FAISS index.

---

## Testing & validation

- Unit tests for extractor on sample PDFs and HTML pages.
- Integration test: ingest one document end-to-end and verify:
  - `documents` row created
  - `chunks` rows created and chunk texts match extraction
  - vectors inserted and retrievable by similarity
  - search in ElasticSearch returns expected chunks for a sample query

- Monitoring: expose `ingestion_jobs` dashboard showing failures, retries, and throughput.

---

## Small-scale deployment notes

- Use SQLite for prototyping, but prefer Postgres for production.
- For vector store prototype, use FAISS on local disk and keep mapping file; for scaling use Milvus/Weaviate.
- Store raw files under `data/archive/` and configure periodic backup.

---

## Security & access control

- Limit access to ingestion endpoints and admin UI.
- Secrets (embedding API keys, DB creds) in environment variables or a secret manager.
- Audit logs for all ingestion actions and redaction events.

---

## Next steps (implementation)

- Implement worker skeleton and embedder wrappers.
- Create small integration test harness (ingest 10 sample documents).
- Tune chunk size and overlapping empirically on sample judgments.

*End of DB Schema & Ingestion Plan.*
