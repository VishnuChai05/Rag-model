# RAG Architecture — Indian Legal Assistant (Assignment)

## Goal
Describe the system architecture and component-level design for a Retrieval-Augmented Generation (RAG) system that assists users with Indian law research. This document is suitable for inclusion in an academic assignment and complements the dataset description (`assignment_indian_law_rag.md`).

---

## High-level architecture

- Ingest pipeline: scrapers/parsers -> preprocessing -> chunking -> embedding
- Vector store & document DB: store embeddings + metadata
- Retriever: hybrid (BM25 + vector similarity)
- Reranker: optional neural cross-encoder
- RAG glue: prompt templates + context assembly
- LLM: API-callable model (with safety layer)
- API & UI: query routing, display, and human-in-the-loop
- Monitoring & audit: logs, evaluation metrics, and escalation workflow

Diagram (textual):

User UI / API
  -> API Layer (auth, rate limits, disclaimer enforcement)
    -> Retriever Service
      -> Vector Store (FAISS / Milvus / Pinecone)
      -> Search Engine (ElasticSearch / OpenSearch BM25)
    -> Reranker (optional)
    -> RAG Assembler (context selection + prompt templating)
    -> LLM Provider (OpenAI / Anthropic / Local LLM)
    -> Response Postprocessor (citation formatting, safety checks)
    -> Human Review Queue (if flagged)

---

## Component details

1. Ingest & Preprocessing
- Responsibilities: download authoritative documents (Bare Acts, judgments, reports), parse PDFs/HTML, extract metadata, normalize text, chunk into passages, compute summaries, and store raw + processed copies.
- Tech choices: Python scripts using `requests`, `BeautifulSoup`, `PyMuPDF` (fitz), `pdfminer.six`. Use `langdetect` for language checks (Hindi/English), `regex` for citation extraction.
- Output: JSON documents with metadata, chunk ids, and source pointers.

2. Chunking & Embeddings
- Chunking strategy: semantic-chunk by paragraph/section with size ~400–600 tokens; 20–25% overlap for context preservation. Use legal-aware boundaries (section headers, paragraphs, numbered clauses).
- Embedding model options:
  - Open-source: `sentence-transformers/all-mpnet-base-v2` (good general-purpose), or `legal-bert`/legal-specific SBERT from Hugging Face if available.
  - Managed: OpenAI Embeddings (text-embedding-3-small) or Anthropic embeddings.
- Compute embeddings per chunk and store vector + metadata.

3. Vector Store
- Small-scale / academic: FAISS with on-disk persistence + metadata in SQLite/Postgres for pointers.
- Production / scalable: Milvus or Weaviate (self-hosted) or Pinecone (managed). Weaviate offers hybrid semantic search + schema support; Milvus for heavy throughput.
- Metadata indexing: keep chunk id, doc id, title, type, court, date, and URL. Store paragraph offsets to enable precise citation.

4. Text Search (BM25)
- ElasticSearch / OpenSearch for keyword-exact matching and legal term searches (statute numbers, case citations). Supports highlighting and fuzzy matching for OCR errors.
- Use as part of hybrid retrieval to ensure statutory references are surfaced even when embeddings are less precise.

5. Retriever & Reranker
- Hybrid retrieval flow:
  1. Run BM25 query on ElasticSearch and vector similarity on vector store in parallel.
  2. Merge top-N results from both (e.g., 5 from each), deduplicate by document id and chunk position.
  3. Optional cross-encoder reranker (small transformer trained/finetuned on legal Q-A pairs) to reorder final list.
- Scoring: weighted sum of BM25 score + cosine similarity (tunable weights).

6. RAG Assembler & Prompting
- Context selection: pick top-k chunks that maximize combined relevance while covering diverse documents (prefer authoritative sources like Supreme Court or statutes).
- Prompt template (System + User):
  - System message: "You are a legal research assistant for Indian law. Use only the provided context; cite each authoritative claim with document title, court/source, date, and URL. Include a short disclaimer. If no clear authority, say 'No clear authority found'."
  - User message: include user question and numbered retrieved passages with citations.
- Context condensation: if token budget is tight, run a context summarizer to compress passages before sending to LLM.

7. LLM choices
- Cloud APIs (easy prototype):
  - OpenAI (gpt-4o / gpt-4o-mini / GPT-4.1 series) — if allowed by policy and budget; strong instruction following and can accept long contexts.
  - Anthropic Claude (if available) — safer-by-design.
- Open-source local models (cost-effective, privacy):
  - Llama 3 family, Mistral, or other instruction-tuned models behind a local server (e.g., using `text-generation-inference`, `llama.cpp` for smaller models).
- Recommendation for assignment/prototype: start with OpenAI or a smaller local LLM for reproducibility; always include an interface layer that allows swapping providers.

8. Postprocessing, Citation, and Safety
- Postprocess to format citations consistently (case name + citation + paragraph if available + URL).
- Add safety checks: detect if the answer includes normative instructions (e.g., "do X to avoid arrest") and route to human review or attach stronger disclaimers.
- If hallucination detect: compare claims to retrieved citations; if unsupported, mark low confidence and show sources only.

9. API & UI
- REST API endpoints:
  - `POST /query` — accepts user question, user metadata; returns answer + sources + confidence.
  - `GET /doc/{id}` — retrieve raw document.
  - `POST /ingest` — admin-only ingestion endpoint.
- UI: simple web UI with search box, results list with excerpts, ability to view full source, and "Flag for review" button.
- Authentication: OAuth2 or API key; roles for reviewers and admins.

10. Monitoring & Logging
- Logging: request logs, retrieval traces (which chunks were returned), LLM response, user feedback, and reviewer actions.
- Metrics: latency, recall@k, precision@k, hallucination rate, user satisfaction.
- Alerts: high hallucination rates or frequent flags trigger review.

---

## Deployment & Infrastructure recommendations

- Development: single-machine setup using FAISS + SQLite/Postgres + local service.
- Staging/Production:
  - Containerize services (Docker): retriever, vector store (Milvus/Weaviate), ElasticSearch, ingestion pipeline, API server, worker for embeddings.
  - Orchestrate with Docker Compose for small deployments, Kubernetes for scale.
  - Use managed vector DB (Pinecone/Weaviate Cloud) to reduce ops cost if budget permits.
- Secrets & data: store API keys and secrets in a secure vault (e.g., AWS Secrets Manager / Azure Key Vault). Limit access to legal team.
- Backups: periodic snapshots of vector DB and document DB; archive original PDFs/HTML.

---

## Cost, Privacy, and Legal Considerations

- Cost drivers: embedding API calls (per chunk), LLM tokens, storage for vectors, and search infrastructure. Estimate: 10k chunks x embedding cost + usage-based LLM cost for queries.
- Privacy: court judgments are public; however, be cautious with sensitive personal data (e.g., juvenile cases). Redact or get approvals if necessary.
- Copyright: prefer public-domain official texts; for third-party commentary, respect licenses.
- Regulatory: adhere to data protection norms where personal data is involved and retain minimal PII.

---

## Evaluation plan (brief)

- Offline tests: build a test-suite of 50 Q-A pairs with gold citations; measure recall@k and answer accuracy.
- Human evaluation: have law students / faculty grade outputs for correctness, citation quality, and helpfulness.
- Safety tests: create adversarial prompts to test hallucination, incorrect synthesis, and overconfidence.

---

## Example prompt templates

System message:
"You are a legal research assistant for Indian law. Use only the context provided. For every legal claim cite the source (title/court/date and URL). Do not provide binding legal advice; always include: 'This is not legal advice; consult a qualified lawyer.'"

User template:
Question: {user_question}

Context:
[1] {title} — {court} — {date}
{passage_text}

Instruction: Answer concisely, cite statements using bracketed references to the Context items (e.g., [1]). If the context does not contain authoritative support, say 'No clear authority found' and recommend follow-up steps.

---

## Next steps for implementation

- Build ingestion scrapers for 3 canonical sources: India Code, Supreme Court judgments, Law Commission reports.
- Create a small sample corpus (10–30 documents), index with FAISS, and wire into a simple Flask/FastAPI server.
- Run evaluation on 30 legal Q-A pairs and iterate on prompt templates and retriever weights.


*End of RAG Architecture document.*
