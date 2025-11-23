# RAG System for Indian Legal Assistance — Assignment Material

## Objective
Provide an assignment-ready description of the dataset, preprocessing, schema, sample records, legal/ethical considerations, and usage for a Retrieval-Augmented Generation (RAG) system that functions as a legal assistant for Indian law.

**Scope**: Indian law (central statutes, Supreme Court and selected High Court judgments, Law Commission reports, government rules/notifications). This material is intended for academic use and a prototype RAG system only; the system must include disclaimers and a human-in-the-loop for legal advice.

**Intended audience**: Course instructor, graders, and developers implementing the prototype.

---

**Dataset Overview**

- **Description**: A curated collection of Indian legal texts: Bare Acts (statutes), Supreme Court judgments, selected High Court judgments, Law Commission reports, government rules and notifications, and selected open-access secondary sources (official circulars, government FAQs). Each document is stored with metadata and chunked into retrievable passages.
- **Primary sources (public/open government sources)**:
  - **India Code / Legislative Department (Bare Acts)**: `https://www.indiacode.nic.in/` and `https://legislative.gov.in/`
  - **Supreme Court of India Judgments**: `https://main.sci.gov.in/judgments` (official repository)
  - **High Court official websites**: (e.g., `https://delhicourts.nic.in/`, `https://bombayhighcourt.nic.in/`) — choose High Courts relevant to your jurisdictional scope
  - **Law Commission of India reports**: `https://lawcommissionofindia.nic.in/`
  - **Official Gazette (notifications/rules)**: `https://egazette.nic.in/`
  - **Government department manuals / circulars** (e.g., Ministry of Corporate Affairs, RBI notifications) — official websites

- **Why these sources**: They are authoritative, government-published, and suitable for teaching and legal research. Avoid scraping paywalled or proprietary services without permission.

---

**Data Model & Schema**

- Collection/table name: `documents`
- Suggested schema (document store + vector store metadata):
  - **id**: string UUID
  - **title**: string — short title (e.g., "State vs. X", or "Indian Contract Act, 1872 — Section 73")
  - **type**: string — `statute` | `judgment` | `report` | `notification` | `faq`
  - **jurisdiction**: string — `India` / `State: Delhi` / `Supreme Court` / `High Court of Bombay`
  - **court_or_source**: string — `Supreme Court`, `Delhi High Court`, `India Code`
  - **date**: ISO date
  - **citation**: string — published citation if available
  - **authors_or_judges**: array<string>
  - **section_references**: array<string> — statutes/sections referenced
  - **tags**: array<string> — subject tags like `contract`, `criminal`, `tax`
  - **text**: string — the cleaned passage or full document text
  - **summary**: string — extractive or abstractive summary
  - **embedding**: vector or stored in vector index
  - **source_url**: string
  - **raw_html_or_pdf**: blob or link to raw file
  - **processed_at**: timestamp
  - **confidence_notes**: string — any automated-extraction caveats

Store metadata in a document DB (MongoDB / PostgreSQL) and vectors in a vector store (FAISS / Milvus / Weaviate / Pinecone).

---

**Sample Records (JSON examples)**

1) Supreme Court judgment passage (sample):

{
  "id": "uuid-0001",
  "title": "Kesavananda Bharati v. State of Kerala (extract)",
  "type": "judgment",
  "jurisdiction": "Supreme Court of India",
  "court_or_source": "Supreme Court",
  "date": "1973-04-24",
  "citation": "(1973) 4 SCC 225",
  "authors_or_judges": ["Sahasrabuddhe J.", "Hegde J."],
  "section_references": [],
  "tags": ["constitutional law", "basic structure"],
  "text": "Extracted paragraph describing the basic structure doctrine...",
  "summary": "Court held that Parliament cannot alter the basic structure of the Constitution.",
  "source_url": "https://main.sci.gov.in/judgment/1973/sha...",
  "processed_at": "2025-11-23T10:00:00Z"
}

2) Statute passage (sample):

{
  "id": "uuid-0002",
  "title": "Indian Contract Act, 1872 — Section 73",
  "type": "statute",
  "jurisdiction": "India",
  "court_or_source": "India Code",
  "date": "1872-09-18",
  "citation": "Indian Contract Act, 1872",
  "section_references": [],
  "tags": ["contract"],
  "text": "When a contract has been broken... the measure of damages...",
  "summary": "Defines compensation for breach of contract.",
  "source_url": "https://www.indiacode.nic.in/bitstream/...",
  "processed_at": "2025-11-23T10:05:00Z"
}

3) Law Commission report excerpt:

{
  "id": "uuid-0003",
  "title": "Law Commission Report No. XYZ (summary)",
  "type": "report",
  "jurisdiction": "India",
  "court_or_source": "Law Commission",
  "date": "2015-06-01",
  "tags": ["criminal law", "reform"],
  "text": "Suggested reforms to sentencing guidelines...",
  "summary": "Recommendations to modernize sentencing policy.",
  "source_url": "https://lawcommissionofindia.nic.in/reports/report-xyz.pdf",
  "processed_at": "2025-11-23T10:10:00Z"
}

---

**Preprocessing & Ingestion Plan (high-level)**

- **Crawl & Harvest**:
  - Use site-specific crawlers or manual download for authoritative sources.
  - Respect `robots.txt` and terms of use of each site. Prefer official government portals.
  - Keep original source URLs and archive copies (for reproducibility).

- **Extraction**:
  - HTML / PDF parsing: use `pdfminer`/`PyMuPDF` for PDFs, `BeautifulSoup` for HTML.
  - Extract structured metadata using regexes and heuristics (case name, judges, date, citations).
  - Generate an initial extractive summary (e.g., TextRank) for metadata.

- **Normalization**:
  - Convert to UTF-8, normalize whitespace, remove boilerplate headers/footers.
  - Standardize dates to ISO 8601.
  - Tag documents with subject taxonomies (manual + automated NER/classifier).

- **PII & Privacy**:
  - If dataset contains personal data beyond public court records, either redact or record a justification for inclusion.
  - Log redaction actions and provide an audit trail.

- **Chunking strategy**:
  - Chunk length: ~400–600 tokens per chunk (roughly 250–400 words), overlap 50–100 tokens to preserve context.
  - Prefer semantic chunking at paragraph or section boundaries for legal texts.

- **Embeddings**:
  - Compute embeddings per chunk using either:
    - Open-source: `sentence-transformers/all-mpnet-base-v2` or `legal-specific` models from Hugging Face.
    - Cloud: OpenAI/Anthropic embeddings if budget and policy allow.

- **Vector Store**:
  - Local / small-scale: FAISS (on-disk), with on-disk persistence.
  - Scalable: Milvus / Weaviate / Pinecone for production/testbeds.
  - Store pointer to original doc and chunk-level metadata (case name, citation, section, url).

- **Indexing**:
  - Save both vector embeddings and inverted indexes (e.g., ElasticSearch / BM25) for hybrid retrieval.

---

**Retrieval Strategy & RAG Glue**

- **Retriever**: hybrid retriever combining BM25 (ElasticSearch) for precise legal term matches + vector similarity for semantic matches.
- **Top-k**: return top 5–10 chunks from vector store + top 5 BM25 results; deduplicate and score.
- **Reranking**: use cross-encoder or lightweight neural ranker if available.
- **Prompt Template** (example):

System: "You are a legal research assistant for Indian law. Use only the provided context and cite each assertion with document title and URL. Never give definitive legal advice — always include a recommendation to consult a qualified lawyer for binding advice."

User prompt skeleton:

"Question: {user_question}

Context (retrieved passages):
[1] {doc1.title} — {doc1.citation} — {doc1.url}
{doc1.text}

[2] ...

Instruction: Provide a concise, cited summary answering the question. For each legal claim, include exact citations (case name, citation, paragraph number if available). If no authoritative answer, say 'No clear authority found' and suggest next steps."

- **Answer format**:
  - Short answer (1-3 sentences)
  - Relevant law/case citations (bullet list)
  - Explanation reasoning with in-text citations
  - Suggested next steps and disclaimer

**Example output snippet**:

Short answer: The compensation clause under Section 73 of the Indian Contract Act applies where a contract is breached and loss is a natural consequence of the breach (see `Indian Contract Act, 1872 — Section 73`).

Relevant authorities:
- Indian Contract Act, 1872 — Section 73: `https://www.indiacode.nic.in/`
- Case: ABC vs. XYZ, (2010) 5 SCC 123 — court confirms measure of damages for breach (para. 12): `https://main.sci.gov.in/judgment/...`

Disclaimer: This is not legal advice. Consult a qualified lawyer for binding advice.

---

**Evaluation & Safety Plan**

- **Evaluation metrics**:
  - Retrieval recall@k: proportion of gold passages returned in top-k.
  - Precision@k of cited authorities.
  - Factual accuracy / hallucination rate: human-annotated checks on model answers.
  - Legal adequacy: legal experts grade correctness on a small test set (rubric-based).
  - User-facing metrics: helpfulness, clarity, and safety (graded surveys).

- **Safety mitigations**:
  - Always include a clear disclaimer: "Not legal advice. Consult a qualified lawyer." in every reply.
  - Provide source citations for every authoritative claim.
  - Flag low-confidence responses and route to human reviewer.
  - Rate-limit model responses for high-risk categories (criminal, family law, major liabilities).
  - Prohibit the system from drafting formal legal documents (e.g., petitions) without lawyer review.

- **Human-in-the-loop policy**:
  - For any output that suggests a course of action with legal consequences, require explicit human lawyer sign-off before delivering final advice.
  - Maintain an escalation log and audit trail of decisions.

- **Ethical & Legal compliance**:
  - Respect copyright and terms of service; avoid copying proprietary paid resources.
  - Where the text is copyrighted, use short excerpts and cite source and license.

---

**Citations & Licensing**

- Prefer government and public-domain sources (India Code, Supreme Court official site, Law Commission reports, Gazette).
- For third-party materials, include license and permission statements. If a source forbids scraping, do not include it.
- Provide a bibliography section in the final submission listing exact URLs used and snapshot timestamps.

---

**Implementation Roadmap (short)**

1. Finalize list of target sources and confirm permission for scraping/harvesting.
2. Write scrapers/parsers and test on 10 sample documents from each source.
3. Implement preprocessing (cleaning, metadata extraction, chunking).
4. Build embedding pipeline and populate a FAISS index for prototype.
5. Implement hybrid retriever and a simple prompt template connected to an LLM API.
6. Run evaluation on a small test-suite of 30 question-answer pairs; iterate.
7. Add safety/disclaimer layer and human review workflow.

---

**Appendix — Example Prompts & Test Cases**

- Example user question 1: "What are the essential elements of a valid contract under Indian law?"
  - Expected: Cite Indian Contract Act sections, and leading case(s). Provide short explanation.

- Example user question 2: "Can the police arrest without a warrant under Indian law?"
  - Expected: Cite Code of Criminal Procedure sections and relevant Supreme Court judgments.

---

**Next Steps (for the assignment submission)**

- Include `assignment_indian_law_rag.md` in your submission folder.
- If you want, I can now: (a) design the RAG architecture document (Task 2), (b) list exact scrapers and code snippets for Task 3, or (c) implement a small prototype that ingests 10 sample documents and runs retrieval.



---

*Prepared for academic assignment use. Ensure you adapt sources and disclaimers to your institution's requirements.*
