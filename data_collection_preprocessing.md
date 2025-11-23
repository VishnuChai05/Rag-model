# Data Collection & Preprocessing — Indian Legal RAG (Task 3)

This document lists exact sources, crawling/parsing strategy, normalization, metadata schema, anonymization/redaction policy, and reproducible starter scripts for collecting Indian legal materials for a RAG system.

---

## Target sources (authoritative & public)

1. India Code / Legislative Department (Bare Acts)
   - https://www.indiacode.nic.in/
   - https://legislative.gov.in/
2. Supreme Court of India — judgments & orders
   - https://main.sci.gov.in/judgments
3. Selected High Courts (pick those relevant to your scope)
   - Delhi High Court: https://delhicourts.nic.in/
   - Bombay High Court: https://bombayhighcourt.nic.in/
   - Madras High Court: https://www.hcmadras.tn.nic.in/
   - Kerala High Court: https://highcourt.kerala.gov.in/
4. Law Commission of India Reports
   - https://lawcommissionofindia.nic.in/
5. Official Gazette (notifications / rules)
   - https://egazette.nic.in/
6. Ministry / Departmental circulars and notifications (e.g., MCA, RBI)
   - Relevant ministry domain (example: https://www.mca.gov.in/)
7. Open-access secondary sources (government FAQs, explanatory notes)
   - Only when official and public-domain

Notes: Prefer government official portals and public-domain content. Avoid paywalled or proprietary publishers unless you have permission.

---

## Crawling & Harvesting strategy

- Respect `robots.txt` and each site's Terms of Use. Use a conservative crawl rate (e.g., 1 request / 2 seconds) and identify via a clear `User-Agent` string.
- Maintain an ingestion manifest CSV with columns: `source`, `url`, `downloaded_at`, `file_path`, `status`, `notes`.
- Archive original downloads (HTML/PDF) to an `archive/` folder and record checksums for reproducibility.
- Parallelization: limit to a small number of worker threads (2–4) for public government sites.
- Rate limiting and error handling: exponential backoff on 5xx; skip on persistent 4xx (respecting access policy).

---

## Parsing tools & environment notes

- Primary Python libraries (see `requirements.txt`): `requests`, `beautifulsoup4`, `PyMuPDF` (`fitz`), `pdfminer.six`, `pytesseract` (for OCR), `pillow`, `langdetect`, `python-dateutil`, `spacy`, `tqdm`.
- OCR: Use `pytesseract` + Tesseract binary only if PDFs are scanned images; this requires Tesseract installed separately (not a pure-Python package).
- For complex PDFs with multi-column layouts, experiment with `pdfplumber` or `Grobid` for bibliographic extraction.

---

## Metadata extraction fields (schema)

One document record should include the following fields (store in JSON/DB):

- `id`: UUID
- `title`: string
- `type`: enum (`statute`, `judgment`, `report`, `notification`, `faq`, `other`)
- `jurisdiction`: string (`India`, `Supreme Court`, `High Court of Delhi`, etc.)
- `court_or_source`: string
- `date`: ISO-8601 date
- `citation`: string (if available)
- `judges_or_authors`: array[string]
- `sections_or_paragraphs`: array[string] — optional structured sections
- `language`: string (`en` | `hi` | other)
- `tags`: array[string] — subject labels
- `source_url`: string
- `raw_path`: string — path to archived file
- `checksum`: string — sha256 of raw file
- `extracted_text_path`: string
- `processed_at`: timestamp
- `extraction_notes`: string

Store chunk-level metadata for each chunk too: `chunk_id`, `doc_id`, `start_offset`, `end_offset`, `chunk_text`, `embedding_id`.

---

## Text cleaning & normalization pipeline

1. Convert to UTF-8 and normalize whitespace; replace non-breaking spaces.
2. Remove boilerplate (site headers, footers). For judgments, remove repetitive docket or navigation text.
3. Normalize citations and section markers where possible (regex to capture patterns like "Section 73", "S. 73", "Art. 21").
4. Standardize dates to `YYYY-MM-DD`.
5. Normalize multi-lingual content: detect language using `langdetect`. For Hindi or mixed-language documents, keep both languages but mark segments with language tag.
6. Sentence segmentation: use spaCy's sentence tokenizer (or simple newline/period heuristics for legal texts).

---

## Chunking strategy

- Chunk size: target ~400–600 tokens (approx 250–400 words). Use word-based approx if not using tokenizer/token counter.
- Overlap: 50–100 tokens overlap between consecutive chunks to preserve context for retrieval.
- Semantic boundaries: prefer chunking at paragraph or section headings; avoid splitting sentences.
- Save chunk offsets (character-level) so final citation can point to the original paragraph.

Example chunk metadata:
```
{
  "chunk_id": "uuid-chunk-1",
  "doc_id": "uuid-0001",
  "start_char": 1020,
  "end_char": 1420,
  "text": "...",
  "tokens_estimate": 520
}
```

---

## Embedding & indexing notes (brief)

- Compute embeddings per chunk using chosen embedding model. Keep original chunk text and metadata in document DB; store vectors in vector store.
- Keep hybrid index: vector store + ElasticSearch for BM25.

---

## Anonymization & PII handling

Legal documents (court judgments) may contain personal details. Steps:

1. Classify document sensitivity: juvenile cases, sexual offences, or sealed records may require redaction.
2. Automated PII detection:
   - Use regex for identifiers (Aadhaar-like patterns not usually present), email addresses, phone numbers.
   - Use NER (spaCy) to find PERSON, ORG, GPE entities.
3. Redaction policy:
   - For public court judgments, names usually remain public; do not redact unless required by law or local rules (e.g., juvenile cases).
   - For sensitive categories (juvenile, medical), redact names and replace with tags (e.g., `[REDACTED_PERSON]`) and log rationale.
4. Manual review: flag documents for human review if automated detection finds sensitive labels.
5. Logging: keep an audit trail of redaction with `redaction_reason`, `redacted_by`, `redacted_at`.

---

## Provenance, licensing, and archiving

- Always store `source_url` and archived raw file with checksum and `downloaded_at` timestamp.
- Keep a `sources_bibliography.csv` listing all base URLs and snapshot timestamps.
- For copyrighted commentary, store license and permission in metadata; for disallowed sources do not ingest.

---

## Quality checks & validation

- Unit checks on parsing: ensure extracted text length > N (e.g., 200 chars) or flag as failed.
- Random audit: sample 5% of documents for manual validation of metadata and redaction.
- OCR confidence: when using OCR, store confidence and mark for human correction if low.

---

## Starter scripts (see `scripts/`)

This repository includes three starter scripts under `scripts/`:

- `ingest_india_code.py` — download & extract a statute page or PDF and output JSON with metadata.
- `ingest_supreme_court.py` — crawl a judgments index page and download available judgments (HTML/PDF), saving raw and extracted text.
- `preprocess.py` — normalize extracted text, chunk into overlapping passages, and write chunk JSON files ready for embedding.

Each script includes configuration placeholders (rate limits, output folders). Review and adapt `USER_AGENT` and rate limits before running.

---

## Operational cautions

- Tesseract and OCR: installing Tesseract on the system is required for scanned PDF processing. OCR is slower and often error-prone for legal PDFs.
- Legal constraints: some High Court websites have terms restricting automated scraping. Always check and, if in doubt, manually download or request permission.
- Sensitive cases: implement strict access control for datasets containing redacted or sensitive documents.

---

## Next actions you can request

- I can now: (A) prepare the ingestion DB schema and vector-store mapping (Task 4), (B) implement and run the starter scripts on 10 sample documents (Task 5 prototype), or (C) produce a short checklist and config file for deploying the pipeline on Windows (PowerShell compatible commands).


*End of Task 3 planning doc.*
