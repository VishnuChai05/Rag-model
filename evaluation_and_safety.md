**Evaluation & Safety Plan for Indian-Law RAG Prototype**

Overview
- Purpose: Provide a concise, reproducible evaluation harness and a safety checklist so the RAG prototype can be measured for retrieval quality and kept within safe bounds for users seeking legal information.

Metrics
- Recall@k (k=1,5,10): whether the gold document appears in top-k retrieved chunks.
- Mean Reciprocal Rank (MRR): average reciprocal rank for first correct retrieval.
- Hallucination checks: flagged by human review or heuristics (unsupported citations, fabricated case names).

Data
- Store a gold test file at `data/eval/gold.jsonl` with entries {id, query, gold_doc_id}.

Automation
- `scripts/evaluate.py` computes recall@k and MRR using the FAISS index and SBERT for query embeddings.
- Results are written to `data/eval/results.csv` for human review.

Safety workflow
- Always provide citations for assertions: doc id, snippet, and URL where available.
- Add an automated flag when (a) model confidence is low, or (b) retrieved sources are sparse. Flagged items should go to a human review queue.
- Maintain a reject-on-risk policy for high-stakes advice. For flagged queries, surface a clear disclaimer, cite uncertainty, and recommend consulting a licensed lawyer.

Next steps
- Expand the gold set to cover 30–100 curated queries across common legal domains.
- Add an annotation UI for labeling hallucinations and bad citations.
- Replace the TF-IDF fallback with BM25 (Elasticsearch/OpenSearch) and tune reranker thresholds.

**Evaluation Results (run on 2025-11-23)**

- Gold queries evaluated: 30
- Recall@1: 0.667
- Recall@5: 1.000
- Recall@10: 1.000
- Mean Reciprocal Rank (MRR): 0.822

Notes on these results
- High Recall@5/10 with lower Recall@1 indicates the correct source is usually retrieved within the top results but not always the top-most item. This suggests hybrid retrieval + reranker is working, but ranking can be improved.
- MRR (0.822) is reasonable for a small prototype corpus. Expect this to change (often drop) when the corpus grows — more documents add more distractors.

Concrete recommendations
- Ingest more canonical Indian law sources: full Indian Bare Acts, Law Commission reports, Supreme Court judgments (structured), and authoritative commentaries. More authoritative documents improve signal and citation quality.
- Improve chunking: make chunks align to semantic units (sections, paragraphs, or judgment reasoning blocks) so retrieved passages are more likely to contain direct answers.
- Tune reranker thresholds: use the cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) on top-k candidates and set confidence cutoffs; move answers below the cutoff to the human-review queue.
- Add BM25 (Elasticsearch/OpenSearch) as the lexical component instead of TF-IDF for better legal-term matching; keep FAISS hybrid for semantics and tune weight `alpha` used by the hybrid merge.
- Add automatic hallucination heuristics and a small annotation UI:
	- Heuristics: (a) check whether generated citations exist in the retrieved docs; (b) check whether the LLM output contains novel case names or statute sections not present in sources; (c) flag low similarity scores from top-k retrieval.
	- UI: a simple static HTML + CSV export or minimal FastAPI + frontend to collect reviewer labels (safe / unsafe / needs correction).
- Add test harness to measure reranker improvements (compare Recall@1 before/after reranker tuning on the gold set).

Quick commands
- Rebuild FAISS index (SBERT preferred):
```
.venv\Scripts\python.exe scripts\rebuild_faiss.py
```
- Run evaluation:
```
.venv\Scripts\python.exe scripts\evaluate.py
```
- Run prototype retrieval with reranker:
```
.venv\Scripts\python.exe scripts\prototype.py --query "<your query>" --rerank --rerank-topk 8
```

Next recommended immediate step
- Implement an automatic hallucination flagging script (heuristics above) and generate a CSV of flagged outputs for the current 30-query gold set so a reviewer can triage them quickly.

