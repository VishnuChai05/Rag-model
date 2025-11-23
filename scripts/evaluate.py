#!/usr/bin/env python3
"""Evaluation harness for the RAG prototype.

Computes recall@k and MRR using the local FAISS index and a small gold Q/A set.

Usage: from the project root (venv active):
  .venv\Scripts\python.exe scripts\evaluate.py

Outputs: `data/eval/results.csv` and printed summary.
"""
import os
import json
import sqlite3
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
FAISS_MAP_PATH = DATA_DIR / "faiss_map.json"
DB_PATH = DATA_DIR / "ingest.db"
GOLD_PATH = DATA_DIR / "eval" / "gold.jsonl"
OUT_CSV = DATA_DIR / "eval" / "results.csv"

def load_faiss_index():
    try:
        import faiss
    except Exception as e:
        print("faiss is required but not importable:", e)
        return None, None
    if not FAISS_INDEX_PATH.exists():
        print(f"FAISS index not found at {FAISS_INDEX_PATH}")
        return None, None
    idx = faiss.read_index(str(FAISS_INDEX_PATH))
    if not FAISS_MAP_PATH.exists():
        print(f"FAISS mapping file not found at {FAISS_MAP_PATH}")
        return idx, None
    with open(FAISS_MAP_PATH, "r", encoding="utf-8") as f:
        faiss_map = json.load(f)
    # faiss_map expected to be {str(faiss_id): chunk_id}
    # convert keys to int
    int_map = {int(k): v for k, v in faiss_map.items()}
    return idx, int_map

def load_chunks_db():
    if not DB_PATH.exists():
        print(f"DB not found at {DB_PATH}")
        return None
    conn = sqlite3.connect(str(DB_PATH))
    return conn

def load_gold():
    if not GOLD_PATH.exists():
        print(f"Gold file not found: {GOLD_PATH}")
        return []
    items = []
    with open(GOLD_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            items.append(json.loads(line))
    return items

def get_chunk_doc_ids(conn, chunk_ids):
    if not chunk_ids:
        return {}
    q = "SELECT id, doc_id FROM chunks WHERE id IN ({})".format(
        ",".join(["?"] * len(chunk_ids))
    )
    cur = conn.execute(q, chunk_ids)
    return {row[0]: row[1] for row in cur.fetchall()}

def compute_query_embedding(model, query):
    # model is a SentenceTransformer instance
    emb = model.encode([query], show_progress_bar=False)
    import numpy as np
    return np.asarray(emb).astype("float32")

def run_faiss_query(idx, q_emb, top_k=10):
    import numpy as np
    if q_emb.ndim == 2:
        q = q_emb
    else:
        q = q_emb.reshape(1, -1)
    D, I = idx.search(q, top_k)
    return I[0].tolist(), D[0].tolist()

def evaluate():
    idx, faiss_map = load_faiss_index()
    conn = load_chunks_db()
    if conn is None:
        print("Cannot open chunks DB; aborting.")
        sys.exit(1)

    # If FAISS index is not available, fall back to a TF-IDF lexical retriever
    use_tfidf_fallback = False
    if idx is None:
        print("FAISS index not available — falling back to TF-IDF retrieval (lexical).")
        use_tfidf_fallback = True
        # load all chunks from DB
        cur = conn.execute("SELECT id, doc_id, text FROM chunks")
        rows = cur.fetchall()
        if not rows:
            print("No chunks found in DB to run TF-IDF fallback; aborting.")
            sys.exit(1)
        chunk_ids_all = [r[0] for r in rows]
        doc_ids_all = [r[1] for r in rows]
        texts_all = [r[2] for r in rows]
        # build TF-IDF matrix
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
        except Exception as e:
            print("scikit-learn is required for TF-IDF fallback. Install with: pip install scikit-learn")
            print(e)
            sys.exit(1)
        vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=50000)
        print("Fitting TF-IDF on", len(texts_all), "chunks...")
        tfidf_matrix = vectorizer.fit_transform(texts_all)
    gold = load_gold()
    if not gold:
        print("No gold items found; aborting.")
        sys.exit(1)

    # load SBERT
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        print("sentence-transformers is required for evaluation. Install with: pip install sentence-transformers")
        print(e)
        sys.exit(1)

    print("Loading SBERT model (all-mpnet-base-v2)...")
    model = SentenceTransformer("all-mpnet-base-v2")

    results = []
    ranks = []
    for item in gold:
        qid = item.get("id")
        query = item.get("query")
        gold_doc = item.get("gold_doc_id")
        top_k = 10
        if not use_tfidf_fallback:
            q_emb = compute_query_embedding(model, query)
            ids, dists = run_faiss_query(idx, q_emb, top_k=top_k)
            # map faiss ids to chunk ids
            chunk_ids = []
            for fid in ids:
                cid = faiss_map.get(fid)
                if cid is not None:
                    chunk_ids.append(cid)
            # get doc ids for these chunk ids
            chunk_doc_map = get_chunk_doc_ids(conn, chunk_ids)
            retrieved_docs = [chunk_doc_map.get(cid) for cid in chunk_ids]
        else:
            # TF-IDF lexical retrieval
            q_vec = vectorizer.transform([query])
            sims = cosine_similarity(q_vec, tfidf_matrix)[0]
            import numpy as np
            top_idxs = np.argsort(-sims)[:top_k]
            chunk_ids = [chunk_ids_all[i] for i in top_idxs]
            # map chunk ids -> doc ids using lists
            retrieved_docs = [doc_ids_all[i] for i in top_idxs]
        # compute rank of gold
        rank = None
        for i, d in enumerate(retrieved_docs, start=1):
            if d == gold_doc:
                rank = i
                break
        if rank is None:
            ranks.append(None)
        else:
            ranks.append(rank)
        results.append({
            "id": qid,
            "query": query,
            "gold_doc": gold_doc,
            "retrieved_docs": retrieved_docs,
            "rank": rank,
        })

    # compute metrics
    def recall_at(k):
        hit = 0
        total = len(ranks)
        for r in ranks:
            if r is not None and r <= k:
                hit += 1
        return hit / total if total else 0.0

    def mrr():
        s = 0.0
        n = 0
        for r in ranks:
            n += 1
            if r is None:
                continue
            s += 1.0 / r
        return s / n if n else 0.0

    r1 = recall_at(1)
    r5 = recall_at(5)
    r10 = recall_at(10)
    mrr_val = mrr()

    # ensure output dir
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "query", "gold_doc", "rank", "retrieved_docs"])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "id": r["id"],
                "query": r["query"],
                "gold_doc": r["gold_doc"],
                "rank": r["rank"] if r["rank"] is not None else "",
                "retrieved_docs": ";".join([d for d in (r["retrieved_docs"] or []) if d])
            })

    print("Evaluation complete")
    print(f"Queries evaluated: {len(ranks)}")
    print(f"Recall@1: {r1:.3f}")
    print(f"Recall@5: {r5:.3f}")
    print(f"Recall@10: {r10:.3f}")
    print(f"MRR: {mrr_val:.3f}")
    print(f"Results written to: {OUT_CSV}")


if __name__ == "__main__":
    evaluate()
