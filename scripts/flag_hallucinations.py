#!/usr/bin/env python3
"""Flag likely hallucinations or low-confidence retrievals using retrieval heuristics.

Heuristics used:
- If the gold document is not present in top_k retrieved docs -> flag
- If the top retrieval similarity score is below `--min-score` threshold -> flag

Outputs CSV: `data/eval/flagged.csv`
"""
import json
import sqlite3
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
FAISS_MAP_PATH = DATA_DIR / "faiss_map.json"
DB_PATH = DATA_DIR / "ingest.db"
GOLD_PATH = DATA_DIR / "eval" / "gold.jsonl"
OUT_CSV = DATA_DIR / "eval" / "flagged.csv"

def load_gold():
    if not GOLD_PATH.exists():
        print("Gold file not found:", GOLD_PATH)
        return []
    items = []
    with open(GOLD_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            items.append(json.loads(line))
    return items

def load_faiss():
    try:
        import faiss
    except Exception:
        return None, None
    if not FAISS_INDEX_PATH.exists():
        return None, None
    idx = faiss.read_index(str(FAISS_INDEX_PATH))
    if FAISS_MAP_PATH.exists():
        with open(FAISS_MAP_PATH, "r", encoding="utf-8") as f:
            faiss_map = json.load(f)
        faiss_map = {int(k): v for k, v in faiss_map.items()}
    else:
        faiss_map = None
    return idx, faiss_map

def load_chunks_db():
    if not DB_PATH.exists():
        print("DB missing:", DB_PATH)
        sys.exit(1)
    conn = sqlite3.connect(str(DB_PATH))
    return conn

def compute_query_embedding(model, query):
    emb = model.encode([query], show_progress_bar=False)
    import numpy as np
    return np.asarray(emb).astype("float32")

def run_faiss_query(idx, q_emb, top_k=10):
    if q_emb.ndim == 2:
        q = q_emb
    else:
        q = q_emb.reshape(1, -1)
    D, I = idx.search(q, top_k)
    return I[0].tolist(), D[0].tolist()

def tfidf_fallback_build(conn):
    from sklearn.feature_extraction.text import TfidfVectorizer
    cur = conn.execute("SELECT id, doc_id, text FROM chunks ORDER BY rowid")
    rows = cur.fetchall()
    ids = [r[0] for r in rows]
    doc_ids = [r[1] for r in rows]
    texts = [r[2] for r in rows]
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=50000)
    mat = vectorizer.fit_transform(texts)
    return vectorizer, mat, ids, doc_ids

def main(args):
    gold = load_gold()
    if not gold:
        print("No gold queries found; aborting.")
        sys.exit(1)

    conn = load_chunks_db()
    idx, faiss_map = load_faiss()
    use_tfidf = False
    if idx is None:
        print("FAISS index unavailable — using TF-IDF fallback for retrieval.")
        use_tfidf = True
        try:
            vectorizer, tfidf_mat, chunk_ids_all, doc_ids_all = tfidf_fallback_build(conn)
            from sklearn.metrics.pairwise import cosine_similarity
        except Exception as e:
            print("TF-IDF fallback unavailable (scikit-learn missing):", e)
            sys.exit(1)

    # load SBERT for query embeddings even when using TF-IDF (we may still use embedding-based score)
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        print("sentence-transformers is required: pip install sentence-transformers")
        raise e
    model = SentenceTransformer("all-mpnet-base-v2")

    import csv
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id","query","gold_doc","top_score","in_top_k","retrieved_docs","flag","reasons"])
        w.writeheader()

        for item in gold:
            qid = item.get("id")
            query = item.get("query")
            gold_doc = item.get("gold_doc_id")
            top_k = args.top_k
            reasons = []

            if not use_tfidf:
                q_emb = compute_query_embedding(model, query)
                ids, scores = run_faiss_query(idx, q_emb, top_k=top_k)
                # map to chunk ids -> doc ids
                chunk_ids = [faiss_map.get(fid) for fid in ids if faiss_map is not None]
                # fetch doc ids for chunk_ids
                if chunk_ids:
                    qmarks = ",".join(["?"]*len(chunk_ids))
                    cur = conn.execute(f"SELECT id, doc_id FROM chunks WHERE id IN ({qmarks})", chunk_ids)
                    mapping = {r[0]: r[1] for r in cur.fetchall()}
                    retrieved_docs = [mapping.get(cid) for cid in chunk_ids]
                else:
                    retrieved_docs = []
                top_score = float(scores[0]) if scores else 0.0
            else:
                # TF-IDF retrieval
                q_vec = vectorizer.transform([query])
                sims = cosine_similarity(q_vec, tfidf_mat)[0]
                import numpy as np
                top_idxs = np.argsort(-sims)[:top_k]
                retrieved_docs = [doc_ids_all[i] for i in top_idxs]
                top_score = float(sims[top_idxs[0]]) if len(top_idxs)>0 else 0.0

            in_top_k = gold_doc in (retrieved_docs or [])
            if not in_top_k:
                reasons.append("gold_missing_in_top_k")
            if top_score < args.min_score:
                reasons.append(f"low_top_score<{args.min_score}")

            flag = len(reasons) > 0
            w.writerow({
                "id": qid,
                "query": query,
                "gold_doc": gold_doc,
                "top_score": f"{top_score:.4f}",
                "in_top_k": str(in_top_k),
                "retrieved_docs": ";".join([d for d in (retrieved_docs or []) if d]),
                "flag": str(flag),
                "reasons": ";".join(reasons)
            })

    print("Flagging complete. Output:", OUT_CSV)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--min-score", type=float, default=0.60, help="Minimum top retrieval score required (FAISS similarity or TF-IDF cosine)")
    args = p.parse_args()
    main(args)
