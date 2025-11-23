#!/usr/bin/env python3
"""Rebuild FAISS index from chunks stored in `data/ingest.db`.

This computes embeddings for each chunk (SBERT local model preferred) and
writes `data/faiss.index` and `data/faiss_map.json`.
"""
import os
from pathlib import Path
import sqlite3
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "ingest.db"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
FAISS_MAP_PATH = DATA_DIR / "faiss_map.json"

def load_chunks():
    if not DB_PATH.exists():
        print("DB not found:", DB_PATH)
        sys.exit(1)
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.execute("SELECT id, text FROM chunks ORDER BY rowid")
    rows = cur.fetchall()
    conn.close()
    return rows

def compute_embeddings_sbert(texts, model_name="all-mpnet-base-v2", batch_size=32):
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer(model_name)
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        e = model.encode(batch, show_progress_bar=False)
        embs.append(e)
    emb = np.vstack(embs).astype("float32")
    return emb

def compute_embeddings_openai(texts, batch_size=16):
    try:
        import openai
    except Exception as e:
        print("OpenAI package not available:", e)
        return None
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY not set; cannot use OpenAI embeddings fallback.")
        return None
    openai.api_key = api_key
    import numpy as np
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        resp = openai.Embedding.create(model="text-embedding-3-small", input=batch)
        for r in resp.data:
            embs.append(r.embedding)
    return np.asarray(embs, dtype="float32")

def build_faiss_index(embs):
    import faiss
    import numpy as np
    # normalize for cosine similarity then use IndexFlatIP
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms==0] = 1.0
    embs_norm = embs / norms
    dim = embs_norm.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs_norm)
    return index

def main():
    rows = load_chunks()
    if not rows:
        print("No chunks found in DB.")
        sys.exit(1)
    ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]

    # try SBERT first
    try:
        print("Attempting SentenceTransformer embeddings (all-mpnet-base-v2)...")
        embs = compute_embeddings_sbert(texts)
    except Exception as e:
        print("SBERT failed or not available:", e)
        embs = None

    if embs is None:
        print("Trying OpenAI embeddings as fallback...")
        embs = compute_embeddings_openai(texts)

    if embs is None:
        print("No embedding method available. Install sentence-transformers or set OPENAI_API_KEY.")
        sys.exit(1)

    print(f"Computed embeddings for {len(texts)} chunks. Building FAISS index...")
    index = build_faiss_index(embs)
    print("Writing FAISS index to:", FAISS_INDEX_PATH)
    FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    import faiss
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    # write mapping: faiss id (int) -> chunk id
    faiss_map = {str(i): ids[i] for i in range(len(ids))}
    with open(FAISS_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(faiss_map, f, ensure_ascii=False, indent=2)

    print("FAISS index and mapping written.")

if __name__ == '__main__':
    main()
