"""
Starter ingestion pipeline skeleton.
- Reads processed JSON files from `data/processed/`
- Performs chunking (if not already done), computes embeddings (placeholder), inserts metadata into SQLite/Postgres, and writes vectors to FAISS (local) mapping.

This is a minimal, self-contained example for development and testing. Replace placeholder embedding and DB code with your production integrations.
"""
import os
import json
import sqlite3
import uuid
from pathlib import Path
from typing import List
from dotenv import load_dotenv
import os

load_dotenv()  # loads .env into environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# OPENAI_API_KEY is available for use by embedding functions if desired

import numpy as np
try:
    import faiss
except Exception:
    faiss = None

# Try to load a sentence-transformers model for local embeddings
try:
    from sentence_transformers import SentenceTransformer
    SBERT_MODEL = SentenceTransformer('all-mpnet-base-v2')
except Exception:
    SBERT_MODEL = None

BASE = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE / "data" / "processed"
CHUNKS_DIR = BASE / "data" / "chunks"
FAISS_MAP = BASE / "data" / "faiss_map.json"

# Placeholder embedding function: replace with real API/model call
def compute_embeddings(texts: List[str]) -> List[List[float]]:
    """Compute embeddings for a list of texts.

    Uses SentenceTransformer if available; raises RuntimeError if no embedding method is available.
    Returns a list of float vectors (list of lists).
    """
    if SBERT_MODEL is not None:
        vecs = SBERT_MODEL.encode(texts, show_progress_bar=False, batch_size=32)
        # Ensure float32
        return [v.astype('float32').tolist() for v in np.array(vecs)]

    # If SBERT isn't available, try OpenAI embeddings via REST client if key present
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else OpenAI()
        out = client.embeddings.create(model='text-embedding-3-small', input=texts)
        vectors = [item['embedding'] for item in out.data]
        return [np.array(v, dtype='float32').tolist() for v in vectors]
    except Exception:
        raise RuntimeError('No embedding model available: install sentence-transformers or provide OpenAI key')


def _ensure_faiss_index(dim: int):
    """Load or create a FAISS index and mapping file. Returns (index, mapping_dict, next_id).

    mapping maps string(index_int) -> chunk_id
    """
    index_path = FAISS_MAP.parent / 'faiss.index'
    mapping_path = FAISS_MAP
    mapping = {}
    if faiss is None:
        raise RuntimeError('faiss is not installed; please install faiss-cpu')

    if index_path.exists() and mapping_path.exists():
        try:
            idx = faiss.read_index(str(index_path))
            with open(mapping_path, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
            next_id = idx.ntotal
            return idx, mapping, next_id
        except Exception:
            # Fall through to create a new index
            pass

    # create new index (inner product) and mapping
    idx = faiss.IndexFlatIP(dim)
    # optionally wrap in IndexIDMap if needing explicit ids (we'll use sequential ids)
    next_id = 0
    return idx, {}, next_id


def ensure_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        title TEXT,
        type TEXT,
        source_url TEXT,
        raw_path TEXT,
        checksum TEXT,
        processed_at TEXT
    )
    ''')
    cur.execute('''
    CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        doc_id TEXT,
        chunk_index INTEGER,
        start_char INTEGER,
        end_char INTEGER,
        text TEXT,
        tokens_estimate INTEGER,
        embedding_id TEXT
    )
    ''')
    conn.commit()
    return conn


def ingest_processed_json(path: Path, conn):
    with open(path, 'r', encoding='utf-8') as f:
        doc = json.load(f)
    doc_id = doc.get('id') or str(uuid.uuid4())

    # Idempotence check
    cur = conn.cursor()
    cur.execute('SELECT id FROM documents WHERE id = ?', (doc_id,))
    if cur.fetchone():
        print(f"Document {doc_id} already ingested — skipping.")
        return

    # Insert document row
    cur.execute(
        'INSERT INTO documents (id, title, type, source_url, raw_path, checksum, processed_at) VALUES (?, ?, ?, ?, ?, ?, ?)',
        (doc_id, doc.get('title'), doc.get('type'), doc.get('source_url'), doc.get('raw_path'), doc.get('checksum'), doc.get('processed_at'))
    )
    conn.commit()

    # If chunk files exist, use them; otherwise chunk text here (simple fallback)
    chunk_files = list((BASE / 'data' / 'chunks').glob('*.json'))
    doc_chunks = [p for p in chunk_files if p.stem.startswith(doc_id[:8]) or True]

    # For demo: create one chunk from the whole text
    text = doc.get('extracted_text') or doc.get('text') or ''
    if not text:
        print(f"No text for {doc_id} — skipping chunks.")
        return

    chunk_id = str(uuid.uuid4())
    chunk_record = {
        'id': chunk_id,
        'doc_id': doc_id,
        'chunk_index': 0,
        'start_char': 0,
        'end_char': len(text),
        'text': text[:2000],
        'tokens_estimate': len(text.split())
    }

    cur.execute(
        'INSERT INTO chunks (id, doc_id, chunk_index, start_char, end_char, text, tokens_estimate, embedding_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
        (chunk_record['id'], chunk_record['doc_id'], chunk_record['chunk_index'], chunk_record['start_char'], chunk_record['end_char'], chunk_record['text'], chunk_record['tokens_estimate'], None)
    )
    conn.commit()

    # Compute embedding for chunk
    try:
        vectors = compute_embeddings([chunk_record['text']])
    except Exception as e:
        print(f"Failed to compute embeddings for chunk {chunk_id}: {e}")
        return

    vec = np.array(vectors, dtype='float32')

    # Persist vectors to FAISS index and mapping
    try:
        index_path = FAISS_MAP.parent / 'faiss.index'
        idx, mapping, next_id = _ensure_faiss_index(dim=vec.shape[1])

        # Normalize vectors for cosine similarity when using Inner Product
        try:
            faiss.normalize_L2(vec)
        except Exception:
            pass

        # Add vectors to index
        idx.add(vec)
        # assigned ids are next_id .. next_id + n - 1
        assigned_start = next_id
        assigned_ids = list(range(assigned_start, assigned_start + vec.shape[0]))

        # update mapping with assigned ids -> chunk_id
        for offset, assigned in enumerate(assigned_ids):
            mapping[str(assigned)] = chunk_record['id']

        # save index and mapping
        faiss.write_index(idx, str(index_path))
        with open(FAISS_MAP, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, indent=2)

        # Update chunk row with embedding_id (store FAISS integer id)
        cur.execute('UPDATE chunks SET embedding_id = ? WHERE id = ?', (str(assigned_ids[0]), chunk_record['id']))
        conn.commit()
        print(f"Ingested doc {doc_id} with chunk {chunk_id} and faiss_id {assigned_ids[0]}.")
    except Exception as e:
        print(f"Failed to persist vector to FAISS for chunk {chunk_id}: {e}")
        # As fallback, store a UUID mapping
        vector_id = str(uuid.uuid4())
        if FAISS_MAP.exists():
            with open(FAISS_MAP, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
        else:
            mapping = {}
        mapping[vector_id] = chunk_record['id']
        with open(FAISS_MAP, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, indent=2)
        cur.execute('UPDATE chunks SET embedding_id = ? WHERE id = ?', (vector_id, chunk_record['id']))
        conn.commit()
        print(f"Ingested doc {doc_id} with chunk {chunk_id} and fallback vector id {vector_id}.")


if __name__ == '__main__':
    db = ensure_db(BASE / 'data' / 'ingest.db')
    processed_files = list(PROCESSED_DIR.glob('*.json'))
    print(f"Found {len(processed_files)} processed files.")
    for p in processed_files:
        try:
            ingest_processed_json(p, db)
        except Exception as e:
            print(f"Failed to ingest {p}: {e}")
