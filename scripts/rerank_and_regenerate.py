#!/usr/bin/env python3
"""Rerank FAISS top-k candidates with a CrossEncoder and regenerate answers for remaining flagged items.

Produces:
- data/eval/rerank_results.csv (per-query before/after ranks)
- data/eval/remaining_flagged.csv (queries still flagged after rerank)
Then calls `scripts/generate_flagged_answers.py --use-openai` for remaining flagged rows.
"""
import json
from pathlib import Path
import sqlite3
import sys
import csv
import argparse

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
FAISS_MAP_PATH = DATA_DIR / "faiss_map.json"
DB_PATH = DATA_DIR / "ingest.db"
GOLD_PATH = DATA_DIR / "eval" / "gold.jsonl"
RERANK_OUT = DATA_DIR / "eval" / "rerank_results.csv"
REMAINING_FLAGGED = DATA_DIR / "eval" / "remaining_flagged.csv"

def load_gold():
    items = []
    with open(GOLD_PATH, 'r', encoding='utf-8') as fh:
        for line in fh:
            items.append(json.loads(line))
    return items

def load_faiss():
    try:
        import faiss
    except Exception as e:
        print("faiss required:", e)
        sys.exit(1)
    if not FAISS_INDEX_PATH.exists():
        print("FAISS index missing at", FAISS_INDEX_PATH)
        sys.exit(1)
    idx = faiss.read_index(str(FAISS_INDEX_PATH))
    with open(FAISS_MAP_PATH, 'r', encoding='utf-8') as f:
        faiss_map = json.load(f)
    faiss_map = {int(k): v for k, v in faiss_map.items()}
    return idx, faiss_map

def get_chunks_for_ids(conn, chunk_ids):
    if not chunk_ids:
        return {}
    q = "SELECT id, doc_id, text FROM chunks WHERE id IN ({})".format(','.join(['?']*len(chunk_ids)))
    cur = conn.execute(q, chunk_ids)
    return {r[0]: {'doc_id': r[1], 'text': r[2]} for r in cur.fetchall()}

def compute_query_embedding(model, query):
    emb = model.encode([query], show_progress_bar=False)
    import numpy as np
    return np.asarray(emb).astype('float32')

def faiss_search(idx, q_emb, top_k=10):
    if q_emb.ndim == 2:
        q = q_emb
    else:
        q = q_emb.reshape(1, -1)
    D, I = idx.search(q, top_k)
    return I[0].tolist(), D[0].tolist()

def main(args):
    gold = load_gold()
    idx, faiss_map = load_faiss()
    conn = sqlite3.connect(str(DB_PATH))

    try:
        from sentence_transformers import SentenceTransformer
        from sentence_transformers import CrossEncoder
    except Exception as e:
        print("sentence-transformers and CrossEncoder required. Install with: pip install sentence-transformers")
        print(e)
        sys.exit(1)

    sbert = SentenceTransformer('all-mpnet-base-v2')
    print('Loading cross-encoder', args.rerank_model)
    reranker = CrossEncoder(args.rerank_model)

    RERANK_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RERANK_OUT, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=['id','query','gold_doc','before_rank','after_rank','before_docs','after_docs','before_scores','after_scores'])
        writer.writeheader()

        remaining = []
        for item in gold:
            qid = item['id']
            query = item['query']
            gold_doc = item['gold_doc_id']
            q_emb = compute_query_embedding(sbert, query)
            top_k = args.top_k
            ids, dists = faiss_search(idx, q_emb, top_k=top_k)
            chunk_ids = [faiss_map.get(fid) for fid in ids]
            chunk_map = get_chunks_for_ids(conn, [c for c in chunk_ids if c])
            passages = [chunk_map.get(cid, {}).get('text','') for cid in chunk_ids]
            before_docs = [chunk_map.get(cid, {}).get('doc_id','') for cid in chunk_ids]
            # before rank: position of gold doc
            before_rank = None
            for i, d in enumerate(before_docs, start=1):
                if d == gold_doc:
                    before_rank = i
                    break

            # rerank using cross-encoder
            pairs = [[query, p] for p in passages]
            scores = reranker.predict(pairs)
            import numpy as np
            order = np.argsort(-scores)
            after_docs = [before_docs[i] for i in order]
            after_scores = [float(scores[i]) for i in order]
            after_rank = None
            for i, d in enumerate(after_docs, start=1):
                if d == gold_doc:
                    after_rank = i
                    break

            writer.writerow({
                'id': qid,
                'query': query,
                'gold_doc': gold_doc,
                'before_rank': before_rank or '',
                'after_rank': after_rank or '',
                'before_docs': ';'.join([d for d in before_docs if d]),
                'after_docs': ';'.join([d for d in after_docs if d]),
                'before_scores': ';'.join([f"{float(x):.4f}" for x in dists]),
                'after_scores': ';'.join([f"{float(x):.4f}" for x in after_scores])
            })

            # determine if still flagged: gold not at rank 1 or top score low
            top_after_score = after_scores[0] if after_scores else 0.0
            if after_rank != 1 or top_after_score < args.min_score:
                remaining.append({'id': qid, 'query': query, 'gold_doc': gold_doc, 'flag': 'True', 'reasons': f"after_rank={after_rank};top_after_score={top_after_score:.3f}", 'top_score': f"{top_after_score:.4f}", 'retrieved_docs': ';'.join(after_docs)})

    # write remaining flagged csv
    with open(REMAINING_FLAGGED, 'w', newline='', encoding='utf-8') as fh2:
        writer2 = csv.DictWriter(fh2, fieldnames=['id','query','gold_doc','flag','reasons','top_score','retrieved_docs'])
        writer2.writeheader()
        for r in remaining:
            writer2.writerow(r)

    print('Reranking complete. Results:', RERANK_OUT)
    print('Remaining flagged count:', len(remaining), 'written to', REMAINING_FLAGGED)

    # regenerate answers for remaining flagged using OpenAI via existing script
    if remaining:
        print('Regenerating answers for remaining flagged queries using OpenAI...')
        import subprocess
        cmd = [sys.executable, str(ROOT / 'scripts' / 'generate_flagged_answers.py'), '--use-openai', '--top-docs', str(args.top_docs), '--chunks-per-doc', str(args.chunks_per_doc), '--max-tokens', str(args.max_tokens)]
        # generate_flagged_answers.py reads flagged.csv by default; back it up and replace
        import shutil
        backup = DATA_DIR / 'eval' / 'flagged.backup.csv'
        orig = DATA_DIR / 'eval' / 'flagged.csv'
        if orig.exists():
            shutil.copy(orig, backup)
        # write remaining to flagged.csv so generator picks them up
        with open(orig, 'w', newline='', encoding='utf-8') as fh3:
            w3 = csv.DictWriter(fh3, fieldnames=['id','query','gold_doc','flag','reasons','top_score','retrieved_docs'])
            w3.writeheader()
            for r in remaining:
                w3.writerow(r)

        subprocess.run(cmd, check=True)

        # restore original flagged.csv
        if backup.exists():
            shutil.move(str(backup), str(orig))

    conn.close()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--top-k', type=int, default=10)
    p.add_argument('--rerank-model', type=str, default='cross-encoder/ms-marco-MiniLM-L-6-v2')
    p.add_argument('--min-score', type=float, default=0.6)
    p.add_argument('--top-docs', type=int, default=3)
    p.add_argument('--chunks-per-doc', type=int, default=2)
    p.add_argument('--max-tokens', type=int, default=512)
    args = p.parse_args()
    main(args)
