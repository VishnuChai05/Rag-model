"""
Prototype retrieval demo (extractive RAG) using TF-IDF for similarity and optional OpenAI generation.

Usage:
  python scripts/prototype.py --query "What are essential elements of a valid contract?"

If `OPENAI_API_KEY` is set in the environment, the script will call OpenAI's chat completions API to generate a concise answer using the retrieved passages as context. Otherwise it prints extractive results.
"""
import sqlite3
import argparse
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from dotenv import load_dotenv

load_dotenv()  # loads .env into environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'ingest.db')

import time
import random
import numpy as np
try:
    import faiss
except Exception:
    faiss = None

try:
    # Use new OpenAI v1 client if available
    from openai import OpenAI
    openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else OpenAI()
except Exception:
    openai_client = None

# Optional local fallback using transformers (only if installed and model available)
try:
    from transformers import pipeline
    _LOCAL_GEN_PIPE = None
    try:
        # Try a small model; users can change to a preferred local model
        _LOCAL_GEN_PIPE = pipeline('text-generation', model='distilgpt2')
    except Exception:
        try:
            _LOCAL_GEN_PIPE = pipeline('text-generation', model='sshleifer/tiny-gpt2')
        except Exception:
            _LOCAL_GEN_PIPE = None
except Exception:
    _LOCAL_GEN_PIPE = None


def load_chunks(db_path):
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DB not found: {db_path}. Run the ingestion pipeline first.")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('''SELECT c.id, c.doc_id, c.chunk_index, c.text, d.title, d.source_url
                   FROM chunks c JOIN documents d ON c.doc_id = d.id''')
    rows = cur.fetchall()
    chunks = []
    for r in rows:
        chunks.append({
            'chunk_id': r[0],
            'doc_id': r[1],
            'chunk_index': r[2],
            'text': r[3],
            'title': r[4],
            'url': r[5]
        })
    conn.close()
    return chunks


def retrieve(query, chunks, top_k=3, alpha=0.6):
    # Hybrid retrieval: run both vector and TF-IDF, then merge scores.
    vec_results = []
    try:
        vec_results = vector_search(query, chunks, top_k=top_k)
    except Exception:
        vec_results = []

    # TF-IDF results
    texts = [c['text'] for c in chunks]
    tfidf_vec = TfidfVectorizer(stop_words='english').fit_transform(texts + [query])
    query_vec = tfidf_vec[-1]
    text_vecs = tfidf_vec[:-1]
    cosine_similarities = linear_kernel(query_vec, text_vecs).flatten()
    tfidf_indices = cosine_similarities.argsort()[::-1][:top_k]
    tfidf_results = [(chunks[idx], float(cosine_similarities[idx])) for idx in tfidf_indices]

    # Normalize both score lists to [0,1]
    def normalize(scores):
        if not scores:
            return {}
        vals = [s for (_, s) in scores]
        lo = min(vals)
        hi = max(vals)
        if hi - lo <= 1e-12:
            return {c['chunk_id']: 1.0 for (c, _) in scores}
        norm = {}
        for (c, s) in scores:
            norm[c['chunk_id']] = (s - lo) / (hi - lo)
        return norm

    vec_norm = normalize(vec_results)
    tfidf_norm = normalize(tfidf_results)

    # Merge by chunk_id using weighted sum
    merged = {}
    for c, _ in vec_results:
        cid = c['chunk_id']
        v = vec_norm.get(cid, 0.0)
        t = tfidf_norm.get(cid, 0.0)
        merged[cid] = (alpha * v) + ((1 - alpha) * t)
    for c, _ in tfidf_results:
        cid = c['chunk_id']
        if cid in merged:
            continue
        v = vec_norm.get(cid, 0.0)
        t = tfidf_norm.get(cid, 0.0)
        merged[cid] = (alpha * v) + ((1 - alpha) * t)

    # Convert merged to sorted list
    merged_items = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    # Map chunk_id back to chunk object
    chunk_map = {c['chunk_id']: c for c in chunks}
    results = []
    for cid, score in merged_items:
        c = chunk_map.get(cid)
        if c:
            results.append((c, float(score)))
    return results


def compute_query_embedding(text: str):
    """Compute a single query embedding using sentence-transformers or OpenAI embeddings."""
    # try sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-mpnet-base-v2')
        emb = model.encode([text], show_progress_bar=False)[0]
        return np.array(emb, dtype='float32')
    except Exception:
        pass

    # fallback to OpenAI embeddings
    try:
        if openai_client is None:
            raise RuntimeError('OpenAI client not available')
        out = openai_client.embeddings.create(model='text-embedding-3-small', input=[text])
        vec = out.data[0]['embedding']
        return np.array(vec, dtype='float32')
    except Exception:
        raise RuntimeError('No embedding method available for query (install sentence-transformers or set OPENAI_API_KEY)')


def vector_search(query: str, chunks: list, top_k: int = 3):
    """Perform vector search using local FAISS index and mapping. Returns list of (chunk, score).

    Raises RuntimeError if FAISS or index/mapping not available.
    """
    if faiss is None:
        raise RuntimeError('faiss not installed')

    base_dir = os.path.dirname(DB_PATH)
    faiss_index_path = os.path.join(base_dir, 'faiss.index')
    faiss_map_path = os.path.join(base_dir, 'faiss_map.json')
    if not os.path.exists(faiss_index_path) or not os.path.exists(faiss_map_path):
        raise RuntimeError('FAISS index or mapping not found')

    with open(faiss_map_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    qvec = compute_query_embedding(query)
    try:
        faiss.normalize_L2(qvec)
    except Exception:
        pass
    qvec = qvec.reshape(1, -1)

    idx = faiss.read_index(faiss_index_path)
    D, I = idx.search(qvec, top_k)

    # build lookup for chunk_id -> chunk object
    chunk_map = {c['chunk_id']: c for c in chunks}
    results = []
    for dist, iid in zip(D[0], I[0]):
        if iid < 0:
            continue
        key = str(int(iid))
        chunk_id = mapping.get(key)
        if not chunk_id:
            continue
        chunk = chunk_map.get(chunk_id)
        if not chunk:
            continue
        results.append((chunk, float(dist)))
    return results


def generate_with_local_model(question, retrieved, max_tokens=200):
    """Generate using a local transformers pipeline if available."""
    if _LOCAL_GEN_PIPE is None:
        return None
    prompt = """Use the following context and answer the question concisely. Include a short disclaimer: This is not legal advice.\n\nContext:\n"""
    prompt += "\n\n".join([f"[{i+1}] {r[0]['title']}: {r[0]['text']}" for i, r in enumerate(retrieved)])
    prompt += f"\n\nQuestion: {question}\nAnswer:" 
    try:
        out = _LOCAL_GEN_PIPE(prompt, max_new_tokens=max_tokens, do_sample=False)
        # pipeline returns list of dicts with 'generated_text'
        text = out[0].get('generated_text') if isinstance(out, list) else str(out)
        return text
    except Exception as e:
        print('Local model generation failed:', e)
        return None


def generate_with_openai(question, retrieved, max_retries=3, base_delay=1.0):
    """Generate an answer using the OpenAI client with retries and exponential backoff on transient errors.

    Returns the generated text or None on failure.
    """
    if openai_client is None:
        print("OpenAI SDK not installed or failed to initialize.")
        return None
    if not OPENAI_API_KEY:
        print("OPENAI_API_KEY not found in environment; skipping generation.")
        return None

    context_text = "\n\n".join([f"[{i+1}] {r[0]['title']} ({r[0]['url']}):\n{r[0]['text']}" for i, r in enumerate(retrieved)])

    # Strong formatting instructions: concise numbered elements with square-bracket citations
    system_prompt = (
        "You are a concise legal research assistant for Indian law. Use ONLY the provided context when answering. "
        "Answer in a numbered list of the essential elements, each item 1-2 short sentences max. "
        "Cite supporting context items using square-bracket numeric citations (e.g., [1]). "
        "Do NOT invent laws or facts. If the context does not support an element, say 'Not supported by provided context.' for that item. "
        "Append a single-line disclaimer at the end: 'Disclaimer: This is not legal advice.'"
    )

    # Provide a short few-shot example to steer output format
    example_q = "What are the essential elements of a valid contract?"
    example_ctx = "[1] Indian Contract Act, 1872 — Section 10: ... (offer and acceptance)\n[2] Sample text: consideration is value exchanged"
    example_ans = (
        "1. Offer and acceptance — A lawful proposal and its unqualified acceptance form an agreement [1].\n"
        "2. Consideration — Something of value exchanged between parties, which must be lawful [2].\n"
        "Disclaimer: This is not legal advice."
    )

    user_prompt = (
        f"Context:\n{context_text}\n\nQuestion: {question}\n\n"
        "Return ONLY the answer text in the exact format shown in the example. "
        "Example:\n"
        f"Q: {example_q}\nContext:\n{example_ctx}\nA:\n{example_ans}\n\nNow answer the question above using the provided Context."
    )

    attempt = 0
    while attempt <= max_retries:
        try:
            resp = openai_client.chat.completions.create(
                model='gpt-3.5-turbo',
                messages=[{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_prompt}],
                max_tokens=400,
                temperature=0.0,
            )
            try:
                return resp.choices[0].message.content
            except Exception:
                return resp['choices'][0]['message']['content']
        except Exception as e:
            err_text = str(e)
            is_transient = False
            if any(tok in err_text.lower() for tok in ['rate limit', '429', 'quota', 'insufficient_quota']):
                is_transient = True

            if is_transient and attempt < max_retries:
                delay = base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                print(f"Transient OpenAI error (attempt {attempt+1}/{max_retries}). Retrying in {delay:.1f}s...")
                time.sleep(delay)
                attempt += 1
                continue
            else:
                if 'insufficient_quota' in err_text or 'quota' in err_text or '429' in err_text:
                    print('OpenAI API error: quota exceeded or insufficient quota. Check your plan and billing at https://platform.openai.com/account/billing.')
                else:
                    print('OpenAI API error:', err_text)
                return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--query', required=True)
    parser.add_argument('--topk', type=int, default=3)
    parser.add_argument('--no-gen', action='store_true', help='Skip LLM generation; only show retrieved passages')
    parser.add_argument('--alpha', type=float, default=0.6, help='Weight for vector score in hybrid retrieval (0-1)')
    parser.add_argument('--rerank', action='store_true', help='Rerank top candidates with a cross-encoder')
    parser.add_argument('--rerank-topk', type=int, default=10, help='Number of candidates to consider for reranking')
    parser.add_argument('--rerank-model', type=str, default='cross-encoder/ms-marco-MiniLM-L-6-v2', help='Cross-encoder model name')
    args = parser.parse_args()

    chunks = load_chunks(DB_PATH)
    if not chunks:
        print("No chunks found in DB. Run the ingestion pipeline first.")
        return
    # retrieve a larger set if we plan to rerank
    retrieve_k = max(args.topk, args.rerank_topk if getattr(args, 'rerank_topk', None) else args.topk)
    retrieved = retrieve(args.query, chunks, top_k=retrieve_k, alpha=args.alpha)

    # optional rerank
    if args.rerank:
        try:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder(args.rerank_model)
            # prepare texts for scoring: pairwise (query, passage)
            passages = [r[0]['text'] for r in retrieved][:args.rerank_topk]
            pairs = [(args.query, p) for p in passages]
            scores = reranker.predict(pairs)
            # merge scores into retrieved list (keep only topk)
            scored = []
            for i, (chunk, _) in enumerate(retrieved[:args.rerank_topk]):
                scored.append((chunk, float(scores[i])))
            # sort and keep top args.topk
            scored = sorted(scored, key=lambda x: x[1], reverse=True)[:args.topk]
            retrieved = scored
        except Exception as e:
            print('Reranker unavailable or failed:', e)
            print('Continuing without reranking.')
    print("Top retrieved passages:")
    for i, (c, score) in enumerate(retrieved, start=1):
        print(f"[{i}] Score: {score:.4f} — {c['title']} ({c['url']})")
        text_excerpt = c['text'][:400].replace('\n', ' ')
        print(text_excerpt)
        print('---')

    # Optional: use OpenAI to generate answer (unless --no-gen)
    if args.no_gen:
        print("\nGeneration skipped by user (--no-gen).")
        return

    answer = generate_with_openai(args.query, retrieved)
    if answer:
        print("\nGenerated Answer:\n")
        print(answer)
    else:
        # Try local fallback if available
        local_ans = generate_with_local_model(args.query, retrieved)
        if local_ans:
            print("\nGenerated Answer (local fallback):\n")
            print(local_ans)
        else:
            print("\nNo generation performed (OpenAI key missing, quota exceeded, or generation failed). Provide the retrieved passages as answer instead.")


if __name__ == '__main__':
    main()
