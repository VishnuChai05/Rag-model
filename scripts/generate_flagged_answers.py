#!/usr/bin/env python3
"""Generate answers for flagged queries using a local transformer model fallback.

Reads `data/eval/flagged.csv`, for each flagged row builds a context from retrieved docs
by querying `data/ingest.db`, then calls a local text-generation model (if available)
to produce an answer. Writes `data/eval/flagged_with_answers.csv`.
"""
import csv
from pathlib import Path
import sqlite3
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "ingest.db"
FLAGGED_CSV = DATA_DIR / "eval" / "flagged.csv"
OUT_CSV = DATA_DIR / "eval" / "flagged_with_answers.csv"

def fetch_context_for_docs(conn, doc_ids, chunks_per_doc=2):
    snippets = []
    cur = conn.cursor()
    for doc_id in doc_ids:
        # fetch up to chunks_per_doc chunks for the doc
        cur.execute("SELECT text FROM chunks WHERE doc_id = ? LIMIT ?", (doc_id, chunks_per_doc))
        rows = cur.fetchall()
        for r in rows:
            snippets.append((doc_id, r[0]))
    return snippets

def build_prompt(query, snippets):
    prompt_lines = []
    prompt_lines.append("You are a legal assistant. Use ONLY the provided sources when answering. If the answer cannot be found in the sources, respond: 'I cannot find supporting information in the provided documents.' Provide short, accurate answers and cite sources using [doc_id].")
    prompt_lines.append("")
    prompt_lines.append("Query:")
    prompt_lines.append(query)
    prompt_lines.append("")
    prompt_lines.append("Sources:")
    for doc_id, text in snippets:
        snippet = text.strip().replace('\n', ' ')[:800]
        prompt_lines.append(f"[{doc_id}] {snippet}")
    prompt_lines.append("")
    prompt_lines.append("Answer:")
    return "\n".join(prompt_lines)

def generate_with_transformers(prompt, max_new_tokens=256):
    try:
        from transformers import pipeline, set_seed
    except Exception as e:
        return None, f"transformers-unavailable: {e}"
    try:
        gen = pipeline("text-generation", model="distilgpt2")
        # small model; set seed for determinism
        set_seed(42)
        out = gen(prompt, max_new_tokens=max_new_tokens, do_sample=False)
        text = out[0]["generated_text"]
        # attempt to extract generation after the prompt
        if prompt in text:
            ans = text.split(prompt, 1)[1].strip()
        else:
            ans = text[len(prompt):].strip()
        return ans, None
    except Exception as e:
        return None, f"generation-error: {e}"


def generate_with_openai(prompt, max_tokens=256, model="gpt-3.5-turbo"):
    try:
        # lazy import to avoid hard dependency when not used
        from dotenv import load_dotenv
        load_dotenv()
        from openai import OpenAI
    except Exception as e:
        return None, f"openai-lib-missing: {e}"
    try:
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0
        )
        # new client: extract message content
        content = resp.choices[0].message.get("content") if resp and getattr(resp, 'choices', None) else None
        if content is None:
            # fallback to string conversion
            content = str(resp)
        return content.strip(), None
    except Exception as e:
        return None, f"openai-error: {e}"

def main(args):
    if not FLAGGED_CSV.exists():
        print("Flagged CSV not found:", FLAGGED_CSV)
        sys.exit(1)
    conn = sqlite3.connect(str(DB_PATH))

    rows = []
    with open(FLAGGED_CSV, newline='', encoding='utf-8') as fh:
        r = csv.DictReader(fh)
        for rec in r:
            rows.append(rec)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as fh_out:
        fieldnames = ['id','query','gold_doc','flag','reasons','top_score','retrieved_docs','answer','error']
        w = csv.DictWriter(fh_out, fieldnames=fieldnames)
        w.writeheader()

        for rec in rows:
            flag = rec.get('flag','').lower() == 'true'
            if not flag:
                # copy through without generating
                w.writerow({k: rec.get(k, '') for k in fieldnames})
                continue

            qid = rec.get('id')
            query = rec.get('query')
            retrieved = rec.get('retrieved_docs','')
            doc_ids = [d for d in retrieved.split(';') if d]
            snippets = fetch_context_for_docs(conn, doc_ids[:args.top_docs], chunks_per_doc=args.chunks_per_doc)
            prompt = build_prompt(query, snippets)

            answer = None
            err = None
            if args.use_openai:
                answer, err = generate_with_openai(prompt, max_tokens=args.max_tokens, model=args.model)
            else:
                answer, err = generate_with_transformers(prompt, max_new_tokens=args.max_tokens)

            answer_text = answer.strip() if answer else ''

            w.writerow({
                'id': qid,
                'query': query,
                'gold_doc': rec.get('gold_doc',''),
                'flag': rec.get('flag',''),
                'reasons': rec.get('reasons',''),
                'top_score': rec.get('top_score',''),
                'retrieved_docs': retrieved,
                'answer': answer_text,
                'error': err or ''
            })

    conn.close()
    print('Generated answers written to', OUT_CSV)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--top-docs', type=int, default=3, help='How many retrieved docs to include as context')
    p.add_argument('--chunks-per-doc', type=int, default=2, help='How many chunks per doc to include')
    p.add_argument('--max-tokens', type=int, default=256, help='Max generation tokens')
    p.add_argument('--use-openai', action='store_true', help='Use OpenAI API for generation (reads OPENAI_API_KEY from env or .env)')
    p.add_argument('--model', type=str, default='gpt-3.5-turbo', help='OpenAI model to use when --use-openai is set')
    args = p.parse_args()
    main(args)
