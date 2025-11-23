"""
Preprocessing and chunking script.
- Reads processed document JSON files from `data/processed/`
- Cleans text, performs sentence splitting (naive), chunks into overlapping chunks, and writes chunk JSON to `data/chunks/`.
"""
import os
import json
import re
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE / "data" / "processed"
CHUNKS_DIR = BASE / "data" / "chunks"
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

# Config
WORDS_PER_CHUNK = 300
OVERLAP_WORDS = 75


def normalize_text(text: str) -> str:
    text = text.replace('\u00a0', ' ')
    text = re.sub(r"\s+", ' ', text)
    text = text.strip()
    return text


def word_tokenize(text: str):
    # Simple whitespace tokenizer; replace with tokenizer-based token counts if available
    return text.split()


def chunk_words(words, chunk_size, overlap):
    i = 0
    chunks = []
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(chunk)
        i += chunk_size - overlap
        if len(chunk) < chunk_size:
            break
    return chunks


def process_file(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        doc = json.load(f)
    text = doc.get('extracted_text') or doc.get('text') or ''
    text = normalize_text(text)
    words = word_tokenize(text)
    if len(words) < 50:
        print(f"Skipping short document: {path.name}")
        return

    word_chunks = chunk_words(words, WORDS_PER_CHUNK, OVERLAP_WORDS)
    for idx, wchunk in enumerate(word_chunks):
        chunk_text = ' '.join(wchunk)
        chunk_id = str(uuid.uuid4())
        chunk_record = {
            'chunk_id': chunk_id,
            'doc_id': doc.get('id'),
            'chunk_index': idx,
            'start_word': idx * (WORDS_PER_CHUNK - OVERLAP_WORDS),
            'end_word': idx * (WORDS_PER_CHUNK - OVERLAP_WORDS) + len(wchunk),
            'text': chunk_text,
            'tokens_estimate': len(wchunk)
        }
        out_path = CHUNKS_DIR / f"{chunk_id}.json"
        with open(out_path, 'w', encoding='utf-8') as outf:
            json.dump(chunk_record, outf, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    files = list(PROCESSED_DIR.glob('*.json'))
    print(f"Found {len(files)} processed files to chunk.")
    for p in files:
        try:
            process_file(p)
        except Exception as e:
            print(f"Failed processing {p}: {e}")
