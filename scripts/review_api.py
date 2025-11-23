#!/usr/bin/env python3
"""FastAPI review server for labeled answers review.

Run with:
  pip install fastapi uvicorn python-dotenv
  uvicorn scripts.review_api:app --reload --host 127.0.0.1 --port 8000

Optional: set `REVIEW_API_TOKEN` in `.env` to require a simple bearer token for POSTs.
"""
from fastapi import FastAPI, Request, Response, HTTPException, Depends
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pathlib import Path
from dotenv import load_dotenv
import os
import json
from typing import Dict, Any

# Try to import the prototype pipeline so we can reuse retrieval+generation
try:
    from scripts import prototype
except Exception:
    # allow the API to start even if prototype import fails; /api/query will return an error
    prototype = None

load_dotenv()
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "eval"
HTML_PATH = DATA_DIR / "review_flagged.html"
LABELS_PATH = DATA_DIR / "labels.csv"

app = FastAPI(title="RAG Review Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET","POST","OPTIONS"],
    allow_headers=["*"],
)

token = os.getenv('REVIEW_API_TOKEN')
security = HTTPBearer() if token else None

async def check_token(credentials: HTTPAuthorizationCredentials = Depends(lambda: None)):
    # If token is configured, validate Bearer token
    if not token:
        return True
    if not credentials:
        raise HTTPException(status_code=401, detail='Authorization required')
    if credentials.scheme.lower() != 'bearer' or credentials.credentials != token:
        raise HTTPException(status_code=403, detail='Invalid token')
    return True

@app.get("/review", response_class=HTMLResponse)
async def get_review():
    if not HTML_PATH.exists():
        raise HTTPException(status_code=404, detail='Review UI not found')
    return HTMLResponse(content=HTML_PATH.read_text(encoding='utf-8'), status_code=200)

@app.get("/", response_class=HTMLResponse)
async def root():
    return await get_review()

@app.post("/save_labels")
async def save_labels(request: Request, valid: bool = Depends(check_token)):
    content_type = request.headers.get('content-type','')
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail='Empty body')
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.write_bytes(body)
    return JSONResponse({"status":"ok","path":str(LABELS_PATH)})

@app.get("/labels.csv")
async def get_labels():
    if not LABELS_PATH.exists():
        raise HTTPException(status_code=404, detail='No labels saved yet')
    return FileResponse(str(LABELS_PATH), media_type='text/csv', filename='labels.csv')


# Simple chat UI and API for quick prompts
CHAT_HTML = DATA_DIR / "simple_chat.html"


@app.get("/chat", response_class=HTMLResponse)
async def chat_ui():
    if not CHAT_HTML.exists():
        raise HTTPException(status_code=404, detail='Chat UI not found')
    return HTMLResponse(content=CHAT_HTML.read_text(encoding='utf-8'), status_code=200)


@app.post("/api/query")
async def api_query(request: Request):
    """Accepts JSON {"query": "..."} and returns retrieval + generated answer.

    This endpoint uses `scripts.prototype` functions if available. If the prototype
    module is not importable, it responds with an error explaining what's missing.
    """
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail='Invalid JSON payload')

    q = payload.get('query') if isinstance(payload, dict) else None
    if not q:
        raise HTTPException(status_code=400, detail='Missing `query` in body')

    if prototype is None:
        return JSONResponse({"error": "server: prototype module unavailable. Ensure scripts/prototype.py is present and importable."}, status_code=500)

    # Run a minimal pipeline: load chunks, retrieve, generate (OpenAI or local fallback)
    try:
        chunks = prototype.load_chunks(prototype.DB_PATH)
    except Exception as e:
        return JSONResponse({"error": f"loading chunks failed: {e}"}, status_code=500)

    try:
        retrieved = prototype.retrieve(q, chunks, top_k=3, alpha=0.6)
    except Exception as e:
        return JSONResponse({"error": f"retrieval failed: {e}"}, status_code=500)

    # attempt generation via OpenAI, then local fallback
    answer = None
    gen_error = None
    try:
        ans = prototype.generate_with_openai(q, retrieved)
        if ans:
            answer = ans
    except Exception as e:
        gen_error = str(e)

    if not answer:
        try:
            local = prototype.generate_with_local_model(q, retrieved)
            if local:
                answer = local
        except Exception as e:
            if not gen_error:
                gen_error = str(e)

    # prepare retrieved snippets for client
    retrieved_out = []
    for i, (c, score) in enumerate(retrieved):
        retrieved_out.append({
            "rank": i + 1,
            "title": c.get('title'),
            "url": c.get('url'),
            "text": (c.get('text') or '')[:1000],
            "score": score,
        })

    return JSONResponse({
        "query": q,
        "answer": answer,
        "retrieved": retrieved_out,
        "gen_error": gen_error,
    })
