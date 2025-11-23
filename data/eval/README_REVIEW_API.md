Review API
==============

This directory contains a small review UI (`review_flagged.html`) and a FastAPI-based server to host it and accept labeled CSVs.

Quick start
1. Install dependencies in your virtualenv:
   ```powershell
   .venv\Scripts\python.exe -m pip install fastapi uvicorn python-dotenv
   ```
2. (Optional) Add a token to `.env` for simple auth:
   ```dotenv
   REVIEW_API_TOKEN=your-secret-token
   ```
3. Run the server:
   ```powershell
   .venv\Scripts\python.exe -m uvicorn scripts.review_api:app --reload --host 127.0.0.1 --port 8000
   ```
4. Open the UI in your browser:
   http://localhost:8000/review

Endpoints
- `GET /review` — serves the static review UI
- `POST /save_labels` — accepts `text/csv` and saves to `data/eval/labels.csv` (if `REVIEW_API_TOKEN` set, send Authorization: Bearer <token>)
- `GET /labels.csv` — download saved labels

Notes
- This is a minimal app intended for local use only. For production, run behind a proper server and enable HTTPS and authentication.
