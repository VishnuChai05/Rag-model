"""
Simple starter script to download and extract a statute page or PDF from India Code.
- This is a minimal example. Adapt selectors and error handling to the real pages you target.
"""
import requests
from bs4 import BeautifulSoup
import fitz  # PyMuPDF
import os
import uuid
import hashlib
import json
from datetime import datetime

USER_AGENT = "AcademicRAGBot/1.0 (+https://your-institute.example)"
HEADERS = {"User-Agent": USER_AGENT}

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url, out_path):
    r = requests.get(url, headers=HEADERS, stream=True, timeout=30)
    r.raise_for_status()
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(8192):
            f.write(chunk)
    return out_path


def extract_text_from_pdf(path):
    doc = fitz.open(path)
    pages = []
    for page in doc:
        pages.append(page.get_text())
    return "\n\n".join(pages)


def extract_text_from_html(html):
    soup = BeautifulSoup(html, "lxml")
    # Remove scripts/styles
    for s in soup(["script", "style", "header", "footer", "nav"]):
        s.extract()
    # Main content heuristic: look for article/body
    main = soup.find(lambda tag: tag.name in ["article", "main"])
    if not main:
        main = soup.find("body")
    text = main.get_text("\n", strip=True)
    return text


def ingest_url(url):
    print("Fetching:", url)
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    content_type = r.headers.get("Content-Type", "")
    doc_id = str(uuid.uuid4())
    downloaded_at = datetime.utcnow().isoformat() + "Z"

    if "application/pdf" in content_type or url.lower().endswith('.pdf'):
        fname = f"{doc_id}.pdf"
        out_path = os.path.join(OUT_DIR, fname)
        open(out_path, "wb").write(r.content)
        checksum = sha256_file(out_path)
        text = extract_text_from_pdf(out_path)
        raw_path = out_path
    else:
        # HTML
        html = r.text
        fname = f"{doc_id}.html"
        out_path = os.path.join(OUT_DIR, fname)
        open(out_path, "w", encoding="utf-8").write(html)
        checksum = sha256_file(out_path)
        text = extract_text_from_html(html)
        raw_path = out_path

    # Basic metadata extraction heuristics
    title = None
    try:
        soup = BeautifulSoup(r.text, "lxml")
        if soup.title:
            title = soup.title.string.strip()
    except Exception:
        pass

    record = {
        "id": doc_id,
        "title": title or "",
        "type": "statute",
        "jurisdiction": "India",
        "court_or_source": "India Code",
        "date": None,
        "citation": None,
        "judges_or_authors": [],
        "language": "en",
        "tags": [],
        "source_url": url,
        "raw_path": raw_path,
        "checksum": checksum,
        "extracted_text_path": None,
        "extracted_text": text,
        "processed_at": downloaded_at,
        "extraction_notes": "auto-extracted"
    }

    out_json = os.path.join(os.path.dirname(OUT_DIR), "processed", f"{doc_id}.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print("Saved processed JSON:", out_json)
    return out_json


if __name__ == "__main__":
    # Example: replace with a real India Code statute URL
    example_url = "https://www.indiacode.nic.in/...replace-with-real-path..."
    print("Note: Replace `example_url` with an actual India Code page or PDF URL before running.")
    try:
        ingest_url(example_url)
    except Exception as e:
        print("Error during ingest:", e)
        print("Check URL, network, and robots.txt before crawling.")
