"""
Starter crawler for Supreme Court judgments listing pages.
This script is a minimal example: adapt selectors and pagination logic to the real site.
"""
import requests
from bs4 import BeautifulSoup
import os
import uuid
import json
from datetime import datetime

USER_AGENT = "AcademicRAGBot/1.0 (+https://your-institute.example)"
HEADERS = {"User-Agent": USER_AGENT}

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)


def fetch_index(index_url):
    r = requests.get(index_url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text


def parse_index_for_judgment_links(html):
    soup = BeautifulSoup(html, "lxml")
    links = []
    # Heuristic: find anchors that look like judgment links
    for a in soup.find_all("a", href=True):
        href = a["href"]
        txt = a.get_text(strip=True)
        if 'judgment' in txt.lower() or 'order' in txt.lower() or 'judgments' in href.lower():
            links.append((txt, href))
    return links


def download_and_save(url):
    # Follow relative links if needed
    print("Downloading:", url)
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    doc_id = str(uuid.uuid4())
    fname = f"{doc_id}.html"
    out_path = os.path.join(OUT_DIR, fname)
    open(out_path, "w", encoding="utf-8").write(r.text)
    record = {
        "id": doc_id,
        "source_url": url,
        "raw_path": out_path,
        "downloaded_at": datetime.utcnow().isoformat() + "Z"
    }
    out_json = os.path.join(os.path.dirname(OUT_DIR), "processed", f"{doc_id}.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print("Saved:", out_json)
    return out_json


if __name__ == "__main__":
    # Replace the index_url below with the Supreme Court judgments page or a specific search results page
    index_url = "https://main.sci.gov.in/judgments"
    print("Fetching index page (replace with paginated index if needed):", index_url)
    html = fetch_index(index_url)
    links = parse_index_for_judgment_links(html)
    print(f"Found {len(links)} candidate links (heuristic). Sample:")
    for txt, href in links[:10]:
        print("-", txt, href)

    # Example: download first few links (user should review list before bulk download)
    for txt, href in links[:5]:
        full_url = href if href.startswith('http') else requests.compat.urljoin(index_url, href)
        try:
            download_and_save(full_url)
        except Exception as e:
            print("Failed to download", full_url, e)
