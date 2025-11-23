#!/usr/bin/env python3
"""Minimal HTTP server to host review UI and accept labeled CSV via POST.

Usage:
  .venv\Scripts\python.exe scripts\review_server.py

Endpoints:
  GET /             -> serves `data/eval/review_flagged.html`
  POST /save_labels -> accepts `text/csv` body and writes to `data/eval/labels.csv`
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import urllib.parse
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "eval"
HTML_PATH = DATA_DIR / "review_flagged.html"
OUT_LABELS = DATA_DIR / "labels.csv"


class Handler(BaseHTTPRequestHandler):
    def _set_cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self._set_cors()
        self.end_headers()

    def do_GET(self):
        if self.path in ('/', '/review'):
            if not HTML_PATH.exists():
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'Not found')
                return
            content = HTML_PATH.read_bytes()
            self.send_response(200)
            self._set_cors()
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        else:
            # serve file if under data/eval (allow images if any)
            p = ROOT / self.path.lstrip('/')
            if p.exists() and p.is_file():
                data = p.read_bytes()
                self.send_response(200)
                self._set_cors()
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'Not found')

    def do_POST(self):
        if self.path == '/save_labels':
            content_length = int(self.headers.get('Content-Length', 0))
            ctype = self.headers.get('Content-Type','')
            body = self.rfile.read(content_length)
            # We expect text/csv
            try:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                with open(OUT_LABELS, 'wb') as fh:
                    fh.write(body)
                self.send_response(200)
                self._set_cors()
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"status":"ok","path":"' + str(OUT_LABELS).encode('utf-8') + b'"}')
            except Exception as e:
                self.send_response(500)
                self._set_cors()
                self.end_headers()
                self.wfile.write(b'{"status":"error","message":"' + str(e).encode('utf-8') + b'"}')
            return
        self.send_response(404)
        self.end_headers()


def run(host='127.0.0.1', port=8000):
    server = HTTPServer((host, port), Handler)
    print(f'Review server running at http://{host}:{port}/review')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopping server')
        server.server_close()


if __name__ == '__main__':
    run()
