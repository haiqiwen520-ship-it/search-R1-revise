"""Minimal CPU retrieval service for the second deployment layer.

It uses only the Python standard library and a small JSONL corpus. The HTTP
contract matches the endpoint consumed by search_r1.llm_agent.generation.py:
POST /retrieve with {queries, topk, return_scores}.
This is a pipeline smoke test, not the dense retriever used for benchmarks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text)}


def load_corpus(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not row.get("id"):
                raise ValueError(f"corpus line {line_number} needs an id")
            title = str(row.get("title", row["id"]))
            text = str(row.get("text", row.get("contents", "")))
            row["title"] = title
            row["text"] = text
            row["contents"] = str(row.get("contents") or f"{title}\n{text}")
            row["_tokens"] = tokens(f"{title} {text}")
            rows.append(row)
    if not rows:
        raise ValueError(f"corpus is empty: {path}")
    return rows


def retrieve(corpus: list[dict[str, Any]], query: str, topk: int) -> list[dict[str, Any]]:
    query_tokens = tokens(query)
    scored = []
    for position, row in enumerate(corpus):
        overlap = len(query_tokens & row["_tokens"])
        # Stable ordering keeps equal-score results reproducible.
        scored.append((overlap, -position, row))
    scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
    selected = scored[:topk]
    return [
        {
            "document": {
                "id": row["id"],
                "title": row["title"],
                "text": row["text"],
                "contents": row["contents"],
            },
            "score": float(score),
        }
        for score, _position, row in selected
    ]


class RetrievalHandler(BaseHTTPRequestHandler):
    corpus: list[dict[str, Any]] = []
    default_topk: int = 3

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK):
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):  # noqa: N802
        if self.path == "/healthz":
            self._send_json({"status": "ok", "documents": len(self.corpus)})
        else:
            self._send_json({"error": "use POST /retrieve"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):  # noqa: N802
        if self.path != "/retrieve":
            self._send_json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            queries = body.get("queries")
            if not isinstance(queries, list) or not all(isinstance(q, str) for q in queries):
                raise ValueError("queries must be a list of strings")
            topk = body.get("topk")
            if topk is None:
                topk = self.default_topk
            if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
                raise ValueError("topk must be a positive integer")
            return_scores = body.get("return_scores", False)
            if not isinstance(return_scores, bool):
                raise ValueError("return_scores must be a boolean")
            result = [retrieve(self.corpus, query, topk) for query in queries]
            if not return_scores:
                result = [[item["document"] for item in row] for row in result]
            self._send_json({"result": result})
        except (ValueError, TypeError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def log_message(self, format_string: str, *args):
        print(f"[cpu-retriever] {self.address_string()} - {format_string % args}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()
    if args.topk < 1:
        parser.error("--topk must be positive")
    corpus = load_corpus(args.corpus)
    RetrievalHandler.corpus = corpus
    RetrievalHandler.default_topk = args.topk
    server = ThreadingHTTPServer((args.host, args.port), RetrievalHandler)
    print(f"CPU retriever ready: http://{args.host}:{args.port}/retrieve")
    print(f"Corpus: {args.corpus} ({len(corpus)} documents)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCPU retriever stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
