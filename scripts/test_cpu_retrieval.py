"""Smoke-test a running CPU retriever without third-party dependencies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post_json(url, payload):
    request = Request(f"{url}/retrieve", data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("output/retrieval_demo/smoke_test.json"))
    args = parser.parse_args()
    with urlopen(f"{args.url}/healthz", timeout=10) as response:
        health = json.load(response)
    assert health["status"] == "ok" and health["documents"] > 0, health
    payload = {
        "queries": ["branch credit sibling", "NVIDIA GPU optimizer CUDA"],
        "topk": 2,
        "return_scores": True,
    }
    result = post_json(args.url, payload)
    assert len(result["result"]) == 2, result
    assert all(len(row) == 2 for row in result["result"]), result
    assert result["result"][0][0]["document"]["id"] == "credit-001", result
    assert result["result"][1][0]["document"]["id"] == "gpu-001", result
    assert all("contents" in item["document"] for row in result["result"] for item in row)
    plain = post_json(args.url, {"queries": [payload["queries"][0]], "topk": 1,
                                "return_scores": False})
    assert len(plain["result"][0]) == 1 and "contents" in plain["result"][0][0], plain
    for invalid in ({"queries": "not a list"}, {"queries": ["test"], "topk": 0}, []):
        try:
            post_json(args.url, invalid)
        except HTTPError as error:
            assert error.code == 400, error
        else:
            raise AssertionError(f"expected HTTP 400 for {invalid!r}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "retriever": "keyword_overlap_on_five_example_documents",
        "health": health, "request": payload, "response": result,
        "plain_response": plain, "invalid_requests_rejected": True,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Health:", health)
    print("First query top result:", result["result"][0][0])
    print("Second query top result:", result["result"][1][0])
    print("PASS: CPU retrieval endpoint")
    print("Request/response record:", args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
