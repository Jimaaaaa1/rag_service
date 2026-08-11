#!/usr/bin/env python3
"""Test retrieved references from the RAG API search endpoint."""

from __future__ import annotations

"""
scripts/test_references.py \
  -u http://127.0.0.1:8080 \
  -k my-secret-key-123 \
  --check-links
"""
import argparse
import json
import os
import sys
import textwrap
import urllib.error
import urllib.request
from typing import Any


DEFAULT_QUERY = "SAIJ80AX50-75SFAHG"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call /api/v1/searchMaterialDocs and print retrieved references.",
    )
    parser.add_argument(
        "-u",
        "--base-url",
        default=os.getenv("MATERIAL_API_BASE_URL", "http://127.0.0.1:8080"),
        help="RAG API base URL. Default: MATERIAL_API_BASE_URL or http://127.0.0.1:8080",
    )
    parser.add_argument(
        "-k",
        "--api-key",
        default=os.getenv("MATERIAL_API_KEY") or os.getenv("API_KEY") or "",
        help="API key. Default: MATERIAL_API_KEY or API_KEY",
    )
    parser.add_argument(
        "-q",
        "--query",
        default=DEFAULT_QUERY,
        help=f"Search query. Default: {DEFAULT_QUERY}",
    )
    parser.add_argument(
        "-n",
        "--top-k",
        type=int,
        default=3,
        help="Requested reference count. Default: 3",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON response.",
    )
    parser.add_argument(
        "--check-links",
        action="store_true",
        help="Check returned image/pdf URLs with GET requests.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds. Default: 60",
    )
    return parser.parse_args()


def request_json(url: str, api_key: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["X-API-Key"] = api_key

    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"request failed: {exc.reason}") from exc

    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"response is not JSON: {body[:500]}") from exc


def check_url(url: str, timeout: float) -> str:
    if not url:
        return "empty"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return f"ok HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return f"fail HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return f"fail {exc.reason}"


def trim(value: Any, width: int = 260) -> str:
    text = " ".join(str(value or "").split())
    return textwrap.shorten(text, width=width, placeholder="...")


def print_summary(response: dict[str, Any], base_url: str, check_links: bool, timeout: float) -> int:
    status = response.get("status")
    info = response.get("info")
    task_id = response.get("taskId")
    data = response.get("data") or {}
    evidences = data.get("evidences") or []

    print(f"status: {status}")
    print(f"info: {info}")
    print(f"taskId: {task_id}")
    print(f"query: {data.get('query')}")
    print(f"evidence_count: {len(evidences)}")

    warnings = data.get("warnings") or []
    if warnings:
        print("warnings:")
        for warning in warnings:
            print(f"  - {warning}")

    for index, evidence in enumerate(evidences, start=1):
        print()
        print(f"[{index}] relevance={evidence.get('relevance')} page={evidence.get('page')}")
        print(f"source: {evidence.get('source')}")
        print(f"pdf: {evidence.get('pdf')}")
        print(f"image: {evidence.get('image')}")
        print(f"documentType: {evidence.get('documentType')}")
        print(f"matchMethod: {evidence.get('matchMethod')}")
        print(f"excerpt: {trim(evidence.get('excerpt'))}")

        if check_links:
            pdf_url = make_absolute_url(base_url, evidence.get("pdf"))
            image_url = make_absolute_url(base_url, evidence.get("image"))
            print(f"pdf_check: {check_url(pdf_url, timeout)} {pdf_url}")
            print(f"image_check: {check_url(image_url, timeout)} {image_url}")

    return 0 if status == 1 and evidences else 2


def make_absolute_url(base_url: str, value: Any) -> str:
    url = str(value or "")
    if not url or url.startswith(("http://", "https://")):
        return url
    return f"{base_url.rstrip('/')}/{url.lstrip('/')}"


def main() -> int:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    url = f"{base_url}/api/v1/searchMaterialDocs"
    payload = {
        "query": args.query,
        "topK": args.top_k,
    }

    try:
        response = request_json(url, args.api_key, payload, args.timeout)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return 0 if response.get("status") == 1 else 2

    return print_summary(response, base_url, args.check_links, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
