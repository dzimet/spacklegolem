#!/usr/bin/env python3
"""Smoke test a running llama-server: health, models, and tool-call support.

Usage: scripts/smoke_llama.py [base_url]   (default $LLAMA_BASE_URL or http://127.0.0.1:8080)
Exit 0 = tool calls parse; nonzero = model/server must NOT be used with the harness.
"""
import json
import os
import sys
import time

import httpx


def origin(base: str) -> str:
    return base.rstrip("/").removesuffix("/v1")


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else os.getenv(
        "LLAMA_BASE_URL", "http://127.0.0.1:8080/v1"
    )
    url = origin(base)
    headers = {}
    if api_key := os.getenv("LLAMA_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"
    print(f"target: {url}")

    ok = False
    for attempt in range(30):
        try:
            r = httpx.get(f"{url}/health", timeout=5)
            if r.status_code == 200:
                ok = True
                break
            print(f"  health: {r.status_code}, retrying ({attempt + 1}/30)")
        except httpx.HTTPError as e:
            print(f"  health check failed: {e.__class__.__name__} (is llama-server running?)")
            return 1
        time.sleep(2)
    if not ok:
        print("FAIL: server never became healthy")
        return 1
    print("  health: OK")

    models = httpx.get(f"{url}/v1/models", timeout=10, headers=headers).json()
    names = [m.get("id") for m in models.get("data", [])]
    print(f"  models: {names}")
    if not names:
        print("FAIL: no models loaded")
        return 1

    model = os.getenv("LLAMA_MODEL") or names[0]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "submit_correction",
                "description": (
                    "ALWAYS call this tool to record any correction to the knowledge base. "
                    "You must use the tool rather than writing the correction in prose."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_path": {"type": "string"},
                        "proposed_text": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["doc_path", "proposed_text"],
                },
            },
        }
    ]
    resp = httpx.post(
        f"{url}/v1/chat/completions",
        timeout=180,
        headers=headers,
        json={
            "model": model,
            "tools": tools,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a knowledge-base assistant. Whenever the user corrects a fact, "
                        "you MUST call submit_correction with doc_path, proposed_text, reason."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "The KB says our project kickoff was April 1, but that is wrong — "
                        "it actually moved to May 15. Please correct kb/schedule.md, "
                        "which currently reads: 'Kickoff is April 1.'"
                    ),
                },
            ],
        },
    )
    if resp.status_code != 200:
        print(f"FAIL: chat completion returned {resp.status_code}: {resp.text[:300]}")
        return 1
    msg = resp.json()["choices"][0]["message"]
    calls = msg.get("tool_calls")
    if not calls:
        print("FAIL: no tool_calls parsed — chat template lacks tool support or model can't do it")
        print(f"  content was: {str(msg.get('content'))[:300]}")
        return 1
    call = calls[0]
    fn = call.get("function", {})
    print(f"  tool_call: {fn.get('name')}")
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError as e:
        print(f"FAIL: tool arguments are not valid JSON: {e}")
        print(f"  raw: {fn.get('arguments')!r}")
        return 1
    print(f"  args parse: OK ({list(args.keys())})")
    print(f"PASS: {model} supports tool calls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
