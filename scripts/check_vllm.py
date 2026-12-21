#!/usr/bin/env python3
"""Check model discovery, chat generation and token logprobs; uses no experiment data."""
import argparse
import json
import os
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", help="API model ID; defaults to first served model")
    p.add_argument("--top-logprobs", type=int, default=50)
    args = p.parse_args()
    if args.top_logprobs < 1:
        p.error("--top-logprobs must be positive")

    def request(path, payload=None):
        headers = {"Content-Type": "application/json"}
        if os.getenv("VLLM_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
        req = urllib.request.Request(args.base_url.rstrip("/") + path,
                                     data=None if payload is None else json.dumps(payload).encode(),
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.load(response)

    models = request("/models")["data"]
    if not models:
        raise RuntimeError("No model served")
    model = args.model or models[0]["id"]
    result = request("/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: ANSWER: 4"}],
        "temperature": 0, "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
        "logprobs": True, "top_logprobs": args.top_logprobs,
    })
    choice = result["choices"][0]
    tokens = (choice.get("logprobs") or {}).get("content") or []
    if not choice["message"].get("content") or choice.get("finish_reason") != "stop":
        raise RuntimeError("Smoke response empty or truncated: " + json.dumps(choice))
    if not tokens or any(t.get("logprob") is None or
                         len(t.get("top_logprobs") or []) < args.top_logprobs for t in tokens):
        raise RuntimeError("Missing requested token logprobs/top-k alternatives")
    print(json.dumps({"model": model, "response": choice["message"]["content"],
                      "tokens_with_logprobs": len(tokens), "top_logprobs": args.top_logprobs,
                      "usage": result.get("usage"), "status": "ok"}, indent=2))


if __name__ == "__main__":
    main()
