"""Minimal Together AI chat client (stdlib only) plus offline mock models.

Model specs (in run configs) accept:
  name                   Together model id, or "mock:best" / "mock:random" / "mock:noisy"
  label                  short name used in results (default: name)
  temperature, max_tokens, top_p
  no_think               send chat_template_kwargs.enable_thinking=false (hybrid reasoning models)
  logprobs               int k > 0 requests token logprobs with top-k alternatives
  extra                  dict merged verbatim into the request body
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional

API = "https://api.together.xyz/v1"


class ModelUnavailable(RuntimeError):
    """The model cannot be served (e.g. not serverless); skip its remaining jobs."""


@dataclass
class ModelSpec:
    name: str
    label: str = ""
    temperature: float = 0.7
    max_tokens: int = 4000
    top_p: Optional[float] = None
    no_think: bool = False
    logprobs: int = 0
    extra: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.label = self.label or self.name

    @property
    def is_mock(self) -> bool:
        return self.name.startswith("mock:")

    @classmethod
    def from_config(cls, spec, defaults: dict) -> "ModelSpec":
        d = dict(defaults)
        d.update({"name": spec} if isinstance(spec, str) else spec)
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def load_api_key(env_file: Optional[str] = None) -> Optional[str]:
    """TOGETHER_API_KEY from the environment, else from a .env file (only that key is read)."""
    key = os.environ.get("TOGETHER_API_KEY")
    if key or not env_file:
        return key
    with open(os.path.expanduser(env_file)) as f:
        for line in f:
            line = line.strip()
            if line.startswith("export "):
                line = line[7:]
            if line.startswith("TOGETHER_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return None


class TogetherClient:
    def __init__(self, api_key: str, max_retries: int = 6, timeout: float = 300):
        self.api_key, self.max_retries, self.timeout = api_key, max_retries, timeout

    def _request(self, path: str, payload: Optional[dict] = None) -> dict:
        req = urllib.request.Request(
            API + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json",
                     "User-Agent": "strategic-uq/0.1"},
        )
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                if e.code == 400 and ("non-serverless" in body or "model_not_available" in body):
                    raise ModelUnavailable(body) from None
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(delay + random.random())
                    delay = min(delay * 2, 60)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {body}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise RuntimeError(f"network error: {e}") from None
        raise RuntimeError("unreachable")

    def pricing(self) -> Dict[str, tuple]:
        """{model_id: (input $/M tokens, output $/M tokens)}"""
        data = self._request("/models")
        data = data.get("data", data) if isinstance(data, dict) else data
        return {m["id"]: ((m.get("pricing") or {}).get("input", 0.0),
                          (m.get("pricing") or {}).get("output", 0.0)) for m in data}

    def chat(self, spec: ModelSpec, messages: List[dict]) -> dict:
        payload = {"model": spec.name, "messages": messages,
                   "temperature": spec.temperature, "max_tokens": spec.max_tokens}
        if spec.top_p is not None:
            payload["top_p"] = spec.top_p
        if spec.no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if spec.logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = spec.logprobs
        payload.update(spec.extra)
        t0 = time.time()
        out = self._request("/chat/completions", payload)
        choice = out["choices"][0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        return {
            "text": text,
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
            "finish_reason": choice.get("finish_reason"),
            "usage": out.get("usage") or {},
            "logprobs": summarize_logprobs(choice.get("logprobs"), spec.logprobs),
            "latency_s": round(time.time() - t0, 3),
        }


def summarize_logprobs(lp, k: int) -> Optional[dict]:
    """Keep the overall mean logprob plus the full detail for the ANSWER line only."""
    if not lp or not k:
        return None
    toks = lps = tops = None
    if isinstance(lp, dict) and isinstance(lp.get("content"), list):  # OpenAI-style
        toks = [c.get("token", "") for c in lp["content"]]
        lps = [c.get("logprob") for c in lp["content"]]
        tops = [{t.get("token"): t.get("logprob") for t in (c.get("top_logprobs") or [])}
                for c in lp["content"]]
    elif isinstance(lp, dict):  # Together-style parallel lists
        toks, lps, tops = lp.get("tokens"), lp.get("token_logprobs"), lp.get("top_logprobs")
    if not toks or not lps:
        return None
    valid = [x for x in lps if x is not None]
    starts, joined = [], ""
    for t in toks:
        starts.append(len(joined))
        joined += t or ""
    idx = joined.upper().rfind("ANSWER")
    span = []
    if idx >= 0:
        end = joined.find("\n", idx)
        end = len(joined) if end < 0 else end
        span = [i for i, s in enumerate(starts)
                if s + len(toks[i] or "") > idx and s < end]
    return {
        "n_tokens": len(toks),
        "mean_logprob": sum(valid) / len(valid) if valid else None,
        "answer_tokens": [toks[i] for i in span],
        "answer_logprobs": [lps[i] for i in span],
        "answer_top_logprobs": [tops[i] for i in span] if tops else None,
    }
