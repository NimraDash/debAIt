"""Unified model-calling layer.

call_model() fronts every provider so the rest of the code never touches a
provider SDK directly. Groq and Gemini are both reached through their
OpenAI-compatible endpoints, so one client library and one retry path cover
both -- adding a provider is a new row in PROVIDER_CONFIG and nothing else.
Both endpoints return a `usage` object, so token counts are read from the
API, never estimated.

A built-in 'mock' provider needs no key and no network, for offline pipeline
testing. For tests only it accepts the gold answer and returns the correct
value ~70% of the time, so the smoke test shows sensible accuracy and you can
watch self-consistency lift it. Real providers ignore the `gold` argument.
"""
from __future__ import annotations
import os
import time
import random
import hashlib

PROVIDER_CONFIG = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
    },
    "gemini": {
        # Google's OpenAI-compatibility endpoint. If a call 404s, check the
        # current path in Google's docs -- these occasionally move.
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
    },
    "cerebras": {  # optional overflow lane; not needed for Phase 1
        "base_url": "https://api.cerebras.ai/v1",
        "key_env": "CEREBRAS_API_KEY",
    },
}

_clients = {}


def _client(provider):
    from openai import OpenAI  # lazy import: mock + tests run without `openai`
    if provider not in _clients:
        cfg = PROVIDER_CONFIG[provider]
        key = os.environ.get(cfg["key_env"])
        if not key:
            raise RuntimeError(
                f"Missing {cfg['key_env']} for provider '{provider}'. "
                f"Set it in your environment or .env."
            )
        _clients[provider] = OpenAI(base_url=cfg["base_url"], api_key=key)
    return _clients[provider]


def call_model(provider, model, messages, temperature=0.7,
               max_tokens=1024, gold=None, max_retries=6):
    """Return a normalised dict:
    {text, prompt_tokens, completion_tokens, total_tokens, provider, model}.
    Retries rate-limit / transient errors with exponential backoff + jitter.
    """
    if provider == "mock":
        return _mock_call(messages, gold)

    from openai import (RateLimitError, APIError,
                        APITimeoutError, APIConnectionError)
    client = _client(provider)
    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens,
            )
            u = resp.usage
            return {
                "text": resp.choices[0].message.content or "",
                "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                "total_tokens": getattr(u, "total_tokens", 0) or 0,
                "provider": provider, "model": model,
            }
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            if attempt == max_retries:
                raise
            time.sleep(_retry_after(e, delay) + random.uniform(0, 1))
            delay = min(delay * 2, 60)
        except APIError as e:
            status = getattr(e, "status_code", None)
            if status and 500 <= status < 600 and attempt < max_retries:
                time.sleep(delay + random.uniform(0, 1))
                delay = min(delay * 2, 60)
                continue
            raise


def _retry_after(e, default):
    try:
        ra = e.response.headers.get("retry-after")
        if ra:
            return float(ra)
    except Exception:
        pass
    return default


def _mock_call(messages, gold):
    """Offline fake. ~70% correct when gold is given, else a pseudo-random int."""
    user = messages[-1]["content"]
    if gold is not None:
        g = float(gold)
        if random.random() < 0.70:
            ans = int(g) if g == int(g) else g
        else:
            ans = int(g) + random.choice([-2, -1, 1, 2, 3])
    else:
        h = hashlib.sha256((user + str(random.random())).encode()).hexdigest()
        ans = int(h, 16) % 50
    text = f"Let me work through it step by step.\n(mock reasoning)\n#### {ans}"
    pt, ct = max(1, len(user) // 4), 20
    return {"text": text, "prompt_tokens": pt, "completion_tokens": ct,
            "total_tokens": pt + ct, "provider": "mock", "model": "mock"}
