"""OpenAI-compatible chat client (DeepSeek by default; endpoint and model names come
from config — FR_LLM_API_KEY / FR_LLM_API_BASE / FR_MODEL_* override the shared
LLM_API_* variables) with JSON mode and retries."""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field

import requests

from .config import LLM_API_BASE, LLM_API_KEY_ENV, MODEL_PHASE1, MODEL_PRO

try:
    from .config import LLM_API_KEY_ENV as _KEY_ENV  # noqa: F401
except Exception:  # pragma: no cover
    _KEY_ENV = "LLM_API_KEY"


class LLMError(RuntimeError):
    pass


def _api_key() -> str:
    import os
    key = os.environ.get(LLM_API_KEY_ENV, "").strip()
    if not key:
        raise LLMError(f"{LLM_API_KEY_ENV} not set (source .env)")
    return key


@dataclass
class LLMResult:
    content: str
    model: str
    usage: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, usage: dict) -> None:
        self.calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))

    def summary(self) -> str:
        return (f"calls={self.calls} prompt_tokens={self.prompt_tokens:,} "
                f"completion_tokens={self.completion_tokens:,}")


TOTAL = Usage()
VERBOSE = True


def chat(messages: list[dict], model: str, max_tokens: int = 8192, json_mode: bool = True,
         timeout: int = 600, retries: int = 2, temperature: float | None = None) -> LLMResult:
    """One chat completion.  ``thinking`` is disabled (DeepSeek v4 default would
    otherwise spend max_tokens on hidden reasoning)."""
    key = _api_key()
    body: dict = {
        "model": model,
        "messages": messages,
        "thinking": {"type": "disabled"},
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if temperature is not None:
        body["temperature"] = temperature
    last: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            resp = requests.post(f"{LLM_API_BASE}/chat/completions",
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"},
                                 json=body, timeout=timeout)
            if resp.status_code != 200:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            content = data["choices"][0]["message"]["content"] or ""
            if not content.strip():
                raise LLMError("empty content")
            usage = data.get("usage", {})
            TOTAL.add(usage)
            if VERBOSE:
                print(f"    [llm {model}] {usage.get('prompt_tokens', '?')}+"
                      f"{usage.get('completion_tokens', '?')} tok, {time.time() - t0:.1f}s",
                      file=sys.stderr, flush=True)
            return LLMResult(content=content, model=model, usage=usage, elapsed_s=time.time() - t0)
        except (requests.RequestException, KeyError, IndexError, ValueError, LLMError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
    raise LLMError(f"chat failed after {retries + 1} attempts: {last}")


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_json(text: str) -> object:
    """Parse JSON from model output, tolerating code fences and leading prose."""
    s = text.strip()
    s = _FENCE.sub("", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Leading prose: take from the first { or [ to the last } or ].
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if starts:
        i = min(starts)
        for j in range(len(s), i, -1):
            if s[j - 1] in "}]":
                try:
                    return json.loads(s[i:j])
                except json.JSONDecodeError:
                    continue
    raise LLMError(f"no JSON found in model output: {s[:200]!r}")


def chat_json(messages: list[dict], model: str, **kw) -> tuple[object, LLMResult]:
    res = chat(messages, model, json_mode=True, **kw)
    return parse_json(res.content), res


__all__ = ["LLMError", "LLMResult", "Usage", "TOTAL", "chat", "chat_json", "parse_json",
           "MODEL_PHASE1", "MODEL_PRO"]
