"""OpenAI-compatible chat client (DeepSeek by default; endpoint and model names come
from config — FR_LLM_API_KEY / FR_LLM_API_BASE / FR_MODEL_* override the shared
LLM_API_* variables) with JSON mode and retries."""
from __future__ import annotations

import json
import os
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
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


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
    finish_reason: str | None = None
    truncation_retries: int = 0     # answers re-requested because they were cut off by max_tokens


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
# Sampling temperature for every pipeline call.  The server default made two runs of the
# same input agree on only ~31% of within-feature commit pairs (R02 runs B/C); the
# pipeline wants the most repeatable answer, not a creative one.
DEFAULT_TEMPERATURE = float(os.environ.get("FR_TEMPERATURE", "0.1"))


TIMEOUT = int(os.environ.get("FR_LLM_TIMEOUT", "900"))   # glm-5.4 needs up to ~7 min on long prompts


def chat(messages: list[dict], model: str, max_tokens: int = 8192, json_mode: bool = True,
         timeout: int = TIMEOUT, retries: int = 2, temperature: float | None = None) -> LLMResult:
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
    body["temperature"] = DEFAULT_TEMPERATURE if temperature is None else temperature
    last: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            resp = requests.post(f"{LLM_API_BASE}/chat/completions",
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"},
                                 json=body, timeout=timeout)
            if resp.status_code != 200:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}", status=resp.status_code)
            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
            if not content.strip():
                raise LLMError("empty content")
            usage = data.get("usage", {})
            TOTAL.add(usage)
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if VERBOSE:
                print(f"    [llm {model}] {usage.get('prompt_tokens', '?')}+"
                      f"{usage.get('completion_tokens', '?')} tok"
                      + (f" (reasoning {reasoning})" if reasoning else "")
                      + f", finish={choice.get('finish_reason')}, {time.time() - t0:.1f}s",
                      file=sys.stderr, flush=True)
            return LLMResult(content=content, model=model, usage=usage, elapsed_s=time.time() - t0,
                             finish_reason=choice.get("finish_reason"))
        except (requests.RequestException, KeyError, IndexError, ValueError, LLMError) as exc:
            last = exc
            if attempt < retries:
                # rate limits (429) need a real pause; everything else a short one
                time.sleep(30 * (attempt + 1) if getattr(exc, "status", None) == 429 else 3 * (attempt + 1))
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


_COMPACT = ("注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：core 只列构成主体的 "
            "commit（每个特性不超过 10 个），definition 不超过 40 个字，commits 与 moves 只在确有必要时输出，"
            "不要重复 clusters 里已经包含的 commit。只输出 JSON。")

# raw answers that could not be parsed (written to features/_debug by the CLI)
LAST_FAILED: list[str] = []


def chat_json(messages: list[dict], model: str, **kw) -> tuple[object, LLMResult]:
    """Chat in JSON mode.  If the answer was cut off by ``max_tokens`` (finish_reason
    ``length``), retry once with an explicit compactness instruction."""
    res = chat(messages, model, json_mode=True, **kw)
    try:
        return parse_json(res.content), res
    except LLMError:
        if res.finish_reason != "length":
            LAST_FAILED.append(res.content)
            raise
    if messages[-1].get("role") != "user":
        LAST_FAILED.append(res.content)
        raise LLMError(f"truncated JSON output ({len(res.content)} chars) and cannot re-prompt")
    retry = messages[:-1] + [{"role": "user", "content": messages[-1]["content"] + "\n\n" + _COMPACT}]
    second = chat(retry, model, json_mode=True, **kw)
    second.truncation_retries = res.truncation_retries + 1
    for k in ("prompt_tokens", "completion_tokens"):
        second.usage[k] = int(second.usage.get(k, 0)) + int(res.usage.get(k, 0))
    second.elapsed_s += res.elapsed_s
    try:
        return parse_json(second.content), second
    except LLMError:
        LAST_FAILED.append(second.content)
        raise


__all__ = ["LLMError", "LLMResult", "Usage", "TOTAL", "chat", "chat_json", "parse_json",
           "MODEL_PHASE1", "MODEL_PRO"]
