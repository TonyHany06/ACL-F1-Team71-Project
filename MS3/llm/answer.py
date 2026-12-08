"""Turn a retrieved context into a written answer with a language model (Graph-RAG: the model sees ONLY the retrieved rows).

    answer(turn, model_id)  ->  LLMAnswer(text, error, fallback_used, ...)

  * No rows (empty result, refusal, clarification, rephrase, prediction hand-off): the model is NEVER called.
  * Any failure (no key, network, HTTP error, rate limit, timeout, empty answer): error == "API connection error" (the
    only text the interface shows) and text == llm.prompts.direct_reading(rows), the retrieved facts read out directly.
  * Responses are cached in logs/llm_cache.json keyed by sha256(model id + prompt text), so evaluation reruns give
    identical answers. Failures are never cached. Neither the key nor request headers are ever stored.
"""
import hashlib
import json
import os
import threading
from dataclasses import dataclass

from .clients import LLMError, chat, load_models
from .prompts import build_messages, direct_reading, results_for_prompt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_PATH = os.path.join(ROOT, "logs", "llm_cache.json")
API_ERROR = "API connection error"
MAX_TOKENS = 1500            # room for the hidden reasoning tokens of gpt-oss / qwen before the visible answer

_lock = threading.Lock()


@dataclass
class LLMAnswer:
    text: str                        # what is shown as the answer (the model's text, or the direct reading on failure)
    model: str                       # config id from llm_models.json
    error: str = None                # None, or exactly "API connection error"
    fallback_used: bool = False
    cached: bool = False
    prompt: str = None               # the messages sent, as JSON text (logged; contains no key)
    latency_ms: float = None
    input_tokens: int = None
    output_tokens: int = None
    reason: str = None               # technical reason for the log only (redacted); NOT shown in the interface
    retries: int = 0                 # retries after HTTP 429/503 in the fresh call (0 for a cached answer; not cached itself)
    retry_wait_ms: int = 0           # milliseconds slept before those retries


def _load_cache():
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_cache(cache):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CACHE_PATH)


def cache_key(model_id, prompt_text):
    return hashlib.sha256((model_id + "\n" + prompt_text).encode("utf-8")).hexdigest()


def model_config(model_id):
    for m in load_models():
        if m["id"] == model_id or m["model"] == model_id:
            return m
    raise KeyError(f"unknown model id: {model_id}")


def answer(turn, model_id, few_shot=False, version="v1", use_cache=True):
    """Answer for one model. Uses turn.results only. Returns None if the turn has no rows (the model is not called)."""
    results = [r for r in (turn.results or []) if r.rows]
    if not results:
        return None
    msgs = build_messages(turn.message, turn.intent, turn.entities, results_for_prompt(results),
                          few_shot=few_shot, version=version)
    return generate(msgs, model_id, direct_reading(results), use_cache=use_cache)


def generate(msgs, model_id, fallback_text, use_cache=True, max_tokens=MAX_TOKENS, extra=None):
    """One model call with cache and failure fallback (shared by the chat answer and the prediction explanation).
    On any failure: error == "API connection error" and text == fallback_text (a direct reading, no model)."""
    cfg = model_config(model_id)
    prompt_text = json.dumps(msgs, ensure_ascii=False)
    key = cache_key(cfg["id"], prompt_text + (json.dumps(extra, sort_keys=True) if extra else ""))
    if extra:
        cfg = {**cfg, "extra": {**cfg.get("extra", {}), **extra}}          # e.g. {"reasoning_effort": "low"}; dropped if rejected
    if use_cache:
        with _lock:
            hit = _load_cache().get(key)
        if hit:
            return LLMAnswer(text=hit["text"], model=cfg["id"], cached=True, prompt=prompt_text,
                             latency_ms=hit.get("latency_ms"), input_tokens=hit.get("input_tokens"),
                             output_tokens=hit.get("output_tokens"))
    r = {}
    try:
        r = chat(cfg, msgs, temperature=0.0, max_tokens=max_tokens)
        if not r["text"].strip():
            raise LLMError("empty answer")
        if r.get("finish_reason") == "length":                  # cut off at the token limit: never show half an answer
            raise LLMError("answer truncated at the token limit")
    except Exception as err:                                # no key, network, rate limit, timeout, bad response ...
        return LLMAnswer(text=fallback_text, model=cfg["id"], error=API_ERROR, fallback_used=True, prompt=prompt_text,
                         reason=f"{type(err).__name__}: {err}"[:300],
                         retries=getattr(err, "retries", r.get("retries", 0)),
                         retry_wait_ms=getattr(err, "retry_wait_ms", r.get("retry_wait_ms", 0)))
    if use_cache:
        with _lock:
            cache = _load_cache()
            cache[key] = {"model": cfg["id"], "text": r["text"], "latency_ms": r["latency_ms"],
                          "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"]}
            _save_cache(cache)
    return LLMAnswer(text=r["text"], model=cfg["id"], prompt=prompt_text, latency_ms=r["latency_ms"],
                     input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                     retries=r.get("retries", 0), retry_wait_ms=r.get("retry_wait_ms", 0))
