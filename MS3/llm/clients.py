"""Language-model clients. Every provider used here speaks the OpenAI chat-completions format
(Groq, OpenRouter, Ollama), so one small HTTP client covers all of them.

API keys are read from environment variables (or a local, uncommitted .env file), never from the repository.
"""
import json
import os
import re
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None},
}


def load_env_file(path=os.path.join(ROOT, ".env")):
    """KEY=VALUE lines from a local .env (listed in .gitignore). Existing environment variables win."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_models(path=os.path.join(ROOT, "llm_models.json")):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["models"]


class LLMError(Exception):
    def __init__(self, msg):
        super().__init__(_redact(str(msg)))


def _redact(text):
    """Safety net: never let a key value appear in an error message, log or printout."""
    for prov in PROVIDERS.values():
        key = os.environ.get(prov["key_env"] or "", "")
        if key and len(key) >= 8:
            text = text.replace(key, "***")
    return text


THINK = re.compile(r"<think>.*?</think>", re.S)


def chat(model_cfg, messages, temperature=0.0, max_tokens=500, timeout=60):
    """Returns dict(text, input_tokens, output_tokens, latency_ms, finish_reason, retries, retry_wait_ms).
    Raises LLMError on any failure; the error carries .retries and .retry_wait_ms too (retries after HTTP 429/503 and the
    milliseconds slept before them; 0 when there were none). Counting only: the retry policy is unchanged."""
    stats = {"retries": 0, "retry_wait_ms": 0}
    try:
        out = _chat(model_cfg, messages, temperature, max_tokens, timeout, stats)
    except LLMError as err:
        err.retries, err.retry_wait_ms = stats["retries"], stats["retry_wait_ms"]
        raise
    out.update(stats)
    return out


def _chat(model_cfg, messages, temperature, max_tokens, timeout, stats):
    load_env_file()
    prov = PROVIDERS[model_cfg["provider"]]
    headers = {"Content-Type": "application/json"}
    if prov["key_env"]:
        key = os.environ.get(prov["key_env"])
        if not key:
            raise LLMError(f"missing {prov['key_env']}")
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": model_cfg["model"], "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    body.update(model_cfg.get("extra", {}))
    t0 = time.time()
    try:
        r = requests.post(prov["base_url"] + "/chat/completions", headers=headers, json=body, timeout=timeout)
    except requests.RequestException as err:
        raise LLMError(f"request failed: {err}") from err
    for wait_try in range(2):                      # rate limit / overloaded: wait a few seconds and try again (max 2 times)
        if r.status_code not in (429, 503):
            break
        try:
            delay = min(float(r.headers.get("retry-after", 5)), 20)
        except ValueError:
            delay = 5
        time.sleep(delay)
        stats["retries"] += 1
        stats["retry_wait_ms"] += int(round(delay * 1000))
        try:
            r = requests.post(prov["base_url"] + "/chat/completions", headers=headers, json=body, timeout=timeout)
        except requests.RequestException as err:
            raise LLMError(f"request failed: {err}") from err
    if r.status_code == 400 and model_cfg.get("extra"):          # provider rejected an optional setting: retry without it
        body = {k: v for k, v in body.items() if k not in model_cfg["extra"]}
        try:
            r = requests.post(prov["base_url"] + "/chat/completions", headers=headers, json=body, timeout=timeout)
        except requests.RequestException as err:
            raise LLMError(f"request failed: {err}") from err
    latency = (time.time() - t0) * 1000
    if r.status_code != 200:
        raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as err:
        raise LLMError(f"unexpected response: {str(data)[:300]}") from err
    text = THINK.sub("", text).strip()          # reasoning models (e.g. Qwen3) may wrap their thinking in <think>
    usage = data.get("usage") or {}
    return {"text": text, "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
            "latency_ms": round(latency, 1), "finish_reason": data["choices"][0].get("finish_reason")}
