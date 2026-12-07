"""List the model ids the Groq API offers and compare them with llm_models.json: python -m eval.list_models
The API key is read from MS3/.env (git-ignored); only its presence is printed, never its value."""
import os
import sys

import requests

from llm.clients import PROVIDERS, _redact, load_env_file, load_models

FAMILIES = ["llama", "qwen", "gpt-oss", "gemma", "mistral", "mixtral", "deepseek", "kimi", "compound"]

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles (cp1252) crash on some model output


def main():
    load_env_file()
    key = os.environ.get("GROQ_API_KEY", "")
    print("GROQ_API_KEY present:", "yes" if key else "no")
    if not key:
        sys.exit(1)
    r = requests.get(PROVIDERS["groq"]["base_url"] + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    if r.status_code != 200:
        print(f"HTTP {r.status_code}: {_redact(r.text[:300])}")
        sys.exit(1)
    models = sorted(r.json().get("data", []), key=lambda m: m["id"])
    ids = {m["id"] for m in models}
    print(f"\n{len(models)} models available:")
    for m in models:
        print(f"  {m['id']:<50} owned_by={m.get('owned_by', '')}  context={m.get('context_window', '')}")
    print("\nConfigured in llm_models.json:")
    missing = 0
    for cfg in load_models():
        if cfg["model"] in ids:
            print(f"  OK       {cfg['model']}  ({cfg['family']}, {cfg['size']})")
        else:
            missing += 1
            fam = next((f for f in FAMILIES if f in cfg["model"].lower()), None)
            cands = sorted(i for i in ids if fam and fam in i.lower())
            print(f"  MISSING  {cfg['model']}  same-family candidates: {cands or 'none'}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
