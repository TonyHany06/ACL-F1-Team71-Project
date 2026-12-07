"""Smoke test: one real retrieved context, one call per configured model: python -m eval.llm_smoke
Prints answer, latency and token counts per model; saves the same to logs/llm_smoke.json (git-ignored).
Not an evaluation (one context, one call): correctness is checked by eye against the expected facts printed."""
import json
import os
import re
import sys
import sys

from llm.clients import LLMError, chat, load_env_file, load_models
from llm.prompts import build_messages, results_for_prompt
from session.logger import TurnLogger
from session.pipeline import Resources, Session

QUESTION = "How many races did Hamilton win in Singapore?"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles (cp1252) crash on some model output


def main():
    load_env_file()
    print("GROQ_API_KEY present:", "yes" if os.environ.get("GROQ_API_KEY") else "no")
    res = Resources()
    turn = Session(res, TurnLogger()).handle(QUESTION)
    res.close()
    assert turn.kind == "answer" and turn.results, f"pipeline did not answer: {turn.kind} {turn.answer}"
    print(f"\nQuestion: {QUESTION}\nIntent: {turn.intent}  templates: {[r.template_id for r in turn.results]}")
    print("Expected facts (from the retrieved rows):")
    for r in turn.results:
        row = r.rows[0]
        keep = {k: row[k] for k in ("driver", "circuit", "races", "wins", "podiums", "first_win", "last_win", "win_years")
                if k in row}
        print(f"  {r.template_id}: {keep}")
    msgs = build_messages(QUESTION, turn.intent, turn.entities, results_for_prompt(turn.results))
    print(f"Prompt: {len(msgs)} messages, {sum(len(m['content']) for m in msgs)} characters (zero-shot, v1)")

    out = {"question": QUESTION, "intent": turn.intent, "templates": [r.template_id for r in turn.results],
           "messages": msgs, "answers": []}
    models = load_models()
    for arg in sys.argv[1:]:
        if arg.startswith("--candidates="):          # ad hoc candidates (not in llm_models.json), provider groq
            for mid in arg.split("=", 1)[1].split(","):
                models.append({"id": "cand:" + mid, "provider": "groq", "model": mid, "family": "candidate", "size": "?"})
    for cfg in models:
        print(f"\n--- {cfg['id']}  ({cfg['model']}, {cfg['family']}, {cfg['size']})")
        try:
            a = chat(cfg, msgs)
        except LLMError as err:
            print(f"FAILED: {err}")
            out["answers"].append({"id": cfg["id"], "error": str(err)})
            continue
        print(a["text"])
        print(f"latency {a['latency_ms'] / 1000:.2f} s | input tokens {a['input_tokens']} | output tokens {a['output_tokens']}"
              f" | mentions 4: {'yes' if re.search(r'(?<![0-9.])4(?![0-9.])|four', a['text'].lower()) else 'no'}")
        out["answers"].append({"id": cfg["id"], **a})
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "llm_smoke.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
