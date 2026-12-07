"""Turn log: one JSON line per turn in logs/session_<date>.jsonl (logs/ is git-ignored).

Spec: "Log every turn: the user message, the intent, the entities, the template, the Cypher, the retrieved results,
the prompt, the answer, the model, the latency, and the token counts."
Nothing from config.txt or .env is ever written here (only what the user typed and what the graph returned).
"""
import datetime
import json
import os
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_ROWS_LOGGED = 25          # rows per template kept in the log (the templates already end in LIMIT <= 25)


class TurnLogger:
    def __init__(self, log_dir=None, session_id=None):
        self.dir = log_dir or os.path.join(ROOT, "logs")
        self.session_id = session_id or uuid.uuid4().hex[:8]
        os.makedirs(self.dir, exist_ok=True)

    @property
    def path(self):
        return os.path.join(self.dir, f"session_{datetime.date.today():%Y%m%d}.jsonl")

    def record(self, turn_no, turn):
        """Build the log dict for one Turn (session/pipeline.py: Turn)."""
        results = turn.results or []
        return {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "session_id": self.session_id,
            "turn": turn_no,
            "message": turn.message,
            "kind": turn.kind,                       # answer | empty | clarify | refusal | rephrase | prediction | error
            "intent": turn.intent,
            "intent_source": turn.source,            # oos_gate | follow_up | rule | embedding | abstain | pending
            "entities": turn.entities,
            "slots": turn.slots,
            "templates": [r.template_id for r in results],
            "cypher": [r.cypher for r in results],
            "params": [r.params for r in results],
            "results": [{"template": r.template_id, "n_rows": len(r.rows), "rows": r.rows[:MAX_ROWS_LOGGED],
                         "note": r.note} for r in results],
            "prompt": turn.prompt,                   # messages sent to the (first) model, JSON text; no key, no headers
            "answer": turn.answer,
            "model": turn.model,                     # "direct_reading" = facts read out without a language model
            "llm": [{"model": m, "latency_ms": a.latency_ms, "input_tokens": a.input_tokens,
                     "output_tokens": a.output_tokens, "fallback_used": a.fallback_used, "cached": a.cached,
                     "error": a.error, "reason": a.reason, "answer": a.text}
                    for m, a in (getattr(turn, "llm", None) or {}).items()],
            "fallback_used": any(a.fallback_used for a in (getattr(turn, "llm", None) or {}).values()),
            "latency_ms": turn.latency_ms,
            "tokens": turn.tokens,                   # {"input": n, "output": n} once an LLM is used
            "options": turn.options,
            "prefill": turn.prefill,
            "cache_after": turn.cache,
        }

    def log(self, turn_no, turn):
        line = json.dumps(self.record(turn_no, turn), ensure_ascii=False, default=str)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        return self.path
