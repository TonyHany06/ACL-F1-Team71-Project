"""Export the evaluation entries of the (git-ignored) response cache logs/llm_cache.json to eval/cache/llm_cache_eval.json.

    python -m eval.export_eval_cache

A grader who copies the exported file to logs/llm_cache.json reruns the evaluation with identical model answers. The exported
file holds, per entry, ONLY: the hash key, the model id, the answer text, the latency and the token counts (the fields the cache
stores). No key, no request header, no prompt, no log. Sources:
  run2 QA      keys recomputed by replaying the run2 pipeline (no model call) and rebuilding each prompt with llm.answer.build_messages
  run1 QA      the run1 answers (eval/results/run1_baseline/qa/llm/calls.csv) matched in the cache by (model, answer text); the run1
               prompts came from an older NLU, so keys cannot be replayed with the current code. Unmatched answers are listed.
  explanations the cache keys recorded in eval/results/run1_baseline/qa/explanation_cases.json
  qualitative  the cache keys recorded in eval/results/qualitative/items.json
Needs Neo4j for the replay. Prints a secret grep result and the per-source counts.
"""
import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CACHE = os.path.join(ROOT, "logs", "llm_cache.json")
OUT = os.path.join(ROOT, "eval", "cache", "llm_cache_eval.json")
FIELDS = ("model", "text", "latency_ms", "input_tokens", "output_tokens")
SECRET = re.compile(r"gsk_|GROQ_API_KEY|PASSWORD|Authorization|Bearer ", re.I)


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from eval.qa_eval import PROMPT_ARMS
    from llm.answer import cache_key, model_config
    from llm.clients import load_models
    from llm.prompts import build_messages, results_for_prompt
    from session.pipeline import Resources, Session

    cache = json.load(open(CACHE, encoding="utf-8"))
    models = [m["id"] for m in load_models()]
    keys = {"run2_qa": set(), "run1_qa": set(), "explanations": set(), "qualitative": set()}
    problems = []

    # ---- run2 QA: replay the pipeline, rebuild the prompts
    res = Resources()
    res.graph.run("RETURN 1 AS ok", {})
    Session(res, logger=False).handle("Which circuit hosted the 2018 Spanish Grand Prix?")
    tests = read_csv(os.path.join(ROOT, "eval", "qa_test_set.csv"))
    calls2 = {(c["id"], c["model"], c["prompt"]): c for c in read_csv(os.path.join(ROOT, "eval", "results", "run2", "qa", "llm", "calls.csv"))}
    cur, session = None, None
    for t in tests:
        if t["conversation_id"] != cur:
            cur, session = t["conversation_id"], Session(res)
        turn = session.handle(t["question"])
        results = [r for r in (turn.results or []) if r.rows]
        if not (turn.has_trace and results):
            continue
        for arm, fs in PROMPT_ARMS:
            m = build_messages(turn.message, turn.intent, turn.entities, results_for_prompt(results), few_shot=fs, version="v1")
            for mid in models:
                k = cache_key(model_config(mid)["id"], json.dumps(m, ensure_ascii=False))
                c = calls2.get((t["id"], mid, arm))
                if c is None or c["status"] != "ok":
                    continue
                if k not in cache or cache[k]["text"] != c["answer"]:
                    problems.append(f"run2 {t['id']} {mid} {arm}: key not in the cache or text differs")
                else:
                    keys["run2_qa"].add(k)
    res.close()

    # ---- run1 QA: match by (model, text)
    by_text = {}
    for k, v in cache.items():
        by_text.setdefault((v["model"], v["text"]), []).append(k)
    unmatched = []
    for c in read_csv(os.path.join(ROOT, "eval", "results", "run1_baseline", "qa", "llm", "calls.csv")):
        if c["status"] != "ok":
            continue
        hit = by_text.get((c["model"], c["answer"]))
        if hit:
            keys["run1_qa"].update(hit)
        else:
            unmatched.append((c["id"], c["model"], c["prompt"]))

    # ---- explanations and qualitative: keys recorded by the scripts
    d = json.load(open(os.path.join(ROOT, "eval", "results", "run1_baseline", "qa", "explanation_cases.json"), encoding="utf-8"))
    for case in d["cases"]:
        for mid, t in case["texts"].items():
            if t["error"] is None:
                if t["cache_key"] in cache:
                    keys["explanations"].add(t["cache_key"])
                else:
                    problems.append(f"explanation case {case['order']} {mid}: key not in the cache")
    q = json.load(open(os.path.join(ROOT, "eval", "results", "qualitative", "items.json"), encoding="utf-8"))["items"]
    for e in q:
        if e["text_source"] == "model":
            if e.get("cache_key") in cache:
                keys["qualitative"].add(e["cache_key"])
            else:
                problems.append(f"qualitative {e['item']}: key not in the cache")

    allkeys = set().union(*keys.values())
    out = {k: {f: cache[k][f] for f in FIELDS if f in cache[k]} for k in sorted(allkeys)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    text = open(OUT, encoding="utf-8").read()
    hits = sorted(set(m.group(0) for m in SECRET.finditer(text)))
    print("entries per source:", {k: len(v) for k, v in keys.items()}, "| union:", len(out), "of", len(cache), "in the cache")
    print("run1 answers with no cache match:", unmatched or "none")
    print("problems:", problems or "none")
    print("secret grep on the export (gsk_, GROQ_API_KEY, PASSWORD, Authorization, Bearer):", hits or "no hits")
    print(f"wrote {os.path.relpath(OUT, ROOT)} ({os.path.getsize(OUT)} bytes)")



if __name__ == "__main__":
    main()
