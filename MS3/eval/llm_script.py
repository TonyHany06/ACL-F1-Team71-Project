"""Scripted LLM test through the whole pipeline: python -m eval.llm_script
One question per intent through two models, the no-LLM turns, the cache, and the failure fallback (wrong key, key removed).
PASS/FAIL only on facts verified earlier against the graph; everything else is printed for reading. Needs Neo4j + key."""
import json
import os
import sys
from unittest import mock

from llm import clients
from llm.answer import API_ERROR, CACHE_PATH
from llm.prompts import direct_reading
from session.logger import TurnLogger
from session.pipeline import Resources, Session

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MODELS = ["gpt-oss-20b", "qwen3.8-27b"]
FAILS = []
COUNT = [0]

# intent, question, facts that must appear (lower-case substrings) in the model answer: verified on the graph earlier
CASES = [
    ("driver_performance", "How many races did Hamilton win in Singapore?", ["4"]),
    ("constructor_performance", "How reliable was Williams between 2014 and 2021?", ["0.831"]),
    ("head_to_head", "Who finished ahead more often, Norris or Ricciardo, as McLaren teammates?", ["32", "12"]),
    ("race_result", "Who won the 2019 German Grand Prix?", ["verstappen"]),
    ("circuit_facts", "Who has won the most races at Silverstone?", ["hamilton", "9"]),
    ("qualifying_grid", "Who got pole position at the 2021 Italian Grand Prix?", []),
    ("pit_stops", "Who made the fastest pit stop at the 2023 Qatar Grand Prix?", ["piastri", "27.489"]),
    ("season_standings", "Who scored the most points in the 2021 season?", ["388.5"]),
    ("team_history", "Which teams did Hamilton drive for?", ["mercedes", "mclaren"]),
]


def check(name, ok):
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILS.append(name)


def show(turn):
    print(f"  -> kind={turn.kind} intent={turn.intent} templates={[r.template_id for r in turn.results]}")
    for m, a in turn.llm.items():
        print(f"  [{m}] cached={a.cached} fallback={a.fallback_used} error={a.error} lat={a.latency_ms} "
              f"tok={a.input_tokens}/{a.output_tokens}\n     " + a.text.replace("\n", "\n     ")[:500])


def run(sess, msg, models=MODELS, **kw):
    print(f"\n  USER: {msg}")
    t = sess.handle(msg, models=models, **kw)
    COUNT[0] += 1
    show(t)
    return t


def main():
    clients.load_env_file()
    print("GROQ_API_KEY present:", "yes" if os.environ.get("GROQ_API_KEY") else "no")
    res = Resources()
    logger = TurnLogger()

    print("\n=== A. one question per intent, two models")
    for intent, q, facts in CASES:
        s = Session(res, logger)
        t = run(s, q)
        check(f"{intent}: classified as {intent}", t.intent == intent)
        check(f"{intent}: both models answered without fallback",
              set(t.llm) == set(MODELS) and not any(a.fallback_used for a in t.llm.values()))
        for m, a in t.llm.items():
            low = a.text.lower()
            for fact in facts:
                check(f"{intent}/{m}: answer contains '{fact}'", fact in low)

    print("\n=== B. turns without rows never call a model")
    s = Session(res, logger)
    with mock.patch("llm.answer.chat", side_effect=AssertionError("model must not be called")):
        for msg in ["How reliable was Haas in 2010?", "What is the salary of Max Verstappen?", "ok",
                    "How many wins did Schumacher get?", "Will Russell get a podium at the 2024 Las Vegas Grand Prix?"]:
            t = run(s, msg)
            check(f"no model call for kind={t.kind}", not t.llm and t.kind in ("empty", "refusal", "rephrase", "clarify", "prediction"))

    print("\n=== C. cache: a second identical call is served from logs/llm_cache.json, same text")
    s = Session(res, logger)
    t1 = run(s, "Who won the 2019 German Grand Prix?", models=["gpt-oss-20b"])
    with mock.patch("llm.answer.chat", side_effect=AssertionError("cache should answer")):
        t2 = run(Session(res, logger), "Who won the 2019 German Grand Prix?", models=["gpt-oss-20b"])
    check("second call cached and identical", t2.llm["gpt-oss-20b"].cached and t2.answer == t1.answer)
    check("cache file exists, holds no key", os.path.exists(CACHE_PATH))

    print("\n=== D. failure fallback: UI text exactly 'API connection error', answer = direct reading")
    q = "How many races did Hamilton win in Singapore?"
    s = Session(res, logger)
    with mock.patch.dict(os.environ, {"GROQ_API_KEY": "wrong-key-for-test"}), mock.patch("llm.answer._load_cache", return_value={}), \
            mock.patch("llm.answer._save_cache"):
        t = run(s, q, models=["gpt-oss-20b"])
    a = t.llm["gpt-oss-20b"]
    check("wrong key: error is exactly 'API connection error'", a.error == API_ERROR == "API connection error")
    check("wrong key: fallback used and text == direct reading", a.fallback_used and a.text == direct_reading(t.results))
    print("     technical reason (log only):", a.reason)
    s = Session(res, logger)
    env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
    with mock.patch.dict(os.environ, env, clear=True), mock.patch("llm.clients.load_env_file"), \
            mock.patch("llm.answer._load_cache", return_value={}), mock.patch("llm.answer._save_cache"):
        t = run(s, q, models=["gpt-oss-20b"])
    a = t.llm["gpt-oss-20b"]
    check("key removed: 'API connection error' + direct reading", a.error == "API connection error" and a.fallback_used
          and a.text == direct_reading(t.results) and "4" in a.text)

    print("\n=== E. log lines")
    with open(logger.path, encoding="utf-8") as f:
        mine = [json.loads(x) for x in f if x.strip() and json.loads(x)["session_id"] == logger.session_id]
    check(f"every turn logged ({len(mine)} lines, {COUNT[0]} turns)", len(mine) == COUNT[0])
    keys = {"prompt", "model", "llm", "latency_ms", "tokens", "fallback_used"}
    check("log lines carry prompt/model/llm/latency/tokens/fallback_used", all(keys <= set(x) for x in mine))
    llm_lines = [x for x in mine if x["llm"]]
    check("LLM turns log prompt + tokens + latency", all(x["prompt"] and x["tokens"] and x["latency_ms"]["llm"] for x in llm_lines
                                                         if not x["fallback_used"]))
    check("fallback turns are flagged in the log", any(x["fallback_used"] for x in mine))
    key = os.environ.get("GROQ_API_KEY", "")
    blob = ""
    for fn in os.listdir(os.path.dirname(CACHE_PATH)):
        with open(os.path.join(os.path.dirname(CACHE_PATH), fn), encoding="utf-8", errors="ignore") as f:
            blob += f.read()
    check("API key value appears nowhere in logs/", bool(key) and key not in blob)

    res.close()
    print("\nFAILED:" if FAILS else "\nALL CHECKS PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
