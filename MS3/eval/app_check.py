"""Scripted checks of the Gridlytics chat page with streamlit.testing.v1.AppTest:  python -m eval.app_check
Runs the real app.py against the real pipeline (Neo4j must be running and GROQ_API_KEY set: otherwise it stops and says so).
AppTest checks what is on the page (elements and text), not how it looks."""
import html
import os
import sys
from unittest import mock

from streamlit.testing.v1 import AppTest

from kg.db import Graph
from llm.clients import load_env_file

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
FAILS = []
EXAMPLE_1 = "How many wins did Hamilton have at Silverstone?"     # first example button (see docs/limitations.md: the design's wording abstains)
COUNTS = {"PASS": 0, "FAIL": 0}
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
FORBIDDEN = ("Traceback", "LLMError", "HTTP 4", "HTTP 5", "invalid_api_key", "Invalid API Key")


def check(name, ok):
    COUNTS["PASS" if ok else "FAIL"] += 1
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILS.append(name)


def page_text(at):
    parts = []
    for kind in ("markdown", "caption", "title", "subheader", "header", "code", "text", "json", "info", "error",
                 "warning", "success"):
        for el in getattr(at, kind, []):
            v = getattr(el, "value", None)
            if v is not None:
                parts.append(str(v))
    for b in at.button:
        parts.append(str(b.label))
    return html.unescape("\n".join(parts))      # the page shows &#x27; as an apostrophe


def common(at, label):
    check(f"{label}: chat input visible", len(at.chat_input) == 1)
    check(f"{label}: no exception on the page", len(at.exception) == 0)
    txt = page_text(at)
    leaked = [w for w in FORBIDDEN if w in txt]
    check(f"{label}: no technical error text on the page {leaked}", not leaked)


def fresh():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    return at


def send(at, text):
    at.chat_input[0].set_value(text).run()
    return at


def buttons(at):
    return {b.label: b for b in at.button}


def main():
    load_env_file()
    if not os.environ.get("GROQ_API_KEY"):
        print("STOP: GROQ_API_KEY is missing; the scenarios need it. Nothing was skipped silently.")
        sys.exit(2)
    try:
        g = Graph(); g.ping(); g.close()
    except Exception as err:
        print(f"STOP: Neo4j is not reachable ({type(err).__name__}). Start the 'ACL Project' instance and rerun.")
        sys.exit(2)

    print("=== 1. first visit")
    at = fresh()
    labels = buttons(at)
    check("8 example questions shown", sum(1 for l in labels if l.startswith(("How many", "Compare", "Who", "What", "Which",
                                                                           "Tell", "Will"))) == 8)
    check("title Gridlytics", any(t.value == "Gridlytics" for t in at.title))
    check("startup checks shown (Neo4j, model file 0.708, Groq key)",
          all(s in page_text(at) for s in ("Neo4j: connected", "check case Norris 2024 = 0.708", "Groq key: present")))
    check("model pickers come from llm_models.json (A = gpt-oss-120b, B = qwen3.8-27b)",
          at.selectbox(key="model_a").value == "gpt-oss-120b" and at.selectbox(key="model_b").value == "qwen3.8-27b")
    common(at, "first visit")

    print("\n=== 2. example question -> answer + trace")
    buttons(at)[EXAMPLE_1].click().run()
    txt = page_text(at)
    check("both model columns labelled with model ids",
          "A · openai/gpt-oss-120b" in txt and "B · qwen/qwen3.8-27b" in txt)
    check("answer mentions 9 (Hamilton's Silverstone wins)", "9" in txt)
    check("trace expander present", any(e.label == "How I got this" for e in at.expander))
    check("trace shows the Cypher and the parameters", len(at.code) >= 1 and "driver_id" in txt)
    check("trace shows the returned rows (dataframe)", len(at.dataframe) >= 2)
    check("race info shows the remembered driver", "Lewis Hamilton" in txt)
    check("example sent the same text as typing (user bubble)", EXAMPLE_1 in txt)
    common(at, "answer")

    print("\n=== 2b. trace is read from the stored turn: no Neo4j access when the page is drawn again")
    with mock.patch("kg.db.Graph.run", side_effect=AssertionError("Neo4j must not be queried while drawing")):
        at.run()
        txt = page_text(at)
        check("page redrawn with the graph unreachable: trace, Cypher and rows still shown",
              any(e.label == "How I got this" for e in at.expander) and len(at.code) >= 1 and len(at.dataframe) >= 2
              and "A · openai/gpt-oss-120b" in txt)
        check("no exception while redrawing", len(at.exception) == 0)

    print("\n=== 3. clarification turn")
    at = fresh()
    send(at, "How many wins did Schumacher get?")
    labels = buttons(at)
    opts = [l for l in labels if "Schumacher" in l]
    check(f"blue clarifying question with 3 options {opts}", len(opts) == 3 and "could be more than one" in page_text(at))
    check("no trace for the clarifying question", not any(e.label == "How I got this" for e in at.expander))
    common(at, "clarify")
    send(at, "Ralf")
    txt = page_text(at)
    check("typed reply 'Ralf' answered (Ralf Schumacher in the answer/trace)", "Ralf Schumacher" in txt
          and any(e.label == "How I got this" for e in at.expander))
    common(at, "clarify answered")

    print("\n=== 4. empty result")
    at = fresh()
    send(at, "How reliable was Haas in 2010?")
    txt = page_text(at)
    check("exact sentence shown", "The knowledge graph has no data for that question." in txt)
    check("no trace and no model columns", not any(e.label == "How I got this" for e in at.expander)
          and "A · " not in txt)
    common(at, "empty")

    print("\n=== 5. simulated model failure (invalid key, cache bypassed: a real HTTP 401)")
    with mock.patch.dict(os.environ, {"GROQ_API_KEY": "invalid-key-for-test"}), \
            mock.patch("llm.answer._load_cache", return_value={}), mock.patch("llm.answer._save_cache"):
        at = fresh()
        send(at, "Who won the 2019 German Grand Prix?")
        txt = page_text(at)
    check("'API connection error' shown for both models", txt.count("API connection error") == 2)
    check("direct reading of the rows shown below it", "From the knowledge graph" in txt and "Verstappen" in txt)
    common(at, "model failure")

    print("\n=== 6. prediction question -> button only, no prediction")
    with mock.patch("prediction.predict.predict", side_effect=AssertionError("predict must not run")), \
            mock.patch("prediction.explain.explain", side_effect=AssertionError("explain must not run")):
        at = fresh()
        send(at, "Will Norris finish on the podium at the 2024 Abu Dhabi Grand Prix?")
        txt = page_text(at)
        check("one short line + Open Prediction button", "That's a prediction question" in txt
              and "Open Prediction" in buttons(at))
        check("no probability shown", "Chance of a podium" not in txt and "probability" not in txt.lower())
        common(at, "prediction line")
        buttons(at)["Open Prediction"].click().run()
        txt = page_text(at)
        check("placeholder shows driver, race, year",
              "Lando Norris" in txt and "2024 Abu Dhabi Grand Prix" in txt and "**Year:** 2024" in txt)
        check("placeholder says nothing was predicted", "Nothing has been predicted" in txt)
        common(at, "prediction placeholder")

    print("\n=== 7. out of scope -> refusal, no trace")
    at = fresh()
    send(at, "What's the weather in Monaco tomorrow?")
    txt = page_text(at)
    check("refusal text, no trace", "I don't have the knowledge to answer that" in txt
          and not any(e.label == "How I got this" for e in at.expander))
    common(at, "refusal")

    print("\n=== 8. Neo4j down (simulated)")
    from neo4j.exceptions import ServiceUnavailable
    with mock.patch("kg.db.Graph.run", side_effect=ServiceUnavailable("simulated")):
        at = fresh()
        txt = page_text(at)
        check("red flag: Neo4j not reachable", "Neo4j: not reachable" in txt)
        common(at, "neo4j down")
        send(at, "Who won the 2021 championship?")
        txt = page_text(at)
        check("message gets the polite stop, no answer", "Neo4j is not reachable" in txt and "A · " not in txt)
        common(at, "neo4j down, message sent")

    print(f"\n{COUNTS['PASS']} PASS, {COUNTS['FAIL']} FAIL")
    print("FAILED:" if FAILS else "ALL CHECKS PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
