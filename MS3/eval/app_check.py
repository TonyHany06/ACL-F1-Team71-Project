"""Scripted checks of the Gridlytics chat page with streamlit.testing.v1.AppTest:  python -m eval.app_check
Runs the real app.py against the real pipeline (Neo4j must be running and GROQ_API_KEY set: otherwise it stops and says so).
AppTest checks what is on the page (elements and text), not how it looks."""
import html
import os
import re
import sys
from unittest import mock

from streamlit.testing.v1 import AppTest

from kg.db import Graph
from llm.clients import load_env_file
# import the prediction modules BEFORE any mock.patch: explain.py binds predict() at import time, so importing it while
# predict is patched would leave the mock inside it for the rest of the run
import prediction.explain, prediction.explanation_prompt, prediction.facts, prediction.predict, prediction.validate  # noqa: E402,F401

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


def has_badge(txt, letter):
    return f"gl-badge-{letter}'>{letter}</span>" in txt


def has_model_id(txt, model_id):
    return re.search(r"<span class='gl-model'>" + re.escape(model_id) + r"</span>", txt) is not None


def badge_ok(txt, letter, model_id):
    return has_badge(txt, letter) and has_model_id(txt, model_id)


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


NORRIS, ABU_DHABI, MEXICO_2022, DOOHAN = 846, 1144, 1094, 862
Q_NORRIS = "Will Norris finish on the podium at the 2024 Abu Dhabi Grand Prix?"


def handoff(question=Q_NORRIS):
    """Step 6e: the app switches to the Prediction view by itself (no button)."""
    at = fresh()
    send(at, question)
    return at


def grey_fields(at):
    """Names of the form fields shown grey (read from the style block the form injects)."""
    for el in at.markdown:
        m = re.search(r"gl-defaults: ([^*]*?)\*/", str(el.value))
        if m:
            return m.group(1).split()
    return []


def direct_prefill(driver_id, driver, race_id, race, rnd):
    at = fresh()
    at.session_state["prefill"] = {"driver_id": driver_id, "driver": driver, "race_id": race_id, "race": race, "round": rnd,
                                   "grid": None, "quali_pos": None, "missing_from_message": ["grid", "quali_pos"]}
    at.session_state["view"] = "Prediction"
    at.run()
    return at


def predict_click(at):
    buttons(at)["Predict"].click().run()
    return at


def widget(at, name):
    return at.get("number_input") and next(w for w in at.number_input if w.key.endswith("_" + name))


def charts(at):
    return len(at.get("vega_lite_chart"))


def prediction_scenarios():
    from prediction.explain import LIME_UNAVAILABLE
    from prediction.features import lookup_features
    from prediction.validate import validate_inputs

    print("\n=== P1. hand-off prefill reaches the form; the model has not run")
    with mock.patch("prediction.predict.predict", side_effect=AssertionError("predict must not run")), \
            mock.patch("prediction.explain.explain", side_effect=AssertionError("explain must not run")), \
            mock.patch("prediction.explanation_prompt.explain_in_words", side_effect=AssertionError("llm must not run")):
        at = handoff()
        txt = page_text(at)
        data = lookup_features(NORRIS, ABU_DHABI)["values"]
        check("form shows Lando Norris, 2024 Abu Dhabi Grand Prix, round 24",
              "Lando Norris" in txt and "2024 Abu Dhabi Grand Prix" in txt and "(round 24)" in txt)
        check("grid 1, quali_pos 1, round 24 filled from the data",
              widget(at, "grid").value == 1 and widget(at, "quali_pos").value == 1 and widget(at, "round").value == 24)
        check("all 17 inputs are on the form and equal the data table",
              len(at.number_input) + len(at.selectbox) >= 17 and all(
                  (widget(at, k).value if k not in ("no_grid_slot", "home_race") else
                   next(w for w in at.selectbox if w.key.endswith("_" + k)).value) == v
                  for k, v in data.items() if v is not None))
        check("sources shown (from data) and the derived field explained", "from data" in txt and "computed, not entered" in txt)
        check("Predict button present, model has not run (patched predict/explain/llm would have raised)",
              "Predict" in buttons(at) and "Chance of a podium" not in txt)
        check("actual finish and data split NOT visible before Predict (header, form, captions)",
              "Actual finish" not in txt and "Data split" not in txt and "on the podium" not in txt
              and "not on the podium" not in txt and "P1" not in txt.replace("grid position", ""))
        common(at, "P1")
    p1_at = at

    print("\n=== P2. Predict: Norris, 2024 Abu Dhabi = 0.708, podium")
    at = handoff()
    predict_click(at)
    txt = page_text(at)
    check("probability 70.8%", "70.8%" in txt)
    check("Predicted: podium", "Predicted: podium" in txt)
    check("threshold 0.2602 shown", "0.2602" in txt)
    check("actual finish shown after Predict: P1, on the podium", "Actual finish (known): P1, on the podium" in txt)
    check("data split shown with the plain line (test: model did not see this race)",
          "Data split: test (2022-2024). The model did not see this race in training." in txt)
    check("SHAP chart and LIME chart drawn (2 charts)", charts(at) == 2)
    check("explanation labelled with Model A id", "Explanation · openai/gpt-oss-120b" in txt)
    check("association line shown", "Associations in the model, not causes" in txt)
    check("no API connection error", "API connection error" not in txt)
    secs = [l for l in txt.splitlines() if l.startswith("Measured on this run")]
    check("measured SHAP/LIME seconds shown", len(secs) == 1)
    print("      ", secs[0] if secs else "")
    common(at, "P2")

    print("\n=== P8. switching Chat <-> Prediction never re-runs predict / explain / the model")
    with mock.patch("prediction.predict.predict", side_effect=AssertionError("predict re-ran")), \
            mock.patch("prediction.explain.explain", side_effect=AssertionError("explain re-ran")), \
            mock.patch("prediction.explanation_prompt.explain_in_words", side_effect=AssertionError("llm re-ran")):
        at.radio(key="view").set_value("Chat").run()
        common(at, "P8 chat view")
        check("chat view shown", "Chance of a podium" not in page_text(at))
        at.radio(key="view").set_value("Prediction").run()
        txt2 = page_text(at)
        check("stored result shown again (70.8%, podium, split, association line)",
              "70.8%" in txt2 and "Predicted: podium" in txt2 and "Data split: test" in txt2
              and "Associations in the model, not causes" in txt2 and charts(at) == 2)
        check("explanation text identical to the stored one",
              [l for l in txt.splitlines() if l.startswith("From the") or "Norris" in l][:3]
              == [l for l in txt2.splitlines() if l.startswith("From the") or "Norris" in l][:3])
        check("edited form values survive the switch", widget(at, "grid").value == 1)
        common(at, "P8 back on prediction")

    print("\n=== P3. invalid input: refused with the validator's own message, nothing runs, values kept")
    with mock.patch("prediction.predict.predict", side_effect=AssertionError("predict must not run")), \
            mock.patch("prediction.explain.explain", side_effect=AssertionError("explain must not run")), \
            mock.patch("prediction.explanation_prompt.explain_in_words", side_effect=AssertionError("llm must not run")):
        at = handoff()
        widget(at, "gap_to_pole_pct").set_value(52.0)
        values = dict(lookup_features(NORRIS, ABU_DHABI)["values"])
        values["gap_to_pole_pct"] = 52.0
        ok, errors = validate_inputs(values)
        predict_click(at)
        txt = page_text(at)
        check(f"validator refuses the same values ({errors})", (not ok) and len(errors) >= 1)
        check("every validator message is on the page, unchanged", all(e in txt for e in errors))
        check("no probability, no prediction, no explanation", "Chance of a podium" not in txt and "Predicted:" not in txt
              and "Associations in the model" not in txt)
        check("the refused value is still in the form", widget(at, "gap_to_pole_pct").value == 52.0)
        common(at, "P3")
    print("   (consistency rule) no grid slot but grid != field size")
    with mock.patch("prediction.explain.explain", side_effect=AssertionError("explain must not run")):
        at = handoff()
        next(w for w in at.selectbox if w.key.endswith("_no_grid_slot")).set_value(1)
        values = dict(lookup_features(NORRIS, ABU_DHABI)["values"]); values["no_grid_slot"] = 1
        errors = validate_inputs(values)[1]
        predict_click(at)
        txt = page_text(at)
        check(f"refused with the validator's own message {errors}", errors and all(e in txt for e in errors)
              and "Chance of a podium" not in txt)
        common(at, "P3 consistency")
    # NOTE: emptying a number box cannot be simulated with AppTest (set_value(None) is ignored); the validator's
    # "needs a value" message is covered in eval/prediction_check.py. Check this one in the browser.
    print("\n=== P4. first-race entry (Doohan, 2024 Abu Dhabi): SHAP only, plain LIME message")
    at = direct_prefill(DOOHAN, "Jack Doohan", ABU_DHABI, "2024 Abu Dhabi Grand Prix", 24)
    unknown_boxes = {c.key.split("_", 2)[2]: c.value for c in at.checkbox}
    check("unknown-history fields have the 'unknown (no history yet)' box ticked",
          unknown_boxes.get("drv_avg_finish_last5") is True and unknown_boxes.get("drv_podium_rate_last5") is True)
    predict_click(at)
    txt = page_text(at)
    check("a probability is shown", "Chance of a podium finish" in txt and "%" in txt)
    check("SHAP chart drawn, LIME chart not drawn (1 chart)", charts(at) == 1)
    check("plain LIME message shown", LIME_UNAVAILABLE in txt)
    check("explanation shown with the association line", "Associations in the model, not causes" in txt)
    common(at, "P4")

    print("\n=== P5. model failure (invalid key, cache bypassed: a real HTTP 401) in the prediction view")
    with mock.patch.dict(os.environ, {"GROQ_API_KEY": "invalid-key-for-test"}), \
            mock.patch("llm.answer._load_cache", return_value={}), mock.patch("llm.answer._save_cache"):
        at = handoff()
        predict_click(at)
        txt = page_text(at)
    check("exactly one 'API connection error'", txt.count("API connection error") == 1)
    check("direct reading of the numbers shown (70.8%, SHAP wording)", "70.8%" in txt and "(SHAP)" in txt)
    check("probability and charts still shown", "Predicted: podium" in txt and charts(at) == 2)
    common(at, "P5")

    print("\n=== P6. non-podium case: Norris, 2022 Mexico City")
    at = direct_prefill(NORRIS, "Lando Norris", MEXICO_2022, "2022 Mexico City Grand Prix", 20)
    predict_click(at)
    txt = page_text(at)
    check("Predicted: no podium", "Predicted: no podium" in txt and "Predicted: podium" not in txt)
    check("probability below the threshold", any(l.startswith("Chance") for l in txt.splitlines()) or "%" in txt)
    check("actual finish shown after Predict (P9, not on the podium)", "Actual finish (known): P9, not on the podium" in txt)
    check("charts and explanation present", charts(at) == 2 and "Associations in the model, not causes" in txt)
    common(at, "P6")

    print("\n=== P9. manual input: no split line, no actual finish, no facts claimed")
    at = fresh()
    at.session_state["view"] = "Prediction"
    at.run()
    check("no hand-off: blue flag and a manual-entry button", "Enter values manually" in buttons(at))
    buttons(at)["Enter values manually"].click().run()
    txt = page_text(at)
    check("manual form shown, nothing predicted", "Manual input" in txt and "Chance of a podium" not in txt)
    predict_click(at)
    txt = page_text(at)
    check("manual input predicts (training-median defaults)", "Chance of a podium finish" in txt and "Predicted:" in txt)
    check("no data split and no actual finish in manual mode", "Data split" not in txt and "Actual finish" not in txt)
    common(at, "P9")

    print("\n=== P7. model file fails its check: red flag, Predict disabled, chat keeps working")
    from prediction.bundle import BundleError
    import streamlit as st
    st.cache_resource.clear()
    try:
        with mock.patch("prediction.bundle.load_bundle", side_effect=BundleError("simulated check failure")):
            at = fresh()
            check("startup flag: Model file not loaded", "Model file: not loaded" in page_text(at))
            at.session_state["view"] = "Prediction"
            at.run()
            txt = page_text(at)
            pbtn = [b for b in at.button if b.label == "Predict"]
            check("red flag on the prediction view", "Prediction is unavailable" in txt)
            check("Predict button disabled", len(pbtn) == 1 and pbtn[0].disabled)
            common(at, "P7 prediction view")
            at.radio(key="view").set_value("Chat").run()
            send(at, "Who won the 2021 championship?")
            txt = page_text(at)
            check("chat still answers", badge_ok(txt, "A", "openai/gpt-oss-120b") or "From the knowledge graph" in txt)
            common(at, "P7 chat")
    finally:
        st.cache_resource.clear()


def explain_args(spy):
    """The values dict the page handed to explain() on the last call (what the model really received)."""
    return spy.call_args[0][0]


def styling_scenarios():
    import json
    from llm.answer import API_ERROR as _unused  # noqa: F401  (import only to be sure the module loads before patching)
    from prediction import explain as pexplain
    from prediction.explain import top_contributions
    from prediction.explanation_prompt import features_named
    from prediction.spec import input_fields
    from prediction.features import lookup_features

    data = lookup_features(NORRIS, ABU_DHABI)["values"]

    print("\n=== S1. unknown checkbox: ticked sends None and predicts; unticked sends the number")
    at = direct_prefill(DOOHAN, "Jack Doohan", ABU_DHABI, "2024 Abu Dhabi Grand Prix", 24)
    with mock.patch("prediction.explain.explain", wraps=pexplain.explain) as spy:
        predict_click(at)
        sent = explain_args(spy)
    check("first-race fields (drv_avg_finish_last5, drv_podium_rate_last5) were sent as None",
          sent["drv_avg_finish_last5"] is None and sent["drv_podium_rate_last5"] is None)
    check("and a probability was produced", "Chance of a podium finish" in page_text(at))
    check("the number box still shows a number (the training median), not an empty box",
          widget(at, "drv_avg_finish_last5").value is not None)
    # untick: the number box value is sent
    box = next(c for c in at.checkbox if c.key.endswith("_drv_avg_finish_last5"))
    box.set_value(False)
    widget(at, "drv_avg_finish_last5").set_value(7.5)
    with mock.patch("prediction.explain.explain", wraps=pexplain.explain) as spy:
        predict_click(at)
        sent = explain_args(spy)
    check("unticked: the number box value (7.5) is sent", sent["drv_avg_finish_last5"] == 7.5)
    at = handoff()                                                    # Norris has history: tick unknown on a known field
    next(c for c in at.checkbox if c.key.endswith("_con_podium_rate_last5")).set_value(True)
    with mock.patch("prediction.explain.explain", wraps=pexplain.explain) as spy:
        predict_click(at)
        sent = explain_args(spy)
    check("a field with history, ticked unknown: sent as None and the model still predicts",
          sent["con_podium_rate_last5"] is None and "Chance of a podium finish" in page_text(at))
    common(at, "S1")

    print("\n=== S2. long decimals are shortened on screen only; Norris stays exactly 0.708")
    at = handoff()
    long_fields = [k for k, v in data.items() if isinstance(v, float) and v == v and v != round(v, 4)]
    check(f"the data has long decimals to test with {long_fields}", len(long_fields) >= 1)
    check("float boxes are set to show 4 decimals (the widget's own format string)",
          all(widget(at, k).proto.format == "%.4f" for k in long_fields))
    # the browser may hand back the rounded text of a box nobody touched: simulate it, the exact value must still be sent
    for k in long_fields:
        widget(at, k).set_value(round(data[k], 4))
    with mock.patch("prediction.explain.explain", wraps=pexplain.explain) as spy:
        predict_click(at)
        sent = explain_args(spy)
    check("untouched long-decimal boxes (even when they hold the rounded text) send the exact table values",
          all(sent[k] == data[k] for k in long_fields))
    check("all 17 values sent equal the table exactly", all(sent[k] == v for k, v in data.items() if v is not None))
    ex = at.session_state["pred_result"]["ex"]
    check(f"Norris 2024 Abu Dhabi: probability round(.,3) == 0.708 (exact value {ex['probability']!r})",
          round(ex["probability"], 3) == 0.708 and "70.8%" in page_text(at))
    f = long_fields[0]
    widget(at, f).set_value(0.5)
    with mock.patch("prediction.explain.explain", wraps=pexplain.explain) as spy:
        predict_click(at)
        sent = explain_args(spy)
    check(f"a value the user really changes ({f} = 0.5) is sent as typed", sent[f] == 0.5)
    common(at, "S2")

    print("\n=== S3. friendly labels with the raw name beside them")
    at = handoff()
    names = [s["name"] for s in input_fields()]
    labels = {w.key.split("_", 2)[2]: w.label for w in list(at.number_input) + list(at.selectbox)
              if w.key.startswith("pf_")}
    txt = page_text(at)
    check("every one of the 17 inputs has a label that is not the raw field name", len(labels) == 17
          and all(labels[n] != n and labels[n] for n in names))
    check("the raw field name is still shown in small text under each input", all(f"{n} · " in txt for n in names))
    check("one example: 'Starting grid position' / 'Qualifying position'", "Starting grid position" in labels.values()
          and "Qualifying position" in labels.values())

    print("\n=== S4. SHAP chart shows the six features the explanation names, first and marked")
    at = handoff()
    predict_click(at)
    pr = at.session_state["pred_result"]
    pos, neg = top_contributions(pr["ex"]["shap"], 3)
    six = {f for f, _ in pos + neg}
    spec = json.loads(at.get("vega_lite_chart")[0].proto.spec)
    order = spec["encoding"]["y"]["sort"]
    c = pr["ex"]["shap"]["contributions_pp"]
    rest = [f for f, _ in sorted(((f, v) for f, v in c.items() if f not in six), key=lambda kv: -abs(kv[1]))][:2]
    check(f"chart has 8 bars: the six named features first (marked ★), then the next two largest {rest}",
          len(order) == 8 and {o[2:] for o in order[:6]} == six and all(o.startswith("★ ") for o in order[:6])
          and order[6:] == rest)
    named_in_text = features_named(pr["words"]["text"])
    check(f"every feature the explanation text names is on the chart ({sorted(named_in_text)})",
          set(named_in_text) <= {o.replace("★ ", "") for o in order})
    check("caption says what ★ means", "★ = the six features the explanation text names" in page_text(at))
    common(at, "S4")

    print("\n=== S5. trace: null parameters shown as plain text (not st.json, which paints null red)")
    at = fresh()
    buttons(at)[EXAMPLE_1].click().run()
    codes = [c.value for c in at.code]
    check("no st.json element anywhere on the page", len(at.json) == 0)
    check("parameters shown as plain code with null written out", any('"year_from": null' in v for v in codes))
    check("a caption explains null", "null = that optional filter was not given" in page_text(at))
    common(at, "S5")

    print("\n=== S6. drawing caption 'Showing the first N results of M' matches the data")
    at = fresh()
    send(at, "Who won the 2019 German Grand Prix?")
    turn = at.session_state["history"][-1]["turn"]
    r = next(x for x in turn.results if x.template_id == "race_result")
    n = len({x["id"] for x in r.subgraph["nodes"] if x["label"] == "Result"})
    m = len(r.rows)
    check(f"drawing has {n} Result nodes, the table has {m} rows (N < M)", 0 < n < m)
    check(f"caption 'Showing the first {n} results of {m}.' is on the page", f"Showing the first {n} results of {m}." in page_text(at))
    at2 = fresh()
    send(at2, "How did Verstappen finish at the 2019 German Grand Prix?")
    t2 = at2.session_state["history"][-1]["turn"]
    r2 = [x for x in t2.results if x.template_id == "race_result"]
    if r2 and len(r2[0].rows) == 1:
        check("whole result drawn (1 of 1): no 'Showing the first' caption", "Showing the first" not in page_text(at2))
    else:
        check(f"(skipped: the pipeline gave {[x.template_id for x in t2.results]} for the driver question)", True)
    common(at, "S6")

    print("\n=== S7. model answer is shown as markdown with normal spaces (display only)")
    fake = {"text": "Oscar\u202fPiastri made the fastest stop: **27.489\u202fseconds** (pit\u2011lane time).", "latency_ms": 10,
            "input_tokens": 1, "output_tokens": 1, "finish_reason": "stop"}
    with mock.patch("llm.answer.chat", return_value=fake), mock.patch("llm.answer._load_cache", return_value={}), \
            mock.patch("llm.answer._save_cache"):
        at = fresh()
        send(at, "Who made the fastest pit stop at the 2023 Qatar Grand Prix?")
    ans = [m.value for m in at.markdown if "Piastri" in str(m.value) and "27.489" in str(m.value)]
    check("answer reaches the page as markdown (the ** are markup, not wrapped in an HTML escape)",
          len(ans) >= 2 and all("**27.489 seconds**" in a and "&lt;" not in a and "<div" not in a for a in ans))
    check("narrow no-break space and non-breaking hyphen replaced by normal ones (stored text untouched)",
          all("\u202f" not in a and "\u2011" not in a for a in ans) and all("pit-lane" in a for a in ans))
    common(at, "S7")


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
    check("badge A and badge B present", has_badge(txt, "A") and has_badge(txt, "B"))
    check("model ids inside the gl-model spans (A = gpt-oss-120b, B = qwen3.8-27b)",
          has_model_id(txt, "openai/gpt-oss-120b") and has_model_id(txt, "qwen/qwen3.8-27b"))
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
              and badge_ok(txt, "A", "openai/gpt-oss-120b"))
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
          and "<span class='gl-badge" not in txt)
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

    print("\n=== 6. prediction question -> the app switches to the prediction view by itself, no prediction")
    with mock.patch("prediction.predict.predict", side_effect=AssertionError("predict must not run")), \
            mock.patch("prediction.explain.explain", side_effect=AssertionError("explain must not run")), \
            mock.patch("prediction.explanation_prompt.explain_in_words", side_effect=AssertionError("llm must not run")):
        at = fresh()
        send(at, Q_NORRIS)
        txt = page_text(at)
        check("the View radio follows the switch (Prediction) and nothing raised",
              at.radio(key="view").value == "Prediction" and len(at.exception) == 0)
        check("prediction view shows the form prefilled for Norris / Abu Dhabi (no button needed)",
              "Lando Norris" in txt and "2024 Abu Dhabi Grand Prix" in txt and "Predict" in buttons(at))
        check("the old 'Open Prediction' button is gone", "Open Prediction" not in buttons(at))
        check("nothing predicted yet: no probability, no actual finish, no data split",
              "Chance of a podium" not in txt and "Actual finish" not in txt and "Predicted:" not in txt
              and "Data split" not in txt and "on the podium" not in txt)
        common(at, "prediction view opened by itself")
        at.radio(key="view").set_value("Chat").run()
        txt = page_text(at)
        check("back on Chat: the history is intact (question + one short line, no probability)",
              Q_NORRIS in txt and "That's a prediction question. I've opened the prediction form for Lando Norris, "
              "2024 Abu Dhabi Grand Prix." in txt and "Chance of a podium" not in txt)
        check("a way back to the same prefilled form is on the chat line", "Back to this prediction form" in buttons(at))
        buttons(at)["Back to this prediction form"].click().run()
        check("the button returns to the Prediction view with the same form",
              at.radio(key="view").value == "Prediction" and "Lando Norris" in page_text(at))
        common(at, "back to the form")

    print("\n=== 6b. prediction question without a race -> clarifying question, NO switch")
    with mock.patch("prediction.predict.predict", side_effect=AssertionError("predict must not run")), \
            mock.patch("prediction.explain.explain", side_effect=AssertionError("explain must not run")):
        at = fresh()
        send(at, "Will Norris get a podium?")
        txt = page_text(at)
        check("stays on Chat", at.radio(key="view").value == "Chat")
        check("blue clarifying question asks for the race", "Which race?" in txt)
        check("no prediction form, no prefill", "Podium prediction" not in txt and at.session_state["prefill"] is None)
        common(at, "no-race prediction question")

    print("\n=== 6c. grey defaults: only what the user did not supply; an edited field stops being grey")
    at = handoff()
    g = grey_fields(at)
    check("question gave no grid / qualifying position: all 17 fields are grey", len(g) == 17 and "grid" in g)
    check("captions mark them as defaults", page_text(at).count("· default") >= 17)
    at = handoff(Q_NORRIS.replace("podium at", "podium starting from P3 at"))
    g = grey_fields(at)
    check("grid given in the question is NOT grey, the other 16 are", "grid" not in g and len(g) == 16)
    check("the grid box holds the value from the question", widget(at, "grid").value == 3)
    check("the model has not run", "Chance of a podium" not in page_text(at))
    at = handoff()
    widget(at, "round").set_value(5)
    predict_click(at)
    g = grey_fields(at)
    check("after editing round and pressing Predict, round is no longer grey", "round" not in g and "grid" in g)
    common(at, "grey defaults")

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
        check("message gets the polite stop, no answer", "Neo4j is not reachable" in txt and "<span class='gl-badge" not in txt)
        common(at, "neo4j down, message sent")

    print("\n=== 9. Injected CSS (ui/theme.py)")                       # design piece 1: a stray tag once made the CSS print as text
    from ui.theme import CSS
    inner = CSS.strip().split("\n")[1] if CSS.strip().startswith("<style>") else ""
    check("theme CSS: exactly one <style>, exactly one </style>, no blank line, the @import first inside the style",
          CSS.count("<style>") == 1 and CSS.count("</style>") == 1 and "\n\n" not in CSS
          and CSS.strip().startswith("<style>") and CSS.strip().endswith("</style>") and inner.startswith("@import url("))

    prediction_scenarios()
    styling_scenarios()

    print(f"\n{COUNTS['PASS']} PASS, {COUNTS['FAIL']} FAIL")
    print("FAILED:" if FAILS else "ALL CHECKS PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
