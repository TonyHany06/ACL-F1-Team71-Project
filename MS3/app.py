"""Gridlytics: Formula 1 knowledge graph assistant (Streamlit). Step 6a: chat view.

Run from the MS3 folder:   streamlit run app.py

The page only shows what the session pipeline (session/pipeline.py) returns: it adds no entity, intent, Cypher or prompt logic.
The "How I got this" trace and the subgraph drawing are read from the stored Turn (rows and paths returned when the
question was answered); nothing is queried again when the page is drawn.
"""
import html
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from llm.clients import load_env_file, load_models
from session.pipeline import Resources, Session

st.set_page_config(page_title="Gridlytics", page_icon="🏁", layout="wide")

EXAMPLES = ["How many wins did Hamilton have at Silverstone?", "Compare Norris and Ricciardo at McLaren",
            "Who was on pole for the 2021 Italian GP?", "What was the fastest pit stop in Qatar 2023?",
            "Who won the 2021 championship?", "Which teams did Alonso drive for?", "Tell me about Monza",
            "Will Norris finish on the podium?"]
PREFERRED = ("gpt-oss-120b", "qwen3.8-27b")          # defaults, used only if these ids are in llm_models.json
NO_DATA = "The knowledge graph has no data for that question."
API_ERROR = "API connection error"
NEO4J_DOWN = "Neo4j is not reachable. Start the 'ACL Project' instance in Neo4j Desktop, wait about 20 seconds and reload the page."

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700&display=swap');
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li, .gl-answer {font-family: 'Titillium Web', sans-serif; font-size: 1.02rem;}
.gl-flag {border-left: 6px solid; padding: 0.45rem 0.8rem; margin: 0.2rem 0 0.5rem 0; border-radius: 3px; font-family: 'Titillium Web', sans-serif;}
.gl-yellow {border-color: #F5C400; background: #FFF8D6;}
.gl-blue {border-color: #1C6DD0; background: #E6F0FB;}
.gl-red {border-color: #E10600; background: #FDE7E6;}
.gl-green {border-color: #1E9E57; background: #E7F6EE;}
.gl-model {font-weight: 700; color: #15151E;}
.gl-meta {color: #6B6B76; font-size: 0.85rem;}
</style>
"""


def flag(colour, text, small=None):
    extra = f"<br><span class='gl-meta'>{html.escape(small)}</span>" if small else ""
    st.markdown(f"<div class='gl-flag gl-{colour}'>{html.escape(text)}{extra}</div>", unsafe_allow_html=True)


def as_markdown(text):
    """Plain text from the pipeline / model, shown without markdown surprises (line breaks kept)."""
    return html.escape(text).replace("\n", "<br>")


# ---------------------------------------------------------------- resources (built once per server process)
@st.cache_resource(show_spinner="Loading the language models and the knowledge graph connection ...")
def get_resources():
    return Resources()


@st.cache_resource
def get_model_list():
    return load_models()


@st.cache_resource
def bundle_status():
    try:
        from prediction.bundle import load_bundle
        b = load_bundle()
        return True, f"scikit-learn {b.raw['sklearn_version']} · check case Norris 2024 = {b.check_probability:.3f}"
    except Exception as err:                                  # never a traceback on screen
        return False, f"Prediction is unavailable: {str(err)[:160]}"


def neo4j_status(res):
    if res is None:
        return False
    try:
        res.graph.ping()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- state
def init_state():
    ss = st.session_state
    ss.setdefault("history", [])            # [{"user": text, "turn": Turn | None, "models": [...], "stopped": bool}]
    ss.setdefault("queued", None)           # message waiting to be handled in this run
    ss.setdefault("prefill", None)
    ss.setdefault("view", "Chat")


def queue_message(text):
    st.session_state.queued = text
    st.session_state.view = "Chat"


def on_chat_submit():
    text = (st.session_state.get("chat_text") or "").strip()
    if text:
        queue_message(text)


def open_prediction(prefill):
    st.session_state.prefill = prefill
    st.session_state.view = "Prediction"


def clear_memory():
    st.session_state.pop("session", None)
    st.session_state.history = []


# ---------------------------------------------------------------- rendering helpers
def model_label(cfg_by_id, mid):
    cfg = cfg_by_id.get(mid, {})
    return cfg.get("model", mid)


def subgraph_dot(sub):
    lines = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#ECEDEF", '
             'color="#15151E", fontname="Helvetica", fontsize=10];', 'edge [color="#E10600", fontname="Helvetica", fontsize=9];']
    ids = {}
    for i, n in enumerate(sub["nodes"]):
        ids[n["id"]] = f"n{i}"
        label = f"{n['label']}\\n{n['caption']}".replace('"', "'")
        lines.append(f'n{i} [label="{label}"];')
    for e in sub["edges"]:
        if e["source"] in ids and e["target"] in ids:
            lines.append(f'{ids[e["source"]]} -> {ids[e["target"]]} [label="{e["type"]}"];')
    lines.append("}")
    return "\n".join(lines)


def render_trace(turn, models_used):
    lat = turn.latency_ms or {}
    query_ms = sum((lat.get("retrieval") or {}).values())
    llm_ms = {m: v for m, v in (lat.get("llm") or {}).items()}
    total = lat.get("total") or 0
    with st.expander("How I got this", expanded=False):
        st.markdown("**Time spent in each stage**")
        rows = [{"stage": f"graph query ({tid})", "seconds": round(ms / 1000, 3)}
                for tid, ms in (lat.get("retrieval") or {}).items()]
        rows += [{"stage": f"model {m}", "seconds": round((ms or 0) / 1000, 3)} for m, ms in llm_ms.items()]
        rows.append({"stage": "understanding + other (derived: total - query - models)",
                     "seconds": round(max(total - query_ms - sum(v or 0 for v in llm_ms.values()), 0) / 1000, 3)})
        rows.append({"stage": "total", "seconds": round(total / 1000, 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown(f"**Intent:** `{turn.intent}` (decided by: {turn.source})")
        st.markdown("**Entities:**")
        st.json(turn.entities or {}, expanded=True)
        for r in turn.results:
            st.markdown(f"**Template `{r.template_id}`** — {r.description}")
            st.caption("Query that ran. Only the parameters change, the text never does.")
            st.code(r.cypher, language="cypher")
            st.markdown("Parameters:")
            st.json(r.params, expanded=True)
            st.markdown(f"Rows it returned ({len(r.rows)}):")
            st.dataframe(pd.DataFrame(r.rows), hide_index=True)
            if r.note:
                st.caption(r.note)
            if r.scope:
                st.caption("Scope: " + r.scope)
            sub = r.subgraph
            if sub and sub.get("nodes"):
                st.markdown("**Part of the graph it used** (paths returned for this question)")
                by_id = {n["id"]: n for n in sub["nodes"]}
                patterns = sorted({f"({by_id[e['source']]['label']})-[:{e['type']}]->({by_id[e['target']]['label']})"
                                   for e in sub["edges"] if e["source"] in by_id and e["target"] in by_id})
                st.markdown("Relationships: " + "  ".join(f"`{p}`" for p in patterns))
                st.graphviz_chart(subgraph_dot(sub))
                st.markdown("Nodes:")
                st.dataframe(pd.DataFrame([{"label": n["label"], "caption": n["caption"]} for n in sub["nodes"]]),
                             hide_index=True)
                st.markdown("Edges:")
                st.dataframe(pd.DataFrame([{"statement": e.get("statement", ""), "type": e["type"]} for e in sub["edges"]]),
                             hide_index=True)
            else:
                st.caption("This question has no subgraph drawing (the query returns totals, not paths).")


def render_answer(turn, models_used, cfg_by_id):
    if not turn.llm:                              # no key: the facts are read out directly, no language model
        st.markdown("<span class='gl-model'>Direct reading</span> <span class='gl-meta'>(no language model)</span>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='gl-answer'>{as_markdown(turn.answer)}</div>", unsafe_allow_html=True)
        return
    cols = st.columns(len(turn.llm))
    for col, (letter, (mid, a)) in zip(cols, zip("AB", turn.llm.items())):
        with col:
            meta = "" if a.error else (f"{(a.latency_ms or 0) / 1000:.1f} s, {a.input_tokens} tokens in, "
                                       f"{a.output_tokens} out" + (" · cached" if a.cached else ""))
            st.markdown(f"<span class='gl-model'>{letter} · {html.escape(model_label(cfg_by_id, mid))}</span> "
                        f"<span class='gl-meta'>{meta}</span>", unsafe_allow_html=True)
            if a.error:
                flag("yellow", API_ERROR)                       # only this text; the technical reason stays in the log
            st.markdown(f"<div class='gl-answer'>{as_markdown(a.text)}</div>", unsafe_allow_html=True)


def render_turn(item, idx, is_last, cfg_by_id):
    with st.chat_message("user"):
        st.markdown(f"<div class='gl-answer'>{html.escape(item['user'])}</div>", unsafe_allow_html=True)
    with st.chat_message("assistant"):
        if item.get("stopped"):
            flag("red", NEO4J_DOWN)
            return
        turn = item["turn"]
        if turn is None:
            flag("red", "Something went wrong while answering. Please try again or rephrase the question.")
            return
        k = turn.kind
        if k == "answer":
            render_answer(turn, item["models"], cfg_by_id)
            render_trace(turn, item["models"])
        elif k == "empty":
            looked = turn.answer.split("(Looked for:", 1)
            flag("yellow", NO_DATA, ("Looked for:" + looked[1].rstrip(")")) if len(looked) > 1 else None)
        elif k == "clarify":
            flag("blue", turn.answer.split("\n")[0])
            if turn.options:
                st.caption("Reply with the number or the name, or tap one:")
                if is_last:
                    for i, opt in enumerate(turn.options, 1):
                        st.button(f"{i} · {opt}", key=f"opt_{idx}_{i}", on_click=queue_message, args=(str(i),))
                else:
                    st.markdown("<br>".join(f"{i} · {html.escape(o)}" for i, o in enumerate(turn.options, 1)),
                                unsafe_allow_html=True)
        elif k == "rephrase":
            flag("blue", turn.answer)
        elif k == "refusal":
            flag("red", turn.answer, "No retrieval trace. The memory is unchanged.")
        elif k == "prediction":
            p = turn.prefill or {}
            st.markdown(f"<div class='gl-answer'>That's a prediction question. I've filled in the form for "
                        f"{html.escape(str(p.get('driver')))}, {html.escape(str(p.get('race')))}.</div>",
                        unsafe_allow_html=True)
            st.button("Open Prediction", key=f"pred_{idx}", type="primary", on_click=open_prediction, args=(p,))
        else:                                                 # "error": e.g. Neo4j stopped during the question
            flag("red", turn.answer)


# ---------------------------------------------------------------- prediction view (step 6b)
GROUPS = [("grid", "Grid", "where the car starts"), ("qualifying", "Qualifying", "Saturday result"),
          ("driver_form", "Driver form", "last 5 races"), ("constructor_form", "Constructor form", "team record"),
          ("standings", "Standings", "before the race"), ("context", "Context", "race details")]
SPLIT_LINES = {
    "train": "Data split: train (2003-2019). The model was fitted on this race, so this is not an independent test.",
    "validation": "Data split: validation (2020-2021). The model was not fitted on this race; it was used to choose the "
                  "decision threshold.",
    "test": "Data split: test (2022-2024). The model did not see this race in training."}
ASSOC = "Associations in the model, not causes"


def _none(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


def default_values():
    from prediction.spec import input_fields
    out = {}
    for s in input_fields():
        d = s["default"]
        out[s["name"]] = int(round(d)) if s["type"] in ("int", "binary") else float(d)
    return out


def sig_of(p):
    return (p.get("driver_id"), p.get("race_id"), p.get("grid"), p.get("quali_pos"))


def load_context(p):
    """Fill the form from the data table (chat grid / qualifying position win over the table). Runs once per new hand-off."""
    from prediction.features import lookup_features
    ss = st.session_state
    ss.pred_gen = ss.get("pred_gen", 0) + 1
    ss.pred_result = None
    ss.pred_errors = None
    found = lookup_features(p["driver_id"], p["race_id"]) if p.get("driver_id") and p.get("race_id") else None
    ctx = {"driver_id": p.get("driver_id"), "driver": p.get("driver"), "race_id": p.get("race_id"), "race": p.get("race"),
           "round": p.get("round")}
    if found:
        values = {k: _none(v) for k, v in found["values"].items()}
        src = {k: "from data" for k in values}
        for k in ("grid", "quali_pos"):
            if p.get(k) is not None:
                values[k] = int(p[k])
                src[k] = "from your question"
        ctx.update(mode="data", constructor_id=found["meta"]["constructorId"], split=found["meta"]["split"],
                   round=found["meta"]["round"], actual=found["actual"])
    else:
        values = default_values()
        src = {k: "default (training median)" for k in values}
        for k in ("grid", "quali_pos"):
            if p.get(k) is not None:
                values[k] = int(p[k])
                src[k] = "from your question"
        ctx.update(mode="defaults", constructor_id=None, split=None, actual=None)
    ss.pred_ctx = ctx
    ss.pred_values = dict(values)
    ss.pred_base = dict(values)
    ss.pred_src = src


def start_manual():
    ss = st.session_state
    ss.pred_gen = ss.get("pred_gen", 0) + 1
    ss.pred_result = None
    ss.pred_errors = None
    v = default_values()
    ss.pred_ctx = {"mode": "manual", "driver_id": None, "driver": None, "race_id": None, "race": None, "round": None,
                   "constructor_id": None, "split": None, "actual": None}
    ss.pred_values, ss.pred_base = dict(v), dict(v)
    ss.pred_src = {k: "default (training median)" for k in v}


def reset_to_data():
    ss = st.session_state
    if ss.prefill:
        load_context(ss.prefill)
        ss.pred_prefill_sig = sig_of(ss.prefill)


def field_input(s, gen, val):
    key = f"pf_{gen}_{s['name']}"
    if s["type"] == "binary":
        return st.selectbox(s["name"], [0, 1], index=int(val or 0), key=key, help=s["help"])
    if s["type"] == "int":
        return st.number_input(s["name"], value=None if val is None else int(val), step=1, format="%d", key=key,
                               help=s["help"], placeholder="unknown" if s["nullable"] else None)
    return st.number_input(s["name"], value=None if val is None else float(val), step=0.01, format="%g", key=key,
                           help=s["help"], placeholder="unknown" if s["nullable"] else None)


def clean_number(x):
    return x                                     # None (empty box) stays None: the validator decides


def render_form(gen):
    """The form. Returns (submitted, values). Nothing here predicts anything."""
    from prediction.spec import input_fields
    ss = st.session_state
    fields = input_fields()
    values = {}
    with st.form(f"pform_{gen}", border=True):
        for gkey, title, sub in GROUPS:
            group = [s for s in fields if s["group"] == gkey]
            if not group:
                continue
            st.markdown(f"**{title}** · <span class='gl-meta'>{sub}</span>", unsafe_allow_html=True)
            cols = st.columns(2)
            for i, s in enumerate(group):
                with cols[i % 2]:
                    values[s["name"]] = field_input(s, gen, ss.pred_values.get(s["name"]))
                    shown = f"{s['min_shown']:g} to {s['max_shown']:g} · {s['unit']}"
                    base, now = ss.pred_base.get(s["name"]), ss.pred_values.get(s["name"])
                    src = "edited" if base != now else ss.pred_src.get(s["name"], "")
                    st.caption(f"{shown} · {src}" + (" · empty = unknown" if s["nullable"] else ""))
            if gkey == "qualifying":
                v = ss.pred_values
                if v.get("grid") is not None and v.get("quali_pos") is not None:
                    st.caption(f"grid_minus_quali = grid - quali_pos = {v['grid'] - v['quali_pos']} (computed, not entered)")
                else:
                    st.caption("grid_minus_quali = grid - quali_pos (computed, not entered)")
        submitted = st.form_submit_button("Predict", type="primary")
    return submitted, {k: clean_number(v) for k, v in values.items()}


def not_available_facts(reason):
    from prediction import facts as pfacts
    return {"race_date": "not applicable", "race": None,
            "facts": [{"template": t, "rows": [], "scope": None, "params": {}, "available": False, "note": reason}
                      for t in pfacts.TEMPLATES]}


def get_facts(ctx, res):
    from prediction import facts as pfacts
    if ctx["mode"] != "data":
        return not_available_facts("manual input: no driver and race selected" if ctx["mode"] == "manual"
                                   else "this driver and race are not in the feature table")
    if res is None:
        return not_available_facts("the knowledge graph is not reachable")
    try:
        return pfacts.pre_race_facts(res.retriever, ctx["driver_id"], ctx["race_id"], ctx["constructor_id"])
    except pfacts.LeakageError:
        return not_available_facts("withheld: a fact failed the date check")
    except Exception:
        return not_available_facts("the knowledge graph could not be read")


def run_prediction(values, res, have_key, model_a):
    """Only called from the Predict button. validate -> explain (SHAP/LIME, includes the probability) -> facts -> words."""
    from prediction import explain as pexplain
    from prediction import explanation_prompt as pprompt
    from prediction import validate as pvalidate
    ss = st.session_state
    ss.pred_values = dict(values)                      # the form keeps what the user typed, valid or not
    ok, errors = pvalidate.validate_inputs(values)
    if not ok:
        ss.pred_errors, ss.pred_result = errors, None
        return
    ss.pred_errors = None
    ctx = ss.pred_ctx
    with st.spinner("Running the model, then SHAP and LIME on this one entry ..."):
        ex = pexplain.explain(values)
        facts = get_facts(ctx, res)
        driver = ctx["driver"] or "the driver (manual input)"
        race = ctx["race"] or "the race (manual input)"
        if have_key:
            words = pprompt.explain_in_words(ex, driver, race, facts, model_a)
        else:
            words = {"text": pprompt.plain_reading(ex, driver, race, facts), "error": None, "model": None, "cached": False,
                     "latency_ms": None, "input_tokens": None, "output_tokens": None}
        if words.get("error") and not words.get("text"):
            words["text"] = pprompt.plain_reading(ex, driver, race, facts)
    ss.pred_result = {"ex": ex, "facts": facts, "words": words, "ctx": dict(ctx), "values": dict(values),
                      "edited": values != ss.pred_base, "have_key": have_key}


def actual_text(actual):
    if not actual:
        return None
    pos = actual.get("position")
    if pos is None:
        return "Actual finish (known): " + ("on the podium" if actual["podium"] else "not on the podium")
    where = f"P{pos}" if str(pos).isdigit() else f"no classified position (status {pos})"
    return f"Actual finish (known): {where}, " + ("on the podium" if actual["podium"] else "not on the podium")


def render_result_summary(pr):
    ex, ctx = pr["ex"], pr["ctx"]
    st.markdown("<span class='gl-meta'>Chance of a podium finish</span>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-family:Titillium Web,sans-serif;font-size:3rem;font-weight:700;line-height:1.1'>"
                f"{ex['probability'] * 100:.1f}%</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='gl-answer'><b>Predicted: {'podium' if ex['is_podium'] else 'no podium'}</b></div>",
                unsafe_allow_html=True)
    st.caption(f"Threshold: {ex['threshold']:.4f} (podium if the chance is at or above {ex['threshold'] * 100:.2f}%). "
               "This is a model estimate, not a certainty.")
    if ctx["mode"] == "data":
        a = actual_text(ctx.get("actual"))
        if a:
            st.markdown(f"<div class='gl-answer'>{html.escape(a)}</div>", unsafe_allow_html=True)
            if pr["edited"]:
                st.caption("You edited some inputs. The actual finish is the real result of the original entry.")
        if ctx.get("split") in SPLIT_LINES:
            st.caption(SPLIT_LINES[ctx["split"]])
    secs = ex["seconds"]
    lime_s = "not run for this entry" if secs.get("lime") is None else f"{secs['lime']:.2f} s"
    st.caption(f"Measured on this run: SHAP {secs['shap']:.2f} s, LIME {lime_s}.")


def shap_chart(contrib):
    top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:8]
    df = pd.DataFrame(top, columns=["feature", "pp"])
    df["direction"] = ["higher" if v > 0 else "lower" for v in df["pp"]]
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("pp:Q", title="percentage points"), y=alt.Y("feature:N", sort=list(df["feature"]), title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["higher", "lower"], range=["#E10600", "#8A8A94"]),
                        legend=alt.Legend(title="associated with")),
        tooltip=["feature", "pp"]).properties(height=260)


def lime_chart(items):
    df = pd.DataFrame(items)[["condition", "weight_pp"]]
    df["direction"] = ["higher" if v > 0 else "lower" for v in df["weight_pp"]]
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("weight_pp:Q", title="percentage points"), y=alt.Y("condition:N", sort=list(df["condition"]), title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["higher", "lower"], range=["#E10600", "#8A8A94"]),
                        legend=alt.Legend(title="associated with")),
        tooltip=["condition", "weight_pp"]).properties(height=260)


def render_explanations(pr, cfg_by_id):
    ex, w = pr["ex"], pr["words"]
    left, right = st.columns(2)
    with left:
        tab_shap, tab_lime = st.tabs(["SHAP", "LIME"])
        with tab_shap:
            st.altair_chart(shap_chart(ex["shap"]["contributions_pp"]), width="stretch")
            st.caption(f"Eight largest contributions, in percentage points relative to the model's average prediction "
                       f"({ex['shap']['base_value'] * 100:.1f}%). Red = associated with a higher chance, grey = lower.")
            with st.expander("All 18 SHAP values"):
                st.dataframe(pd.DataFrame(sorted(ex["shap"]["contributions_pp"].items(), key=lambda kv: -abs(kv[1])),
                                          columns=["feature", "percentage points"]), hide_index=True)
        with tab_lime:
            if ex["lime"]:
                st.altair_chart(lime_chart(ex["lime"]), width="stretch")
                st.caption("LIME: a local approximation around this entry, in percentage points. It can disagree with SHAP.")
            else:
                flag("yellow", ex["lime_message"] or "LIME is not available for this entry.")
    with right:
        if w.get("error"):
            flag("yellow", API_ERROR)                              # only this text; the reason stays in the log
            st.markdown("<span class='gl-model'>Direct reading</span> <span class='gl-meta'>(from the numbers)</span>",
                        unsafe_allow_html=True)
        elif w.get("model"):
            meta = f"{(w.get('latency_ms') or 0) / 1000:.1f} s" + (" · cached" if w.get("cached") else "")
            st.markdown(f"<span class='gl-model'>Explanation · {html.escape(model_label(cfg_by_id, w['model']))}</span> "
                        f"<span class='gl-meta'>{meta}</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='gl-model'>Direct reading (no language model)</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='gl-answer'>{as_markdown(w['text'])}</div>", unsafe_allow_html=True)
        st.caption(ASSOC)


def prediction_view(res, bundle_ok, bundle_msg, have_key, model_a, cfg_by_id):
    ss = st.session_state
    st.subheader("Podium prediction")
    if not bundle_ok:
        flag("red", "Prediction is unavailable: the model file did not load or did not pass its check.", bundle_msg)
        st.button("Predict", disabled=True, key="predict_disabled")
        st.caption("The chat view still works.")
        return
    p = ss.prefill
    if p and ss.get("pred_prefill_sig") != sig_of(p):
        load_context(p)
        ss.pred_prefill_sig = sig_of(p)
    ctx = ss.get("pred_ctx")
    if ctx is None:
        flag("blue", "Ask a prediction question in the chat (for example: Will Norris finish on the podium at the 2024 "
                     "Abu Dhabi Grand Prix?) and press Open Prediction, or enter the values yourself.")
        st.button("Enter values manually", on_click=start_manual, key="manual_start")
        return
    if ctx["mode"] == "manual":
        st.markdown("**Manual input** · no driver or race selected")
    else:
        st.markdown(f"**{html.escape(str(ctx['driver']))}** · {html.escape(str(ctx['race']))}"
                    + (f" (round {ctx['round']})" if ctx.get("round") else ""))
        if ctx["mode"] == "defaults":
            flag("blue", "This driver and race are not in the 2003-2024 feature table, so the form holds training medians. "
                         "Please edit the values.")
        else:
            missing = (p or {}).get("missing_from_message") or []
            if missing:
                st.caption("Not given in the question, filled from the data: " + ", ".join(missing))
    b1, b2, _ = st.columns([1, 1, 3])
    if p:
        b1.button("Reset to data", on_click=reset_to_data, key="reset_data")
    b2.button("Enter manually", on_click=start_manual, key="manual_btn")
    st.caption("Nothing is predicted until you press Predict. Every value is checked first; an invalid value is refused.")

    form_col, result_col = st.columns([5, 6])
    with form_col:
        submitted, values = render_form(ss.pred_gen)
    if submitted:
        run_prediction(values, res, have_key, model_a)
    with result_col:
        if ss.get("pred_errors"):
            flag("red", "Nothing was predicted. These values were refused:")
            for e in ss.pred_errors:
                flag("red", e)
        elif ss.get("pred_result"):
            render_result_summary(ss.pred_result)
        else:
            st.caption("The result appears here after you press Predict.")
    if ss.get("pred_result") and not ss.get("pred_errors"):
        render_explanations(ss.pred_result, cfg_by_id)


# ---------------------------------------------------------------- page
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    load_env_file()
    have_key = bool(os.environ.get("GROQ_API_KEY"))
    models = get_model_list()
    cfg_by_id = {m["id"]: m for m in models}
    ids = [m["id"] for m in models]
    defaults = [p for p in PREFERRED if p in ids] + [i for i in ids if i not in PREFERRED]

    try:
        res = get_resources()
    except Exception:
        res = None
    neo_ok = neo4j_status(res)
    bundle_ok, bundle_msg = bundle_status()

    st.title("Gridlytics")
    st.caption("Formula 1 knowledge graph assistant")

    # startup checks (flag colours: red = stopped, yellow = works with less)
    c1, c2, c3 = st.columns(3)
    with c1:
        if neo_ok:
            flag("green", "Neo4j: connected")
        else:
            flag("red", "Neo4j: not reachable", "The chat is stopped until Neo4j runs.")
    with c2:
        flag("green" if bundle_ok else "red", "Model file: " + ("OK" if bundle_ok else "not loaded"), bundle_msg)
    with c3:
        if have_key:
            flag("green", "Groq key: present")
        else:
            flag("yellow", "Groq key: not found",
                 "Chat answers will show a plain reading of the rows. Add GROQ_API_KEY to the .env file.")

    # sidebar: Garage + Race info
    with st.sidebar:
        st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
        st.header("Garage")
        st.caption("Two models answer the same question side by side.")
        model_a = st.selectbox("Model A", ids, index=ids.index(defaults[0]),
                               format_func=lambda i: f"{cfg_by_id[i]['model']} ({cfg_by_id[i]['size']})", key="model_a")
        model_b = st.selectbox("Model B", ids, index=ids.index(defaults[1]),
                               format_func=lambda i: f"{cfg_by_id[i]['model']} ({cfg_by_id[i]['size']})", key="model_b")
        shots = st.radio("Prompt", ["Zero-shot", "Few-shot"], horizontal=True, key="shots")
        st.header("Race info")
        snap = {}
        if "session" in st.session_state and res is not None:
            sess = st.session_state.session
            snap = sess.cache.snapshot(res.gaz)
        labels = {"intent": "Topic", "drivers": "Driver(s)", "constructor": "Constructor", "circuit": "Circuit",
                  "grand_prix": "Grand Prix", "seasons": "Years"}
        shown = False
        for k, lab in labels.items():
            v = snap.get(k)
            if v:
                shown = True
                st.markdown(f"**{lab}:** {', '.join(v) if isinstance(v, list) else v}")
        if not shown:
            st.caption("Nothing remembered yet.")
        st.caption("Follow-up questions reuse this. Refusals and empty answers never change it.")
        st.button("Clear", on_click=clear_memory, key="clear")

    # the text box is ALWAYS there, in every state and on every view
    st.chat_input("Ask a question about Formula 1", key="chat_text", on_submit=on_chat_submit)

    if res is not None and "session" not in st.session_state:
        st.session_state.session = Session(res)

    # handle a queued message (typed, example button or option button: all the same path)
    text = st.session_state.queued
    if text:
        st.session_state.queued = None
        used = list(dict.fromkeys([model_a, model_b])) if have_key else None
        item = {"user": text, "turn": None, "models": used or [], "stopped": False}
        if not neo_ok:
            item["stopped"] = True
        else:
            try:
                with st.spinner("Querying the knowledge graph" + (" and asking the models ..." if used else " ...")):
                    item["turn"] = st.session_state.session.handle(text, models=used, few_shot=(shots == "Few-shot"))
            except Exception:
                item["turn"] = None                             # shown as a polite red flag, never a traceback
        st.session_state.history.append(item)
        st.rerun()

    if st.session_state.view == "Prediction":
        prediction_view(res, bundle_ok, bundle_msg, have_key, model_a, cfg_by_id)
        return

    if not neo_ok:
        flag("red", NEO4J_DOWN)
    hist = st.session_state.history
    if not hist:
        st.subheader("Ask about Formula 1")
        st.caption("Drivers, teams, circuits, seasons, pit stops and podium chances, 1950 to 2024. Tap a question to start.")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLES):
            cols[i % 2].button(q, key=f"ex_{i}", on_click=queue_message, args=(q,), width="stretch")
    for i, item in enumerate(hist):
        render_turn(item, i, i == len(hist) - 1, cfg_by_id)


main()
