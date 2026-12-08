"""Gridlytics: Formula 1 knowledge graph assistant (Streamlit). Step 6a: chat view.

Run from the MS3 folder:   streamlit run app.py

The page only shows what the session pipeline (session/pipeline.py) returns: it adds no entity, intent, Cypher or prompt logic.
The "How I got this" trace and the subgraph drawing are read from the stored Turn (rows and paths returned when the
question was answered); nothing is queried again when the page is drawn.
"""
import html
import json
import os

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
        st.subheader("Podium prediction")
        p = st.session_state.prefill
        if not p:
            flag("blue", "Ask a prediction question in the chat (for example: Will Norris finish on the podium at the "
                         "2024 Abu Dhabi Grand Prix?) and press Open Prediction.")
        else:
            st.markdown(f"**Driver:** {p.get('driver')}  \n**Race:** {p.get('race')}  \n**Year:** {p.get('season')}  \n"
                        f"**Round:** {p.get('round')}")
            missing = p.get("missing_from_message") or []
            if missing:
                st.caption("Not given in the question (will be filled from the data in the form): " + ", ".join(missing))
        flag("blue", "The prediction form comes in step 6b. Nothing has been predicted.")
        return

    if not neo_ok:
        flag("red", NEO4J_DOWN)
    hist = st.session_state.history
    if not hist:
        st.subheader("Ask about Formula 1")
        st.caption("Drivers, teams, circuits, seasons, pit stops and podium chances, 1950 to 2024. Tap a question to start.")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLES):
            cols[i % 2].button(q, key=f"ex_{i}", on_click=queue_message, args=(q,), use_container_width=True)
    for i, item in enumerate(hist):
        render_turn(item, i, i == len(hist) - 1, cfg_by_id)


main()
