"""Graph retrieval layer: choose the template(s) for an intent, run them with the extracted entities as parameters,
and return named rows plus, for graphical results, the subgraph (nodes and edges)."""
import datetime
import re
from dataclasses import dataclass, field

from .templates import TEMPLATES, all_params

# Which slot each intent needs, and the question asked when it is missing.
ASK = {
    "driver_id": "Which driver do you mean?",
    "driver2_id": "Which second driver should I compare with?",
    "constructor_id": "Which team (constructor) do you mean?",
    "circuit_id": "Which circuit do you mean?",
    "race_id": "Which race? Please give the Grand Prix (or circuit) and the year, e.g. 'the 2021 Italian Grand Prix'.",
    "race_year": "Which year's race do you mean?",
    "race_name": "Which Grand Prix or circuit do you mean?",
    "season": "Which season (one year) do you mean?",
    "two_seasons": "Which two seasons should I compare, e.g. 'between 2020 and 2021'?",
}


# Question wording that changes which template answers (general word families, not question copies).
WIN_WORD = re.compile(r"\b(win|wins|won|winning|victory|victories)\b")
WHEN_WORD = re.compile(r"\b(when|what year|which years?|which seasons?|in which (year|season)s?|first|last|latest|"
                       r"most recent|recently|years?)\b")
FASTEST_LAP = re.compile(r"\b(fastest|quickest|best) lap\b")
AVG_WORD = re.compile(r"\b(average|avg|mean|typical|typically|on average)\b")
STOP_TIME_WORD = re.compile(r"\b(time|times|duration|durations|long|seconds|quick|quickly|slow|slowly|lasted?|take|took)\b")
STOP_COUNT_WORD = re.compile(r"\b(how many|number of|count|per race|per grand prix|per gp|each race|stops? per)\b")
# team chronology (same wording family as nlu.intents.CHRONO, kept here so kg does not import nlu)
TEAM_CHRONO = re.compile(r"\b(debut\w*|(first|last|final|earliest|latest) (season|year|appearance|entry|time)|"
                         r"(first|last) (enter|entered|appear|appeared|compete|competed|race|raced)|"
                         r"(enter|entered|join|joined|leave|left|withdraw|withdrew|quit|return|returned|exit|exited|stop|stopped|"
                         r"start|started|begin|began) (competing|racing|f1|formula one|formula 1|the (grid|sport|championship))|"
                         r"(return|returned|returning) (to|as)|appearance on the grid)\b")
TEAM_PEOPLE = re.compile(r"\b(who|drivers?|line ?up|pairing|partnered)\b")
LAPS_WORD = re.compile(r"\blaps?\b")
LAPS_NOT_LENGTH = re.compile(r"\b(led|lead|leading|fastest|quickest|best|behind|safety|completed by|per driver)\b")


def is_pit_time_question(question):
    """'average pit stop time / duration / how long ...' (not 'average number of stops' or 'stops per race')."""
    q = question.lower()
    return bool(AVG_WORD.search(q) and STOP_TIME_WORD.search(q)) and not STOP_COUNT_WORD.search(q)


def is_laps_question(question):
    """'How many laps was ...?': the length of a race in laps. Not laps led, laps behind a safety car or fastest laps."""
    q = question.lower()
    return bool(LAPS_WORD.search(q)) and not LAPS_NOT_LENGTH.search(q)


@dataclass
class Plan:
    templates: list = field(default_factory=list)   # template ids, run in order
    fallbacks: dict = field(default_factory=dict)   # template id -> template id to run if the first is empty
    missing: str = None                             # slot key in ASK


def plan(intent, slots, question=""):
    q = question.lower()
    has = lambda k: slots.get(k) is not None
    single_season = has("year_from") and slots.get("year_from") == slots.get("year_to")
    if intent == "driver_performance":
        if not has("driver_id"):
            return Plan(missing="driver_id")
        if WIN_WORD.search(q) and WHEN_WORD.search(q):
            return Plan(["driver_wins"])           # "when did he last win at Spa?", "in which years did he win?"
        return Plan(["driver_stats"])
    if intent == "constructor_performance":
        return Plan(["constructor_stats"]) if has("constructor_id") else Plan(missing="constructor_id")
    if intent == "head_to_head":
        if not has("driver_id"):
            return Plan(missing="driver_id")
        if not has("driver2_id"):
            return Plan(missing="driver2_id")
        return Plan(["h2h_teammates"], fallbacks={"h2h_teammates": "h2h_any"})
    if intent == "race_result":
        if not has("race_id"):
            return Plan(missing=slots.get("_race_missing") or "race_id")
        if FASTEST_LAP.search(q):
            return Plan(["race_fastest_lap", "race_result"])   # the fastest-lap holder may be outside the top 10
        return Plan(["race_result"])
    if intent == "circuit_facts":
        if has("race_id") and is_laps_question(q):
            return Plan(["race_laps"])             # "how many laps was the 2023 Monaco Grand Prix?"
        return Plan(["circuit_info", "circuit_winners"]) if has("circuit_id") else Plan(missing="circuit_id")
    if intent == "qualifying_grid":
        if has("race_id"):
            gain = re.search(r"gain|made up|make up|places|positions gained|lost", q)
            return Plan(["grid_gains", "quali_race"] if gain else ["quali_race", "grid_gains"])
        if has("driver_id"):
            return Plan(["quali_driver"])
        if has("year_from"):
            return Plan(["quali_season_poles"])
        return Plan(missing="race_id")
    if intent == "pit_stops":
        if has("race_id"):
            return Plan(["pit_race"])
        if (has("driver_id") or has("constructor_id")) and is_pit_time_question(q):
            return Plan(["pit_average"])           # "average pit stop time of Russell / of Mercedes in 2023"
        if has("driver_id"):
            return Plan(["pit_driver"])
        return Plan(missing=slots.get("_race_missing") or "race_id")
    if intent == "season_standings":
        if not single_season:
            return Plan(missing="season")
        main = "season_constructors" if slots.get("team_scope") else "season_drivers"
        return Plan([main, "season_summary"])
    if intent == "team_history":
        if has("driver_id"):
            return Plan(["driver_teams"])
        if has("constructor_id"):
            if TEAM_CHRONO.search(q) and not TEAM_PEOPLE.search(q):
                return Plan(["team_seasons"])      # "when did Haas enter Formula 1?", "Toyota's last season"
            return Plan(["team_lineup"])
        if has("year_from") and has("year_to") and slots["year_from"] != slots["year_to"]:
            return Plan(["team_changes"])
        return Plan(missing="two_seasons")
    raise ValueError(f"no retrieval plan for intent {intent}")


def _plain(v):
    """Neo4j values -> plain Python for display, JSON logs and the prompt."""
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "iso_format"):
        return v.iso_format()
    if isinstance(v, (datetime.date, datetime.datetime)):
        return v.isoformat()
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e12:
        return v
    return v


def node_caption(labels, props):
    label = labels[0] if labels else "Node"
    if label == "Driver":
        return f"{props.get('forename', '')} {props.get('surname', '')}".strip()
    if label == "Constructor":
        return props.get("constructor_name", "?")
    if label == "Circuit":
        return props.get("circuit_name", "?")
    if label == "Race":
        return f"{props.get('year', '')} {props.get('name', '')}".strip()
    if label == "Season":
        return str(props.get("year"))
    if label == "Result":
        return f"Result P{props.get('positionText', '?')}"
    if label == "Qualifying":
        return f"Quali P{props.get('position', '?')}"
    if label == "PitStop":
        ms = props.get("milliseconds")
        return f"Stop {props.get('stop', '?')}" + (f" ({ms / 1000:.3f}s)" if ms else "")
    if label == "Status":
        return props.get("status", "?")
    return label


def paths_to_subgraph(records):
    nodes, edges = {}, {}
    for rec in records:
        for path in rec["paths"] or []:
            if path is None:
                continue
            for n in path.nodes:
                props = {k: _plain(v) for k, v in dict(n).items()}
                nodes[n.element_id] = {"id": n.element_id, "label": list(n.labels)[0] if n.labels else "",
                                       "caption": node_caption(list(n.labels), props), "properties": props}
            for r in path.relationships:
                edges[r.element_id] = {"id": r.element_id, "type": r.type,
                                       "source": r.start_node.element_id, "target": r.end_node.element_id}
    edges = list(edges.values())
    for e in edges:
        s, t = nodes.get(e["source"]), nodes.get(e["target"])
        e["statement"] = f"({s['label']} '{s['caption']}')-[:{e['type']}]->({t['label']} '{t['caption']}')" if s and t else ""
    return {"nodes": list(nodes.values()), "edges": edges}


@dataclass
class RetrievalResult:
    template_id: str
    description: str
    cypher: str
    params: dict
    rows: list
    scope: str
    ms: float
    subgraph: dict = None
    note: str = ""


class Retriever:
    def __init__(self, graph):
        self.graph = graph

    def run_template(self, tid, slots, with_graph=True):
        t = TEMPLATES[tid]
        params = {k: slots.get(k) for k in set(t.required + t.optional)}
        missing = [k for k in t.required if params.get(k) is None]
        if missing:
            raise ValueError(f"template {tid} is missing {missing}")
        records, ms = self.graph.run(t.cypher, params)
        rows = [{k: _plain(v) for k, v in r.items()} for r in records]
        sub = None
        if with_graph and t.graph_cypher and rows:
            try:
                g_records, _ = self.graph.run(t.graph_cypher, params)
                sub = paths_to_subgraph(g_records)
            except Exception as err:               # the drawing is optional: never fail the answer because of it
                sub = {"nodes": [], "edges": [], "error": str(err)}
        return RetrievalResult(tid, t.description, t.cypher, params, rows, t.scope, ms, sub)

    def execute(self, p, slots):
        out = []
        for tid in p.templates:
            res = self.run_template(tid, slots)
            if not res.rows and tid in p.fallbacks:
                fb = self.run_template(p.fallbacks[tid], slots)
                fb.note = f"Template '{tid}' returned no rows (the drivers were never teammates in that period); " \
                          f"used '{fb.template_id}' instead."
                res = fb
            out.append(res)
        return out
