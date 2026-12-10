"""Session pipeline: one conversation, from message to answer (no language model yet: answers are read out with
llm.prompts.direct_reading).

    message -> pending clarification? -> entities -> intent (hybrid) -> slot merge with the entity cache
            -> ambiguity / missing slot? ask  -> race / circuit resolution -> plan -> Cypher templates -> answer

Rules implemented here (spec sections 1.a, 1.b, 2, 5):
  * Entity cache (driver(s), constructor, circuit, Grand Prix, years, last intent). It is only written after an
    in-domain turn that completed (answer, empty result or prediction hand-off). Out-of-scope messages, rephrase
    requests and unanswered clarifications never touch it.
  * Follow-ups: an elliptical message ("And in 2020?", "What about Norris?") keeps the cached intent and the whole
    cache and replaces only the slot it names. A message that points back ("How many points did he score in 2019?",
    "When did he last win there?") fills only the referenced slots (driver / place / year) from the cache.
    Required driver or team slots may also come from the cache. A pronoun with nothing cached asks which driver.
  * Clarification turns: ambiguous name, missing slot, a Grand Prix held at several circuits, "the next race". The
    reply is resolved by number or by name; a reply that is really a new question drops the pending clarification.
  * Empty result -> "The knowledge graph has no data for that question." (the model is never asked to fill the gap).
  * Out of scope -> refusal with no retrieval trace.
  * podium_prediction -> hand-off (driver + race resolved to ids, grid / quali position if given) for the prediction view.
"""
import re
import time
from dataclasses import dataclass, field

from kg.db import Graph
from kg.retrieval import ASK, Retriever, is_laps_question, plan
from llm.prompts import direct_reading
from nlu.entities import EntityExtractor
from nlu.followup import has_topic, is_elliptical, references
from nlu.gazetteer import get_gazetteer, norm
from nlu.hybrid import IntentPipeline
from nlu.intent_embed import EmbeddingIntentClassifier
from nlu.intents import RuleIntentClassifier

from .logger import TurnLogger

REFUSAL = ("I don't have the knowledge to answer that. I can answer questions about Formula 1 World Championship data "
           "from 1950 to 2024 (drivers, teams, races, circuits, qualifying, pit stops, seasons) and estimate podium "
           "chances with the Milestone 1 model.")
REPHRASE = ("I'm not sure what you are asking. Could you rephrase it? For example: 'How many wins did Hamilton have "
            "at Silverstone?' or 'Who won the 2019 German Grand Prix?'")
NO_DATA = "The knowledge graph has no data for that question."
RELATIVE_RACE = ("I can't tell which race 'the next race' is: my data covers the seasons up to 2024. Which race do you "
                 "mean? Please give the Grand Prix and the year, e.g. 'the 2024 Las Vegas Grand Prix'.")
ERROR_GRAPH = "I could not reach the knowledge graph. Please check that Neo4j is running and try again."

RACE_LEVEL = {"race_result", "podium_prediction"}               # always about one race
RACE_IF_YEAR = {"pit_stops", "qualifying_grid"}                  # one race when a Grand Prix/circuit + one year is given
CIRCUIT_FROM_GP = {"driver_performance", "circuit_facts", "qualifying_grid"}   # intents whose filter is a circuit
REQUIRED_FROM_CACHE = {"driver_performance": "driver", "constructor_performance": "constructor",
                       "head_to_head": "driver"}
MISSING_SLOT = {"driver_id": "driver", "driver2_id": "driver2", "constructor_id": "constructor", "circuit_id": "circuit",
                "race_id": "race", "race_year": "year", "race_name": "race", "season": "year", "two_seasons": "two_years"}
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5,
            "5th": 5, "sixth": 6, "6th": 6}
PRONOUN = re.compile(r"\b(he|his|him)\b", re.I)
FILLER = {"the", "a", "an", "i", "me", "mean", "meant", "it", "its", "is", "was", "that", "this", "one", "please",
          "yes", "yeah", "ok", "okay", "of", "i'm", "im", "sorry", "my", "oh", "well", "then", "for", "to", "option"}


# ---------------------------------------------------------------------------------------------------------------
@dataclass
class EntityCache:
    intent: str = None
    drivers: list = field(default_factory=list)
    constructor: int = None
    circuit: int = None
    gp: str = None
    year_from: int = None
    year_to: int = None
    team_scope: bool = False
    last_q: str = None

    def snapshot(self, g):
        """What the interface shows ("which driver / team / season is a follow-up using?")."""
        out = {"intent": self.intent}
        if self.drivers:
            out["drivers"] = [g.driver_name[d] for d in self.drivers]
        if self.constructor:
            out["constructor"] = g.constructor_name[self.constructor]
        if self.circuit:
            out["circuit"] = g.circuit_name[self.circuit]
        if self.gp:
            out["grand_prix"] = self.gp
        if self.year_from or self.year_to:
            out["seasons"] = (str(self.year_from) if self.year_from == self.year_to
                              else f"{self.year_from or '…'}–{self.year_to or '…'}")
        return out


@dataclass
class State:
    """One question being worked out (kept across clarification turns)."""
    intent: str
    message: str
    q: str                                   # text used to choose between a question type's templates
    source: str
    elliptical: bool = False
    drivers: list = field(default_factory=list)
    constructor: int = None
    circuit: int = None                      # a circuit the user named (or chose)
    gp: str = None
    year_from: int = None
    year_to: int = None
    team_scope: bool = False
    grid: int = None
    quali_pos: int = None
    race_id: int = None
    relative_race: bool = False
    ambiguous: list = field(default_factory=list)      # [(kind, mention, [candidate ids])]
    driver_pick: list = None                           # cached drivers when a pronoun is not enough
    circuit_from_gp: int = None
    race_missing: str = None


@dataclass
class Turn:
    message: str
    kind: str                                # answer | empty | clarify | refusal | rephrase | prediction | error
    answer: str
    intent: str = None
    source: str = None
    entities: dict = None
    slots: dict = None
    results: list = field(default_factory=list)        # RetrievalResult objects (template, cypher, params, rows, subgraph)
    options: list = None
    prefill: dict = None
    cache: dict = None
    latency_ms: dict = None
    model: str = None                        # "direct_reading" for answers read out without a language model
    prompt: str = None
    tokens: dict = None
    llm: dict = field(default_factory=dict)  # model id -> llm.answer.LLMAnswer (filled when models are given)

    @property
    def has_trace(self):
        """Out-of-scope refusals and clarifications show no retrieval trace."""
        return self.kind in ("answer", "empty") and bool(self.results)


class Resources:
    """Heavy objects built once (embedding model, gazetteer, Neo4j connection) and shared by sessions."""

    def __init__(self, graph=None, mode="hybrid"):
        self.gaz = get_gazetteer()
        self.ext = EntityExtractor(self.gaz)
        self.rule = RuleIntentClassifier()
        self.emb = EmbeddingIntentClassifier(self.ext)
        self.pipe = IntentPipeline(self.rule, self.emb, mode)
        self.graph = graph or Graph()
        self.retriever = Retriever(self.graph)

    def close(self):
        self.graph.close()


# ---------------------------------------------------------------------------------------------------------------
class Session:
    def __init__(self, resources, logger=None):
        self.res = resources
        self.g = resources.gaz
        self.cache = EntityCache()
        self.pending = None
        self.logger = logger if logger is not None else TurnLogger()
        self.turn_no = 0

    # ---------- public ----------
    def handle(self, message, models=None, few_shot=False, version="v1"):
        """models: optional list of model ids from llm_models.json. With none, answers are read out directly
        (model "direct_reading"). With models, each one answers from the retrieved rows only; turns without rows
        (empty, refusal, clarification, rephrase, prediction) never call a model."""
        t0 = time.time()
        turn = self._handle(message)
        turn.cache = self.cache.snapshot(self.g)
        if models and turn.has_trace:
            from llm.answer import answer as llm_answer       # imported here: the session also works without the LLM layer
            for mid in models:
                a = llm_answer(turn, mid, few_shot=few_shot, version=version)
                if a is not None:
                    turn.llm[mid] = a
            if turn.llm:
                first = next(iter(turn.llm.values()))
                turn.answer, turn.model, turn.prompt = first.text, first.model, first.prompt
                turn.tokens = {m: {"input": a.input_tokens, "output": a.output_tokens} for m, a in turn.llm.items()}
        per_template = {r.template_id: round(r.ms, 1) for r in turn.results}
        turn.latency_ms = {"total": round((time.time() - t0) * 1000, 1), "retrieval": per_template,
                           "llm": {m: a.latency_ms for m, a in turn.llm.items()}}
        self.turn_no += 1
        if self.logger:
            self.logger.log(self.turn_no, turn)
        return turn

    # ---------- main flow ----------
    def _handle(self, message):
        if self.pending:
            turn = self._resolve_pending(message)
            if turn is not None:
                return turn
        ents = self.res.ext.extract(message)
        label, source = self.res.pipe.predict(message, ents, self.cache.intent)
        if source == "follow_up":
            refs = references(message)
            has_content = (ents.any_entity() or ents.year_from or ents.grid or ents.quali_pos or refs
                           or has_topic(message))
            if not has_content:                              # 'ok', 'q', 'thanks': nothing to continue
                return Turn(message, "rephrase", REPHRASE, source="abstain")
            if not is_elliptical(message) and not refs:      # entity + topic word of its own: a new question
                label, source = self.res.pipe.predict(message, ents, None)
        if label == "out_of_scope":
            return Turn(message, "refusal", REFUSAL, intent="out_of_scope", source=source)
        if label is None:
            if "driver" in references(message) and not ents.drivers and not ents.ambiguous_driver and not self.cache.drivers:
                # 'How many points did he score in 2019?' with nothing cached: never guess who 'he' is
                self.pending = {"type": "pronoun", "original": message, "text": ASK["driver_id"], "tries": 0}
                return Turn(message, "clarify", ASK["driver_id"], source=source, entities={})
            return Turn(message, "rephrase", REPHRASE, source=source)
        st = self._new_state(message, label, source, ents)
        return self._advance(st)

    # ---------- state building ----------
    def _new_state(self, message, intent, source, ents):
        c = self.cache
        elliptical = source == "follow_up" and is_elliptical(message)
        st = State(intent=intent, message=message, q=(c.last_q if elliptical and c.last_q else message),
                   source=source, elliptical=elliptical)
        if elliptical:                                       # keep the whole cache, replace only what is named
            st.drivers, st.constructor, st.circuit, st.gp = list(c.drivers), c.constructor, c.circuit, c.gp
            st.year_from, st.year_to, st.team_scope = c.year_from, c.year_to, c.team_scope
        self._apply_entities(st, ents)
        if not elliptical:
            self._fill_from_cache(st, message)
        return st

    def _apply_entities(self, st, e):
        """Replace the slots a message names; leave the others as they are."""
        if e.drivers:
            if st.elliptical and st.intent == "head_to_head" and len(e.drivers) == 1 and len(st.drivers) >= 2:
                st.drivers = [st.drivers[0], e.drivers[0]]   # 'What about Sainz?' in a comparison: the other driver
            else:
                st.drivers = list(e.drivers)
        if e.ambiguous_driver and not e.drivers:
            st.drivers = st.drivers[:1] if st.elliptical and st.intent == "head_to_head" and len(st.drivers) >= 2 else []
        if e.ambiguous_driver:
            st.ambiguous.append(("driver", e.ambiguous_driver["mention"], list(e.ambiguous_driver["candidates"])))
        if e.constructor:
            st.constructor = e.constructor
        if e.ambiguous_constructor:
            st.ambiguous.append(("constructor", e.ambiguous_constructor["mention"], list(e.ambiguous_constructor["candidates"])))
        if e.circuit or e.gp:
            st.circuit, st.gp = e.circuit, e.gp               # a new place replaces the old one
            st.race_id = None
        if e.ambiguous_circuit:
            st.ambiguous.append(("circuit", e.ambiguous_circuit["mention"], list(e.ambiguous_circuit["candidates"])))
        if e.year_from or e.year_to:
            st.year_from, st.year_to = e.year_from, e.year_to
            st.race_id = None
        if e.team_scope:
            st.team_scope = True
        if e.grid:
            st.grid = e.grid
        if e.quali_pos:
            st.quali_pos = e.quali_pos
        if e.relative_race:
            st.relative_race = True

    def _fill_from_cache(self, st, message):
        """New question: only what the message points back to, plus a required driver / team."""
        c, refs = self.cache, references(message)
        if "driver" in refs and not st.drivers and not st.ambiguous:
            if len(c.drivers) == 1:
                st.drivers = [c.drivers[0]]
            elif len(c.drivers) > 1:
                st.driver_pick = list(c.drivers)
        if "place" in refs and not st.gp and not st.circuit:
            st.gp, st.circuit = c.gp, c.circuit
        if "year" in refs and st.year_from is None:
            st.year_from, st.year_to = c.year_from, c.year_to
        need = REQUIRED_FROM_CACHE.get(st.intent)
        if need == "driver" and not st.drivers and not st.ambiguous and not st.driver_pick and c.drivers:
            st.drivers = [c.drivers[0]]
        if need == "constructor" and not st.constructor and c.constructor:
            st.constructor = c.constructor

    # ---------- the work of one question ----------
    def _advance(self, st):
        g = self.g
        single_year = st.year_from is not None and st.year_from == st.year_to
        has_race_ref = bool((st.gp or st.circuit) and single_year)
        race_level = (st.intent in RACE_LEVEL or (st.intent in RACE_IF_YEAR and has_race_ref)
                      or (st.intent == "circuit_facts" and has_race_ref and is_laps_question(st.q)))   # laps of one race

        if st.relative_race and st.intent in RACE_LEVEL | RACE_IF_YEAR and not has_race_ref:
            return self._ask_slot(st, "race", RELATIVE_RACE)
        if st.driver_pick:                                   # 'he' but two drivers are cached
            opts = [{"label": g.driver_name[d], "value": d} for d in st.driver_pick]
            return self._ask_choice(st, "driver_pick", "Which driver do you mean?", opts)
        if st.ambiguous:
            kind, mention, cands = st.ambiguous[0]
            return self._ask_choice(st, kind, f"'{mention}' could be more than one. Did you mean " + self._or_list(kind, cands) + "?",
                                    self._options(kind, cands))

        if race_level and st.race_id is None:
            turn = self._resolve_race(st, single_year, has_race_ref)
            if turn is not None:
                return turn
        elif not race_level and st.intent in CIRCUIT_FROM_GP and st.gp and not st.circuit:
            cands = g.gp_circuits(st.gp, st.year_from, st.year_to)
            if len(cands) == 1:
                st.circuit_from_gp = cands[0]
            elif len(cands) > 1:
                opts = [{"label": g.circuit_name[c], "value": c} for c in cands]
                return self._ask_choice(st, "gp_circuit", f"The {st.gp} was held at several circuits. Which circuit do you mean? "
                                        + ", ".join(o["label"] for o in opts) + ".", opts)
            else:
                return self._no_data(st, f"The data has no {st.gp} in that period.")

        slots = self._slots(st)
        if st.intent == "podium_prediction":
            return self._prediction(st, slots)

        p = plan(st.intent, slots, st.q)
        if p.missing:
            return self._ask_slot(st, MISSING_SLOT.get(p.missing, "race"), ASK[p.missing], slots=slots)
        return self._execute(st, p, slots)

    def _slots(self, st):
        return {"driver_id": st.drivers[0] if st.drivers else None,
                "driver2_id": st.drivers[1] if len(st.drivers) > 1 else None,
                "constructor_id": st.constructor, "circuit_id": st.circuit or st.circuit_from_gp,
                "race_id": st.race_id, "year_from": st.year_from, "year_to": st.year_to,
                "team_scope": st.team_scope, "_race_missing": st.race_missing}

    def _resolve_race(self, st, single_year, has_race_ref):
        """Grand Prix (or circuit) + one year -> raceId. Returns a Turn when it must ask or cannot resolve."""
        g = self.g
        if has_race_ref:
            races = (g.races_by_gp_year(st.gp, st.year_from) if st.gp
                     else g.races_by_circuit_year(st.circuit, st.year_from))
            if len(races) == 1:
                st.race_id = int(races.iloc[0]["raceId"])
                return None
            if len(races) == 0:
                what = st.gp or g.circuit_name[st.circuit]
                return self._no_data(st, f"The knowledge graph has no {what} in {st.year_from}.")
            opts = [{"label": f"{g.race_label(int(r.raceId))} (round {int(r.round)})", "value": int(r.raceId)}
                    for r in races.itertuples()]
            return self._ask_choice(st, "race", "There were several races there that year. Which one do you mean? "
                                    + ", ".join(o["label"] for o in opts) + ".", opts)
        if st.gp or st.circuit:
            st.race_missing = "race_year"
        elif single_year:
            st.race_missing = "race_name"
        else:
            st.race_missing = "race_id"
        return None

    def _prediction(self, st, slots):
        if not st.drivers:
            return self._ask_slot(st, "driver", ASK["driver_id"], slots=slots)
        if st.race_id is None:
            key = st.race_missing or "race_id"
            return self._ask_slot(st, MISSING_SLOT[key], ASK[key], slots=slots)
        g = self.g
        row = g.race_row(st.race_id)
        prefill = {"driver_id": st.drivers[0], "driver": g.driver_name[st.drivers[0]], "race_id": st.race_id,
                   "race": g.race_label(st.race_id), "season": int(row["year"]), "round": int(row["round"]),
                   "circuit_id": int(row["circuitId"]), "grid": st.grid, "quali_pos": st.quali_pos}
        prefill["missing_from_message"] = [k for k in ("grid", "quali_pos") if prefill[k] is None]
        self._remember(st)
        answer = (f"Opening the prediction view for {prefill['driver']} at the {prefill['race']}. "
                  + ("Grid and qualifying position were not given, so they are filled with defaults you can edit."
                     if prefill["missing_from_message"] == ["grid", "quali_pos"] else
                     "Please check the pre-filled values, edit them if needed, then press Predict."))
        return Turn(st.message, "prediction", answer, intent=st.intent, source=st.source,
                    entities=self._describe(st), slots=slots, prefill=prefill)

    def _execute(self, st, p, slots):
        try:
            results = self.res.retriever.execute(p, slots)
        except Exception as err:                       # Neo4j stopped, timeout ...: never crash the chat
            return Turn(st.message, "error", f"{ERROR_GRAPH} ({type(err).__name__})", intent=st.intent,
                        source=st.source, entities=self._describe(st), slots=slots)
        if all(not r.rows for r in results):
            # an empty result leaves the cache as it was: entities that led nowhere must not become sticky
            detail = self._describe_text(st)
            return Turn(st.message, "empty", NO_DATA + (f" (Looked for: {detail}.)" if detail else ""), intent=st.intent,
                        source=st.source, entities=self._describe(st), slots=slots, results=results)
        self._remember(st)
        return Turn(st.message, "answer", direct_reading(results), intent=st.intent, source=st.source,
                    entities=self._describe(st), slots=slots, results=results, model="direct_reading")

    def _no_data(self, st, text):
        return Turn(st.message, "empty", text, intent=st.intent, source=st.source, entities=self._describe(st),
                    slots=self._slots(st))

    def _remember(self, st):
        self.cache = EntityCache(intent=st.intent, drivers=list(st.drivers), constructor=st.constructor,
                                 circuit=st.circuit, gp=st.gp, year_from=st.year_from, year_to=st.year_to,
                                 team_scope=st.team_scope, last_q=st.q)

    # ---------- asking ----------
    def _ask_slot(self, st, slot, text, slots=None):
        self.pending = {"type": "slot", "slot": slot, "state": st, "text": text, "tries": 0}
        return Turn(st.message, "clarify", text, intent=st.intent, source=st.source,
                    entities=self._describe(st), slots=slots)

    def _ask_choice(self, st, slot, text, options):
        self.pending = {"type": "choice", "slot": slot, "state": st, "text": text, "options": options, "tries": 0}
        numbered = "\n".join(f"{i}. {o['label']}" for i, o in enumerate(options, 1))
        return Turn(st.message, "clarify", f"{text}\n{numbered}\nReply with the number or the name.", intent=st.intent,
                    source=st.source, entities=self._describe(st), options=[o["label"] for o in options])

    def _options(self, kind, cands):
        g = self.g
        out = []
        for c in cands:
            if kind == "driver":
                yrs = g.driver_years.get(c, set())
                label = f"{g.driver_name[c]} ({min(yrs)}–{max(yrs)})" if yrs else g.driver_name[c]
            elif kind == "constructor":
                yrs = g.constructor_years.get(c, set())
                label = f"{g.constructor_name[c]} ({min(yrs)}–{max(yrs)})" if yrs else g.constructor_name[c]
            else:
                label = g.circuit_name[c]
            out.append({"label": label, "value": c})
        return out

    def _or_list(self, kind, cands):
        labels = [o["label"] for o in self._options(kind, cands)]
        return ", ".join(labels[:-1]) + f" or {labels[-1]}" if len(labels) > 1 else labels[0]

    # ---------- resolving a reply to a clarification ----------
    def _resolve_pending(self, message):
        pend = self.pending
        if pend["type"] == "pronoun":
            e = self.res.ext.extract(message)
            if e.drivers or e.ambiguous_driver:
                self.pending = None
                merged = PRONOUN.sub(message.strip().rstrip("?.!"), pend["original"], count=1)
                return self._handle(merged)
            if self._looks_like_new_question(message):
                self.pending = None
                return None
            pend["tries"] += 1
            if pend["tries"] >= 2:
                self.pending = None
                return Turn(message, "rephrase", REPHRASE, source="pending")
            return Turn(message, "clarify", "I did not catch that. " + pend["text"], source="pending")
        st = pend["state"]
        if pend["type"] == "choice":
            pick = self._pick_option(message, pend["options"])
            if pick is not None:
                self.pending = None
                self._apply_choice(st, pend["slot"], pick["value"])
                return self._advance(st)
        else:
            e = self.res.ext.extract(message)
            if self._fill_slot(st, pend["slot"], e):
                self.pending = None
                return self._advance(st)
        if self._looks_like_new_question(message):
            self.pending = None
            return None                                    # handled as a fresh message
        pend["tries"] += 1
        if pend["tries"] >= 2:
            self.pending = None
            return Turn(message, "rephrase", REPHRASE, source="pending")
        extra = ""
        if pend["type"] == "choice":
            extra = "\n" + "\n".join(f"{i}. {o['label']}" for i, o in enumerate(pend["options"], 1))
        return Turn(message, "clarify", "I did not catch that. " + pend["text"] + extra, intent=st.intent,
                    source="pending", options=[o["label"] for o in pend.get("options", [])] or None)

    @staticmethod
    def _looks_like_new_question(message):
        return len(message.split()) >= 4

    def _pick_option(self, message, options):
        t = norm(message)
        m = re.search(r"\b(\d{1,2})\b", t)
        if m and 1 <= int(m.group(1)) <= len(options) and not re.search(r"\b(19|20)\d\d\b", t):
            return options[int(m.group(1)) - 1]
        for w in t.split():
            if w in ORDINALS and ORDINALS[w] <= len(options):
                return options[ORDINALS[w] - 1]
        words = [w for w in t.split() if w not in FILLER]
        if not words:
            return None
        hits = [o for o in options if all(w in norm(o["label"]).split() or w in norm(o["label"]) for w in words)]
        if len(hits) == 1:
            return hits[0]
        e = self.res.ext.extract(message)                  # 'Lewis', 'Ferrari' ... resolved to ids by the extractor
        ids = set(e.drivers) | ({e.constructor} if e.constructor else set()) | ({e.circuit} if e.circuit else set())
        hits = [o for o in options if o["value"] in ids]
        return hits[0] if len(hits) == 1 else None

    def _apply_choice(self, st, slot, value):
        if slot == "driver":
            st.drivers.append(value)
            st.ambiguous.pop(0)
        elif slot == "constructor":
            st.constructor = value
            st.ambiguous.pop(0)
        elif slot == "circuit":
            st.circuit, st.gp = value, None
            st.ambiguous.pop(0)
        elif slot == "gp_circuit":
            st.circuit = value                             # the user chose the circuit; the Grand Prix name is kept
        elif slot == "race":
            st.race_id = value
        elif slot == "driver_pick":
            st.drivers, st.driver_pick = [value], None

    def _fill_slot(self, st, slot, e):
        """Use the entities of the reply for the slot that was asked about. True if the reply answered it."""
        if slot in ("driver", "driver2"):
            if e.drivers:
                st.drivers = (e.drivers[:1] + st.drivers) if slot == "driver" else (st.drivers[:1] + e.drivers[:1])
                return True
            if e.ambiguous_driver:
                self._apply_entities(st, e)
                return True
        elif slot == "constructor":
            if e.constructor or e.ambiguous_constructor:
                self._apply_entities(st, e)
                return True
        elif slot == "circuit":
            if e.circuit or e.gp or e.ambiguous_circuit:
                self._apply_entities(st, e)
                return True
        elif slot == "race":
            if e.gp or e.circuit or e.year_from or e.ambiguous_circuit:
                st.relative_race = False
                self._apply_entities(st, e)
                st.relative_race = False if (e.gp or e.circuit) else st.relative_race
                return True
        elif slot == "year":
            if e.year_from:
                self._apply_entities(st, e)
                return True
        elif slot == "two_years":
            if e.year_from and e.year_to and e.year_from != e.year_to:
                self._apply_entities(st, e)
                return True
        return False

    # ---------- descriptions ----------
    def _describe(self, st):
        g = self.g
        out = {}
        if st.drivers:
            out["drivers"] = [g.driver_name[d] for d in st.drivers]
        if st.constructor:
            out["constructor"] = g.constructor_name[st.constructor]
        circuit = st.circuit or st.circuit_from_gp
        if circuit:
            out["circuit"] = g.circuit_name[circuit]
        if st.gp:
            out["grand_prix"] = st.gp
        if st.year_from or st.year_to:
            out["seasons"] = (str(st.year_from) if st.year_from == st.year_to
                              else f"{st.year_from or '…'}–{st.year_to or '…'}")
        if st.grid:
            out["grid"] = st.grid
        if st.quali_pos:
            out["qualifying"] = st.quali_pos
        return out

    def _describe_text(self, st):
        d = self._describe(st)
        parts = [", ".join(d["drivers"])] if "drivers" in d else []
        for k in ("constructor", "circuit", "grand_prix", "seasons"):
            if k in d:
                parts.append(str(d[k]))
        return ", ".join(parts)
