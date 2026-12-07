"""Pre-race facts from the knowledge graph for the explanation, STRICTLY before the date of the scored race.
Uses the parameterised templates pre_driver_circuit, pre_constructor_form, pre_driver_season (nothing is concatenated into Cypher).
Each returned row carries latest_race_date; this module refuses (raises) if any row is dated on or after the race date.
If the graph has no rows for a fact, that fact is reported as not available. Nothing is ever filled in."""
from kg.retrieval import Retriever
from nlu.gazetteer import get_gazetteer

TEMPLATES = ["pre_driver_circuit", "pre_constructor_form", "pre_driver_season"]
NOT_AVAILABLE = {"pre_driver_circuit": "no earlier race of this driver at this circuit in the graph",
                 "pre_constructor_form": "no earlier results of this team in the graph for that period",
                 "pre_driver_season": "no earlier race of this driver in this season (round 1)"}


class LeakageError(RuntimeError):
    pass


def pre_race_facts(retriever, driver_id, race_id, constructor_id):
    if not isinstance(retriever, Retriever):
        raise TypeError("retriever must be a kg.retrieval.Retriever")
    race = get_gazetteer().race_row(int(race_id))
    before = str(race["date"])[:10]
    slots = {"driver_id": int(driver_id), "constructor_id": int(constructor_id), "circuit_id": int(race["circuitId"]),
             "season": int(race["year"]), "before_date": before}
    facts = []
    for tid in TEMPLATES:
        res = retriever.run_template(tid, slots, with_graph=False)
        for row in res.rows:
            latest = row.get("latest_race_date")
            if latest is not None and str(latest)[:10] >= before:
                raise LeakageError(f"{tid} returned a race dated {latest}, not before {before}")
        facts.append({"template": tid, "rows": res.rows, "scope": res.scope, "params": res.params,
                      "available": bool(res.rows), "note": None if res.rows else NOT_AVAILABLE[tid]})
    return {"race_date": before, "race": f"{int(race['year'])} {race['name']}", "facts": facts}
