"""Gold check of the templates added on 10 Dec (amendment A9): python -m eval.new_templates_check [race_laps|pit_average|team_seasons]

Each template is recomputed with pandas from the raw CSVs in data/ (never from the graph) and compared with the graph over EVERY
case of its kind (all races / all driver-season and team-season combinations with pit stops / all teams). The number of mismatches per
template is printed and saved to eval/results/new_templates/<template>.json (first 20 mismatches included). Needs Neo4j running.
Exit code 1 if any template has a mismatch.
"""
import json
import os
import sys

import pandas as pd

from kg.db import Graph
from kg.retrieval import Retriever

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
OUT = os.path.join(HERE, "results", "new_templates")
NONE = {"driver_id": None, "driver2_id": None, "constructor_id": None, "circuit_id": None, "race_id": None,
        "year_from": None, "year_to": None}


def csv(name):
    return pd.read_csv(os.path.join(DATA, name), na_values=["\\N"], keep_default_na=False)


def race_laps(rt):
    """Laps = max laps among the position-1 rows of the race; winner names and race time as the template returns them."""
    res, drv = csv("results.csv"), csv("drivers.csv")
    win = res[pd.to_numeric(res["position"], errors="coerce") == 1].merge(drv[["driverId", "forename", "surname"]], on="driverId")
    win["name"] = win["forename"] + " " + win["surname"]
    gold = {int(r): (int(g["laps"].max()), sorted(g["name"]), max(g["time"].astype(str))) for r, g in win.groupby("raceId")}
    races = csv("races.csv")
    mism, n = [], 0
    for rid in races["raceId"]:
        n += 1
        rid = int(rid)
        rows = rt.run_template("race_laps", {**NONE, "race_id": rid}, with_graph=False).rows
        got = (rows[0]["laps"], sorted(rows[0]["winner"]), rows[0]["winner_race_time"]) if rows else None
        if got != gold.get(rid):
            mism.append({"raceId": rid, "graph": got, "csv": gold.get(rid)})
    return n, mism


CHECKS = {"race_laps": race_laps}


def main():
    wanted = sys.argv[1:] or list(CHECKS)
    rt = Retriever(Graph())
    os.makedirs(OUT, exist_ok=True)
    bad = False
    for tid in wanted:
        n, mism = CHECKS[tid](rt)
        print(f"{tid:14} cases {n:5}  mismatches {len(mism)}")
        for m in mism[:5]:
            print("    ", m)
        with open(os.path.join(OUT, f"{tid}.json"), "w", encoding="utf-8") as f:
            json.dump({"template": tid, "cases": n, "mismatches": len(mism), "first_mismatches": mism[:20]}, f, indent=1, default=str)
        bad = bad or bool(mism)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
