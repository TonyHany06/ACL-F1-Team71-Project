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


LONG_MS = 120000          # stops this long or longer (red flags) are left out of the average and counted


def pit_average(rt):
    """Same rule as the template: average of the stops under 120000 ms, the long ones counted, median over all stops, 2011 on."""
    ps, races, res, drv, con = csv("pit_stops.csv"), csv("races.csv"), csv("results.csv"), csv("drivers.csv"), csv("constructors.csv")
    pairs = res[["raceId", "driverId", "constructorId"]].drop_duplicates()
    df = ps.merge(races[["raceId", "year", "circuitId"]], on="raceId").merge(pairs, on=["raceId", "driverId"])
    assert len(df) == len(ps), f"each stop must match exactly one result ({len(df)} of {len(ps)})"
    df = df.merge(drv[["driverId", "forename", "surname"]], on="driverId")
    df["dname"] = df["forename"] + " " + df["surname"]
    cname = dict(zip(con["constructorId"], con["name"]))
    df["cname"] = df["constructorId"].map(cname)

    def gold(d):
        short = d[d["milliseconds"] < LONG_MS]["milliseconds"]
        return {"stops": len(d), "races": d["raceId"].nunique(), "long": int((d["milliseconds"] >= LONG_MS).sum()),
                "avg": short.mean() / 1000 if len(short) else None, "med": d["milliseconds"].median() / 1000,
                "first": int(d["year"].min()), "last": int(d["year"].max()),
                "drivers": set(d["dname"]), "constructors": set(d["cname"])}

    cases = []                                   # (label, graph slots, gold dataframe)
    for (dr, y), d in df.groupby(["driverId", "year"]):
        cases.append((f"driver {dr} {y}", {"driver_id": int(dr), "year_from": int(y), "year_to": int(y)}, d))
    for (c, y), d in df.groupby(["constructorId", "year"]):
        cases.append((f"constructor {c} {y}", {"constructor_id": int(c), "year_from": int(y), "year_to": int(y)}, d))
    for dr, d in df.groupby("driverId"):
        cases.append((f"driver {dr} all years", {"driver_id": int(dr)}, d))
    for c, d in df.groupby("constructorId"):
        cases.append((f"constructor {c} all years", {"constructor_id": int(c)}, d))
        cases.append((f"constructor {c} since 2021", {"constructor_id": int(c), "year_from": 2021}, d[d["year"] >= 2021]))
        cases.append((f"constructor {c} 2014-2016", {"constructor_id": int(c), "year_from": 2014, "year_to": 2016},
                      d[(d["year"] >= 2014) & (d["year"] <= 2016)]))
    for (c, ci), d in list(df.groupby(["constructorId", "circuitId"]))[:40]:
        cases.append((f"constructor {c} circuit {ci}", {"constructor_id": int(c), "circuit_id": int(ci)}, d))
    for (dr, c, y), d in list(df.groupby(["driverId", "constructorId", "year"]))[:30]:
        cases.append((f"driver {dr} + constructor {c} {y}", {"driver_id": int(dr), "constructor_id": int(c), "year_from": int(y),
                                                             "year_to": int(y)}, d))
    mism, n = [], 0
    for label, slots, d in cases:
        if d.empty:
            continue
        n += 1
        g = gold(d)
        rows = rt.run_template("pit_average", {**NONE, **slots}, with_graph=False).rows
        if not rows:
            mism.append({"case": label, "problem": "graph returned no row", "csv": {k: v for k, v in g.items() if k not in ("drivers", "constructors")}})
            continue
        r, bad = rows[0], []
        for gk, rk in (("stops", "stops_recorded"), ("races", "races"), ("long", "long_stops_left_out"), ("first", "first_season"),
                       ("last", "last_season")):
            if r[rk] != g[gk]:
                bad.append((rk, r[rk], g[gk]))
        if (g["avg"] is None) != (r["average_stop_seconds"] is None) or (g["avg"] is not None and abs(r["average_stop_seconds"] - g["avg"]) > 0.0011):
            bad.append(("average_stop_seconds", r["average_stop_seconds"], g["avg"]))
        if abs(r["median_stop_seconds_all_stops"] - g["med"]) > 0.0011:
            bad.append(("median_stop_seconds_all_stops", r["median_stop_seconds_all_stops"], g["med"]))
        for rk, gk, lim in (("drivers", "drivers", 10), ("constructors", "constructors", 5)):
            gs, rs = g[gk], set(r[rk])
            if len(gs) <= lim and rs != gs or len(gs) > lim and not (len(r[rk]) == lim and rs <= gs):
                bad.append((rk, sorted(rs), sorted(gs)[:lim]))
        if bad:
            mism.append({"case": label, "differences": bad})
    return n, mism


def team_seasons(rt):
    """Every constructor: first/last season and counts from results x races; separately listed = names starting with 'name-'."""
    res, races, con = csv("results.csv"), csv("races.csv"), csv("constructors.csv")
    df = res[["raceId", "constructorId"]].merge(races[["raceId", "year"]], on="raceId")
    stat = {int(c): (int(g["year"].min()), int(g["year"].max()), int(g["year"].nunique()), int(g["raceId"].nunique()))
            for c, g in df.groupby("constructorId")}
    names = dict(zip(con["constructorId"].astype(int), con["name"]))
    mism = []
    for cid, name in names.items():
        rows = rt.run_template("team_seasons", {**NONE, "constructor_id": cid}, with_graph=False).rows
        if cid not in stat:
            if rows:
                mism.append({"constructorId": cid, "name": name, "problem": "graph returned a row for a team with no results"})
            continue
        f, l, ns, nr = stat[cid]
        sep = sorted(f"{names[v]} ({stat[v][0]}-{stat[v][1]})" for v in stat if names[v].startswith(name + "-"))
        if not rows:
            mism.append({"constructorId": cid, "name": name, "problem": "graph returned no row"})
            continue
        r = rows[0]
        got = (r["constructor"], r["first_season"], r["last_season"], r["seasons_raced"], r["races"], sorted(r["listed_separately"]))
        if got != (name, f, l, ns, nr, sep):
            mism.append({"constructorId": cid, "graph": got, "csv": (name, f, l, ns, nr, sep)})
    return len(names), mism


CHECKS = {"race_laps": race_laps, "pit_average": pit_average, "team_seasons": team_seasons}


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
