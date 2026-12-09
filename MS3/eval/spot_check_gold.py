"""Protocol section 7: spot-check of 8 gold sets against the RAW CSVs in data/ (pandas only: no Neo4j, no kg/ code).

    python -m eval.spot_check_gold

For q02, q06, q11, q14, q17, q19, q23 and q25 the key facts are recomputed from data/*.csv and compared with the gold rows the
run produced (eval/results/run1_baseline/qa/gold_rows.json; the run2 file is compared too). A mismatch is reported, never fixed.
Writes eval/results/spot_check/spot_check.csv (one line per key fact) and spot_check_rows.json (the CSV rows that were used).
Rules used (MS2 conventions): win = results.position = 1 (positionOrder for the winner of a race); points = sum of results.points.
"""
import csv
import json
import os
import sys
import unicodedata

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "eval", "results", "spot_check")
GOLD1 = os.path.join(ROOT, "eval", "results", "run1_baseline", "qa", "gold_rows.json")
GOLD2 = os.path.join(ROOT, "eval", "results", "run2", "qa", "gold_rows.json")
ITEMS = ["q02", "q06", "q11", "q14", "q17", "q19", "q23", "q25"]


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)).lower().strip()


def rd(name):
    return pd.read_csv(os.path.join(DATA, name), na_values=["\\N"], keep_default_na=False, na_filter=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    races, results, drivers = rd("races.csv"), rd("results.csv"), rd("drivers.csv")
    cons, circuits, quali, pits = rd("constructors.csv"), rd("circuits.csv"), rd("qualifying.csv"), rd("pit_stops.csv")
    drivers["full"] = drivers.forename + " " + drivers.surname
    dname = dict(zip(drivers.driverId, drivers.full))
    gold = json.load(open(GOLD1, encoding="utf-8"))
    gold2 = json.load(open(GOLD2, encoding="utf-8")) if os.path.exists(GOLD2) else {}
    lines, used = [], {}

    def add(item, fact, gold_v, csv_v, rows, note=""):
        same = norm(gold_v) == norm(csv_v) if not isinstance(gold_v, (int, float)) else float(gold_v) == float(csv_v)
        lines.append({"id": item, "key_fact": fact, "gold_value": gold_v, "csv_value": csv_v, "matches": "yes" if same else "NO",
                      "note": note})
        used.setdefault(item, []).extend(rows)

    def rows(df):
        return json.loads(df.to_json(orient="records"))

    # q02: Hamilton 2018 points (q01's driver, year replaced)
    ham = int(drivers[(drivers.forename == "Lewis") & (drivers.surname == "Hamilton")].driverId.iloc[0])
    r18 = races[races.year == 2018].raceId
    d = results[(results.driverId == ham) & results.raceId.isin(r18)]
    g = gold["q02"]["key_facts"][0]
    add("q02", "Hamilton 2018 points", g[1], float(d.points.sum()), rows(d[["resultId", "raceId", "driverId", "points"]]),
        f"{len(d)} result rows summed")

    # q06: McLaren wins in 2024 (position = 1)
    mc = int(cons[cons.name == "McLaren"].constructorId.iloc[0])
    r24 = races[races.year == 2024].raceId
    d = results[(results.constructorId == mc) & results.raceId.isin(r24) & (results.position == 1)]
    g = gold["q06"]["key_facts"][0]
    add("q06", "McLaren 2024 wins", g[1], len(d), rows(d[["resultId", "raceId", "driverId", "constructorId", "position"]]),
        "results with position = 1 for McLaren in 2024 races")

    # q11: winner of the 2021 Abu Dhabi GP
    rid = races[(races.year == 2021) & (races.name == "Abu Dhabi Grand Prix")]
    d = results[(results.raceId == int(rid.raceId.iloc[0])) & (results.positionOrder == 1)]
    g = gold["q11"]["key_facts"][0]
    add("q11", "winner 2021 Abu Dhabi GP", g[1], dname[int(d.driverId.iloc[0])], rows(rid[["raceId", "year", "name"]]) + rows(d[["resultId", "raceId", "driverId", "positionOrder", "position"]]))

    # q14: circuit of the 1994 San Marino GP
    rid = races[(races.year == 1994) & (races.name == "San Marino Grand Prix")]
    c = circuits[circuits.circuitId == int(rid.circuitId.iloc[0])]
    g = gold["q14"]["key_facts"][0]
    add("q14", "circuit 1994 San Marino GP", g[1], c.name.iloc[0], rows(rid[["raceId", "year", "name", "circuitId"]]) + rows(c[["circuitId", "name", "location"]]))

    # q17: pole at Monza in 2022
    monza = circuits[circuits.name.str.contains("Monza", case=False)].circuitId.tolist()
    rid = races[(races.year == 2022) & races.circuitId.isin(monza)]
    d = quali[(quali.raceId == int(rid.raceId.iloc[0])) & (quali.position == 1)]
    g = gold["q17"]["key_facts"][0]
    add("q17", "pole Monza 2022", g[1], dname[int(d.driverId.iloc[0])], rows(rid[["raceId", "year", "name", "circuitId"]]) + rows(d[["qualifyId", "raceId", "driverId", "position", "q3"]]))

    # q19: top three qualifiers at the 2024 Monaco GP
    rid = races[(races.year == 2024) & (races.name == "Monaco Grand Prix")]
    d = quali[(quali.raceId == int(rid.raceId.iloc[0])) & quali.position.isin([1, 2, 3])].sort_values("position")
    for (_, gv), (_, r) in zip(gold["q19"]["key_facts"], d.iterrows()):
        add("q19", f"qualifying P{int(r.position)} 2024 Monaco GP", gv, dname[int(r.driverId)], rows(pd.DataFrame([r])[["qualifyId", "raceId", "driverId", "position", "q3"]]))
    if len(d) != 3:
        lines.append({"id": "q19", "key_fact": "three qualifying rows", "gold_value": 3, "csv_value": len(d), "matches": "NO", "note": ""})

    # q23: stops per driver at the 2024 Japanese GP, for the 10 drivers of the gold rows
    rid = races[(races.year == 2024) & (races.name == "Japanese Grand Prix")]
    p = pits[pits.raceId == int(rid.raceId.iloc[0])].groupby("driverId").stop.max()
    gk = gold["q23"]["key_facts"]
    for k in range(0, len(gk), 2):
        name, stops = gk[k][1], gk[k + 1][1]
        did = [i for i, n in dname.items() if norm(n) == norm(name)]
        v = int(p.get(did[0], -1)) if did else -1
        add("q23", f"stops {name} 2024 Japanese GP", stops, v, rows(pits[(pits.raceId == int(rid.raceId.iloc[0])) & pits.driverId.isin(did)][["raceId", "driverId", "stop", "lap"]]),
            "max(stop) per driver in pit_stops.csv")
    in_gold = {norm(gk[k][1]) for k in range(0, len(gk), 2)}
    most = sorted(p.items(), key=lambda kv: -kv[1])
    lines.append({"id": "q23", "key_fact": "note on the template LIMIT", "gold_value": f"{len(in_gold)} drivers in the gold rows",
                  "csv_value": f"{len(p)} drivers with stops in the CSV", "matches": "n/a",
                  "note": "the question asks for every driver; the template returns only 10, so only those 10 can be checked"})

    # q25: third in the 2019 drivers' standings (sum of points)
    r19 = races[races.year == 2019].raceId
    tot = results[results.raceId.isin(r19)].groupby("driverId").points.sum().sort_values(ascending=False)
    third = int(tot.index[2])
    g = gold["q25"]["key_facts"][0]
    add("q25", "third in the 2019 drivers' standings", g[1], dname[third],
        [{"driverId": int(i), "driver": dname[int(i)], "points_2019": float(v)} for i, v in tot.head(5).items()],
        "sum of results.points over the 2019 races; top 5 listed")

    # the run2 gold must equal the run1 gold for these items
    for i in ITEMS:
        if gold2:
            same = gold[i]["key_facts"] == gold2[i]["key_facts"] and gold[i]["rows"] == gold2[i]["rows"]
            lines.append({"id": i, "key_fact": "run2 gold_rows.json equals run1 gold_rows.json", "gold_value": "", "csv_value": "",
                          "matches": "yes" if same else "NO", "note": ""})

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "spot_check.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "key_fact", "gold_value", "csv_value", "matches", "note"], lineterminator="\n")
        w.writeheader()
        w.writerows(lines)
    with open(os.path.join(OUT, "spot_check_rows.json"), "w", encoding="utf-8") as f:
        json.dump(used, f, ensure_ascii=False, indent=1)
    bad = [x for x in lines if x["matches"] == "NO"]
    for x in lines:
        print(f"{x['id']}  {x['matches']:3s}  {x['key_fact']:48s} gold={x['gold_value']!s:28s} csv={x['csv_value']!s}")
    n_yes = sum(x["matches"] == "yes" for x in lines)
    print(f"\n{n_yes} checks match, {len(lines) - n_yes - len(bad)} note line(s) (n/a), {len(bad)} mismatch(es)"
          + (": see above (not fixed)" if bad else ""))
    for i in ITEMS:
        r = [x for x in lines if x["id"] == i and x["matches"] in ("yes", "NO")]
        print(f"  {i}: {'yes' if all(x['matches'] == 'yes' for x in r) else 'NO'}  ({len(r)} checks)")


if __name__ == "__main__":
    main()
