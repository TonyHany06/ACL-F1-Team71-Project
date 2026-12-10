"""Run every Cypher template once against your Neo4j graph and save the results.

Usage (from the MS3 folder):   python -m eval.check_templates
Writes logs/template_check.json and prints one line per template: OK / EMPTY / ERROR, row count, time.
Two of the cases repeat Milestone 2 verified answers, so they double as a sanity check.
"""
import json
import os
import sys
import traceback

from kg.db import Graph
from kg.retrieval import Retriever
from kg.templates import TEMPLATES

NONE = {"driver_id": None, "driver2_id": None, "constructor_id": None, "circuit_id": None, "race_id": None,
        "year_from": None, "year_to": None, "before_date": None, "season": None}

CASES = [
    ("driver_stats", {"driver_id": 844, "year_from": 2022, "year_to": 2022}, "Leclerc 2022"),
    ("driver_stats", {"driver_id": 1, "circuit_id": 9, "year_to": 2019}, "Hamilton at Silverstone before 2020"),
    ("driver_stats", {"driver_id": 1, "circuit_id": 15}, "Hamilton at Singapore (wins must be 4, not 105)", {"wins": 4}),
    ("driver_wins", {"driver_id": 1, "circuit_id": 15}, "Hamilton's wins at Singapore",
     {"wins": 4, "first_win": 2009, "last_win": 2018, "win_years": [2009, 2014, 2017, 2018]}),
    ("constructor_stats", {"constructor_id": 3, "year_from": 2014, "year_to": 2021}, "Williams 2014-2021"),
    ("h2h_teammates", {"driver_id": 846, "driver2_id": 817, "constructor_id": 1}, "Norris vs Ricciardo at McLaren"),
    ("h2h_teammates", {"driver_id": 1, "driver2_id": 822}, "Hamilton vs Bottas (MS2 Q3: Mercedes 100 / 75 / 25)"),
    ("h2h_any", {"driver_id": 830, "driver2_id": 1, "year_from": 2021, "year_to": 2021}, "Verstappen vs Hamilton 2021"),
    ("race_result", {"race_id": 1020}, "2019 German GP"),
    ("race_result", {"race_id": 1020, "driver_id": 1}, "Hamilton at 2019 German GP"),
    ("race_fastest_lap", {"race_id": 1020}, "2019 German GP fastest laps (rank 1..3)", {"fastest_lap_rank": 1}),
    ("circuit_info", {"circuit_id": 14}, "Monza"),
    ("circuit_winners", {"circuit_id": 9}, "Silverstone winners"),
    ("race_laps", {"race_id": 1104}, "2023 Monaco GP laps", {"laps": 78, "race": "Monaco Grand Prix"}),
    ("quali_race", {"race_id": 1065}, "2021 Italian GP qualifying"),
    ("grid_gains", {"race_id": 1065}, "2021 Italian GP grid gains"),
    ("quali_driver", {"driver_id": 844, "year_from": 2022, "year_to": 2022}, "Leclerc 2022 qualifying"),
    ("quali_season_poles", {"year_from": 2020, "year_to": 2020}, "Poles 2020"),
    ("pit_race", {"race_id": 1115}, "2023 Qatar GP pit stops"),
    ("pit_driver", {"driver_id": 846, "year_from": 2023, "year_to": 2023}, "Norris 2023 pit stops"),
    ("pit_average", {"driver_id": 830, "year_from": 2022, "year_to": 2022}, "Verstappen 2022 average pit time (3 long stops left out)",
     {"stops_recorded": 47, "long_stops_left_out": 3, "average_stop_seconds": 24.314}),
    ("pit_average", {"constructor_id": 6, "year_from": 2023, "year_to": 2023}, "Ferrari 2023 average pit time",
     {"stops_recorded": 76, "long_stops_left_out": 7, "average_stop_seconds": 23.663}),
    ("season_drivers", {"year_from": 2021, "year_to": 2021}, "2021 drivers (MS2 Q1: Verstappen 388.5 / 10)"),
    ("season_constructors", {"year_from": 2021, "year_to": 2021}, "2021 constructors"),
    ("season_summary", {"year_from": 2019, "year_to": 2019}, "2019 summary"),
    ("driver_teams", {"driver_id": 1}, "Hamilton's teams"),
    ("team_lineup", {"constructor_id": 6, "year_from": 2019, "year_to": 2019}, "Ferrari 2019 line-up"),
    ("team_seasons", {"constructor_id": 6}, "Ferrari first and last season", {"first_season": 1950, "last_season": 2024, "seasons_raced": 75}),
    ("team_seasons", {"constructor_id": 1}, "McLaren first and last season (early engine variants listed separately)",
     {"first_season": 1968, "last_season": 2024, "seasons_raced": 55}),
    ("team_changes", {"year_from": 2020, "year_to": 2021}, "Changes 2020->2021 (MS2 Q5: 6 drivers)"),
    ("pre_driver_circuit", {"driver_id": 846, "circuit_id": 79, "before_date": "2024-05-05"}, "Norris at Miami before 2024 race"),
    ("pre_constructor_form", {"constructor_id": 1, "before_date": "2024-05-05", "season": 2024}, "McLaren form before Miami 2024"),
    ("pre_driver_season", {"driver_id": 846, "season": 2024, "before_date": "2024-05-05"}, "Norris 2024 before Miami"),
]


def main():
    g = Graph()
    rt = Retriever(g)
    report, ok = [], True
    covered = set()
    for case in CASES:
        tid, params, label = case[:3]
        expect = case[3] if len(case) > 3 else {}
        slots = {**NONE, **params}
        covered.add(tid)
        try:
            res = rt.run_template(tid, slots)
            n_nodes = len(res.subgraph["nodes"]) if res.subgraph else 0
            status = "OK" if res.rows else "EMPTY"
            wrong = {k: (res.rows[0].get(k), v) for k, v in expect.items() if res.rows and res.rows[0].get(k) != v}
            if wrong:
                raise AssertionError(f"expected values differ (got, expected): {wrong}")
            print(f"{status:5} {tid:22} {len(res.rows):3} rows {res.ms:7.0f} ms  graph nodes {n_nodes:3}  {label}")
            report.append({"template": tid, "label": label, "status": status, "params": params, "rows": res.rows,
                           "subgraph_nodes": n_nodes, "subgraph_error": (res.subgraph or {}).get("error"), "ms": res.ms})
        except Exception as err:
            ok = False
            print(f"ERROR {tid:22} {label}: {err}")
            report.append({"template": tid, "label": label, "status": "ERROR", "params": params,
                           "error": f"{err}\n{traceback.format_exc()}"})
    missing = set(TEMPLATES) - covered
    if missing:
        print("Templates without a test case:", sorted(missing))
    os.makedirs("logs", exist_ok=True)
    with open(os.path.join("logs", "template_check.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str, ensure_ascii=False)
    print("\nSaved logs/template_check.json", "- all templates ran" if ok else "- SOME TEMPLATES FAILED")
    g.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
