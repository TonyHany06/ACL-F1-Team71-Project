"""
Local check for Milestone 2 (NOT a deliverable - do not submit).
Run after Create_kg.py:   python verify.py
Checks node/relationship counts, property types, missing values, and compares
the output of each query in queries.txt with answers computed from the CSVs.
"""
import json
import os
import re

from neo4j import GraphDatabase

from Create_kg import read_config, BASE_DIR

EXPECTED_NODES = {"Driver": 861, "Constructor": 212, "Circuit": 77, "Season": 75,
                  "Status": 139, "Race": 1125, "Result": 26759, "Qualifying": 10494,
                  "PitStop": 11371}
EXPECTED_RELS = {("Race", "AT_CIRCUIT", "Circuit"): 1125, ("Race", "IN_SEASON", "Season"): 1125,
                 ("Result", "FOR_RACE", "Race"): 26759, ("Result", "BY_DRIVER", "Driver"): 26759,
                 ("Result", "FOR_CONSTRUCTOR", "Constructor"): 26759,
                 ("Result", "HAS_STATUS", "Status"): 26759,
                 ("Qualifying", "FOR_RACE", "Race"): 10494, ("Qualifying", "BY_DRIVER", "Driver"): 10494,
                 ("Qualifying", "FOR_CONSTRUCTOR", "Constructor"): 10494,
                 ("PitStop", "FOR_RACE", "Race"): 11371, ("PitStop", "BY_DRIVER", "Driver"): 11371}
INT, FLOAT, STR, DATE = "INTEGER", "FLOAT", "STRING", "DATE"
TYPES = {
    "Driver": {"driverId": INT, "driverRef": STR, "number": INT, "code": STR, "forename": STR,
               "surname": STR, "dob": DATE, "nationality": STR},
    "Constructor": {"constructorId": INT, "constructorRef": STR, "constructor_name": STR,
                    "constructor_nationality": STR},
    "Circuit": {"circuitId": INT, "circuitRef": STR, "circuit_name": STR, "circuit_loc": STR,
                "circuit_country": STR, "lat": FLOAT, "lng": FLOAT, "alt": INT},
    "Season": {"year": INT},
    "Status": {"statusId": INT, "status": STR},
    "Race": {"raceId": INT, "year": INT, "round": INT, "name": STR, "date": DATE, "time": STR},
    "Result": {"resultId": INT, "number": INT, "grid": INT, "position": INT, "positionText": STR,
               "positionOrder": INT, "points": FLOAT, "laps": INT, "time": STR, "milliseconds": INT,
               "fastestLap": INT, "rank": INT, "fastestLapTime": STR, "fastestLapSpeed": FLOAT},
    "Qualifying": {"qualifyId": INT, "number": INT, "position": INT, "q1": STR, "q2": STR, "q3": STR},
    "PitStop": {"eventId": STR, "stop": INT, "lap": INT, "time": STR, "duration": STR,
                "milliseconds": INT},
}
PY_TYPE = {"int": INT, "float": FLOAT, "str": STR, "Date": DATE}
problems = []


def check(ok, message):
    print(("  OK    " if ok else "  FAIL  ") + message)
    if not ok:
        problems.append(message)


def parse_queries(path):
    text = open(path, "r", encoding="utf-8").read()
    parts = re.split(r"^\s*//\s*(\d+)\.\s*Query\s*\d+\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 0.005
    if isinstance(a, list) and isinstance(b, list):
        return sorted(a) == sorted(b)
    return a == b


def check_links(session):
    """Every fact node must point to exactly the parents its CSV row names."""
    import csv
    specs = [("Result", "resultId", "results.csv",
              [("FOR_RACE", "Race", "raceId"), ("BY_DRIVER", "Driver", "driverId"),
               ("FOR_CONSTRUCTOR", "Constructor", "constructorId"), ("HAS_STATUS", "Status", "statusId")]),
             ("Qualifying", "qualifyId", "qualifying.csv",
              [("FOR_RACE", "Race", "raceId"), ("BY_DRIVER", "Driver", "driverId"),
               ("FOR_CONSTRUCTOR", "Constructor", "constructorId")]),
             ("PitStop", "eventId", "pit_stops.csv",
              [("FOR_RACE", "Race", "raceId"), ("BY_DRIVER", "Driver", "driverId")]),
             ("Race", "raceId", "races.csv",
              [("AT_CIRCUIT", "Circuit", "circuitId"), ("IN_SEASON", "Season", "year")])]
    for label, key, filename, links in specs:
        with open(os.path.join(BASE_DIR, filename), "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for rel, parent, parent_key in links:
            want = {}
            for row in rows:
                if label == "PitStop":
                    node_id = "{}:{}:{}".format(int(row["raceId"]), int(row["driverId"]), int(row["stop"]))
                else:
                    node_id = int(row[key])
                want[node_id] = [int(row[parent_key])]
            got = {}
            query = "MATCH (n:`{}`)-[:`{}`]->(p:`{}`) RETURN n.`{}` AS id, p.`{}` AS parent".format(
                label, rel, parent, key, parent_key)
            for rec in session.run(query):
                got.setdefault(rec["id"], []).append(rec["parent"])
            wrong = [k for k in want if got.get(k) != want[k]] + [k for k in got if k not in want]
            check(not wrong, "({})-[:{}]->({}): every node linked to the parent in its CSV row{}".format(
                label, rel, parent, "" if not wrong else " - {} wrong, e.g. {}".format(len(wrong), wrong[:3])))



def main():
    cfg = read_config(os.path.join(BASE_DIR, "config.txt"))
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    db = cfg.get("DATABASE")
    session = driver.session(database=db) if db else driver.session()

    print("Counts")
    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    check(nodes == 51113, "total nodes = {} (expected 51113)".format(nodes))
    check(rels == 163510, "total relationships = {} (expected 163510)".format(rels))
    for label, expected in EXPECTED_NODES.items():
        got = session.run("MATCH (n:`{}`) RETURN count(n) AS c".format(label)).single()["c"]
        check(got == expected, "{}: {} nodes (expected {})".format(label, got, expected))
    for (a, rel, b), expected in EXPECTED_RELS.items():
        got = session.run("MATCH (:`{}`)-[r:`{}`]->(:`{}`) RETURN count(r) AS c".format(a, rel, b)).single()["c"]
        check(got == expected, "({})-[:{}]->({}): {} (expected {})".format(a, rel, b, got, expected))

    print("Property names and types")
    for label, spec in TYPES.items():
        seen = {}
        for rec in session.run("MATCH (n:`{}`) RETURN n".format(label)):
            for key, value in dict(rec["n"]).items():
                seen.setdefault(key, set()).add(PY_TYPE.get(type(value).__name__, type(value).__name__))
                if value in ("", "\\N"):
                    problems.append("{}.{} stores a missing value".format(label, key))
        extra = set(seen) - set(spec)
        missing = set(spec) - set(seen)
        wrong = {k: v for k, v in seen.items() if k in spec and v != {spec[k]}}
        check(not extra and not missing and not wrong,
              "{}: extra={} never_set={} wrong_type={}".format(label, sorted(extra), sorted(missing), wrong))

    print("Links match the CSV rows")
    check_links(session)

    print("Queries")
    queries = parse_queries(os.path.join(BASE_DIR, "queries.txt"))
    expected = json.load(open(os.path.join(BASE_DIR, "expected_answers.json"), encoding="utf-8"))
    check(sorted(queries) == ["1", "2", "3", "4", "5"], "queries.txt has queries 1-5: found {}".format(sorted(queries)))
    for number in sorted(queries):
        try:
            rows = [dict(r) for r in session.run(queries[number])]
        except Exception as error:
            check(False, "Query {} failed: {}".format(number, error))
            continue
        exp = expected[number]
        ok = len(rows) == len(exp)
        if ok:
            for got, want in zip(rows, exp):
                if list(got.keys()) != list(want.keys()) or not all(same(got[k], want[k]) for k in want):
                    ok = False
                    print("        first difference: got {} / expected {}".format(got, want))
                    break
        check(ok, "Query {}: {} rows (expected {})".format(number, len(rows), len(exp)))
        for row in rows[:3]:
            print("        ", row)

    session.close()
    driver.close()
    print("\nALL CHECKS PASSED" if not problems else "\n{} PROBLEM(S):".format(len(problems)))
    for p in problems[:30]:
        print(" -", p)


if __name__ == "__main__":
    main()
