"""
Milestone 2 - Formula 1 Knowledge Graph
Builds the KG in Neo4j from the nine CSV files located next to this script.

Usage:  python Create_kg.py
Needs:  config.txt (URI, USERNAME, PASSWORD, optional DATABASE) in the same folder.
Safe to re-run: every node and relationship is written with MERGE.
"""
import csv
import os
import time
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 5000
MISSING = {"", "\\N"}


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def read_config(path):
    """Read KEY=VALUE lines by key (order and extra lines do not matter)."""
    config = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    return config


# --------------------------------------------------------------------------
# Value converters: a missing value becomes None and the property is omitted
# --------------------------------------------------------------------------
def to_str(value):
    if value is None or value.strip() in MISSING:
        return None
    return value


def to_int(value):
    if value is None or value.strip() in MISSING:
        return None
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        return int(float(value))


def to_float(value):
    if value is None or value.strip() in MISSING:
        return None
    return float(value.strip())


def to_date(value):
    if value is None or value.strip() in MISSING:
        return None
    return date.fromisoformat(value.strip())


def read_csv(filename):
    path = os.path.join(BASE_DIR, filename)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def props(row, spec):
    """spec: list of (property_name, csv_column, converter). Drops missing values."""
    out = {}
    for prop, column, convert in spec:
        value = convert(row.get(column))
        if value is not None:
            out[prop] = value
    return out


# --------------------------------------------------------------------------
# Schema: property name, CSV column, type
# --------------------------------------------------------------------------
DRIVER = [("driverId", "driverId", to_int), ("driverRef", "driverRef", to_str),
          ("number", "number", to_int), ("code", "code", to_str),
          ("forename", "forename", to_str), ("surname", "surname", to_str),
          ("dob", "dob", to_date), ("nationality", "nationality", to_str)]

CONSTRUCTOR = [("constructorId", "constructorId", to_int),
               ("constructorRef", "constructorRef", to_str),
               ("constructor_name", "name", to_str),
               ("constructor_nationality", "nationality", to_str)]

CIRCUIT = [("circuitId", "circuitId", to_int), ("circuitRef", "circuitRef", to_str),
           ("circuit_name", "name", to_str), ("circuit_loc", "location", to_str),
           ("circuit_country", "country", to_str), ("lat", "lat", to_float),
           ("lng", "lng", to_float), ("alt", "alt", to_int)]

SEASON = [("year", "year", to_int)]

STATUS = [("statusId", "statusId", to_int), ("status", "status", to_str)]

RACE = [("raceId", "raceId", to_int), ("year", "year", to_int),
        ("round", "round", to_int), ("name", "name", to_str),
        ("date", "date", to_date), ("time", "time", to_str)]

RESULT = [("resultId", "resultId", to_int), ("number", "number", to_int),
          ("grid", "grid", to_int), ("position", "position", to_int),
          ("positionText", "positionText", to_str),
          ("positionOrder", "positionOrder", to_int), ("points", "points", to_float),
          ("laps", "laps", to_int), ("time", "time", to_str),
          ("milliseconds", "milliseconds", to_int), ("fastestLap", "fastestLap", to_int),
          ("rank", "rank", to_int), ("fastestLapTime", "fastestLapTime", to_str),
          ("fastestLapSpeed", "fastestLapSpeed", to_float)]

QUALIFYING = [("qualifyId", "qualifyId", to_int), ("number", "number", to_int),
              ("position", "position", to_int), ("q1", "q1", to_str),
              ("q2", "q2", to_str), ("q3", "q3", to_str)]

PITSTOP = [("stop", "stop", to_int), ("lap", "lap", to_int), ("time", "time", to_str),
           ("duration", "duration", to_str), ("milliseconds", "milliseconds", to_int)]

CONSTRAINTS = [("Driver", "driverId"), ("Constructor", "constructorId"),
               ("Circuit", "circuitId"), ("Season", "year"), ("Status", "statusId"),
               ("Race", "raceId"), ("Result", "resultId"), ("Qualifying", "qualifyId"),
               ("PitStop", "eventId")]


# --------------------------------------------------------------------------
# Row preparation
# --------------------------------------------------------------------------
def entity_rows(filename, spec, key):
    rows = []
    for row in read_csv(filename):
        p = props(row, spec)
        rows.append({"id": p[key], "props": p})
    return rows


def race_rows():
    rows = []
    for row in read_csv("races.csv"):
        p = props(row, RACE)
        rows.append({"id": p["raceId"], "props": p,
                     "circuitId": to_int(row.get("circuitId")),
                     "year": to_int(row.get("year"))})
    return rows


def fact_rows(filename, spec, key, foreign_keys):
    rows = []
    for row in read_csv(filename):
        p = props(row, spec)
        item = {"id": p[key], "props": p}
        for fk in foreign_keys:
            item[fk] = to_int(row.get(fk))
        rows.append(item)
    return rows


def pitstop_rows():
    rows = []
    for row in read_csv("pit_stops.csv"):
        race_id = to_int(row.get("raceId"))
        driver_id = to_int(row.get("driverId"))
        p = props(row, PITSTOP)
        event_id = "{}:{}:{}".format(race_id, driver_id, p["stop"])
        p["eventId"] = event_id
        rows.append({"id": event_id, "props": p,
                     "raceId": race_id, "driverId": driver_id})
    return rows


# --------------------------------------------------------------------------
# Cypher
# --------------------------------------------------------------------------
def node_query(label, key):
    # SET n = props also clears any stale property left by an earlier run
    return ("UNWIND $rows AS row "
            "MERGE (n:{label} {{{key}: row.id}}) "
            "SET n = row.props").format(label=label, key=key)


def rel_query(label, key, rel_type, parent_label, parent_key, row_field):
    return ("UNWIND $rows AS row "
            "MATCH (n:{label} {{{key}: row.id}}) "
            "MATCH (p:{parent_label} {{{parent_key}: row.{row_field}}}) "
            "MERGE (n)-[:{rel_type}]->(p)").format(
                label=label, key=key, rel_type=rel_type, parent_label=parent_label,
                parent_key=parent_key, row_field=row_field)


def _run(tx, query, rows):
    tx.run(query, rows=rows).consume()


def run_batches(session, query, rows):
    write = getattr(session, "execute_write", None) or session.write_transaction
    for start in range(0, len(rows), BATCH_SIZE):
        write(_run, query, rows[start:start + BATCH_SIZE])


def create_constraints(session):
    for label, key in CONSTRAINTS:
        name = "{}_{}_unique".format(label.lower(), key.lower())
        try:
            session.run("CREATE CONSTRAINT {name} IF NOT EXISTS "
                        "FOR (n:{label}) REQUIRE n.{key} IS UNIQUE".format(
                            name=name, label=label, key=key)).consume()
        except Exception:
            try:  # older Neo4j syntax
                session.run("CREATE CONSTRAINT {name} IF NOT EXISTS "
                            "ON (n:{label}) ASSERT n.{key} IS UNIQUE".format(
                                name=name, label=label, key=key)).consume()
            except Exception as error:
                print("  constraint on {}.{} skipped: {}".format(label, key, error))
    try:
        session.run("CALL db.awaitIndexes(300)").consume()
    except Exception:
        pass


def load_nodes(session, label, key, rows):
    run_batches(session, node_query(label, key), rows)
    print("  {:<12} {:>6} nodes".format(label, len(rows)))


def load_rels(session, label, key, rows, links):
    for rel_type, parent_label, parent_key, row_field in links:
        run_batches(session, rel_query(label, key, rel_type, parent_label,
                                       parent_key, row_field), rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build(session):
    print("Creating constraints...")
    create_constraints(session)

    print("Loading entity nodes...")
    load_nodes(session, "Driver", "driverId", entity_rows("drivers.csv", DRIVER, "driverId"))
    load_nodes(session, "Constructor", "constructorId",
               entity_rows("constructors.csv", CONSTRUCTOR, "constructorId"))
    load_nodes(session, "Circuit", "circuitId", entity_rows("circuits.csv", CIRCUIT, "circuitId"))
    load_nodes(session, "Season", "year", entity_rows("seasons.csv", SEASON, "year"))
    load_nodes(session, "Status", "statusId", entity_rows("status.csv", STATUS, "statusId"))

    races = race_rows()
    load_nodes(session, "Race", "raceId", races)
    load_rels(session, "Race", "raceId", races, [
        ("AT_CIRCUIT", "Circuit", "circuitId", "circuitId"),
        ("IN_SEASON", "Season", "year", "year")])

    print("Loading fact nodes...")
    results = fact_rows("results.csv", RESULT, "resultId",
                        ["raceId", "driverId", "constructorId", "statusId"])
    load_nodes(session, "Result", "resultId", results)
    load_rels(session, "Result", "resultId", results, [
        ("FOR_RACE", "Race", "raceId", "raceId"),
        ("BY_DRIVER", "Driver", "driverId", "driverId"),
        ("FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId"),
        ("HAS_STATUS", "Status", "statusId", "statusId")])

    qualifying = fact_rows("qualifying.csv", QUALIFYING, "qualifyId",
                           ["raceId", "driverId", "constructorId"])
    load_nodes(session, "Qualifying", "qualifyId", qualifying)
    load_rels(session, "Qualifying", "qualifyId", qualifying, [
        ("FOR_RACE", "Race", "raceId", "raceId"),
        ("BY_DRIVER", "Driver", "driverId", "driverId"),
        ("FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId")])

    pitstops = pitstop_rows()
    load_nodes(session, "PitStop", "eventId", pitstops)
    load_rels(session, "PitStop", "eventId", pitstops, [
        ("FOR_RACE", "Race", "raceId", "raceId"),
        ("BY_DRIVER", "Driver", "driverId", "driverId")])

    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print("Graph now has {} nodes and {} relationships.".format(nodes, rels))


def main():
    started = time.time()
    config = read_config(os.path.join(BASE_DIR, "config.txt"))
    uri = config["URI"]
    username = config["USERNAME"]
    password = config["PASSWORD"]
    database = config.get("DATABASE")  # optional; never hardcoded

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        session = driver.session(database=database) if database else driver.session()
        try:
            build(session)
        finally:
            session.close()
    finally:
        driver.close()
    print("Done in {:.1f} s.".format(time.time() - started))


if __name__ == "__main__":
    main()
