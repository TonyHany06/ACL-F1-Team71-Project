"""Scripted conversations through the whole session pipeline (no LLM): python -m eval.session_script

Hard checks (PASS/FAIL) only on values verified earlier against the graph; everything else is printed for reading.
Exit code 1 if any check fails. Needs Neo4j running.
"""
import json
import sys

from session.logger import TurnLogger
from session.pipeline import Resources, Session

FAILS = []
COUNT = [0]


def check(name, ok):
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILS.append(name)


def say(sess, msg):
    t = sess.handle(msg)
    COUNT[0] += 1
    print(f"\n  USER: {msg}\n  -> kind={t.kind} intent={t.intent} src={t.source} templates={[r.template_id for r in t.results]}")
    print("     " + t.answer.replace("\n", "\n     ")[:600])
    print(f"     cache={t.cache}")
    return t


def first(t, col):
    return t.results[0].rows[0].get(col) if t.results and t.results[0].rows else None


def main():
    res = Resources()
    logger = TurnLogger()
    n_logged = 0

    print("=== S1 pronoun with an empty cache asks which driver (FIRST turn of the script)")
    s = Session(res, logger)
    t = say(s, "How many points did he score in 2019?")
    check("asks which driver, no retrieval", t.kind == "clarify" and not t.results and "driver" in t.answer.lower())
    t = say(s, "Hamilton")
    check("driver_stats for Hamilton 2019", t.kind == "answer" and t.intent == "driver_performance"
          and t.slots["driver_id"] == 1 and t.slots["year_from"] == 2019)
    n_logged += 2

    print("\n=== S2 Singapore chain")
    s = Session(res, logger)
    t = say(s, "How many races did Hamilton win in Singapore?")
    check("circuit 15, wins 4", t.slots["circuit_id"] == 15 and first(t, "wins") == 4)
    t = say(s, "When did he last win there?")
    check("driver_wins, last win 2018", "driver_wins" in [r.template_id for r in t.results] and first(t, "last_win") == 2018)
    t = say(s, "And in 2019?")
    check("2019 + Singapore + Hamilton kept, 0 wins", t.slots["year_from"] == 2019 and t.slots["circuit_id"] == 15
          and t.slots["driver_id"] == 1 and first(t, "wins") == 0)
    t = say(s, "How many points did he score in 2019?")
    check("Hamilton 2019, NO circuit filter", t.slots["driver_id"] == 1 and t.slots["circuit_id"] is None
          and t.slots["year_from"] == 2019)
    before = dict(t.cache)
    t = say(s, "What's the weather in Monaco tomorrow?")
    check("refusal, no trace, cache unchanged", t.kind == "refusal" and not t.has_trace and t.cache == before)
    t = say(s, "And in 2018?")
    check("cache survives the refusal (Hamilton, 2018)", t.slots["driver_id"] == 1 and t.slots["year_from"] == 2018)
    n_logged += 6 + 1 - 1 + 0

    print("\n=== S3 German GP chain")
    s = Session(res, logger)
    t = say(s, "Who won the 2019 German Grand Prix?")
    check("race_result answered", t.kind == "answer" and "Verstappen" in t.answer)
    t = say(s, "What about Hamilton?")
    check("race_result with driver filter", t.kind == "answer" and t.slots["driver_id"] == 1 and len(t.results[0].rows) == 1)
    t = say(s, "And in 2018?")
    check("new race 2018 German GP", t.slots["race_id"] != 1020 and t.slots["driver_id"] == 1)

    print("\n=== S4 ambiguous Schumacher")
    s = Session(res, logger)
    t = say(s, "How many wins did Schumacher get?")
    check("clarify with 3 options", t.kind == "clarify" and len(t.options or []) == 3)
    t = say(s, "Ralf")
    check("resolved by name -> answer", t.kind == "answer" and "Ralf" in t.answer)

    print("\n=== S5 British GP -> which circuit")
    s = Session(res, logger)
    t = say(s, "How many wins did Hamilton get at the British Grand Prix?")
    check("asks which circuit", t.kind == "clarify" and len(t.options or []) >= 2)
    t = say(s, "1")
    check("Silverstone chosen, 9 wins", t.kind == "answer" and t.slots["circuit_id"] == 9 and first(t, "wins") == 9)

    print("\n=== S6 missing race")
    s = Session(res, logger)
    t = say(s, "Who won the race in 2021?")
    check("asks which race", t.kind == "clarify")
    t = say(s, "Monaco")
    check("2021 Monaco GP answered", t.kind == "answer" and t.slots["race_id"] is not None)

    print("\n=== S7 empty result")
    s = Session(res, logger)
    t = say(s, "How reliable was Haas in 2010?")
    check("empty -> 'no data' message", t.kind == "empty" and "no data" in t.answer.lower())
    check("cache after the empty turn has no Haas and no 2010",
          "constructor" not in t.cache and "seasons" not in t.cache)
    t = say(s, "hamilton wins at singapor")
    check("short new question: Hamilton + circuit 15, no Haas, no 2010 (typo 'singapor' fixed)",
          t.kind == "answer" and t.slots["driver_id"] == 1 and t.slots["circuit_id"] == 15
          and t.slots["constructor_id"] is None and t.slots["year_from"] is None)
    t = say(s, "ok")
    check("'ok' -> rephrase, no retrieval", t.kind == "rephrase" and not t.results)
    t = say(s, "q")
    check("'q' -> rephrase, no retrieval", t.kind == "rephrase" and not t.results)
    t = say(s, "And in 2012?")
    check("cache intact after rephrase turns (Hamilton, Singapore, 2012)",
          t.slots["driver_id"] == 1 and t.slots["circuit_id"] == 15 and t.slots["year_from"] == 2012)

    print("\n=== S7b short new question after an answered team question (bug found in manual chat)")
    s = Session(res, logger)
    t = say(s, "How reliable was Haas in 2018?")
    check("Haas 2018 answered", t.kind == "answer" and t.slots["constructor_id"] is not None)
    t = say(s, "hamilton wins at singapor")
    check("new question: no inherited constructor/year", t.slots["driver_id"] == 1 and t.slots["circuit_id"] == 15
          and t.slots["constructor_id"] is None and t.slots["year_from"] is None)

    print("\n=== S8 prediction hand-off")
    s = Session(res, logger)
    t = say(s, "Will Russell get a podium in the next race?")
    check("asks which race (no guessing)", t.kind == "clarify")
    t = say(s, "the 2024 Las Vegas Grand Prix")
    check("prediction prefill Russell + Las Vegas", t.kind == "prediction" and t.prefill["driver"].endswith("Russell")
          and "Las Vegas" in t.prefill["race"] and not t.results)
    print("     prefill:", json.dumps(t.prefill, default=str))

    print("\n=== S8b laps of one race (circuit_facts, race resolved from Grand Prix + year)")
    s = Session(res, logger)
    t = say(s, "How many laps was the 2023 Monaco Grand Prix?")
    check("race_laps: 78 laps, race 1104, no circuit_info", t.kind == "answer" and t.intent == "circuit_facts"
          and [r.template_id for r in t.results] == ["race_laps"] and first(t, "laps") == 78 and t.slots["race_id"] == 1104)

    print("\n=== S8c average pit-stop time of a team (pit_stops, no race)")
    s = Session(res, logger)
    t = say(s, "Average pit stop time for Ferrari in 2023")
    check("pit_average for Ferrari 2023: 76 stops, 7 long ones left out, no 'which race?'", t.kind == "answer"
          and t.intent == "pit_stops" and [r.template_id for r in t.results] == ["pit_average"]
          and first(t, "stops_recorded") == 76 and first(t, "long_stops_left_out") == 7)

    print("\n=== S8d first and last season of a team (team_history, chronology wording, no driver)")
    s = Session(res, logger)
    t = say(s, "When did Haas enter Formula 1?")
    check("team_seasons for Haas: first season 2016, last 2024, not the line-up", t.kind == "answer" and t.intent == "team_history"
          and [r.template_id for r in t.results] == ["team_seasons"] and first(t, "first_season") == 2016
          and first(t, "last_season") == 2024)

    print("\n=== S9 refusal first")
    s = Session(res, logger)
    t = say(s, "What is the salary of Max Verstappen?")
    check("refusal without trace", t.kind == "refusal" and not t.has_trace)

    # log check
    with open(logger.path, encoding="utf-8") as f:
        lines = [json.loads(x) for x in f if x.strip()]
    mine = [x for x in lines if x["session_id"] == logger.session_id]
    check(f"every turn logged ({len(mine)} lines, {COUNT[0]} turns)", len(mine) == COUNT[0])
    keys = {"message", "kind", "intent", "entities", "templates", "cypher", "params", "results", "answer", "model", "latency_ms"}
    check("log lines have the required fields", all(keys <= set(x) for x in mine))
    res.close()
    print("\nFAILED:" if FAILS else "\nALL CHECKS PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
