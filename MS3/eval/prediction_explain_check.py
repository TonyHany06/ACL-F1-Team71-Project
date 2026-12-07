"""Checks for the prediction explanation: python -m eval.prediction_explain_check   (exit 1 on any FAIL)
SHAP + LIME with the MS1 setup, pre-race graph facts (strictly before the race), the written explanation (cached LLM response,
so reruns are identical) and the automatic text checks. Needs Neo4j. Without GROQ_API_KEY the LLM checks are skipped and the
fallback path is tested. Never retrains the model."""
import os
import sys
from unittest import mock

import numpy as np
import pandas as pd

from kg.db import Graph
from kg.retrieval import Retriever
from llm import clients
from prediction import explain as ex_mod
from prediction.bundle import load_bundle
from prediction.explain import explain, top_contributions
from prediction.explanation_prompt import (causal_words, explain_in_words, features_named, invented_numbers, leaning_verbs, normalise,
                                           plain_reading)
from prediction.facts import pre_race_facts
from prediction.features import feature_table, lookup_features
from prediction.predict import InvalidInput
from nlu.gazetteer import get_gazetteer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MODEL = "gpt-oss-20b"
FAILS = []


def check(name, ok):
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILS.append(name)


def pick_cases(b, t):
    test = t[t.split == "test"].copy()
    test["p"] = b.model.predict_proba(test[b.features])[:, 1]
    races = pd.read_csv("data/races.csv")
    abu = int(races[(races.year == 2024) & (races.name == "Abu Dhabi Grand Prix")].raceId.iloc[0])
    tp = test[(test.p >= b.threshold) & (test.podium == 1)].sort_values("p")
    tn = test[(test.p < b.threshold) & (test.podium == 0) & test.grid.between(6, 10)].sort_values("p")
    fp = test[(test.p >= b.threshold) & (test.podium == 0)].sort_values("p")
    fn = test[(test.p < b.threshold) & (test.podium == 1)].sort_values("p")
    first = t[t.drv_prior_races == 0]
    first = first[first.drv_avg_finish_last5.isna()].sort_index()
    return [("check case: predicted podium", (abu, 846)),
            ("typical predicted podium", tp.index[len(tp) // 2]),
            ("typical predicted non-podium", tn.index[len(tn) // 2]),
            ("false positive (predicted podium, no podium)", fp.index[-1]),
            ("missed podium (predicted no podium, podium)", fn.index[0]),
            ("first race (unknown history)", first.index[-1])]


def main():
    clients.load_env_file()
    have_key = bool(os.environ.get("GROQ_API_KEY"))
    b = load_bundle()
    t = feature_table()
    g = get_gazetteer()
    graph = Graph()
    ret = Retriever(graph)
    try:
        graph.ping()
    except Exception as err:
        print("Neo4j is not reachable:", type(err).__name__, "- start the 'ACL Project' instance and rerun.")
        sys.exit(1)
    print(f"LLM key present: {'yes' if have_key else 'no (LLM checks skipped, fallback tested)'}   model: {MODEL}")

    print("\n=== 1. invalid input never reaches SHAP or LIME")
    rec = {k: v for k, v in b.raw["check"]["record"].items() if k != "grid_minus_quali"}
    with mock.patch.object(ex_mod, "shap_explain", side_effect=AssertionError("reached SHAP")), \
            mock.patch.object(ex_mod, "lime_explain", side_effect=AssertionError("reached LIME")):
        try:
            explain({**rec, "gap_to_pole_pct": 52})
            check("invalid input refused before SHAP/LIME", False)
        except InvalidInput as err:
            check(f"invalid input refused before SHAP/LIME ({err})", True)

    print("\n=== 2. cases")
    for label, key in pick_cases(b, t):
        rid, drv = key
        L = lookup_features(drv, rid)
        values = L["values"]
        r = explain(values)
        r2 = explain(values)
        name = f"{g.driver_name[drv]}"
        race = g.race_label(rid)
        pos, neg = top_contributions(r["shap"], 3)
        top3 = sorted(r["shap"]["contributions_pp"].items(), key=lambda z: -abs(z[1]))[:3]
        print(f"\n  --- {label}: {name}, {race}")
        print(f"  probability {r['probability']:.3f}, threshold {r['threshold']:.4f} -> {'PODIUM' if r['is_podium'] else 'no podium'}; "
              f"actual finish {L['actual']}")
        print("  SHAP top 3 (pp): " + ", ".join(f"{f} {v:+.1f}" for f, v in top3) + f"   base {r['shap']['base_value']:.3f}")
        if r["lime"]:
            print("  LIME top 3 (pp): " + ", ".join(f"{c['condition']} {c['weight_pp']:+.1f}" for c in r["lime"][:3]))
        else:
            print("  LIME top 3: unavailable -> " + r["lime_message"])
        print(f"  time: SHAP {r['seconds']['shap']:.2f} s, LIME " + (f"{r['seconds']['lime']:.2f} s" if r["seconds"]["lime"] else "n/a"))
        check(f"SHAP additivity: base + sum = probability (difference {r['shap']['additivity_error']:.1e})",
              abs(r["shap"]["additivity_error"]) < 1e-6)
        d_shap = max(abs(r["shap"]["contributions_pp"][f] - r2["shap"]["contributions_pp"][f]) for f in b.features)
        d_lime = (max(abs(a["weight_pp"] - c["weight_pp"]) for a, c in zip(r["lime"], r2["lime"]))
                  if r["lime"] else 0.0)
        print(f"  repeat run: max difference SHAP {d_shap:.1e} pp, LIME {d_lime:.1e} pp")
        check("same input twice -> identical SHAP and LIME", d_shap == 0 and d_lime == 0
              and ([c["condition"] for c in r["lime"]] == [c["condition"] for c in r2["lime"]] if r["lime"] else True))
        unknown = any(v is None for v in values.values())
        check("LIME only when all values are known (first-race rows: SHAP only + plain message)",
              (r["lime"] is None and bool(r["lime_message"])) if unknown else (r["lime"] is not None and len(r["lime"]) == 8))

        facts = pre_race_facts(ret, drv, rid, L["meta"]["constructorId"])
        dates = [row["latest_race_date"] for f in facts["facts"] for row in f["rows"]]
        check(f"facts strictly before {facts['race_date']} (latest dates in rows: {sorted(set(dates))})",
              all(d < facts["race_date"] for d in dates))
        for f in facts["facts"]:
            print(f"    {f['template']}: " + (str(f["rows"][0]) if f["rows"] else f"NOT AVAILABLE ({f['note']})"))

        # written explanation
        if have_key:
            out = explain_in_words(r, name, race, facts, MODEL)
            print(f"  explanation ({'cached' if out['cached'] else 'fresh'}, {out['latency_ms']} ms, "
                  f"{out['input_tokens']}/{out['output_tokens']} tokens, error={out['error']}):")
            print("    " + out["text"].replace("\n", "\n    "))
            check(f"model call succeeded (error={out['error']}, reason={out['reason']})", out["error"] is None)
            if out["error"]:
                continue                                     # the plain reading is not the model's text: no text checks on it
            text = normalise(out["text"])
            check(f"no causal words {causal_words(text)}", not causal_words(text))
            check("contributions are worded as associations ('associates ... with')", "associat" in text.lower())
            print(f"  warning (not a failure): causal-leaning verbs used: {leaning_verbs(text)}")
            inv = invented_numbers(text, out["data_block"])
            check(f"no number outside the input {inv}", not inv)
            named = features_named(text)
            given = {f for f, _ in pos + neg}                # the strongest positive and negative contributions the prompt gives
            top6_abs = {f for f, _ in sorted(r["shap"]["contributions_pp"].items(), key=lambda z: -abs(z[1]))[:6]}
            glob = {x["feature"] for x in r["global_top"]}
            print(f"  features named: {named}")
            print(f"    among the strongest local contributions given (3 up + 3 down): {len([f for f in named if f in given])}/{len(named)};"
                  f" among the 6 largest |SHAP|: {len([f for f in named if f in top6_abs])}/{len(named)};"
                  f" global findings only: {[f for f in named if f not in given and f in glob]}")
            check("every named feature is one of the strongest local contributions given, or a stated global finding",
                  all(f in given or f in glob for f in named))
            check("probability and threshold stated, estimate not certainty",
                  f"{r['probability'] * 100:.1f}%" in text and "estimate" in text.lower() and "threshold" in text.lower())
        else:
            print("  (LLM checks skipped: no key)")

    print("\n=== 3. leakage control on the check race (graph)")
    rid, drv = pick_cases(b, t)[0][1]
    race = g.race_row(rid)
    cons = lookup_features(drv, rid)["meta"]["constructorId"]
    strict = {f["template"]: f["rows"][0] for f in pre_race_facts(ret, drv, rid, cons)["facts"] if f["rows"]}
    incl = ret.run_template("pre_driver_season", {"driver_id": drv, "season": int(race["year"]), "before_date": "2024-12-09"},
                            with_graph=False).rows[0]
    print(f"  Norris {race['year']} season before the race: {strict['pre_driver_season']}")
    print(f"  same query with the cut-off moved one day after the race: {incl}")
    check("moving the cut-off past the race adds exactly that race (strict excludes it)",
          incl["races_so_far"] == strict["pre_driver_season"]["races_so_far"] + 1
          and strict["pre_driver_season"]["latest_race_date"] < str(race["date"])[:10] <= incl["latest_race_date"])

    print("\n=== 4. fallback when the model call fails (key removed)")
    r = explain(lookup_features(drv, rid)["values"])
    facts = pre_race_facts(ret, drv, rid, cons)
    env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
    with mock.patch.dict(os.environ, env, clear=True), mock.patch("llm.clients.load_env_file"), \
            mock.patch("llm.answer._load_cache", return_value={}), mock.patch("llm.answer._save_cache"):
        out = explain_in_words(r, "Lando Norris", "2024 Abu Dhabi Grand Prix", facts, MODEL, use_cache=False)
    check("error is exactly 'API connection error'", out["error"] == "API connection error")
    check("text = plain reading of the numbers (no model)",
          out["fallback_used"] and out["text"] == plain_reading(r, "Lando Norris", "2024 Abu Dhabi Grand Prix", facts)
          and "70.8%" in out["text"])
    print("    " + out["text"].replace("\n", "\n    "))

    graph.close()
    print("\nFAILED:" if FAILS else "\nALL CHECKS PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
