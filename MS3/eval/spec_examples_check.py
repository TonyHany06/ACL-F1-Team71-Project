"""Spec-examples check (step 8): python -m eval.spec_examples_check

Two new phrasings of every example question type of spec section 2a (eval/spec_examples.csv) plus the two qualitative-sheet
items w12 and w19, each run through session/pipeline.py (hybrid, a fresh session per row, direct reading: NO language model
is called). Needs Neo4j running. Nothing is fixed: this script only measures and diagnoses.

Pass = intent equals the expected intent AND the turn is an answer AND at least one expected template ran AND the first
rows are not empty. For every row the diagnostics are saved (entities found, rule scores, embedding top two, templates, row
counts, column names) so that a failure can be assigned to a stage:
  intent   - the predicted intent differs from the expected one
  entity   - the intent is right but the entities are missing / ambiguous / wrong, so the turn asks or refuses
  plan     - intent and entities are fine but a different template than expected was chosen
  query    - the template ran and returned no rows
Options (step 9, post-evaluation fix; the defaults reproduce the original run):
    --csv FILE   questions to run (default eval/spec_examples.csv; the holdout is eval/spec_examples_holdout.csv)
    --out DIR    output folder (default eval/results/spec_examples); an out_of_scope question passes when the turn is a refusal
Output: results.csv, diagnostics.json in the output folder, stdout.txt (written by the shell redirect, see README)."""
import csv
import argparse
import difflib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "spec_examples")
OVERLAP_SETS = ["qa_test_set.csv", "qa_dev_set.csv", "intent_dev_set.csv", "intent_test_set.csv", "qualitative_questions.csv",
                "spec_examples.csv", "spec_examples_holdout.csv"]
LIMIT = 0.8


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def overlap(rows, own):
    ref = [(n, r["question"].lower()) for n in OVERLAP_SETS if n != own for r in read(os.path.join(HERE, n))]
    res = {}
    for r in rows:
        q = r["question"].lower()
        res[r["id"]] = max((difflib.SequenceMatcher(None, q, t).ratio(), n) for n, t in ref)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE, "spec_examples.csv"))
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    rows = read(args.csv)
    ov = overlap(rows, os.path.basename(args.csv))
    print(f"commit {subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE, text=True).strip()}")
    for r in rows:                                   # w12 / w19 are existing questions on purpose: overlap is expected
        flag = "" if r["id"].startswith("w") or ov[r["id"]][0] < LIMIT else "  TOO CLOSE"
        print(f"overlap {r['id']}: {ov[r['id']][0]:.2f} ({ov[r['id']][1]}){flag}")
        if flag:
            sys.exit("STOP: a new phrasing is too close to an existing question. Nothing was run.")

    from session.pipeline import Resources, Session
    res = Resources()
    res.graph.run("RETURN 1 AS ok", {})
    Session(res, logger=False).handle("Which circuit hosted the 2018 Spanish Grand Prix?")     # warm-up

    results, diag = [], {}
    for r in rows:
        s = Session(res, logger=False)
        ents = res.ext.extract(r["question"])
        feats = res.pipe.features(r["question"], ents)
        rule_sorted = sorted(feats["rule_scores"].items(), key=lambda kv: -kv[1])[:3]
        emb_sorted = sorted((feats["emb_scores"] or {}).items(), key=lambda kv: -kv[1])[:2]
        try:
            turn = s.handle(r["question"])
        except Exception as err:                     # noqa: BLE001
            turn = None
            err_text = f"{type(err).__name__}: {err}"
        expected = r["expected_templates"].split(";")
        if turn is None:
            kind, intent, tmpl, counts, cols, stage, cause = "exception", None, [], [], [], "exception", err_text
            ok = False
        else:
            kind, intent = turn.kind, turn.intent
            tmpl = [x.template_id for x in turn.results]
            counts = [len(x.rows) for x in turn.results]
            cols = list(turn.results[0].rows[0].keys()) if turn.results and turn.results[0].rows else []
            if r["intent"] == "out_of_scope":
                ok = intent == "out_of_scope" and kind == "refusal"
            else:
                ok = intent == r["intent"] and kind == "answer" and any(t in expected for t in tmpl) and bool(counts) and counts[0] > 0
            stage, cause = "", ""
            if not ok:
                if intent != r["intent"]:
                    stage = "intent"
                    cause = f"predicted {intent} by {turn.source}; rule top3 {rule_sorted}; embedding top2 {[(k, round(v, 3)) for k, v in emb_sorted]}"
                elif kind in ("clarify", "rephrase", "refusal") and r["intent"] != "out_of_scope":
                    stage, cause = "entity", f"turn kind {kind}: {turn.answer[:120]}"
                elif not any(t in expected for t in tmpl):
                    stage, cause = "plan", f"templates run {tmpl}, expected one of {expected}"
                else:
                    stage, cause = "query", f"kind {kind}; row counts {counts}"
        results.append({"id": r["id"], "spec_type": r["spec_type"], "question": r["question"], "expected_intent": r["intent"],
                        "intent": intent, "source": getattr(turn, "source", ""), "kind": kind, "templates": ";".join(tmpl),
                        "row_counts": ";".join(map(str, counts)), "pass": "PASS" if ok else "FAIL", "stage": stage, "cause": cause,
                        "columns": ";".join(cols), "overlap_max": round(ov[r["id"]][0], 2)})
        diag[r["id"]] = {"question": r["question"], "entities": turn.entities if turn else None, "slots": turn.slots if turn else None,
                         "rule_scores_top3": rule_sorted, "embedding_top2": emb_sorted,
                         "first_rows": [x.rows[:3] for x in turn.results] if turn else None,
                         "answer": turn.answer if turn else None}
        print(f"{r['id']:4} {results[-1]['pass']}  {kind:8} {str(intent):24} {';'.join(tmpl):28} rows={counts}  {r['question']}")
    res.close()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    with open(os.path.join(args.out, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=1, ensure_ascii=False, default=str)
    npass = lambda xs: sum(x["pass"] == "PASS" for x in xs)
    sheet = [x for x in results if x["id"].startswith("w")]
    other = [x for x in results if not x["id"].startswith("w")]
    print(f"\n{len(other)} spec-type rows: {npass(other)} pass" + (f"; w-rows: {npass(sheet)}/{len(sheet)} pass" if sheet else ""))


if __name__ == "__main__":
    main()
