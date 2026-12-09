"""Step 7d: intent accuracy of the CURRENT system on eval/qa_dev_set.csv (dev only, never the test set).

    python -m eval.qa_dev_eval --out eval/results/run2/dev_before/qa_dev

Every row is asked in a fresh Session (empty entity cache), through the same pipeline as the chat and as
eval/qa_eval.py, with no language model. It records turn.intent, turn.source and turn.kind, and reports accuracy overall,
per failure_type and on the 'regression' rows. A turn with no intent (rephrase) counts as wrong, as in protocol 2.1.
Needs Neo4j (the pipeline builds its graph connection), although no template result is scored here.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV_SET = os.path.join(ROOT, "eval", "qa_dev_set.csv")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, ROOT)
    from session.pipeline import Resources, Session

    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", "nlu", "kg", "session", "llm"))
    with open(DEV_SET, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    try:
        res = Resources()
        res.graph.run("RETURN 1 AS ok", {})
    except Exception as err:                       # noqa: BLE001
        sys.exit(f"STOP: cannot start the pipeline or reach Neo4j ({type(err).__name__}). Nothing was written.")
    Session(res, logger=False).handle("Which circuit hosted the 2018 Spanish Grand Prix?")     # warm-up, discarded

    per_item = []
    for r in rows:
        turn = Session(res, logger=False).handle(r["question"])
        per_item.append({"id": r["id"], "question": r["question"], "failure_type": r["failure_type"],
                         "gold_intent": r["intent"], "pred_intent": turn.intent or "", "source": turn.source or "",
                         "turn_kind": turn.kind, "ok": (turn.intent or "") == r["intent"]})
    res.close()

    def acc(items):
        return {"n": len(items), "correct": sum(i["ok"] for i in items),
                "accuracy": round(sum(i["ok"] for i in items) / max(1, len(items)), 3)}

    types = sorted({i["failure_type"] for i in per_item})
    summary = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "nlu_kg_session_llm_dirty": dirty,
               "overall": acc(per_item),
               "targeted_T1_T7": acc([i for i in per_item if i["failure_type"] != "regression"]),
               "regression": acc([i for i in per_item if i["failure_type"] == "regression"]),
               "by_failure_type": {t: acc([i for i in per_item if i["failure_type"] == t]) for t in types}}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "per_item.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_item[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(per_item)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    for i in per_item:
        if not i["ok"]:
            print(f"WRONG {i['id']} [{i['failure_type']}] gold={i['gold_intent']} pred={i['pred_intent'] or None}/{i['source']} "
                  f"kind={i['turn_kind']}: {i['question']}")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("run_at",)}, indent=1))


if __name__ == "__main__":
    main()
