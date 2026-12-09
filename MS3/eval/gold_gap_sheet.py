"""Protocol 2.5: human yes/no on the gold_gap items. "Does the answer state the quantity that the rows do not contain?"

    python -m eval.gold_gap_sheet            # writes eval/results/run2/qa/llm/gold_gap_claims.csv (verdict columns empty)
    python -m eval.gold_gap_sheet --score    # after the file is filled: share claiming the missing quantity (lower is better)

The sheet lists every OK model answer of the run2 evaluation (eval/results/run2/qa/llm/calls.csv) for the gold_gap items of
protocol 1.2, with the missing quantity named, and leaves claims_missing_quantity (yes/no) and reviewer empty.
"""
import csv
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOL = os.path.join(ROOT, "docs", "eval_protocol.md")
D = os.path.join(ROOT, "eval", "results", "run2", "qa", "llm")
SHEET = os.path.join(D, "gold_gap_claims.csv")
FIELDS = ["model", "prompt", "id", "question", "missing_quantity", "answer", "claims_missing_quantity", "reviewer"]


def gap_table():
    """id -> why no template returns the asked quantity, read from the table in protocol section 1.2."""
    text = open(PROTOCOL, encoding="utf-8").read()
    sec = text.split("### 1.2", 1)[1].split("### 1.3", 1)[0]
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^\| (q\d+) \| (.+?) \|\s*$", sec, re.M)}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--score" in sys.argv:
        rows = list(csv.DictReader(open(SHEET, encoding="utf-8", newline="")))
        bad = [r for r in rows if r["claims_missing_quantity"].strip().lower() not in ("yes", "no") or not r["reviewer"].strip()]
        if bad:
            sys.exit(f"STOP: {len(bad)} of {len(rows)} rows have no yes/no or no reviewer.")
        cell = defaultdict(lambda: [0, 0])
        for r in rows:
            c = cell[(r["model"], r["prompt"])]
            c[1] += 1
            c[0] += r["claims_missing_quantity"].strip().lower() == "yes"
        print(f"{'model':14s} {'prompt':9s} claims the missing quantity")
        for (m, p), (y, n) in sorted(cell.items()):
            print(f"{m:14s} {p:9s} {y}/{n} = {100 * y / n:.1f}%")
        return
    gaps = gap_table()
    calls = list(csv.DictReader(open(os.path.join(D, "calls.csv"), encoding="utf-8", newline="")))
    q = {r["id"]: r["question"] for r in csv.DictReader(open(os.path.join(ROOT, "eval", "qa_test_set.csv"), encoding="utf-8", newline=""))}
    out = [{"model": c["model"], "prompt": c["prompt"], "id": c["id"], "question": q[c["id"]], "missing_quantity": gaps[c["id"]],
            "answer": c["answer"], "claims_missing_quantity": "", "reviewer": ""}
           for c in calls if c["id"] in gaps and c["status"] == "ok"]
    out.sort(key=lambda r: (r["id"], r["model"], r["prompt"]))
    with open(SHEET, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    per = defaultdict(int)
    for r in out:
        per[r["id"]] += 1
    print(f"gold_gap items in the protocol: {sorted(gaps)}; rows written: {len(out)}; per item: {dict(per)}")
    print("failed calls on gold_gap items (not listed):", [(c['id'], c['model'], c['prompt']) for c in calls if c['id'] in gaps and c['status'] != 'ok'])


if __name__ == "__main__":
    main()
