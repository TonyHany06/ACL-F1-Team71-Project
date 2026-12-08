"""Guard against test leakage: python -m eval.check_question_overlap [file.csv]   (default: eval/qualitative_questions.csv)
For every question in the file, the highest difflib ratio (lower-cased) against every question in eval/qa_test_set.csv,
eval/intent_dev_set.csv and eval/intent_test_set.csv is printed. Exit 1 if any ratio is 0.8 or more. String comparison only:
no pipeline, no model, no network."""
import csv
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = ["qa_test_set.csv", "intent_dev_set.csv", "intent_test_set.csv"]
LIMIT = 0.8


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "qualitative_questions.csv")
    ref = [(name, r["question"]) for name in REFERENCE for r in read(os.path.join(HERE, name))]
    bad = 0
    for row in read(target):
        q = row["question"].lower()
        best = max(((difflib.SequenceMatcher(None, q, text.lower()).ratio(), name, text) for name, text in ref))
        flag = "TOO CLOSE" if best[0] >= LIMIT else "ok"
        bad += best[0] >= LIMIT
        print(f"{row['id']}  max ratio {best[0]:.2f}  {flag}  closest: [{best[1]}] {best[2]}")
    print(f"\n{bad} row(s) at or above {LIMIT}" if bad else f"\nall rows below {LIMIT}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
