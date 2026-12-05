"""Test-set hygiene check: no test question may (almost) equal a classifier example or a dev question.

Entities (drivers, teams, circuits, Grand Prix names, years) are replaced by placeholders first, because the
embedding classifier will see placeholders, so 'Hamilton at Silverstone' and 'Alonso at Monza' are the same sentence.
A test question is flagged when, after masking, difflib ratio >= THRESHOLD against any masked EXAMPLES sentence or
any masked dev question (or an exact match).

Run from the MS3 root:  python -m eval.leakage_check            (exit code 1 if anything is flagged)
"""
import csv
import difflib
import os
import re
import sys

from nlu.gazetteer import get_gazetteer, norm
from nlu.intents import EXAMPLES

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.8
# Tony's own questions that overlap with dev by construction; reported, kept on purpose, never a failure.
KNOWN_OVERLAP = {"u01": "known overlap, tony_written, kept on purpose",
                 "u11": "known overlap, tony_written, kept on purpose"}
YEAR = re.compile(r"^(19[5-9]\d|20[0-4]\d)$")


class Masker:
    def __init__(self, gaz=None):
        self.g = gaz or get_gazetteer()

    def _tag(self, phrase):
        g = self.g
        if phrase in g.constructor_phrases and max(g.constructor_entries.get(c, 0) for c in g.constructor_phrases[phrase]) >= 300:
            return "TEAM"
        if phrase in g.driver_phrases:
            return "DRIVER"
        if phrase in g.constructor_phrases:
            return "TEAM"
        if phrase in g.circuit_phrases:
            return "CIRCUIT"
        if phrase in g.gp_names:
            return "RACE"
        return None

    def mask(self, text):
        t = re.findall(r"[a-z0-9]+", norm(text))
        out, i = [], 0
        while i < len(t):
            if YEAR.match(t[i]):
                out.append("YEAR"); i += 1; continue
            hit = None
            for n in range(5, 0, -1):
                tag = self._tag(" ".join(t[i:i + n])) if i + n <= len(t) else None
                if tag:
                    hit = (tag, n); break
            if hit:
                tag, n = hit
                i += n
                if tag == "RACE" and t[i:i + 2] == ["grand", "prix"]:
                    i += 2
                elif tag == "RACE" and t[i:i + 1] == ["gp"]:
                    i += 1
                if tag == "RACE":
                    out.append("RACE")
                else:
                    out.append(tag)
                continue
            out.append(t[i]); i += 1
        # collapse repeated placeholders ("DRIVER DRIVER" from first + last name)
        res = []
        for w in out:
            if not (res and res[-1] == w and w.isupper()):
                res.append(w)
        return " ".join(res)


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(test_rows, dev_rows, masker, threshold=THRESHOLD):
    refs = [("EXAMPLES:" + label, masker.mask(x)) for label, xs in EXAMPLES.items() for x in xs]
    refs += [("dev:" + r["id"], masker.mask(r["question"])) for r in dev_rows]
    flagged = []
    for r in test_rows:
        m = masker.mask(r["question"])
        best = max(((difflib.SequenceMatcher(None, m, rm).ratio(), src, rm) for src, rm in refs), key=lambda x: x[0])
        if best[0] >= threshold:
            flagged.append((r["id"], r["kind"], r["question"], m, round(best[0], 2), best[1], best[2]))
    return flagged


def main():
    test, dev = load("intent_test_set.csv"), load("intent_dev_set.csv")
    flagged = check(test, dev, Masker())
    known = [f for f in flagged if f[0] in KNOWN_OVERLAP]
    bad = [f for f in flagged if f[0] not in KNOWN_OVERLAP]
    print(f"test rows: {len(test)}  dev rows: {len(dev)}  threshold: ratio >= {THRESHOLD}  "
          f"flagged: {len(bad)}  known overlap: {len(known)}")
    for fid, kind, q, m, ratio, src, rm in bad:
        print(f"FLAGGED {fid} [{kind}] {q}\n    masked : {m}\n    matches: {rm}   ({src}, ratio {ratio})")
    for fid, kind, q, m, ratio, src, rm in known:
        print(f"{fid}: {KNOWN_OVERLAP[fid]} ({q!r} ~ {rm!r}, {src}, ratio {ratio})")
    print("RESULT:", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
