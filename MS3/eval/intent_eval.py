"""Intent classification + entity extraction evaluation.

Run from the MS3 root:  python -m eval.intent_eval

- Tunes the embedding classifier's MIN_SCORE / MARGIN on eval/intent_dev_set.csv only.
- Reports both classifiers on eval/intent_test_set.csv (never used for tuning).
- Follow-up rows: when the classifier has no confident intent, the session keeps the previous intent
  (that is the session rule), so the row counts as correct if that previous intent equals the gold intent.
- Any other row where the classifier abstains (None) counts as wrong (the user would get a rephrase request).
- Writes eval/results/: intent_eval.json, confusion_*.csv/png, intent_errors.csv, entity_errors.csv.
"""
import csv
import json
import os
import re
import sys

import numpy as np

from nlu.entities import EntityExtractor
from nlu.gazetteer import get_gazetteer, norm
from nlu.intent_embed import EmbeddingIntentClassifier, decide
from nlu.intents import INTENTS, RuleIntentClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
LABELS = list(INTENTS)
ABSTAIN = "(abstain)"


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def final_label(pred, row):
    """Apply the session rule for follow-ups; return the label that would drive retrieval, or ABSTAIN."""
    if pred is None:
        if row["kind"] == "follow_up" and row["prev_intent"]:
            return row["prev_intent"]
        return ABSTAIN
    return pred


def accuracy(rows, preds):
    return sum(final_label(p, r) == r["gold_intent"] for r, p in zip(rows, preds)) / len(rows)


def confusion(rows, preds):
    cols = LABELS + [ABSTAIN]
    m = np.zeros((len(LABELS), len(cols)), dtype=int)
    for r, p in zip(rows, preds):
        m[LABELS.index(r["gold_intent"]), cols.index(final_label(p, r))] += 1
    return m, cols


def save_confusion(m, cols, name, title):
    with open(os.path.join(OUT, f"confusion_{name}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold \\ predicted"] + cols)
        for lab, row in zip(LABELS, m):
            w.writerow([lab] + list(row))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"confusion_{name}.png"), dpi=130)
    plt.close(fig)


# ---------------- entity check ----------------
def check_entities(spec, e, g):
    """spec like 'driver=Norris;years=2019-2021;ambiguous=driver'. Returns a list of failed items."""
    fails = []
    if not spec:
        return fails
    want_drivers = []
    for part in spec.split(";"):
        key, _, val = part.partition("=")
        if key == "driver":
            want_drivers.append(val)
        elif key == "constructor":
            if not (e.constructor and val.lower() in norm(g.constructor_name[e.constructor])):
                fails.append(part)
        elif key == "circuit":
            if not (e.circuit and val.lower() in norm(g.circuit_name[e.circuit])):
                fails.append(part)
        elif key == "gp":
            if not (e.gp and val.lower() in e.gp.lower()):
                fails.append(part)
        elif key == "years":
            a, _, b = val.partition("-")
            if (e.year_from, e.year_to) != (int(a), int(b or a)):
                fails.append(part)
        elif key == "grid":
            if e.grid != int(val):
                fails.append(part)
        elif key == "quali":
            if e.quali_pos != int(val):
                fails.append(part)
        elif key == "ambiguous":
            if not (e.ambiguous_driver and not e.drivers):
                fails.append(part)
    got = [norm(g.driver_name[d]) for d in e.drivers]
    for w in want_drivers:
        if not any(norm(w) in n for n in got):
            fails.append(f"driver={w}")
    if want_drivers and len(got) != len(want_drivers):
        fails.append(f"driver count {len(got)}!={len(want_drivers)}")
    return fails


def main():
    os.makedirs(OUT, exist_ok=True)
    dev, test = load("intent_dev_set.csv"), load("intent_test_set.csv")
    g = get_gazetteer()
    ext = EntityExtractor(g)
    rule = RuleIntentClassifier()
    emb = EmbeddingIntentClassifier()

    def prep(rows):
        ents = [ext.extract(r["question"]) for r in rows]
        gate = [rule.is_out_of_scope(r["question"], e) for r, e in zip(rows, ents)]
        rule_pred = [rule.predict(r["question"], e)[0] for r, e in zip(rows, ents)]
        sims = [emb.intent_scores(r["question"]) for r in rows]
        return ents, gate, rule_pred, sims

    dev_p, test_p = prep(dev), prep(test)

    # ----- tune MIN_SCORE / MARGIN on the dev set only -----
    best = None
    grid_res = []
    for ms in np.arange(0.20, 0.71, 0.05):
        for mg in np.arange(0.0, 0.121, 0.01):
            preds = [decide(s, gt, ms, mg)[0] for s, gt in zip(dev_p[3], dev_p[1])]
            acc = accuracy(dev, preds)
            n_abs = sum(final_label(p, r) == ABSTAIN for r, p in zip(dev, preds))
            grid_res.append((round(float(ms), 2), round(float(mg), 2), acc, n_abs))
            key = (acc, -n_abs, -abs(ms - 0.45))      # prefer accuracy, then fewer abstentions, then near default
            if best is None or key > best[0]:
                best = (key, float(ms), float(mg))
    _, tuned_ms, tuned_mg = best
    with open(os.path.join(OUT, "embedding_tuning_dev.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["min_score", "margin", "dev_accuracy", "dev_abstentions"])
        w.writerows(grid_res)

    # ----- evaluate on dev (rule) and test (all) -----
    results = {"tuned": {"min_score": round(tuned_ms, 2), "margin": round(tuned_mg, 2)}}
    configs = {
        "rule": lambda p: p[2],
        "embedding_default": lambda p: [decide(s, gt)[0] for s, gt in zip(p[3], p[1])],
        "embedding_tuned": lambda p: [decide(s, gt, tuned_ms, tuned_mg)[0] for s, gt in zip(p[3], p[1])],
    }
    test_preds = {}
    for name, fn in configs.items():
        dpred, tpred = fn(dev_p), fn(test_p)
        test_preds[name] = tpred
        m, cols = confusion(test, tpred)
        save_confusion(m, cols, name, f"{name}: test set (n={len(test)})")
        by_kind = {}
        for kind in sorted({r["kind"] for r in test}):
            idx = [i for i, r in enumerate(test) if r["kind"] == kind]
            by_kind[kind] = {"n": len(idx),
                             "accuracy": round(sum(final_label(tpred[i], test[i]) == test[i]["gold_intent"] for i in idx) / len(idx), 3)}
        results[name] = {"dev_accuracy": round(accuracy(dev, dpred), 3), "test_accuracy": round(accuracy(test, tpred), 3),
                         "test_abstentions": int(sum(final_label(p, r) == ABSTAIN for r, p in zip(test, tpred))),
                         "test_by_kind": by_kind}

    # ----- errors -----
    with open(os.path.join(OUT, "intent_errors.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "question", "gold", "rule", "embedding_default", "embedding_tuned"])
        for i, r in enumerate(test):
            row = [final_label(test_preds[n][i], r) for n in configs]
            if any(x != r["gold_intent"] for x in row):
                w.writerow([r["id"], r["kind"], r["question"], r["gold_intent"]] + row)

    # ----- entity extraction on test + dev -----
    ent_rows, ent_fail, ent_total = [], 0, 0
    for rows, p in ((dev, dev_p), (test, test_p)):
        for r, e in zip(rows, p[0]):
            if not r["entity_check"]:
                continue
            ent_total += 1
            fails = check_entities(r["entity_check"], e, g)
            if fails:
                ent_fail += 1
                ent_rows.append([r["id"], r["question"], r["entity_check"], "; ".join(fails), json.dumps(e.to_dict())])
    with open(os.path.join(OUT, "entity_errors.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "expected", "failed", "extracted"])
        w.writerows(ent_rows)
    results["entities"] = {"checked": ent_total, "all_correct": ent_total - ent_fail,
                           "accuracy": round((ent_total - ent_fail) / ent_total, 3)}
    results["sizes"] = {"dev": len(dev), "test": len(test)}

    with open(os.path.join(OUT, "intent_eval.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    sys.exit(main())
