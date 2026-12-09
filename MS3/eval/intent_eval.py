"""Intent classification + entity extraction evaluation (round 2).

Run from the MS3 root:
  python -m eval.intent_eval            dev set only: accuracy of rule / embedding / hybrid + every dev error
  python -m eval.intent_eval --tune     grid search on the DEV set only; writes nlu/intent_params.json
  python -m eval.intent_eval --final    ONE run on the fresh test set; writes eval/results/run2/ and refuses to
                                        overwrite an existing final result (use --force only with a new test set)

All three classifiers go through the same session wrapper (nlu/hybrid.py: IntentPipeline): explicit out-of-scope
gate -> follow-up detector -> no-F1-content gate -> classifier. A row's cache is its prev_intent column (empty =
first message). A prediction is correct only if it equals gold_intent; an abstention (None) counts as wrong.
Round-1 numbers (different test set, old code) are kept in eval/results/run1_baseline/.
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

from nlu.entities import EntityExtractor
from nlu.gazetteer import get_gazetteer, norm
from nlu.hybrid import PARAMS_FILE, IntentPipeline, Params
from nlu.intent_embed import EmbeddingIntentClassifier
from nlu.intents import INTENTS, RuleIntentClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
RUN2 = os.path.join(HERE, "results", "run2")
LABELS = list(INTENTS)
ABSTAIN = "(abstain)"
MODES = ("rule", "embedding", "hybrid")
FOLLOWUP_WEIGHT = 0.2          # tuning objective = 0.8 * overall accuracy + 0.2 * accuracy on rows with a cache


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------- prediction ----------------
class Evaluator:
    def __init__(self):
        self.g = get_gazetteer()
        self.ext = EntityExtractor(self.g)
        self.rule = RuleIntentClassifier()
        self.emb = EmbeddingIntentClassifier(self.ext)

    def prepare(self, rows):
        """Entities + all scores per row, computed once."""
        pipe = IntentPipeline(self.rule, self.emb, "hybrid", Params())
        out = []
        for r in rows:
            e = self.ext.extract(r["question"])
            out.append({"row": r, "ents": e, "feats": pipe.features(r["question"], e)})
        return out

    def run(self, prepared, mode, params):
        pipe = IntentPipeline(self.rule, self.emb, mode, params)
        preds = []
        for p in prepared:
            label, source = pipe.predict(p["row"]["question"], p["ents"], p["row"]["prev_intent"] or None, p["feats"])
            preds.append((label or ABSTAIN, source))
        return preds


def metrics(prepared, preds):
    rows = [p["row"] for p in prepared]
    ok = [pr[0] == r["gold_intent"] for r, pr in zip(rows, preds)]
    answered = [pr[0] != ABSTAIN for pr in preds]
    cache_idx = [i for i, r in enumerate(rows) if r["prev_intent"]]
    m = {"n": len(rows), "accuracy": round(float(np.mean(ok)), 3),
         "abstentions": int(len(rows) - sum(answered)),
         "coverage": round(sum(answered) / len(rows), 3),
         "selective_accuracy": round(sum(o for o, a in zip(ok, answered) if a) / max(1, sum(answered)), 3),
         "wrong_answers": int(sum(a and not o for o, a in zip(ok, answered))),
         "with_cache": {"n": len(cache_idx),
                        "accuracy": round(float(np.mean([ok[i] for i in cache_idx])), 3) if cache_idx else None},
         "by_kind": {}}
    for kind in sorted({r["kind"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
        m["by_kind"][kind] = {"n": len(idx), "accuracy": round(float(np.mean([ok[i] for i in idx])), 3)}
    sources = {}
    for _, s in preds:
        sources[s] = sources.get(s, 0) + 1
    m["decided_by"] = sources
    return m


def objective(m):
    fu = m["with_cache"]["accuracy"] or 0.0
    return (1 - FOLLOWUP_WEIGHT) * m["accuracy"] + FOLLOWUP_WEIGHT * fu


# ---------------- tuning grid (dev only) ----------------
def grid(mode):
    fu = [2, 3, 4]
    if mode == "rule":
        for rm, rmg, f in itertools.product([2, 3, 4], [1, 2], fu):
            yield Params(rule_min=rm, rule_margin=rmg, followup_kw=f)
    elif mode == "embedding":
        for em, emg, f in itertools.product(np.round(np.arange(0.35, 0.701, 0.05), 2),
                                            np.round(np.arange(0.02, 0.101, 0.02), 2), fu):
            yield Params(emb_min=float(em), emb_margin=float(emg), followup_kw=f)
    else:
        for hm, hmg, em, emg, f in itertools.product([3, 4, 5, 6], [1, 2, 3],
                                                    np.round(np.arange(0.35, 0.701, 0.05), 2),
                                                    np.round(np.arange(0.02, 0.101, 0.02), 2), fu):
            yield Params(hybrid_rule_min=hm, hybrid_rule_margin=hmg, emb_min=float(em), emb_margin=float(emg),
                         followup_kw=f)


def tune(ev, dev_prep):
    os.makedirs(RUN2, exist_ok=True)
    best_all, log = {}, []
    default = Params()
    for mode in MODES:
        best = None
        for p in grid(mode):
            m = metrics(dev_prep, ev.run(dev_prep, mode, p))
            # prefer: objective, then fewer confident wrong answers, then settings closest to the defaults
            dist = abs(p.emb_min - default.emb_min) + abs(p.emb_margin - default.emb_margin)
            key = (round(objective(m), 4), -m["wrong_answers"], -dist)
            log.append({"mode": mode, **p.to_dict(), "objective": round(objective(m), 4), "accuracy": m["accuracy"],
                        "with_cache_accuracy": m["with_cache"]["accuracy"], "abstentions": m["abstentions"],
                        "wrong_answers": m["wrong_answers"]})
            if best is None or key > best[0]:
                best = (key, p, m)
        best_all[mode] = best[1].to_dict()
        print(f"{mode:9s} best dev: acc {best[2]['accuracy']:.3f}  with-cache {best[2]['with_cache']['accuracy']}  "
              f"abstain {best[2]['abstentions']}  wrong {best[2]['wrong_answers']}  params {best[1].to_dict()}")
    with open(PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(best_all, f, indent=2)
    with open(os.path.join(RUN2, "tuning_dev.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(log)
    print(f"wrote {os.path.relpath(PARAMS_FILE)} and eval/results/run2/tuning_dev.csv ({len(log)} settings)")


# ---------------- outputs ----------------
def save_confusion(prepared, preds, path_base, title):
    cols = LABELS + [ABSTAIN]
    m = np.zeros((len(LABELS), len(cols)), dtype=int)
    for p, pr in zip(prepared, preds):
        m[LABELS.index(p["row"]["gold_intent"]), cols.index(pr[0])] += 1
    with open(path_base + ".csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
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
    fig.savefig(path_base + ".png", dpi=130)
    plt.close(fig)


def check_entities(spec, e, g):
    """spec like 'driver=Norris;years=2019-2021;ambiguous=driver'. Returns the failed items."""
    fails, want_drivers = [], []
    if not spec:
        return fails
    for part in spec.split(";"):
        key, _, val = part.partition("=")
        if key == "driver":
            want_drivers.append(val)
        elif key == "constructor" and not (e.constructor and val.lower() in norm(g.constructor_name[e.constructor])):
            fails.append(part)
        elif key == "circuit" and not (e.circuit and val.lower() in norm(g.circuit_name[e.circuit])):
            fails.append(part)
        elif key == "gp" and not (e.gp and val.lower() in e.gp.lower()):
            fails.append(part)
        elif key == "years":
            a, _, b = val.partition("-")
            if (e.year_from, e.year_to) != (int(a), int(b or a)):
                fails.append(part)
        elif key == "grid" and e.grid != int(val):
            fails.append(part)
        elif key == "quali" and e.quali_pos != int(val):
            fails.append(part)
        elif key == "ambiguous" and not (e.ambiguous_driver and not e.drivers):
            fails.append(part)
    got = [norm(g.driver_name[d]) for d in e.drivers]
    for w in want_drivers:
        if not any(norm(w) in n for n in got):
            fails.append(f"driver={w}")
    if want_drivers and len(got) != len(want_drivers):
        fails.append(f"driver count {len(got)}!={len(want_drivers)}")
    return fails


def entity_report(ev, prepared):
    errs, total = [], 0
    for p in prepared:
        r = p["row"]
        if not r["entity_check"]:
            continue
        total += 1
        fails = check_entities(r["entity_check"], p["ents"], ev.g)
        if fails:
            errs.append([r["id"], r["question"], r["entity_check"], "; ".join(fails), p["ents"].masked])
    return {"checked": total, "all_correct": total - len(errs),
            "accuracy": round((total - len(errs)) / max(1, total), 3)}, errs


def print_errors(prepared, preds_by_mode, only_mode=None):
    for i, p in enumerate(prepared):
        r = p["row"]
        got = {m: preds_by_mode[m][i] for m in preds_by_mode}
        modes = [only_mode] if only_mode else list(got)
        if any(got[m][0] != r["gold_intent"] for m in modes):
            cache = f" (cache: {r['prev_intent']})" if r["prev_intent"] else ""
            print(f"{r['id']} [{r['kind']}] {r['question']}{cache}\n    gold={r['gold_intent']} | "
                  + " | ".join(f"{m}={got[m][0]}/{got[m][1]}" for m in got) + f"\n    masked: {p['ents'].masked}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--test-out", metavar="DIR", help="step 7d: evaluate the frozen intent_test_set with the CURRENT code and "
                    "params, write the --final files into DIR (a reference run, not a tuning step); refuses a non-empty DIR")
    ap.add_argument("--errors", choices=MODES, default="hybrid", help="dev errors to list (default hybrid)")
    a = ap.parse_args()

    ev = Evaluator()
    dev_prep = ev.prepare(load("intent_dev_set.csv"))
    if a.tune:
        tune(ev, dev_prep)
        return 0

    params = {m: Params.load(m) for m in MODES}
    dev_preds = {m: ev.run(dev_prep, m, params[m]) for m in MODES}
    dev_metrics = {m: metrics(dev_prep, dev_preds[m]) for m in MODES}

    if not a.final and not a.test_out:
        print_errors(dev_prep, dev_preds, a.errors)
        for m in MODES:
            d = dev_metrics[m]
            print(f"DEV {m:9s} acc {d['accuracy']:.3f}  with-cache {d['with_cache']['accuracy']}  "
                  f"abstain {d['abstentions']}  wrong {d['wrong_answers']}  by kind "
                  + ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in d["by_kind"].items()))
        ents, _ = entity_report(ev, dev_prep)
        print("DEV entities:", ents)
        return 0

    # ---------- final: once, on the fresh test set ----------
    outdir = os.path.abspath(a.test_out) if a.test_out else RUN2
    out_json = os.path.join(outdir, "test_results.json")
    if a.test_out and os.path.isdir(outdir) and os.listdir(outdir):
        print(f"{a.test_out} is not empty: refusing to overwrite a reference run.")
        return 1
    if os.path.exists(out_json) and not a.force:
        print(f"{os.path.relpath(out_json)} already exists: the test set has been evaluated. Refusing to rerun "
              "(use --force only with a new, unseen test set).")
        return 1
    os.makedirs(outdir, exist_ok=True)
    test_prep = ev.prepare(load("intent_test_set.csv"))
    test_preds = {m: ev.run(test_prep, m, params[m]) for m in MODES}
    res = {"run_at": time.strftime("%Y-%m-%d %H:%M"), "params": {m: params[m].to_dict() for m in MODES},
           "dev": dev_metrics, "test": {m: metrics(test_prep, test_preds[m]) for m in MODES}}
    for m in MODES:
        save_confusion(test_prep, test_preds[m], os.path.join(outdir, f"confusion_test_{m}"),
                       f"{m}: fresh test set (n={len(test_prep)})")
    with open(os.path.join(outdir, "test_predictions.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "kind", "question", "prev_intent", "gold"] + [f"{m}" for m in MODES]
                   + [f"{m}_source" for m in MODES] + ["masked"])
        for i, p in enumerate(test_prep):
            r = p["row"]
            w.writerow([r["id"], r["kind"], r["question"], r["prev_intent"], r["gold_intent"]]
                       + [test_preds[m][i][0] for m in MODES] + [test_preds[m][i][1] for m in MODES]
                       + [p["ents"].masked])
    ents, errs = entity_report(ev, test_prep)
    res["test_entities"] = ents
    with open(os.path.join(outdir, "test_entity_errors.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "question", "expected", "failed", "masked"])
        w.writerows(errs)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for m in MODES:
        t = res["test"][m]
        print(f"TEST {m:9s} acc {t['accuracy']:.3f}  with-cache {t['with_cache']['accuracy']}  abstain {t['abstentions']}"
              f"  wrong {t['wrong_answers']}  by kind " + ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in t["by_kind"].items()))
    print("TEST entities:", ents)
    print_errors(test_prep, test_preds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
