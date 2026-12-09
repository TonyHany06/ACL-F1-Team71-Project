"""Protocol sections 4a-4c: explanation cases chosen by the written rule, texts from the four compared models, fidelity.

    python -m eval.explanation_eval --select-only     # print the pool, the two medians and the 5 cases; no model call
    python -m eval.explanation_eval                   # + SHAP/LIME, pre-race facts, 4 models x 5 cases = 20 explanation texts

Selection (protocol 4a, fixed before any case was chosen):
 1. pool = rows of artifacts/features_2003_2024.csv with split == "test", all 17 form inputs known, minus the six step-5b
    development cases (driver, race);
 2. probability = the saved model's predict_proba on the stored row; class = podium when p >= the saved threshold (0.2602);
 3. per class m = median of p; order by |p - m|, then raceId, then driverId;
 4. greedy pick, skipping a row whose driverId or raceId was already picked (either class); podium class first (3), then
    non-podium (2). A class with too few rows stops the script.
Fidelity (4b): BOTH numbers are reported per case and model:
 (i) named vs the prompt's 3 strongest up + 3 strongest down (given6): precision and coverage (/6);
 (ii) named vs the 6 largest |SHAP| (top6abs): precision and overlap (/6).
Helper checks are listed but are not verdicts. Causal language is decided by the human raters (qualitative sheet), not here.
Output: eval/results/run1_baseline/qa/explanation_cases.json and explanation_fidelity.csv
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "eval", "results", "run1_baseline", "qa")
MODELS = ["gpt-oss-20b", "gpt-oss-120b", "qwen3.8-27b", "allam-2-7b"]      # all four compared models (amendment A5)
DEV_CASES = [("Lando", "Norris", 2024, "Abu Dhabi Grand Prix"), ("Sergio", "P", 2024, "Saudi Arabian Grand Prix"),
             ("Lando", "Norris", 2022, "Mexico City Grand Prix"), ("Max", "Verstappen", 2024, "Australian Grand Prix"),
             ("Pierre", "Gasly", 2024, "Paulo"), ("Jack", "Doohan", 2024, "Abu Dhabi Grand Prix")]
N_PODIUM, N_NON = 3, 2


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def resolve_dev_cases():
    """(driverId, raceId) of the six development cases, from the raw CSVs (names with accents matched by prefix)."""
    d = pd.read_csv(os.path.join(ROOT, "data", "drivers.csv"))
    r = pd.read_csv(os.path.join(ROOT, "data", "races.csv"), na_values=["\\N"])
    out = []
    for fore, sur, year, name in DEV_CASES:
        dd = d[(d.forename == fore) & d.surname.str.startswith(sur)]
        rr = r[(r.year == year) & r.name.str.contains(name, regex=False)]
        assert len(dd) == 1 and len(rr) == 1, (fore, sur, year, name, len(dd), len(rr))
        out.append((int(dd.driverId.iloc[0]), int(rr.raceId.iloc[0]), f"{fore} {dd.surname.iloc[0]}, {rr.name.iloc[0]} {year}"))
    return out


def select_cases():
    from prediction.bundle import load_bundle
    from prediction.features import feature_table
    b, t = load_bundle(), feature_table()
    dev = resolve_dev_cases()
    pool_all = t[t.split == "test"].copy()
    known = pool_all[[c for c in b.features if c != "grid_minus_quali"]].notna().all(axis=1)
    pool = pool_all[known].copy()
    n_known = len(pool)
    dev_idx = {(rid, did) for did, rid, _ in dev}
    pool = pool[[(rid, did) not in dev_idx for rid, did in pool.index]]
    pool["p"] = b.model.predict_proba(pool[b.features])[:, 1]
    pool["cls"] = np.where(pool.p >= b.threshold, "podium", "non-podium")
    info = {"test_rows": int(len(pool_all)), "all_inputs_known": int(n_known), "after_exclusions": int(len(pool)),
            "dev_cases_excluded": [{"driverId": d, "raceId": r, "label": lab, "in_known_pool": (r, d) in set(pool_all[known].index)}
                                   for d, r, lab in dev],
            "threshold": float(b.threshold), "per_class_rows": {c: int((pool.cls == c).sum()) for c in ("podium", "non-podium")}}
    picked, used_d, used_r, medians = [], set(), set(), {}
    for cls, k in (("podium", N_PODIUM), ("non-podium", N_NON)):
        sub = pool[pool.cls == cls].reset_index()
        m = float(sub.p.median())
        medians[cls] = m
        sub["dist"] = (sub.p - m).abs()
        sub = sub.sort_values(["dist", "raceId", "driverId"], kind="mergesort")
        got = 0
        for _, row in sub.iterrows():
            if got == k:
                break
            if int(row.driverId) in used_d or int(row.raceId) in used_r:
                continue
            used_d.add(int(row.driverId)), used_r.add(int(row.raceId))
            picked.append({"order": len(picked) + 1, "class": cls, "raceId": int(row.raceId), "driverId": int(row.driverId),
                           "p_table": float(row.p), "abs_dist_to_median": float(row.dist)})
            got += 1
        if got < k:
            sys.exit(f"STOP: class {cls} has too few rows after the skip rule ({got} of {k}). The rule is not relaxed.")
    info["medians"] = medians
    return info, picked


def metrics_for(text, shap, data_block):
    from prediction.explain import top_contributions
    from prediction.explanation_prompt import causal_words, features_named, invented_numbers, leaning_verbs, normalise
    t = normalise(text)
    pos, neg = top_contributions(shap, 3)
    given6 = [f for f, _ in pos] + [f for f, _ in neg]
    top6 = [f for f, _ in sorted(shap["contributions_pp"].items(), key=lambda z: -abs(z[1]))[:6]]
    named = features_named(t)
    n_given, n_top = len(set(named) & set(given6)), len(set(named) & set(top6))
    return {"named": named, "given6": given6, "top6abs": top6,
            "i_precision": n_given / len(named) if named else 0.0, "i_coverage": n_given / 6,
            "ii_precision": n_top / len(named) if named else 0.0, "ii_overlap": n_top / 6,
            "named_empty": not named,
            "helpers": {"invented_numbers": invented_numbers(t, data_block), "causal_words_prefilter": causal_words(t),
                        "leaning_verbs_prefilter": leaning_verbs(t), "associates_wording": "associat" in t.lower()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    info, picked = select_cases()
    print(f"pool: {info['test_rows']} test rows -> {info['all_inputs_known']} with all 17 inputs known -> "
          f"{info['after_exclusions']} after removing the six development cases")
    for c in info["dev_cases_excluded"]:
        print(f"  excluded dev case: {c['label']} (driverId {c['driverId']}, raceId {c['raceId']}, in the known-input pool: {c['in_known_pool']})")
    print(f"threshold {info['threshold']:.4f}; rows per class: {info['per_class_rows']}; "
          f"medians: podium {info['medians']['podium']:.4f}, non-podium {info['medians']['non-podium']:.4f}")
    from nlu.gazetteer import get_gazetteer
    g = get_gazetteer()
    for c in picked:
        c["driver"], c["race"] = g.driver_name[c["driverId"]], g.race_label(c["raceId"])
        print(f"  case {c['order']}: {c['class']:10s} p={c['p_table']:.4f} |p-m|={c['abs_dist_to_median']:.4f}  {c['driver']}, {c['race']}")
    if args.select_only:
        return

    from kg.db import Graph
    from kg.retrieval import Retriever
    from llm import answer as llm_answer
    from llm.clients import load_env_file
    from prediction import explanation_prompt as ep
    from prediction.bundle import load_bundle
    from prediction.explain import explain
    from prediction.facts import pre_race_facts
    from prediction.features import lookup_features
    load_env_file()
    b = load_bundle()
    graph = Graph()
    graph.ping()
    ret = Retriever(graph)
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", ".", ":(exclude)eval/results"))

    captured = []
    real_generate = ep.generate

    def spy(msgs, model_id, fallback_text, **kw):
        a = real_generate(msgs, model_id, fallback_text, **kw)
        cfg = llm_answer.model_config(model_id)
        extra = kw.get("extra")
        key = llm_answer.cache_key(cfg["id"], json.dumps(msgs, ensure_ascii=False) + (json.dumps(extra, sort_keys=True) if extra else ""))
        captured.append({"key": key, "model": a.model, "cached": a.cached, "error": a.error, "reason": a.reason,
                         "retries": a.retries, "retry_wait_ms": a.retry_wait_ms, "latency_ms": a.latency_ms,
                         "input_tokens": a.input_tokens, "output_tokens": a.output_tokens})
        return a

    cases = []
    with mock.patch.object(ep, "generate", spy):
        for c in picked:
            L = lookup_features(c["driverId"], c["raceId"])
            r = explain(L["values"])
            assert abs(r["probability"] - c["p_table"]) < 1e-6, "explain() probability differs from the table prediction"
            facts = pre_race_facts(ret, c["driverId"], c["raceId"], L["meta"]["constructorId"])
            case = {**c, "probability": r["probability"], "is_podium": r["is_podium"], "threshold": r["threshold"],
                    "actual": L["actual"], "values": L["values"],
                    "shap_contributions_pp": r["shap"]["contributions_pp"], "lime_available": r["lime"] is not None, "texts": {}}
            for mid in MODELS:
                n0 = len(captured)
                out = ep.explain_in_words(r, c["driver"], c["race"], facts, mid)
                cap = captured[n0]
                rec = {"text": out["text"], "error": out["error"], "fallback_used": out["fallback_used"], "cache_key": cap["key"],
                       **{k: cap[k] for k in ("cached", "retries", "retry_wait_ms", "latency_ms", "input_tokens", "output_tokens", "reason")}}
                if out["error"] is None:
                    rec["metrics"] = metrics_for(out["text"], r["shap"], out["data_block"])
                    pcts = f"{r['probability'] * 100:.1f}%"
                    side = ("above" if r["is_podium"] else "below")
                    low = out["text"].lower()
                    rec["metrics"]["helpers"]["probability_stated"] = pcts in ep.normalise(out["text"])
                    rec["metrics"]["helpers"]["threshold_side_stated"] = side in low
                case["texts"][mid] = rec
                print(f"  case {c['order']} {mid:14s} {'FAILED: ' + str(out['error']) if out['error'] else 'ok':20s} "
                      f"{'cached' if cap['cached'] else 'fresh '} retries {cap['retries']} {cap['latency_ms']} ms")
            cases.append(case)
    graph.close()

    # ---- fidelity table
    rows, summary = [], {}
    for mid in MODELS:
        ok = [(c, c["texts"][mid]) for c in cases if c["texts"][mid]["error"] is None]
        for c, t in ok:
            m = t["metrics"]
            rows.append({"case": c["order"], "class": c["class"], "driver": c["driver"], "race": c["race"], "model": mid,
                         "named": " ".join(m["named"]), "n_named": len(m["named"]), "named_empty": m["named_empty"],
                         "i_precision": round(m["i_precision"], 3), "i_coverage": round(m["i_coverage"], 3),
                         "ii_precision": round(m["ii_precision"], 3), "ii_overlap": round(m["ii_overlap"], 3),
                         "invented_numbers": " ".join(m["helpers"]["invented_numbers"]),
                         "probability_stated": m["helpers"]["probability_stated"],
                         "threshold_side_stated": m["helpers"]["threshold_side_stated"],
                         "associates_wording": m["helpers"]["associates_wording"],
                         "causal_words_prefilter": " ".join(m["helpers"]["causal_words_prefilter"])})
        mean = lambda k: round(statistics.mean(t["metrics"][k] for _, t in ok), 3) if ok else None
        summary[mid] = {"texts_scored": len(ok), "texts_failed": len(cases) - len(ok),
                        "i_precision_mean": mean("i_precision"), "i_coverage_mean": mean("i_coverage"),
                        "ii_precision_mean": mean("ii_precision"), "ii_overlap_mean": mean("ii_overlap"),
                        "named_empty_cases": sum(t["metrics"]["named_empty"] for _, t in ok)}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "explanation_fidelity.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "explanation_cases.json"), "w", encoding="utf-8") as f:
        json.dump({"commit": commit, "code_dirty_at_start": dirty, "selection": info, "models": MODELS, "prompt": "zero-shot, as committed",
                   "fidelity_summary": summary, "cases": cases}, f, ensure_ascii=False, indent=1, default=str)

    print("\nFIDELITY (mean over scored texts)")
    print(f"{'model':14s} {'n':>2s} | (i) vs prompt's 3+3: precision coverage | (ii) vs top-6 |SHAP|: precision overlap")
    for mid, s in summary.items():
        print(f"{mid:14s} {s['texts_scored']:>2d} | {s['i_precision_mean']!s:>9s} {s['i_coverage_mean']!s:>9s} | {s['ii_precision_mean']!s:>9s} {s['ii_overlap_mean']!s:>9s}"
              f"   (failed {s['texts_failed']}, no feature named {s['named_empty_cases']})")


if __name__ == "__main__":
    main()
