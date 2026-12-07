"""Re-runnable checks for the prediction module: python -m eval.prediction_check   (exit 1 on any FAIL)
No retraining: everything uses artifacts/podium_model.joblib and artifacts/features_2003_2024.csv as saved by MS1."""
import math
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score

from prediction.bundle import load_bundle
from prediction.features import feature_table, lookup_features
from prediction.predict import InvalidInput, model_row, predict
from prediction.spec import field_spec, input_fields

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
FAILS = []
MS1_TEST_PR_AUC = 0.708


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILS.append(name)


def names():
    d = pd.read_csv("data/drivers.csv").set_index("driverId")
    r = pd.read_csv("data/races.csv").set_index("raceId")
    return (lambda i: f"{d.at[i, 'forename']} {d.at[i, 'surname']}"), (lambda i: f"{r.at[i, 'year']} {r.at[i, 'name']}")


def main():
    driver, race = names()
    print("=== 1. bundle")
    b = load_bundle()
    check(f"bundle loads; sklearn {sklearn.__version__} == saved {b.raw['sklearn_version']}",
          sklearn.__version__ == b.raw["sklearn_version"])
    check(f"18 features in order, threshold {b.threshold:.4f}", len(b.features) == 18 and round(b.threshold, 4) == 0.2602)
    print(f"  check record probability = {b.check_probability:.4f}")
    check("check case (Norris, 2024 Abu Dhabi) = 0.708", round(b.check_probability, 3) == 0.708)
    rec = {k: v for k, v in b.raw["check"]["record"].items() if k != "grid_minus_quali"}
    p = predict(rec)["probability"]
    check(f"predict() on the check record (grid_minus_quali derived) = {p:.4f}", round(p, 3) == 0.708)

    print("\n=== 2. form spec")
    spec = field_spec()
    check("18 fields, ranges/defaults from the bundle, 17 asked (grid_minus_quali derived)",
          len(spec) == 18 and len(input_fields()) == 17 and all(s["min"] == b.ranges.loc[s["name"], "min"] for s in spec))
    for s in spec:
        print(f"    {s['name']:<26} {s['group']:<17} {s['type']:<6} {s['min_shown']:g}..{s['max_shown']:g} "
              f"default {s['default']:g}{'  derived' if s['derived'] else ''}{'  unknown allowed' if s['nullable'] else ''}")

    print("\n=== 3. invalid inputs are refused (and no probability is computed)")
    base = {k: v for k, v in rec.items()}

    def bad(label, mutate, expect=None):
        v = dict(base)
        mutate(v)
        try:
            predict(v)
            check(f"{label}: refused", False)
        except InvalidInput as err:
            msg = "; ".join(err.errors)
            check(f"{label}: refused -> {msg}", expect is None or expect in msg)

    bad("missing field", lambda v: v.pop("quali_pos"), "quali_pos is missing")
    bad("text value", lambda v: v.update(grid="third"), "grid must be a number")
    bad("below min", lambda v: v.update(field_size=10), "field_size 10 is outside the valid range 18 to 24")
    bad("above max", lambda v: v.update(gap_to_pole_pct=52), "gap_to_pole_pct 52 is outside the valid range 0 to 45.6")
    bad("grid_minus_quali supplied", lambda v: v.update(grid_minus_quali=0), "grid_minus_quali is computed")
    bad("fractional int", lambda v: v.update(grid=3.5), "grid must be a whole number")
    bad("binary = 2", lambda v: v.update(home_race=2), "home_race must be 0 or 1")
    bad("None on a required field", lambda v: v.update(grid=None), "grid needs a value")
    bad("grid > field_size", lambda v: v.update(grid=22), "grid 22 cannot be larger than field_size 20")
    bad("no_grid_slot=1 but grid != field_size", lambda v: v.update(no_grid_slot=1, grid=5), "grid must equal field_size")
    bad("unknown extra key", lambda v: v.update(weather=1), "weather is not a model input")
    bad("driver form unknown with prior races", lambda v: v.update(drv_avg_finish_last5=None), "first race")
    bad("NaN value", lambda v: v.update(round=float("nan")), "round must be a finite number")
    bad("bool as number", lambda v: v.update(grid=True), "grid must be a number")
    bad("rate above 1", lambda v: v.update(drv_podium_rate_last5=1.2), "outside the valid range 0 to 1")

    print("\n=== 4. lookup from features_2003_2024.csv")
    t = feature_table()
    races = pd.read_csv("data/races.csv")
    abu = int(races[(races.year == 2024) & (races.name == "Abu Dhabi Grand Prix")].raceId.iloc[0])
    nan_row = t[t.drv_avg_finish_last5.isna()].index[0]
    pairs = [(846, abu), (2, 108), (nan_row[1], nan_row[0])]
    for drv, rid in pairs:
        L = lookup_features(drv, rid)
        row = t.loc[(rid, drv)]
        same = L is not None and all((L["values"][f] is None and pd.isna(row[f])) or
                                     (L["values"][f] is not None and math.isclose(L["values"][f], row[f]))
                                     for f in L["values"])
        check(f"{driver(drv)} at the {race(rid)}: matches the CSV row (actual {L and L['actual']})", same)
    check("unknown pair (race after 2024) -> None", lookup_features(846, 99999) is None)
    check(f"{driver(1)} at the {race(108)} (he did not race in 2003) -> None",
          (108, 1) not in t.index and lookup_features(1, 108) is None)

    print("\n=== 5. parity: predict() vs the raw pipeline on the original CSV rows (tolerance 1e-9)")
    rng = np.random.RandomState(42)
    idx = list(t.index[rng.choice(len(t), 15, replace=False)]) + list(t[t.drv_pos_before.isna()].index[:3]) \
        + list(t[t.drv_avg_finish_last5.isna()].index[:2])
    worst = 0.0
    for key in idx:
        raw = float(b.model.predict_proba(t.loc[[key], b.features])[0, 1])
        L = lookup_features(key[1], key[0])
        mine = predict(L["values"])["probability"]
        worst = max(worst, abs(raw - mine))
    check(f"{len(idx)} rows (incl. 5 with unknown history): max |difference| = {worst:.2e}", worst < 1e-9)

    print("\n=== 6. test-split PR-AUC with the saved model (recomputed, not forced)")
    test = t[t.split == "test"]
    probs = b.model.predict_proba(test[b.features])[:, 1]
    ap = average_precision_score(test.podium, probs)
    print(f"  PR-AUC (average precision) on {len(test)} test rows: {ap:.4f}   MS1 reported: {MS1_TEST_PR_AUC}")
    check("recomputed PR-AUC rounds to the MS1 value", round(ap, 3) == MS1_TEST_PR_AUC)

    print("\n=== 7. one predicted podium, one predicted non-podium (test split)")
    test = test.assign(p=probs)
    tp = test[(test.p >= b.threshold) & (test.podium == 1)].sort_values("p")
    tn = test[(test.p < b.threshold) & (test.podium == 0) & test.grid.between(6, 10)].sort_values("p")
    pod, non = tp.iloc[len(tp) // 2], tn.iloc[len(tn) // 2]        # typical cases: the median of each group
    for label, row in (("podium", pod), ("non-podium", non)):
        rid, drv = row.name
        L = lookup_features(drv, rid)
        out = predict(L["values"])
        print(f"  {label}: {driver(drv)}, {race(rid)}: grid {L['values']['grid']}, quali {L['values']['quali_pos']}, "
              f"gap {L['values']['gap_to_pole_pct']:.2f}%, podium rate last5 {L['values']['drv_podium_rate_last5']}, "
              f"points share {L['values']['drv_pts_share_before']:.3f}")
        print(f"     probability {out['probability']:.3f} vs threshold {out['threshold']:.4f} -> "
              f"{'PODIUM' if out['is_podium'] else 'no podium'}; actual finish {L['actual']}")
        check(f"{label} case classified as expected", out["is_podium"] == (label == "podium"))

    print("\nFAILED:" if FAILS else "\nALL CHECKS PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
