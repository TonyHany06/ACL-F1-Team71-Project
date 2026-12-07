"""Pre-race features for a known (driver, race) pair, from the Milestone 1 feature table (built with the MS1 leakage rules:
rolling form uses previous races only, standings = after the previous round, field size = entry list). The graph is not used.
Returns None when the pair is not in the table (race after 2024, driver who did not start): the UI then asks for manual input."""
import math
import os
from functools import lru_cache

import pandas as pd

from .spec import DERIVED, input_fields

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(ROOT, "artifacts", "features_2003_2024.csv")
RESULTS_CSV = os.path.join(ROOT, "data", "results.csv")


@lru_cache(maxsize=1)
def feature_table():
    return pd.read_csv(FEATURES_CSV).set_index(["raceId", "driverId"]).sort_index()


@lru_cache(maxsize=1)
def results_table():
    r = pd.read_csv(RESULTS_CSV, usecols=["raceId", "driverId", "positionText", "positionOrder"])
    return r.drop_duplicates(["raceId", "driverId"]).set_index(["raceId", "driverId"])


def _val(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else (int(x) if float(x).is_integer() else float(x))


def lookup_features(driver_id, race_id):
    t = feature_table()
    key = (int(race_id), int(driver_id))
    if key not in t.index:
        return None
    row = t.loc[key]
    values = {s["name"]: _val(row[s["name"]]) for s in input_fields()}
    actual = {"podium": int(row["podium"])}
    res = results_table()
    if key in res.index:
        actual["position"] = str(res.loc[key, "positionText"])
        actual["position_order"] = int(res.loc[key, "positionOrder"])
    return {"values": values, "grid_minus_quali": {d: _val(row[d]) for d in DERIVED},
            "meta": {"year": int(row["year"]), "round": int(row["round"]), "constructorId": int(row["constructorId"]),
                     "split": row["split"]},
            "actual": actual}
