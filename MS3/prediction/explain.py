"""Local explanations of one podium prediction, with exactly the Milestone 1 setup saved in the bundle.

SHAP : shap.Explainer(predict_proba_fn, Independent(background 100 rows), algorithm="permutation", seed 42).
       Contributions are returned in percentage points; base value + sum of contributions = the predicted probability.
LIME : LimeTabularExplainer(training data, categorical = no_grid_slot and home_race, discretize_continuous=True,
       random_state=42), num_features=8, num_samples=5000.
       LIME is NOT produced for rows with an unknown history value (first race etc.): LIME turns a missing value into the
       highest bin of its discretiser and would report e.g. "podium rate > 0.20" for a driver who has no history at all.
Every explainer is rebuilt for every call (LIME advances its random generator on each call), so the same input always gives the
same numbers. The input must pass prediction.validate first: invalid input never reaches SHAP or LIME.
"""
import time

import numpy as np
import pandas as pd

from .bundle import load_bundle
from .predict import InvalidInput, model_row, predict
from .validate import validate_inputs

LIME_UNAVAILABLE = ("The LIME view is not available for first-race entries or rows with an unknown history value: "
                    "LIME cannot represent a missing value, so no LIME explanation is shown (SHAP is shown).")


def _proba_fn(bundle):
    feats = bundle.features

    def fn(X):
        return bundle.model.predict_proba(pd.DataFrame(np.asarray(X, dtype=float), columns=feats))[:, 1]
    return fn


def shap_explain(x, bundle=None):
    import shap
    b = bundle or load_bundle()
    raw = b.raw
    fn = _proba_fn(b)
    ex = shap.Explainer(fn, shap.maskers.Independent(raw["shap_background"]), algorithm="permutation",
                        feature_names=b.features, seed=raw["shap_seed"])
    e = ex(x)
    base, vals = float(e.base_values[0]), np.asarray(e.values[0], dtype=float)
    prob = float(fn(x)[0])
    return {"base_value": base, "contributions_pp": {f: float(v) * 100 for f, v in zip(b.features, vals)},
            "probability": prob, "additivity_error": base + float(vals.sum()) - prob}


def lime_explain(x, bundle=None):
    from lime.lime_tabular import LimeTabularExplainer
    b = bundle or load_bundle()
    raw = b.raw
    fn = _proba_fn(b)
    le = LimeTabularExplainer(raw["lime_train"], feature_names=b.features, categorical_features=raw["lime_categorical"],
                              discretize_continuous=True, random_state=42)
    ex = le.explain_instance(x[0], lambda X: np.c_[1 - fn(X), fn(X)], num_features=raw["lime_num_features"],
                             num_samples=raw["lime_num_samples"], labels=(1,))
    return [{"condition": c, "weight_pp": float(w) * 100} for c, w in ex.as_list(label=1)]


def global_top(n=6, bundle=None):
    s = (bundle or load_bundle()).raw["shap_global_rank"].sort_values(ascending=False).head(n)
    return [{"feature": f, "mean_abs_shap_pp": float(v) * 100} for f, v in s.items()]


def explain(values):
    """values: the 17 form fields (None = unknown history). Raises InvalidInput before any explainer is built."""
    ok, errors = validate_inputs(values)
    if not ok:
        raise InvalidInput(errors)
    b = load_bundle()
    pred = predict(values)
    x = model_row(values).values.astype(float)
    t0 = time.time()
    sh = shap_explain(x, b)
    t_shap = time.time() - t0
    lime, lime_msg, t_lime = None, None, None
    if np.isnan(x).any():
        lime_msg = LIME_UNAVAILABLE
    else:
        t0 = time.time()
        lime = lime_explain(x, b)
        t_lime = time.time() - t0
    return {"probability": pred["probability"], "is_podium": pred["is_podium"], "threshold": pred["threshold"],
            "inputs": pred["inputs"], "shap": sh, "lime": lime, "lime_message": lime_msg,
            "global_top": global_top(6, b), "seconds": {"shap": t_shap, "lime": t_lime}}


def top_contributions(shap_result, k=3):
    c = shap_result["contributions_pp"]
    pos = sorted(((f, v) for f, v in c.items() if v > 0), key=lambda z: -z[1])[:k]
    neg = sorted(((f, v) for f, v in c.items() if v < 0), key=lambda z: z[1])[:k]
    return pos, neg
