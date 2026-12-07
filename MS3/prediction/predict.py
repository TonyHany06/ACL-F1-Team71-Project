"""Podium probability from the saved pipeline (no refit). Validation runs first; invalid input never gets a probability."""
import numpy as np
import pandas as pd

from .bundle import load_bundle
from .spec import apply_no_grid_slot
from .validate import validate_inputs


class InvalidInput(ValueError):
    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


def model_row(values):
    """The 18 inputs in model order (derived grid_minus_quali computed here; unknown history -> NaN)."""
    b = load_bundle()
    v = apply_no_grid_slot(values)
    v["grid_minus_quali"] = v["grid"] - v["quali_pos"]
    return pd.DataFrame([[np.nan if v[f] is None else float(v[f]) for f in b.features]], columns=b.features)


def predict(values):
    ok, errors = validate_inputs(values)
    if not ok:
        raise InvalidInput(errors)
    b = load_bundle()
    x = model_row(values)
    p = float(b.model.predict_proba(x)[0, 1])
    return {"probability": p, "is_podium": p >= b.threshold, "threshold": b.threshold,
            "inputs": {f: (None if pd.isna(x.iloc[0][f]) else float(x.iloc[0][f])) for f in b.features}}


def try_predict(values):
    """UI convenience: {ok: False, errors} instead of an exception."""
    try:
        return {"ok": True, **predict(values)}
    except InvalidInput as err:
        return {"ok": False, "errors": err.errors}
