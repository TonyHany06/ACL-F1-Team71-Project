"""Manual-input validation. If anything is wrong the caller gets the error list and NO probability is computed.
Rules are checked against the exact data min/max; messages print the bounds rounded outward (floor for min, ceil for
max, 1 decimal) so a message never contradicts the rule."""
import math
import numbers

from .spec import DERIVED, DRIVER_FORM, spec_by_name


def _fmt(x):
    return f"{x:g}"


def validate_inputs(values):
    spec = spec_by_name()
    errors = []
    if not isinstance(values, dict):
        return False, ["inputs must be a dictionary of field -> value"]
    for k in values:
        if k in DERIVED:
            errors.append(f"{k} is computed from grid and quali_pos; do not enter it")
        elif k not in spec:
            errors.append(f"{k} is not a model input")
    clean = {}
    for name, s in spec.items():
        if s["derived"]:
            continue
        if name not in values:
            errors.append(f"{name} is missing")
            continue
        v = values[name]
        if v is None:
            if s["nullable"]:
                clean[name] = None
            else:
                errors.append(f"{name} needs a value")
            continue
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or isinstance(v, complex):
            errors.append(f"{name} must be a number (got {v!r})")
            continue
        v = float(v)
        if math.isnan(v) or math.isinf(v):
            errors.append(f"{name} must be a finite number")
            continue
        if s["type"] == "binary" and v not in (0.0, 1.0):
            errors.append(f"{name} must be 0 or 1 (got {_fmt(v)})")
            continue
        if s["type"] == "int" and v != int(v):
            errors.append(f"{name} must be a whole number (got {_fmt(v)})")
            continue
        if v < s["min"] or v > s["max"]:
            errors.append(f"{name} {_fmt(v)} is outside the valid range {_fmt(s['min_shown'])} to {_fmt(s['max_shown'])}")
            continue
        clean[name] = v
    # consistency between fields (only when the fields involved are valid)
    fs = clean.get("field_size")
    if fs is not None:
        for f in ("grid", "quali_pos"):
            if clean.get(f) is not None and clean[f] > fs:
                errors.append(f"{f} {_fmt(clean[f])} cannot be larger than field_size {_fmt(fs)}")
        if clean.get("no_grid_slot") == 1 and clean.get("grid") is not None and clean["grid"] != fs:
            errors.append(f"with no_grid_slot = 1 the grid must equal field_size ({_fmt(fs)})")
    if any(f in clean and clean[f] is None for f in DRIVER_FORM) and clean.get("drv_prior_races", 0) not in (0, None):
        errors.append("driver form can only be unknown for a driver's first race (drv_prior_races = 0)")
    return (not errors), errors
