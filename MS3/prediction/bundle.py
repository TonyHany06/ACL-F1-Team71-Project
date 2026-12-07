"""Load the saved Milestone 1 podium model (never retrained here) and prove it is the same model.

On load: (1) the installed scikit-learn must equal the version the bundle was pickled with, (2) the saved check record
(Lando Norris, 2024 Abu Dhabi GP) must give probability 0.708 to 3 decimals. Either failure stops the app with a clear message.
"""
import os
from dataclasses import dataclass
from functools import lru_cache

import joblib
import pandas as pd
import sklearn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "artifacts", "podium_model.joblib")


class BundleError(RuntimeError):
    pass


@dataclass
class Bundle:
    model: object                 # fitted sklearn Pipeline: SimpleImputer(median, add_indicator) -> StandardScaler -> MLP
    threshold: float              # 0.2602 (rule A, chosen on validation 2020-2021 in MS1)
    features: list                # the 18 features, in the order the model expects
    groups: dict                  # grid / qualifying / driver_form / constructor_form / standings / context
    ranges: pd.DataFrame          # min, max (2003-2024) and train_median per feature
    check_probability: float      # 0.708
    raw: dict                     # the whole bundle (SHAP background, LIME data ... for step 5b)


@lru_cache(maxsize=1)
def load_bundle(path=MODEL_PATH):
    if not os.path.exists(path):
        raise BundleError(f"Model file not found: {path}")
    b = joblib.load(path)
    if sklearn.__version__ != b["sklearn_version"]:
        raise BundleError(f"scikit-learn {sklearn.__version__} is installed but the model was saved with "
                          f"{b['sklearn_version']}. Run: pip install scikit-learn=={b['sklearn_version']}")
    rec = pd.DataFrame([b["check"]["record"]])[b["features"]]
    p = float(b["model"].predict_proba(rec)[0, 1])
    if round(p, 3) != round(b["check"]["probability"], 3):
        raise BundleError(f"Model check failed: the saved check record gives {p:.4f}, expected "
                          f"{b['check']['probability']:.3f}. The model file or the library version is wrong.")
    return Bundle(model=b["model"], threshold=float(b["threshold"]), features=list(b["features"]), groups=b["groups"],
                  ranges=b["ranges"], check_probability=p, raw=b)
