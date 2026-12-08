"""Prompt for the written explanation of one podium prediction (built from data only), plus the checks used by the evaluation.

The model is given: the 18 feature values, the probability and class versus the threshold, the strongest positive and negative
SHAP contributions in percentage points, the global SHAP ranking, and the pre-race graph facts (strictly before the race).
It is told to describe contributions as associations inside the model, never as causes, and to use nothing that is not given.
The actual finishing position is NOT in the prompt. On a failed model call the result is exactly "API connection error"
plus a direct plain-text reading of the same numbers (no model).
"""
import re

from llm.answer import API_ERROR, generate
from .bundle import load_bundle
from .explain import top_contributions
from .spec import UNITS

CAUSAL = re.compile(r"\b(because|caused?|causing|causes|due to|led to|leads? to|leading to|result(?:s|ed|ing)? (?:of|from|in)|"
                    r"therefore|thus|hence|consequently|thanks to|owing to|as a result|so that|explains why|reason (?:why|for))\b", re.I)
COLLINEARITY = ("Caveat from the Milestone 1 analysis: drv_avg_finish_last5 is strongly correlated with drv_podium_rate_last5 "
                "and with the standings features, so its own contribution can be small or have an odd sign for top drivers.")
UNKNOWN = "unknown, no history yet"

PERSONA = ("You are Gridlytics, the analyst of a Formula 1 fan assistant. You explain, in plain English, what a trained podium-"
           "prediction model produced for one driver in one race.")
RULES = """Rules:
- Use ONLY the numbers, names and facts in the data block. Use nothing from your own knowledge of the driver, the team or the race.
- Copy every number exactly as written in the data block; do not round, add, subtract or recompute numbers.
- Refer to features by their exact names (for example grid, quali_pos), you may add a few plain words in brackets.
- A contribution is an association inside the model, not a cause. Do not use any word that gives a reason (because, since, thus, hence, therefore). Write "the model associates ... with a higher probability" or "... with a lower probability". Never use the words because, caused, due to, led to, result of, therefore, thus, hence, so, thanks to.
- Whenever you describe a feature's effect, use exactly the form "the model associates <feature> with a higher probability" or "the model associates <feature> with a lower probability". Do not use words like contributes, drives, causes or leads to.
- If a pre-race fact is marked not available, say that it is not available. Do not fill it in.
- State that the prediction is a model estimate, not a certainty, and say whether the probability is above or below the threshold. State the class as a plain sentence, for example "The predicted class is podium."
- Do not mention how the race actually ended.
- The explanation must contain, in this order: (1) the probability and the class versus the threshold; (2) the strongest features, each written as "the model associates <feature> with a higher/lower probability" with its percentage points. Do not use the words "contribution" or "contributions" for features. Start each statement about a feature with "The model associates", followed by the feature and "with a higher probability" or "with a lower probability"; (3) the pre-race facts, or that they are not available; (4) the sentence that this is a model estimate, not a certainty.
- Write 5 to 9 sentences of plain text, no headings, no tables, no bullet lists."""


def _num(v):
    return UNKNOWN if v is None else f"{v:g}"


def _pp(v):
    return f"{v:+.1f} percentage points"


def feature_lines(inputs):
    return [f"{f} = {_num(v)} ({UNITS[f]})" for f, v in inputs.items()]


def facts_lines(facts):
    out = []
    for f in facts["facts"]:
        if not f["available"]:
            out.append(f"{f['template']}: not available ({f['note']})")
            continue
        for row in f["rows"]:
            out.append(f"{f['template']}: " + "; ".join(f"{k.replace('_', ' ')} {_num(v) if isinstance(v, (int, float)) else v}"
                                                         for k, v in row.items()))
    return out


def data_block(explanation, driver, race, facts):
    ex = explanation
    pos, neg = top_contributions(ex["shap"], 3)
    pct = lambda p: f"{p * 100:.1f}%"
    lines = [f"Driver: {driver}", f"Race: {race}",
             f"Model: neural network trained on 2003-2019 seasons; decision threshold {pct(ex['threshold'])}",
             f"Estimated podium probability: {pct(ex['probability'])}",
             f"Predicted class: {'podium' if ex['is_podium'] else 'no podium'} (probability "
             f"{'at or above' if ex['is_podium'] else 'below'} the threshold {pct(ex['threshold'])})",
             f"Average model probability before looking at this entry (base value): {pct(ex['shap']['base_value'])}",
             "", "Feature values entered (18):"] + ["- " + l for l in feature_lines(ex["inputs"])]
    lines += ["", "Features the model associates with a HIGHER probability for this entry (strongest SHAP contributions):"] + \
             [f"- {f}: {_pp(v)}" for f, v in pos] + \
             ["Features the model associates with a LOWER probability for this entry (strongest SHAP contributions):"] + [f"- {f}: {_pp(v)}" for f, v in neg]
    lines += ["", "Global findings (mean absolute SHAP over the Milestone 1 test set, in percentage points):"] + \
             [f"- {g['feature']}: {g['mean_abs_shap_pp']:.1f}" for g in ex["global_top"]]
    lines += ["", f"Pre-race facts from the knowledge graph (only races before {facts['race_date']}):"] + \
             ["- " + l for l in facts_lines(facts)]
    unknown_top = [f for f, _ in pos + neg if ex["inputs"].get(f) is None]
    if unknown_top:
        lines += ["", "Note: " + ", ".join(unknown_top) + " had no known value (no history yet). For such a feature the model uses "
                  "the training median plus a missing-value flag, so its contribution reflects that default, not a real record. Say this as two plain sentences, for example: \"X had no known value. The model used the training median instead.\""]
    if any(f == "drv_avg_finish_last5" for f, _ in pos + neg):
        lines += ["", COLLINEARITY]
    return "\n".join(lines)


def build_messages(explanation, driver, race, facts):
    block = data_block(explanation, driver, race, facts)
    return [{"role": "system", "content": PERSONA + "\n\n" + RULES},
            {"role": "user", "content": "Data block:\n" + block + "\n\nWrite the explanation now, following the rules."}], block


def plain_reading(explanation, driver, race, facts):
    """Direct reading of the numbers (used when the model call fails; no model involved)."""
    ex = explanation
    pos, neg = top_contributions(ex["shap"], 3)
    lines = [f"{driver}, {race}: estimated podium probability {ex['probability'] * 100:.1f}% "
             f"(threshold {ex['threshold'] * 100:.1f}%) -> predicted {'podium' if ex['is_podium'] else 'no podium'}. "
             "This is a model estimate, not a certainty.",
             "Features the model associates with a higher probability (SHAP): " + "; ".join(f"{f} {_pp(v)}" for f, v in pos),
             "Features the model associates with a lower probability (SHAP): " + ("; ".join(f"{f} {_pp(v)}" for f, v in neg) or "none"),
             "Pre-race facts: " + " | ".join(facts_lines(facts))]
    return "\n".join(lines)


def explain_in_words(explanation, driver, race, facts, model_id, use_cache=True):
    """-> dict(text, error, fallback_used, prompt, data_block, ...). Only called with an explanation of validated inputs."""
    msgs, block = build_messages(explanation, driver, race, facts)
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model_id else None      # short hidden reasoning: leaves room for the answer
    a = generate(msgs, model_id, plain_reading(explanation, driver, race, facts), use_cache=use_cache, max_tokens=3000,
                 extra=extra)
    return {"text": a.text, "error": a.error, "fallback_used": a.fallback_used, "cached": a.cached, "model": a.model,
            "prompt": a.prompt, "data_block": block, "latency_ms": a.latency_ms,
            "input_tokens": a.input_tokens, "output_tokens": a.output_tokens, "reason": a.reason}


# ------------------------------------------------------------------ checks used by eval/prediction_explain_check.py
LEANING = re.compile(r"\b(raises|raised|lowers|lowered|increas\w+|decreas\w+|drives|driving|boosts|pushes|pulls|reduces|reduced)\b", re.I)


def leaning_verbs(text):
    """Soft warning only: verbs that read as causal even though the rules ask for 'associates ... with'."""
    return sorted({m.group(0).lower() for m in LEANING.finditer(text)})


def causal_words(text):
    return sorted({m.group(0).lower() for m in CAUSAL.finditer(text)})


def numbers_in(text):
    return {re.sub(r"^[+-]", "", m).rstrip("0").rstrip(".") if "." in m else re.sub(r"^[+-]", "", m)
            for m in re.findall(r"[+-]?\d+(?:\.\d+)?", text)}


def invented_numbers(text, block):
    """Numbers in the explanation text that do not occur in the data block (empty = every number was in the input)."""
    return sorted(numbers_in(text) - numbers_in(block))


def features_named(text):
    return [f for f in load_bundle().features if re.search(rf"(?<![a-z_]){f}(?![a-z_])", text)]


def normalise(text):
    """Typographic spaces / dashes from the model must not hide or fake a number: '70.8 %' is 70.8%."""
    t = (text.replace(" ", " ").replace(" ", " ").replace("‑", "-").replace("−", "-")
         .replace("–", "-"))
    return re.sub(r"\s+%", "%", t)
