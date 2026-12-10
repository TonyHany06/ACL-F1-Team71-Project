"""Intent pipeline used by the session: out-of-scope gate -> follow-up detector -> classifier.

The same wrapper is used for all three classifiers so they are compared fairly:
  mode="rule"       rule scores only
  mode="embedding"  embedding similarity on masked text only
  mode="hybrid"     rule when it is confident (clear keyword evidence), otherwise the embedding; a rule lead of one point
                    is overruled by a confident embedding (post-evaluation fix, step 9)

Order of decisions for one message (cached_intent = intent of the previous turn, or None):
  1. explicit out-of-scope topic (salary, weather, tyres, future seasons, ...)   -> out_of_scope
  2. follow-up (cue + no new-task keyword + a cached intent exists)              -> cached_intent
  3. no F1 content at all (no name, year, pronoun or F1 word)                    -> out_of_scope
  4. classifier                                                                   -> intent, or None (ask to rephrase)
Out of scope therefore comes only from the rule gate (1 and 3), never from embedding similarity alone.
"""
import json
import os
from dataclasses import asdict, dataclass, fields

from .followup import KEYWORD_THRESHOLD, is_follow_up
from .intent_embed import MARGIN, MIN_SCORE, decide


@dataclass
class Params:
    rule_min: int = 2            # rule: minimum winning score
    rule_margin: int = 1         # rule: winner must beat the runner-up by this much
    hybrid_rule_min: int = 4     # hybrid: rule result is trusted from this score on, else the embedding decides
    hybrid_rule_margin: int = 2
    emb_min: float = MIN_SCORE
    emb_margin: float = MARGIN
    followup_kw: int = KEYWORD_THRESHOLD
    emb_override_min: float = 2.0     # hybrid: a rule lead of at most emb_override_lead points is overruled by a CONFIDENT embedding
    emb_override_margin: float = 0.0  #   (top similarity >= min and ahead of the runner-up by >= margin); 2.0 = switched off
    emb_override_lead: int = 1

    @classmethod
    def load(cls, mode="hybrid", path=None):
        """Tuned values from nlu/intent_params.json (written by eval/intent_eval.py --tune); defaults if absent."""
        path = path or PARAMS_FILE
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh).get(mode, {})
            return cls(**{k: v for k, v in d.items() if k in {f.name for f in fields(cls)}})
        return cls()

    def to_dict(self):
        return asdict(self)


PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intent_params.json")


class IntentPipeline:
    def __init__(self, rule, emb=None, mode="hybrid", params=None):
        self.rule, self.emb, self.mode = rule, emb, mode
        self.p = params or Params.load(mode)

    def features(self, text, ents, with_embedding=True):
        """Everything the decision needs, computed once per message (the tuner reuses it for every setting)."""
        return {"explicit_oos": self.rule.explicit_oos(text),
                "keyword_scores": self.rule.keyword_scores(text),
                "no_f1": self.rule.no_f1_content(text, ents),
                "rule_scores": self.rule.scores(text, ents),
                "emb_scores": (self.emb.intent_scores(text, ents.masked if ents is not None else None)
                               if with_embedding and self.emb is not None else None)}

    def predict(self, text, ents, cached_intent=None, feats=None):
        """Returns (label or None, source). source: oos_gate | follow_up | rule | embedding | abstain."""
        f = feats or self.features(text, ents, with_embedding=self.mode != "rule")
        p = self.p
        if f["explicit_oos"]:
            return "out_of_scope", "oos_gate"
        if is_follow_up(text, f["keyword_scores"], cached_intent, p.followup_kw):
            return cached_intent, "follow_up"
        if f["no_f1"]:
            return "out_of_scope", "oos_gate"

        ranked = sorted(f["rule_scores"].items(), key=lambda kv: -kv[1])
        (r_label, r1), (_, r2) = ranked[0], ranked[1]
        if self.mode == "rule":
            if r1 >= p.rule_min and r1 - r2 >= p.rule_margin:
                return r_label, "rule"
            return None, "abstain"
        if self.mode == "hybrid" and r1 >= p.hybrid_rule_min and r1 - r2 >= p.hybrid_rule_margin:
            if r1 - r2 <= p.emb_override_lead:
                # a narrow rule lead (generic words such as "championship" or "per race") against a confident embedding:
                # follow the embedding. Out of scope is never taken from similarity: that label is excluded here.
                es = f["emb_scores"]
                if es is None:
                    es = self.emb.intent_scores(text, ents.masked if ents is not None else None)
                (e_label, e1), (_, e2) = sorted(es.items(), key=lambda kv: -kv[1])[:2]
                if e_label not in (r_label, "out_of_scope") and e1 >= p.emb_override_min and e1 - e2 >= p.emb_override_margin:
                    return e_label, "embedding"
            return r_label, "rule"

        emb_scores = f["emb_scores"]
        if emb_scores is None:
            emb_scores = self.emb.intent_scores(text, ents.masked if ents is not None else None)
        label, _ = decide(emb_scores, False, p.emb_min, p.emb_margin)
        if label is not None:
            return label, "embedding"
        return None, "abstain"
