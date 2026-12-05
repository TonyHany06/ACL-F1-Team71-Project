"""Neural intent classifier: embedding similarity on entity-masked text.

Names are replaced by placeholders first (DRIVER, TEAM, CIRCUIT, RACE, YEAR; see EntityExtractor.mask), for the
user message and for every example phrasing. Without masking, a question about "Red Bull Ring" landed near team
questions and "Button vs Hamilton" near team-history examples that mention the same names (round-1 errors).

The masked examples of each intent are embedded once. A message goes to the intent of its most similar example
(cosine similarity). If the best score is below MIN_SCORE, or the second-best intent is within MARGIN, the
classifier abstains and the assistant asks the user to rephrase instead of guessing.

Out of scope is never decided by similarity alone: the 'out_of_scope' label is only accepted when the rule gate
(no F1 entity, no F1 vocabulary, or an explicit out-of-scope topic) agrees. Otherwise the result is an abstention.
MIN_SCORE / MARGIN below are the values tuned on the dev set (eval/intent_eval.py --tune).
"""
import numpy as np

from .intents import EXAMPLES

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # 22M parameters, runs on CPU in a few ms per message
MIN_SCORE = 0.45
MARGIN = 0.03


class EmbeddingIntentClassifier:
    def __init__(self, extractor=None, model_name=MODEL_NAME, min_score=MIN_SCORE, margin=MARGIN, mask=True):
        from sentence_transformers import SentenceTransformer
        if mask and extractor is None:
            from .entities import EntityExtractor
            extractor = EntityExtractor()
        self.extractor = extractor if mask else None
        self.model = SentenceTransformer(model_name, device="cpu")
        self.model_name = model_name
        self.min_score, self.margin = min_score, margin
        self.labels, texts = [], []
        for label, examples in EXAMPLES.items():
            for ex in examples:
                self.labels.append(label)
                texts.append(self._prep(ex))
        self.labels = np.array(self.labels)
        self.example_texts = texts
        self.example_vecs = self.model.encode(texts, normalize_embeddings=True)

    def _prep(self, text, masked=None):
        if self.extractor is None:
            return text
        return masked if masked is not None else self.extractor.mask(text)

    def intent_scores(self, text, masked=None):
        """masked: the already-masked message (Entities.masked), to avoid extracting twice."""
        v = self.model.encode([self._prep(text, masked)], normalize_embeddings=True)[0]
        sims = self.example_vecs @ v
        return {label: float(sims[self.labels == label].max()) for label in EXAMPLES}

    def predict(self, text, rule_oos_gate=None, masked=None):
        """Returns (label or None, best score, scores). None means: ask the user to rephrase."""
        s = self.intent_scores(text, masked)
        label, b1 = decide(s, rule_oos_gate, self.min_score, self.margin)
        return label, b1, s


def decide(s, rule_oos_gate, min_score=MIN_SCORE, margin=MARGIN):
    """Turn per-intent similarities into a label (or None). Separate so thresholds can be tuned on cached scores."""
    ranked = sorted(s.items(), key=lambda kv: -kv[1])
    (best, b1), (_, b2) = ranked[0], ranked[1]
    if b1 < min_score or b1 - b2 < margin:
        # low or tied similarity: if the rule gate says out of scope (no F1 content), refuse; else ask to rephrase
        return ("out_of_scope" if rule_oos_gate else None), b1
    if best == "out_of_scope" and not rule_oos_gate:
        return None, b1
    return best, b1
