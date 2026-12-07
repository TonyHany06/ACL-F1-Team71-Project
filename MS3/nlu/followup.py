"""Follow-up detection: does this message continue the previous question?

A follow-up keeps the cached intent and only replaces the slot it names ("And in 2020?", "What about Norris?",
"How did he do there?"). Before this module existed, a follow-up was assumed whenever the classifier abstained,
which broke as soon as the classifier became confident on short messages (round 1: 17% follow-up accuracy).

A message is a follow-up when ALL of these hold:
  1. a cached intent exists (there is something to follow up on), and
  2. it carries a follow-up cue: it starts with a continuation word (and / what about / how about / same / also /
     now / then / ok / so / but), or contains 'instead' / 'as well' / ends in 'too', or is very short
     (<= SHORT_TOKENS words), or refers back with a pronoun or deictic phrase (he, his, they, there, that year,
     that race, the same, the last one ...), and
  3. it does NOT name a new task: no intent keyword pattern scores >= keyword_threshold.
     ("How many poles did he get that year?" has a pronoun but 'poles' names a new task -> not a follow-up.)
Explicit out-of-scope topics are checked before this (see nlu/hybrid.py), so "And his salary?" is still refused.
"""
import re

from .gazetteer import norm

SHORT_TOKENS = 4
KEYWORD_THRESHOLD = 3

START_CUE = re.compile(r"^(and|what about|how about|same|also|now|then|ok|okay|so|but)\b")
ANY_CUE = re.compile(r"\b(instead|as well)\b|\btoo$")
BACK_REFERENCE = re.compile(r"\b(he|his|him|she|her|they|them|their|there|that year|that season|that race|"
                            r"that one|the same|same race|same season|this one|the last one|the first one)\b")


def has_cue(text):
    t = norm(text)
    return bool(START_CUE.search(t) or ANY_CUE.search(t) or BACK_REFERENCE.search(t)
                or len(t.split()) <= SHORT_TOKENS)


def is_follow_up(text, keyword_scores, cached_intent, keyword_threshold=KEYWORD_THRESHOLD):
    """keyword_scores: rule pattern scores WITHOUT entity signals (RuleIntentClassifier.keyword_scores)."""
    if not cached_intent:
        return False
    if not has_cue(text):
        return False
    return max(keyword_scores.values(), default=0) < keyword_threshold


# ---------------------------------------------------------------------------------------------------------------
# Which cached slots does a message point back to?  ("How many points did he score in 2019?" -> the driver;
# "When did he last win there?" -> the driver and the circuit/Grand Prix.)  Used by session/pipeline.py to fill
# only the referenced slots from the entity cache, so a pronoun never drags unrelated filters along.
# ---------------------------------------------------------------------------------------------------------------
REF_DRIVER = re.compile(r"\b(he|his|him|himself|she|her)\b")
REF_PLACE = re.compile(r"\b(there|that (race|circuit|track|grand prix|gp)|the same (race|circuit|track|grand prix|gp)|same place)\b")
REF_YEAR = re.compile(r"\b(that (year|season)|the same (year|season)|same (year|season))\b")


def references(text):
    """Returns the set of cached slot kinds the message points to: any of {'driver', 'place', 'year'}."""
    t = norm(text)
    out = set()
    if REF_DRIVER.search(t):
        out.add("driver")
    if REF_PLACE.search(t):
        out.add("place")
    if REF_YEAR.search(t):
        out.add("year")
    return out


# a message that names a topic of its own is a question, not a bare continuation
TOPIC_WORD = re.compile(r"\b(win|wins|won|winner|points?|podiums?|races?|poles?|stops?|pit|pits|finish|finishes|finished|laps?|"
                        r"results?|standings?|championships?|grid|teammates?|fastest|starts?|started|"
                        r"dnfs?|retired|compare|versus|vs|better|average|best|worst|score|scored|entries|seasons?)\b|\b(qualif|reliab|retire|poles?)")


def has_topic(text):
    return bool(TOPIC_WORD.search(norm(text)))


def is_elliptical(text):
    """Bare continuation ('And in 2020?', 'What about Norris?', 'Norris?', '2021?'): keep the whole cache and replace only
    the named slot. A message that names a topic of its own ('hamilton wins at singapor', 'When did he last win there?')
    is a question: its slots come from the message (plus pronoun references), never from the whole cache."""
    t = norm(text)
    if START_CUE.search(t) or ANY_CUE.search(t):
        return True
    return not has_topic(t)
