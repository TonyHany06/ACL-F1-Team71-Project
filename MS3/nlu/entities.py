"""Entity extraction: drivers, constructors, circuits, races (Grand Prix + year), seasons and year ranges.

The extractor only finds names and resolves them to graph IDs. It never guesses: a name that fits several drivers
(e.g. 'Schumacher') is returned as ambiguous so the assistant can ask the user.
"""
import difflib
import re
import unicodedata
from dataclasses import dataclass, field, asdict

from .gazetteer import get_gazetteer, norm, COMMON_WORD_SURNAMES

MODERN_FROM = 2010   # with no year in the message, a surname that fits exactly one driver active since 2010 resolves to him

FUZZY_SKIP = {"season", "seasons", "points", "podium", "podiums", "driver", "drivers", "constructor", "constructors",
              "circuit", "circuits", "races", "starts", "start", "started", "finish", "finished", "position", "positions",
              "qualifying", "pole", "poles", "fastest", "stops", "stop", "average", "between", "before", "after",
              "which", "where", "there", "their", "about", "against", "teammate", "teammates", "championship",
              "leader", "winner", "winners", "victories", "reliable", "reliability", "changed", "teams", "grand",
              "predict", "prediction", "chance", "chances", "would", "could", "should", "places", "gained", "result",
              "results", "career", "record", "total", "first", "second", "third", "fourth", "fifth", "ahead",
              "often", "compare", "comparison", "versus", "during", "since", "until", "season", "standings",
              "score", "scored", "hello", "thanks", "weather", "recipe", "france", "spain", "italy", "japan",
              "brazil", "mexico", "canada", "austria", "monaco", "qatar", "miami", "britain", "british", "held",
              "located", "lineup", "drove", "drive", "racing", "point", "bulls"}


@dataclass
class Entities:
    drivers: list = field(default_factory=list)          # resolved driverIds, in order of mention
    ambiguous_driver: dict = None                        # {"mention": str, "candidates": [ids]}
    constructor: int = None
    ambiguous_constructor: dict = None
    circuit: int = None
    ambiguous_circuit: dict = None
    gp: str = None                                       # Grand Prix name exactly as in races.csv
    year_from: int = None
    year_to: int = None
    pronoun: bool = False                                # 'he', 'his', 'him': refers to the cached driver
    grid: int = None                                     # prediction only: 'from P3', 'starting on pole'
    quali_pos: int = None                                # prediction only: 'qualified 2nd'
    team_scope: bool = False                             # 'team', 'constructor' words: standings by team
    unresolved_names: list = field(default_factory=list) # capitalised words that look like names but match nothing
    masked: str = None                                   # message with names replaced: DRIVER, TEAM, CIRCUIT, RACE, YEAR
    relative_race: bool = False                          # 'the next race', 'this weekend's Grand Prix': no race can be resolved

    def to_dict(self):
        return asdict(self)

    def any_entity(self):
        return bool(self.drivers or self.ambiguous_driver or self.constructor or self.ambiguous_constructor
                    or self.circuit or self.ambiguous_circuit or self.gp)


def _ascii(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


YEAR = r"(19[5-9]\d|20[0-4]\d)"

# 'the next race', 'upcoming Grand Prix', "this weekend's race", 'tomorrow's GP': the data has no calendar of
# future races, so the assistant must ask which race is meant instead of guessing.
RELATIVE_RACE = re.compile(r"\b(next|upcoming|coming|following|this weekend s?|today s|tomorrow s|current|latest|"
                           r"forthcoming|this season s)\s+(race|grand prix|gp|round|event|weekend)\b")


def extract_years(text):
    t = norm(text)
    m = re.search(rf"(?:between|from) {YEAR} (?:and|to|until|till) {YEAR}", t) or re.search(rf"{YEAR} (?:to|until|till|and) {YEAR}", t)
    if not m:
        m = re.search(rf"{YEAR}\s*-\s*{YEAR}", _ascii(text))
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return a, b
    m = re.search(rf"(?:before|prior to|until|up to) {YEAR}", t)
    if m:
        y = int(m.group(1))
        word = re.search(r"(before|prior to|until|up to)", m.group(0)).group(1)
        return None, (y - 1 if word in ("before", "prior to") else y)
    m = re.search(rf"(?:after) {YEAR}", t)
    if m:
        return int(m.group(1)) + 1, None
    m = re.search(rf"(?:since) {YEAR}", t)
    if m:
        return int(m.group(1)), None
    years = [int(y) for y in re.findall(rf"\b{YEAR}\b", t)]
    if years:
        return min(years), max(years)
    return None, None


def extract_grid(text):
    t = norm(text)
    if re.search(r"\b(from|on|starting on|starts on|start on) pole\b", t) or "pole position" in t and "start" in t:
        return 1
    m = re.search(r"\b(?:from|starting|starts|start|starting from|grid|grid slot|grid position|lining up)\s*(?:p|position|slot)?\s*(\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m and not re.search(YEAR, m.group(0)):
        v = int(m.group(1))
        return v if 1 <= v <= 40 else None
    m = re.search(r"\bp(\d{1,2})\b", t)
    if m and re.search(r"\b(start|starting|grid|from)\b", t):
        return int(m.group(1))
    return None


def extract_quali(text):
    t = norm(text)
    m = re.search(r"\bqualif(?:ied|ying|ies)\s*(?:in\s*)?(?:p|position)?\s*(\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m:
        v = int(m.group(1))
        return v if 1 <= v <= 40 else None
    return None


class EntityExtractor:
    def __init__(self, gaz=None):
        self.g = gaz or get_gazetteer()
        self.max_n = 5
        # fuzzy targets: surnames of drivers who raced since 2000 (typos like 'Verstapen', 'Lecler')
        recent = [d for d, yrs in self.g.driver_years.items() if max(yrs) >= 2000]
        self.fuzzy_surnames = {}
        for d in recent:
            s = norm(self.g.drivers.set_index("driverId").at[d, "surname"])
            if len(s) >= 5:
                self.fuzzy_surnames.setdefault(s, set()).add(d)
        # fuzzy targets for places: single-word circuit names and unambiguous GP names (not ordinary place words)
        self.fuzzy_places = sorted(
            k for k in set(self.g.circuit_phrases) | (set(self.g.gp_names) & GP_STRONG)
            if " " not in k and len(k) >= 6 and k not in PLACE_FUZZY_EXCLUDE)

    # ---------- driver resolution ----------
    def resolve_drivers(self, candidates, year_from=None, year_to=None):
        """Return (resolved_id or None, remaining candidates). Never picks between two plausible drivers."""
        cands = sorted(candidates)
        if len(cands) == 1:
            return cands[0], cands
        if year_from or year_to:
            lo, hi = year_from or self.g.min_year, year_to or self.g.max_year
            active = [d for d in cands if any(lo <= y <= hi for y in self.g.driver_years.get(d, ()))]
            if len(active) == 1:
                return active[0], active
            if active and year_from and year_to:          # a closed range that still fits several drivers: ask
                return None, active
            cands = active or cands                       # open range ('before 2020'): fall through to the modern rule
        modern = [d for d in cands if max(self.g.driver_years.get(d, {0})) >= MODERN_FROM]
        if len(modern) == 1:
            return modern[0], modern
        return None, cands

    def resolve_by_years(self, candidates, years_table, year_from, year_to):
        cands = sorted(candidates)
        if len(cands) == 1:
            return cands[0], cands
        lo, hi = year_from or self.g.min_year, year_to or self.g.max_year
        active = [c for c in cands if any(lo <= y <= hi for y in years_table.get(c, ()))]
        if len(active) == 1:
            return active[0], active
        # most entries wins only if it dominates (>= 5x every other)
        ranked = sorted(active or cands, key=lambda c: -self.g.constructor_entries.get(c, 0))
        if len(ranked) > 1 and self.g.constructor_entries.get(ranked[0], 0) >= 5 * self.g.constructor_entries.get(ranked[1], 1):
            return ranked[0], ranked
        return None, ranked

    # ---------- main ----------
    def extract(self, text):
        g = self.g
        e = Entities()
        e.year_from, e.year_to = extract_years(text)
        e.grid = extract_grid(text)
        e.quali_pos = extract_quali(text)
        t_norm = norm(text)
        e.pronoun = bool(re.search(r"\b(he|his|him|himself)\b", t_norm))
        e.relative_race = bool(RELATIVE_RACE.search(t_norm))
        e.team_scope = bool(re.search(r"\b(team|teams|constructor|constructors)\b", t_norm))

        orig_tokens = re.findall(r"[A-Za-z0-9]+", _ascii(text).replace("&", " and "))
        tokens = [w.lower() for w in orig_tokens]
        used = [False] * len(tokens)
        tags = [None] * len(tokens)                      # placeholder per token, for the masked text
        driver_mentions, constructor_hits, circuit_hits, gp_hits = [], [], [], []

        # 3-letter driver codes typed in capitals: 'VER', 'HAM'
        for i, w in enumerate(orig_tokens):
            if len(w) == 3 and w.isupper() and w in g.driver_codes:
                driver_mentions.append((w, g.driver_codes[w]))
                used[i] = True
                tags[i] = "DRIVER"

        for n in range(self.max_n, 0, -1):
            for i in range(0, len(tokens) - n + 1):
                if any(used[i:i + n]):
                    continue
                phrase = " ".join(tokens[i:i + n])
                if phrase.isdigit():
                    continue
                nxt = " ".join(tokens[i + n:i + n + 2])
                is_gp_context = nxt.startswith("grand prix") or nxt.startswith("gp")
                hit, tag = False, None
                country_gp = None if is_gp_context else g.country_gp(phrase, e.year_from, e.year_to)
                if country_gp:                                   # 'Hungary 2021': one race of that country in that season
                    gp_hits.append(country_gp); hit = True; tag = "RACE"
                elif phrase in g.gp_names and (is_gp_context or phrase in GP_STRONG):
                    gp_hits.append(g.gp_names[phrase]); hit = True; tag = "RACE"
                    if is_gp_context:
                        k = 2 if nxt.startswith("grand prix") else 1
                        for j in range(i + n, min(len(tokens), i + n + k)):
                            used[j] = True
                            tags[j] = "RACE"
                if phrase in g.circuit_phrases and not is_gp_context:
                    circuit_hits.append((phrase, g.circuit_phrases[phrase])); hit = True; tag = tag or "CIRCUIT"
                is_driver = phrase in g.driver_phrases
                if is_driver and n == 1 and phrase in COMMON_WORD_SURNAMES and not orig_tokens[i][0].isupper():
                    is_driver = False
                is_con = phrase in g.constructor_phrases
                if is_driver and is_con:
                    big = max(g.constructor_entries.get(c, 0) for c in g.constructor_phrases[phrase]) >= 300
                    is_driver, is_con = (not big), big
                if is_con:
                    constructor_hits.append((phrase, g.constructor_phrases[phrase])); hit = True; tag = tag or "TEAM"
                elif is_driver and not (hit and n == 1):
                    driver_mentions.append((phrase, g.driver_phrases[phrase])); hit = True; tag = tag or "DRIVER"
                if hit:
                    for j in range(i, i + n):
                        used[j] = True
                        tags[j] = tag

        # fuzzy match for typos in surnames and place names (long tokens only, never common words)
        for i, w in enumerate(tokens):
            if used[i] or len(w) < 5 or w.isdigit() or w in FUZZY_SKIP or w in COMMON_WORD_SURNAMES:
                continue
            d_close = difflib.get_close_matches(w, list(self.fuzzy_surnames), n=1, cutoff=0.85)
            p_close = (difflib.get_close_matches(w, self.fuzzy_places, n=1, cutoff=0.86)
                       if len(w) >= 6 and w not in self.fuzzy_places else [])
            d_r = difflib.SequenceMatcher(None, w, d_close[0]).ratio() if d_close else 0
            p_r = difflib.SequenceMatcher(None, w, p_close[0]).ratio() if p_close else 0
            if p_r > d_r:
                key = p_close[0]
                if key in g.circuit_phrases:
                    circuit_hits.append((key, g.circuit_phrases[key])); used[i] = True; tags[i] = "CIRCUIT"
                elif key in g.gp_names:
                    gp_hits.append(g.gp_names[key]); used[i] = True; tags[i] = "RACE"
            elif d_close:
                driver_mentions.append((w, self.fuzzy_surnames[d_close[0]]))
                used[i] = True
                tags[i] = "DRIVER"
            elif orig_tokens[i][0].isupper() and i > 0:
                e.unresolved_names.append(orig_tokens[i])

        # resolve drivers (keep order, drop duplicates)
        for mention, cands in driver_mentions:
            rid, rest = self.resolve_drivers(cands, e.year_from, e.year_to)
            if rid is not None:
                if rid not in e.drivers:
                    e.drivers.append(rid)
            elif e.ambiguous_driver is None:
                e.ambiguous_driver = {"mention": mention, "candidates": rest[:6]}
        for mention, cands in constructor_hits:
            rid, rest = self.resolve_by_years(cands, g.constructor_years, e.year_from, e.year_to)
            if rid is not None:
                e.constructor = e.constructor or rid
            elif e.ambiguous_constructor is None:
                e.ambiguous_constructor = {"mention": mention, "candidates": rest[:6]}
        for mention, cands in circuit_hits:
            if len(cands) == 1:
                e.circuit = e.circuit or next(iter(cands))
            elif e.ambiguous_circuit is None:
                e.ambiguous_circuit = {"mention": mention, "candidates": sorted(cands)[:6]}
        if gp_hits:
            e.gp = gp_hits[0]
        e.masked = _mask(tokens, tags)
        return e

    def mask(self, text):
        """'How did Hamilton do at the 2021 British GP?' -> 'how did DRIVER do at the YEAR RACE'."""
        return self.extract(text).masked

    # ---------- labels for the interface ----------
    def describe(self, e):
        g = self.g
        out = {}
        if e.drivers:
            out["drivers"] = [g.driver_name[d] for d in e.drivers]
        if e.constructor:
            out["constructor"] = g.constructor_name[e.constructor]
        if e.circuit:
            out["circuit"] = g.circuit_name[e.circuit]
        if e.gp:
            out["grand_prix"] = e.gp
        if e.year_from or e.year_to:
            out["seasons"] = (f"{e.year_from}" if e.year_from == e.year_to else f"{e.year_from or '…'}–{e.year_to or '…'}")
        if e.grid:
            out["grid"] = e.grid
        if e.quali_pos:
            out["qualifying"] = e.quali_pos
        return out


def _mask(tokens, tags):
    out = []
    for w, tag in zip(tokens, tags):
        if tag is None and re.fullmatch(YEAR, w):
            tag = "YEAR"
        piece = tag or w
        if not (tag and out and out[-1] == piece):     # 'Lewis Hamilton' -> one DRIVER, 'British Grand Prix' -> one RACE
            out.append(piece)
    return " ".join(out)


# real places / words that are circuit keys but must not be typo-matched ('kent', 'george' ...)
PLACE_FUZZY_EXCLUDE = {"george", "florida", "california", "nevada", "liverpool", "dallas", "phoenix", "riverside",
                       "ontario", "americas", "charade", "casablanca", "berlin", "brussels", "madrid", "lisbon",
                       "quebec", "detroit", "indianapolis", "valencia", "barcelona", "melbourne", "montreal"}

# GP keys that may be matched without the words 'grand prix' (unambiguous place names)
GP_STRONG = {"abu dhabi", "miami", "las vegas", "monaco", "qatar", "saudi arabian", "emilia romagna", "sao paulo",
             "mexico city", "azerbaijan", "singapore", "bahrain", "70th anniversary"}
