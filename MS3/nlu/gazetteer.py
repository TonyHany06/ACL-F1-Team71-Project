"""Name lists for entity extraction, built once from the Milestone 2 CSVs (the same data that is in the graph).

Every entity resolves to the ID used in the knowledge graph (driverId, constructorId, circuitId, raceId),
so the Cypher templates receive IDs as parameters and never user text.
"""
import os
import re
import unicodedata
from functools import lru_cache

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def norm(text):
    """Lower case, accents removed, punctuation turned into spaces: 'Pérez' -> 'perez', 'Red-Bull' -> 'red bull'."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = text.replace("&amp;", "and").lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Surnames that are also ordinary English words: matched only when the user capitalises them ("Hunt", not "hunt").
COMMON_WORD_SURNAMES = {"love", "hunt", "hill", "may", "will", "brown", "green", "white", "black", "bell", "king",
                        "rose", "long", "young", "new", "miles", "rich", "price", "hall", "wood", "stone", "rice",
                        "west", "day", "ford", "field", "grand", "race", "best", "lane", "sharp", "barber", "glass",
                        "cross", "fry", "turner", "moore", "walker", "parker", "ward", "fisher", "baker", "gray",
                        "grey", "bird", "fox", "lord", "page", "shaw", "nice", "stuck", "bonnet", "moss", "brooks",
                        "pace", "speed", "pilot", "driver", "team", "most", "more", "team", "watson", "gordon"}

# Nicknames and first names that unambiguously mean one modern driver (driverRef on the right).
DRIVER_ALIASES = {"max": "max_verstappen", "lewis": "hamilton", "checo": "perez", "seb": "vettel",
                  "kimi": "raikkonen", "fernando": "alonso", "lando": "norris", "charles": "leclerc",
                  "valtteri": "bottas", "daniel": "ricciardo", "carlos": "sainz", "oscar": "piastri",
                  "pierre": "gasly", "esteban": "ocon", "lance": "stroll", "yuki": "tsunoda",
                  "alex albon": "albon", "nico hulkenberg": "hulkenberg", "hulk": "hulkenberg",
                  "schumi": "michael_schumacher", "msc": "michael_schumacher"}

# Short names and compact aliases for constructors (constructorRef on the right).
CONSTRUCTOR_ALIASES = {"redbull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull",
                       "mercedes amg": "mercedes", "merc": "mercedes", "amg": "mercedes",
                       "scuderia ferrari": "ferrari", "alpha tauri": "alphatauri", "toro rosso": "toro_rosso",
                       "tororosso": "toro_rosso", "str": "toro_rosso", "racing bulls": "rb", "vcarb": "rb",
                       "rb f1": "rb", "visa cashapp rb": "rb", "alpine": "alpine", "haas": "haas", "aston": "aston_martin",
                       "force india": "force_india", "racing point": "racing_point", "sauber": "sauber",
                       "kick sauber": "sauber", "stake": "sauber", "alfa": "alfa", "williams": "williams",
                       "mclaren": "mclaren", "renault": "renault", "lotus f1": "lotus_f1", "brawn gp": "brawn",
                       "bar": "bar", "jordan": "jordan", "minardi": "minardi", "toyota": "toyota", "honda": "honda"}

# Words that name constructors but are mostly ordinary words; never matched as a constructor on their own.
CONSTRUCTOR_STOP = {"march", "spirit", "shadow", "eagle", "pacific", "life", "wolf", "token", "ensign", "onyx",
                    "rial", "re", "hall", "fry", "moore", "turner", "watson", "stewart", "brabham", "surtees",
                    "fittipaldi", "penske", "amon", "simca", "rae", "elder", "dunn", "olson", "nichels", "pawl",
                    "ewing", "klenk", "kuzma", "trevis", "stevens", "lambo", "milano", "boro", "maki", "protos",
                    "phillips", "sutton", "lyncar", "trojan", "theodore", "martini", "connew", "kojima", "lec",
                    "politoys", "merzario", "rebaque", "scirocco", "shannon", "sherman", "stebro", "deidt", "langley",
                    "schroeder", "snowberger", "wetteroth", "apollon", "bellasi", "christensen", "derrington",
                    "lesovsky", "mcguire", "meskowski", "marchese", "kauhsen", "bromme", "gilby", "emeryson",
                    "boro", "enb", "afm", "ats", "mbm", "ram", "lds", "hwm", "jbw", "era", "emw", "brp", "ags", "lola"}

# Grand Prix by country or common short form (GP name without "Grand Prix" on the right).
GP_ALIASES = {"brazil": "brazilian", "interlagos": "brazilian", "sao paulo": "sao paulo", "italy": "italian",
              "japan": "japanese", "spain": "spanish", "hungary": "hungarian", "belgium": "belgian",
              "netherlands": "dutch", "holland": "dutch", "austria": "austrian", "canada": "canadian",
              "mexico": "mexico city", "mexican": "mexico city", "bahrain": "bahrain", "saudi": "saudi arabian",
              "saudi arabia": "saudi arabian", "jeddah": "saudi arabian", "azerbaijan": "azerbaijan",
              "baku": "azerbaijan", "singapore": "singapore", "china": "chinese", "australia": "australian",
              "germany": "german", "france": "french", "portugal": "portuguese", "turkey": "turkish",
              "russia": "russian", "korea": "korean", "india": "indian", "malaysia": "malaysian",
              "monaco": "monaco", "usa": "united states", "us": "united states", "cota": "united states",
              "austin": "united states", "vegas": "las vegas", "las vegas": "las vegas", "miami": "miami",
              "qatar": "qatar", "abu dhabi": "abu dhabi", "imola": "emilia romagna", "silverstone": "british",
              "britain": "british", "uk": "british", "monza": "italian", "spa": "belgian", "suzuka": "japanese",
              "zandvoort": "dutch", "montreal": "canadian", "budapest": "hungarian", "hungaroring": "hungarian",
              "melbourne": "australian", "shanghai": "chinese", "sochi": "russian", "yas marina": "abu dhabi",
              "losail": "qatar", "lusail": "qatar", "sakhir": "bahrain", "barcelona": "spanish",
              "catalunya": "spanish", "red bull ring": "austrian", "spielberg": "austrian",
              "marina bay": "singapore", "hockenheim": "german", "magny cours": "french", "paul ricard": "french"}

CIRCUIT_ALIASES = {"spa": "spa", "spa francorchamps": "spa", "cota": "americas", "circuit of the americas": "americas",
                   "austin": "americas", "red bull ring": "red_bull_ring", "spielberg": "red_bull_ring",
                   "yas marina": "yas_marina", "marina bay": "marina_bay", "albert park": "albert_park",
                   "montreal": "villeneuve", "gilles villeneuve": "villeneuve", "interlagos": "interlagos",
                   "hermanos rodriguez": "rodriguez", "mexico city": "rodriguez", "paul ricard": "ricard",
                   "barcelona": "catalunya", "catalunya": "catalunya", "jeddah": "jeddah", "lusail": "losail",
                   "losail": "losail", "imola": "imola", "monza": "monza", "silverstone": "silverstone",
                   "suzuka": "suzuka", "zandvoort": "zandvoort", "hungaroring": "hungaroring", "budapest": "hungaroring",
                   "baku": "baku", "sochi": "sochi", "shanghai": "shanghai", "sepang": "sepang", "sakhir": "bahrain",
                   "bahrain international": "bahrain", "monaco": "monaco", "monte carlo": "monaco",
                   "las vegas": "vegas", "vegas": "vegas", "miami": "miami", "hockenheim": "hockenheimring",
                   "hockenheimring": "hockenheimring", "nurburgring": "nurburgring", "portimao": "portimao",
                   "mugello": "mugello", "istanbul": "istanbul", "magny cours": "magny_cours", "melbourne": "albert_park",
                   "indianapolis": "indianapolis", "yeongam": "yeongam", "buddh": "buddh", "valencia": "valencia"}


def _load(name):
    return pd.read_csv(os.path.join(DATA_DIR, f"{name}.csv"), na_values=["\\N"], keep_default_na=False)


class Gazetteer:
    """All names the extractor can match, with lookups from name -> IDs."""

    def __init__(self):
        self.drivers = _load("drivers")
        self.constructors = _load("constructors")
        self.circuits = _load("circuits")
        self.races = _load("races")
        results = _load("results")[["raceId", "driverId", "constructorId"]].merge(
            self.races[["raceId", "year"]], on="raceId")

        self.driver_name = {r.driverId: f"{r.forename} {r.surname}" for r in self.drivers.itertuples()}
        self.driver_years = results.groupby("driverId")["year"].agg(set).to_dict()
        self.driver_starts = results.groupby("driverId").size().to_dict()
        self.constructor_name = dict(zip(self.constructors.constructorId, self.constructors["name"].str.replace("&amp;", "&")))
        self.constructor_years = results.groupby("constructorId")["year"].agg(set).to_dict()
        self.constructor_entries = results.groupby("constructorId").size().to_dict()
        self.circuit_name = dict(zip(self.circuits.circuitId, self.circuits["name"]))
        self.max_year = int(self.races["year"].max())
        self.min_year = int(self.races["year"].min())

        # phrase -> set of IDs
        self.driver_phrases = {}
        ref_to_id = dict(zip(self.drivers.driverRef, self.drivers.driverId))
        for r in self.drivers.itertuples():
            full, sur = norm(f"{r.forename} {r.surname}"), norm(r.surname)
            self._add(self.driver_phrases, full, r.driverId)
            self._add(self.driver_phrases, sur, r.driverId)
        for alias, ref in DRIVER_ALIASES.items():
            if ref in ref_to_id:
                self.driver_phrases[norm(alias)] = {ref_to_id[ref]}
        self.driver_codes = {}
        for r in self.drivers.itertuples():
            if isinstance(r.code, str) and len(r.code) == 3:
                self.driver_codes.setdefault(r.code.upper(), set()).add(r.driverId)

        self.constructor_phrases = {}
        cref_to_id = dict(zip(self.constructors.constructorRef, self.constructors.constructorId))
        for r in self.constructors.itertuples():
            n = norm(r.name.replace("&amp;", "&"))
            if n in CONSTRUCTOR_STOP or self.constructor_entries.get(r.constructorId, 0) < 10:
                continue
            self._add(self.constructor_phrases, n, r.constructorId)
            if n.endswith(" f1 team"):
                self._add(self.constructor_phrases, n[: -len(" f1 team")], r.constructorId)
        for alias, ref in CONSTRUCTOR_ALIASES.items():
            if ref in cref_to_id:
                self.constructor_phrases[norm(alias)] = {cref_to_id[ref]}

        self.circuit_phrases = {}
        ref_c = dict(zip(self.circuits.circuitRef, self.circuits.circuitId))
        raced = set(self.races.circuitId)
        for r in self.circuits.itertuples():
            if r.circuitId not in raced:
                continue
            self._add(self.circuit_phrases, norm(r.name), r.circuitId)
            self._add(self.circuit_phrases, norm(r.circuitRef.replace("_", " ")), r.circuitId)
            if isinstance(r.location, str):
                self._add(self.circuit_phrases, norm(r.location), r.circuitId)
        for alias, ref in CIRCUIT_ALIASES.items():
            if ref in ref_c:
                self.circuit_phrases[norm(alias)] = {ref_c[ref]}

        # Grand Prix names without the words "Grand Prix": 'british', 'abu dhabi', ...
        self.gp_names = {}
        for name in self.races["name"].unique():
            key = norm(name).replace(" grand prix", "").strip()
            self.gp_names[key] = name
        for alias, key in GP_ALIASES.items():
            if key in self.gp_names:
                self.gp_names.setdefault(norm(alias), self.gp_names[key])

    COUNTRY_ALIASES = {"britain": "uk", "great britain": "uk", "united kingdom": "uk", "america": "usa", "united states": "usa",
                       "holland": "netherlands", "emirates": "uae"}

    def country_gp(self, phrase, year_from, year_to):
        """A country named with ONE year ('Hungary 2021') is that year's Grand Prix only when the country hosted exactly one race
        that season (Italy 2019 -> Italian GP; Italy 2020 hosted three, USA 2022 two: no answer, the caller asks). None otherwise."""
        if year_from is None or year_from != year_to:
            return None
        if not hasattr(self, "_country_races"):
            r = self.races.merge(self.circuits[["circuitId", "country"]], on="circuitId")
            self._country_races = {}
            for row in r.itertuples():
                self._country_races.setdefault((norm(row.country), int(row.year)), []).append(row.name)
        key = norm(self.COUNTRY_ALIASES.get(phrase, phrase))
        names = self._country_races.get((key, int(year_from)))
        return names[0] if names and len(names) == 1 else None

    @staticmethod
    def _add(table, phrase, value):
        if phrase:
            table.setdefault(phrase, set()).add(value)

    # ---------- race lookups ----------
    def races_by_gp_year(self, gp_name, year):
        r = self.races[(self.races["name"] == gp_name) & (self.races["year"] == year)]
        return r.sort_values("round")

    def gp_circuits(self, gp_name, year_from=None, year_to=None):
        """CircuitIds that hosted this Grand Prix name (optionally only in a year range), sorted by number of races.
        Singapore Grand Prix -> [15]; British Grand Prix -> [Silverstone, Brands Hatch, Aintree]."""
        r = self.races[self.races["name"] == gp_name]
        if year_from is not None:
            r = r[r["year"] >= year_from]
        if year_to is not None:
            r = r[r["year"] <= year_to]
        counts = r.groupby("circuitId").size().sort_values(ascending=False)
        return [int(c) for c in counts.index]

    def races_by_circuit_year(self, circuit_id, year):
        r = self.races[(self.races["circuitId"] == circuit_id) & (self.races["year"] == year)]
        return r.sort_values("round")

    def race_label(self, race_id):
        r = self.races[self.races["raceId"] == race_id].iloc[0]
        return f"{int(r.year)} {r['name']}"

    def race_row(self, race_id):
        return self.races[self.races["raceId"] == race_id].iloc[0]


@lru_cache(maxsize=1)
def get_gazetteer():
    return Gazetteer()
