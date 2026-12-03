"""The intent set: 9 retrieval intents + podium prediction + out of scope (11 labels).

EXAMPLES are the phrasings the embedding classifier is built from. The labelled evaluation set
(eval/intent_test_set.csv) is written separately and phrased differently.
"""

INTENTS = {
    "driver_performance": "A driver's statistics: points, wins, podiums, races, average finish, best finish, for a season, "
                          "a range of seasons, a career, or at one circuit.",
    "constructor_performance": "A team's statistics over a season or period: points, wins, podiums, reliability (share of "
                               "entries classified).",
    "head_to_head": "Two drivers compared in the races they both started, usually as teammates: who finished ahead more often.",
    "race_result": "The result of one Grand Prix in one year: winner, podium, finishing order, where a driver finished.",
    "circuit_facts": "Facts about a circuit: where it is, how many races were held there, first/last year, most successful drivers there.",
    "qualifying_grid": "Qualifying and the starting grid: pole positions, Q3 appearances, qualifying positions, places gained from grid to finish.",
    "pit_stops": "Pit stops: fastest pit stop in a race, number of stops, average stop time for a driver or a race.",
    "season_standings": "A whole season: points leader or champion by summed race points, top drivers or teams, number of races and drivers.",
    "team_history": "Which teams a driver drove for, a team's driver line-up in a season, drivers who changed teams between two seasons.",
    "podium_prediction": "Predict whether a driver will finish on the podium in a given race (uses the Milestone 1 model).",
    "out_of_scope": "Anything the F1 knowledge graph cannot answer: non-F1 topics, salaries, opinions, future seasons, weather, news.",
}

RETRIEVAL_INTENTS = [k for k in INTENTS if k not in ("podium_prediction", "out_of_scope")]

EXAMPLES = {
    "driver_performance": [
        "How many points did Verstappen score in 2021?", "How many races has Alonso won in his career?",
        "What is Hamilton's average finishing position at Silverstone?", "How many podiums did Leclerc get in 2022?",
        "What was Sainz's best result in 2020?", "How many Grands Prix did Raikkonen start?",
        "Number of victories for Vettel between 2010 and 2013", "Give me Norris's stats for 2023",
    ],
    "constructor_performance": [
        "How reliable was Williams between 2014 and 2021?", "How many points did Ferrari score in 2019?",
        "How many wins did Red Bull get in 2023?", "How many podiums did McLaren have from 2012 to 2020?",
        "What percentage of Haas entries finished in 2018?", "How did Mercedes do as a team in 2016?",
        "How often did Toro Rosso cars retire between 2010 and 2015?", "Team results for Alpine in 2022",
    ],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?", "Hamilton vs Bottas as teammates",
        "Compare Leclerc and Sainz at Ferrari", "Did Vettel beat Webber more often when they were teammates?",
        "Head to head between Russell and Hamilton in 2023", "Who had the upper hand, Rosberg or Hamilton?",
        "Verstappen against Perez in shared races", "How many times did Ocon finish ahead of Gasly?",
    ],
    "race_result": [
        "Who won the 2019 German Grand Prix?", "What was the podium of the 2021 Abu Dhabi Grand Prix?",
        "Where did Hamilton finish in the 2020 Turkish Grand Prix?", "Give me the top 10 of the 2016 Spanish Grand Prix",
        "Who came second in Monaco 2018?", "Results of the 2022 British GP",
        "Did Perez finish the 2021 Mexico City Grand Prix?", "Who scored points at the 2019 Brazilian Grand Prix?",
    ],
    "circuit_facts": [
        "Where is the Hungaroring?", "How many races were held at Monza?", "In which country is Suzuka?",
        "When was the first race at Silverstone?", "Which driver has won the most at Spa?",
        "Which city is the Circuit Gilles Villeneuve in?", "How many Grands Prix took place at Interlagos?",
        "Who are the most successful drivers at Monaco?",
    ],
    "qualifying_grid": [
        "How many pole positions did Leclerc get in 2022?", "Who was on pole for the 2021 Italian Grand Prix?",
        "Which driver gained the most places from the grid at Monza in 2021?", "How many times did Albon reach Q3 in 2023?",
        "What was Russell's average qualifying position in 2022?", "Qualifying order of the 2019 Japanese Grand Prix",
        "Who had the most poles in 2020?", "How many places did Perez make up in the 2022 Saudi Arabian Grand Prix?",
    ],
    "pit_stops": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?", "How many pit stops did Hamilton make in the 2021 Abu Dhabi Grand Prix?",
        "Average pit stop time in the 2019 Brazilian Grand Prix", "Which driver stopped the most times at the 2022 Monaco Grand Prix?",
        "How long was Verstappen's quickest stop in 2021?", "Pit stop summary for Norris in 2023",
        "Who had the slowest stops at the 2020 Austrian Grand Prix?", "How many stops per race did Alonso average in 2022?",
    ],
    "season_standings": [
        "Who led the points in 2021?", "Which driver scored the most points in 2016?", "Top 5 drivers of 2019 by points",
        "Which team scored the most points in 2020?", "How many races were there in 2022?",
        "How many different drivers raced in 2018?", "Who won the most races in 2023?", "Constructor points ranking for 2017",
    ],
    "team_history": [
        "Which drivers changed teams between 2020 and 2021?", "Which teams did Alonso drive for?",
        "Who drove for Ferrari in 2019?", "Who were Mercedes's drivers in 2014?", "What team was Vettel with in 2016?",
        "List the teams Sainz has raced for", "Which drivers moved to a new team from 2018 to 2019?",
        "Who was Hamilton's team in 2010?",
    ],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix", "Will Leclerc finish on the podium in Monaco 2024?",
        "What are Verstappen's chances of a podium at the 2023 Dutch Grand Prix?", "Podium probability for Hamilton starting P5 in Silverstone 2024",
        "Can Piastri get a top 3 at the 2024 Italian Grand Prix?", "Run the podium model for Sainz in Australia 2024",
        "Would Russell make the podium from pole in Las Vegas 2023?", "Estimate Alonso's podium chance in Bahrain 2023",
    ],
    "out_of_scope": [
        "What is the capital of France?", "How much does Hamilton earn per year?", "What is the weather in Monaco tomorrow?",
        "Who will win the 2030 championship?", "Tell me a joke", "Who is the team principal of Ferrari?",
        "What tyre compound did Verstappen use?", "Recommend a good football team to support",
    ],
}

# ---------------------------------------------------------------------------------------------------------------
# Rule-based classifier: keyword / pattern scores per intent, plus entity signals. Paraphrase patterns are regexes.
# ---------------------------------------------------------------------------------------------------------------
import re

from .gazetteer import norm

PATTERNS = {
    "podium_prediction": [(r"\bpredict\w*\b", 4), (r"\b(chance|chances|probability|odds|likely|likelihood)\b", 3),
                          (r"\bwill \w+ (finish|make|get|be) (on )?(the )?(podium|top 3|top three)", 4),
                          (r"\b(would|could|can) \w+ (make|get|reach|finish) (on )?(the )?(podium|top 3|top three)", 4),
                          (r"\b(podium model|run the model|forecast|estimate)\b", 3)],
    "pit_stops": [(r"\bpit ?stops?\b", 4), (r"\bpit\b", 3), (r"\bstops?\b", 2), (r"\bstopped\b", 2), (r"\bpitted\b", 3),
                  (r"\b(box|boxed|pit lane)\b", 2)],
    "qualifying_grid": [(r"\bpoles?\b", 3), (r"\bpole positions?\b", 4), (r"\bqualif\w*\b", 4), (r"\bq3\b", 4), (r"\bq2\b", 3),
                        (r"\b(places? gained|gained|made up|make up|positions? gained|lost places|grid to finish)\b", 4),
                        (r"\bfrom the grid\b", 3), (r"\bstarting grid\b", 3), (r"\bstarted from\b", 2), (r"\bgrid\b", 1)],
    "head_to_head": [(r"\b(vs|versus|against)\b", 3), (r"\bteammates?\b", 3), (r"\bhead to head\b", 5),
                     (r"\b(ahead more often|finished ahead|beat|beaten|outperform\w*|upper hand|better than)\b", 3),
                     (r"\bcompare\b", 2)],
    "race_result": [(r"\bwho won the\b", 3), (r"\b(winner|won|win) (of|at) the\b", 2), (r"\bpodium of\b", 3),
                    (r"\b(finishing order|classification|top (10|ten|5|five) of|results? of)\b", 3),
                    (r"\bwhere did \w+ finish\b", 3), (r"\bdid \w+ finish\b", 3), (r"\bcame (first|second|third|\d+\w*)\b", 3),
                    (r"\b(grand prix|gp)\b", 1), (r"\bscored points at\b", 2)],
    "circuit_facts": [(r"\bwhere is\b", 3), (r"\b(located|location|which city|which country|what country|in which country)\b", 3),
                      (r"\bhow many (races|grands? prix|grand prix|times) (were |was |have been |has been )?(held|run|raced|staged|took place|hosted)\b", 4),
                      (r"\b(held|hosted|took place|staged)\b", 2), (r"\bfirst (race|grand prix) (at|in)\b", 3),
                      (r"\b(most successful|won the most|most wins) (driver )?(at|in)\b", 3), (r"\bcircuit\b", 1), (r"\btrack\b", 1)],
    "season_standings": [(r"\b(champion|championship|title|standings|leader|led the points|points leader)\b", 3),
                         (r"\b(most points|top \d+ drivers|top \w+ drivers|ranking|ranked)\b", 3),
                         (r"\bhow many (races|grands prix|rounds) (were there|in)\b", 3), (r"\bhow many (different )?drivers (raced|took part|competed)\b", 3),
                         (r"\bwho won the most races\b", 3), (r"\bseason\b", 1)],
    "team_history": [(r"\b(changed|switched|moved to|move to|swapped) (teams?|a new team)\b", 5), (r"\bchanged teams\b", 5),
                     (r"\b(teams?|which team|what team) (did|was|has) \w+ (drive|drove|race|raced|with|been)\b", 4),
                     (r"\bdrove for\b", 4), (r"\bdrive for\b", 3), (r"\braced for\b", 4), (r"\b(line ?up|lineup|drivers of|'s drivers|s drivers)\b", 3),
                     (r"\bwho drove\b", 4), (r"\bteam was \w+ (with|in)\b", 3), (r"\bteams \w+ (has )?(raced|driven) for\b", 4),
                     (r"\b\w+ s team\b", 2)],
    "constructor_performance": [(r"\b(reliable|reliability|retire\w*|dnf\w*|breakdowns?|mechanical)\b", 3),
                                (r"\bas a team\b", 3), (r"\bteam (results|points|wins|record)\b", 3), (r"\bclassified\b", 2)],
    "driver_performance": [(r"\b(how many )?(points|wins|victories|podiums|races won|starts|races)\b", 1),
                           (r"\b(career|average finish\w*|best (result|finish)|stats|statistics|record)\b", 2),
                           (r"\bhow many (wins|podiums|points|victories|races|grands prix)\b", 2)],
}

OOS_PATTERNS = [r"\b(salary|earn\w*|net worth|paid|money|contract value|girlfriend|wife|married|instagram|twitter)\b",
                r"\b(weather|forecast for tomorrow|temperature|rain tomorrow)\b", r"\b(team principal|boss of|ceo|owner of)\b",
                r"\b(tyre|tire|compound|engine supplier|power unit|sponsor|livery|car design|aero)\b",
                r"\b(joke|recipe|football|soccer|nba|tennis|movie|song|capital of|president of|stock)\b",
                r"\b(will win the 20[3-9]\d|20[3-9]\d (season|championship|title))\b", r"\b(opinion|favourite|favorite|best ever|goat|greatest)\b",
                r"\b(lap ?times?|fastest lap|top speed|sprint)\b"]

F1_WORDS = r"\b(f1|formula ?1|formula one|grand prix|gp|race|races|raced|racing|driver|drivers|team|teams|constructor|constructors|" \
           r"circuit|track|podium|podiums|pole|poles|qualifying|grid|pit|stops?|points|wins|won|season|championship|" \
           r"teammates?|finish\w*|standings)\b"


class RuleIntentClassifier:
    """Keyword and paraphrase-pattern scoring. Returns (label, score, scores)."""

    def __init__(self, min_score=2):
        self.min_score = min_score
        self.compiled = {k: [(re.compile(p), w) for p, w in v] for k, v in PATTERNS.items()}
        self.oos = [re.compile(p) for p in OOS_PATTERNS]
        self.f1 = re.compile(F1_WORDS)

    def scores(self, text, ents=None):
        t = norm(text)
        s = {k: sum(w for p, w in pats if p.search(t)) for k, pats in self.compiled.items()}
        if ents is not None:
            n_drivers = len(ents.drivers) + (1 if ents.ambiguous_driver else 0)
            if n_drivers >= 2:
                s["head_to_head"] += 2
            if (ents.constructor or ents.ambiguous_constructor) and not n_drivers:
                s["constructor_performance"] += 1
                s["team_history"] += 1 if re.search(r"\b(who|drivers?)\b", t) else 0
            if n_drivers == 1 or ents.pronoun:
                s["driver_performance"] += 1
            if ents.gp and ents.year_from:
                s["race_result"] += 1
            if ents.circuit and not (n_drivers or ents.year_from or ents.constructor):
                s["circuit_facts"] += 1
            if ents.year_from and not (n_drivers or ents.constructor or ents.circuit or ents.gp):
                s["season_standings"] += 1
            if ents.grid and n_drivers:
                s["podium_prediction"] += 1
        return s

    def is_out_of_scope(self, text, ents):
        t = norm(text)
        if any(p.search(t) for p in self.oos):
            return True
        if ents is not None and (ents.any_entity() or ents.year_from or ents.pronoun):
            return False
        return not self.f1.search(t)

    def predict(self, text, ents=None):
        if self.is_out_of_scope(text, ents):
            return "out_of_scope", 99, {}
        s = self.scores(text, ents)
        label = max(s, key=s.get)
        best = s[label]
        if best < self.min_score:
            return None, best, s          # no confident intent: follow-up or clarification is decided by the session
        return label, best, s
