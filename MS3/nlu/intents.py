"""The intent set: 9 retrieval intents + podium prediction + out of scope (11 labels).

EXAMPLES are the phrasings the embedding classifier is built from. The labelled evaluation set
(eval/intent_test_set.csv) is written separately and phrased differently; eval/leakage_check.py enforces it.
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


# Example phrasings for the embedding classifier, written from the intent definitions above (not from any
# evaluation question). They are masked like user messages (names -> DRIVER/TEAM/CIRCUIT/RACE/YEAR) before
# embedding, so the classifier learns the shape of the question, not the names in it. Mixed styles on purpose:
# full questions, commands, keyword-only queries, casual wording.
EXAMPLES = {
    "driver_performance": [
        "How many points did Verstappen score in 2021?", "How many races has Alonso won in his career?",
        "What is Hamilton's average finishing position at Silverstone?", "How many podiums did Leclerc get in 2022?",
        "What was Sainz's best result in 2020?", "How many Grands Prix did Raikkonen start?",
        "Number of victories for Vettel between 2010 and 2013", "Give me Norris's stats for 2023",
        "Bottas career numbers", "How did Ricciardo do in 2019?", "Stroll season summary 2021",
        "Total points for Tsunoda since 2021", "How often did Webber finish in the top three?",
        "Albon results overview for 2023", "Did Hulkenberg ever score a podium?", "Massa win count",
    ],
    "constructor_performance": [
        "How reliable was Williams between 2014 and 2021?", "How many points did Ferrari score in 2019?",
        "How many wins did Red Bull get in 2023?", "How many podiums did McLaren have from 2012 to 2020?",
        "What percentage of Haas entries finished in 2018?", "How did Mercedes do as a team in 2016?",
        "How often did Toro Rosso cars retire between 2010 and 2015?", "Team results for Alpine in 2022",
        "Renault constructor record 2016-2020", "How many DNFs did Force India have in 2017?",
        "Sauber team points since 2019", "How good was Lotus as a constructor in 2013?",
        "Number of Brawn victories during 2009", "Did Racing Point finish most of its races in 2020?",
        "Constructor stats for Toyota", "How well did AlphaTauri perform in 2021?",
    ],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?", "Hamilton vs Bottas as teammates",
        "Compare Leclerc and Sainz at Ferrari", "Did Vettel beat Webber more often when they were teammates?",
        "Head to head between Russell and Hamilton in 2023", "Who had the upper hand, Rosberg or Hamilton?",
        "Verstappen against Perez in shared races", "How many times did Ocon finish ahead of Gasly?",
        "Stroll or Vettel at Aston Martin, who came out better?", "Button versus Alonso 2015-2017",
        "Teammate battle Bottas Zhou", "Which of Massa and Raikkonen beat the other more?",
        "Was Kvyat quicker than Sainz in their shared races?", "Ricciardo compared with Vettel at Red Bull in 2014",
        "Alonso against Ocon in the races they both finished", "Hulkenberg vs Magnussen record",
    ],
    "race_result": [
        "Who won the 2019 German Grand Prix?", "What was the podium of the 2021 Abu Dhabi Grand Prix?",
        "Where did Hamilton finish in the 2020 Turkish Grand Prix?", "Give me the top 10 of the 2016 Spanish Grand Prix",
        "Who came second in Monaco 2018?", "Results of the 2022 British GP",
        "Did Perez finish the 2021 Mexico City Grand Prix?", "Who scored points at the 2019 Brazilian Grand Prix?",
        "Who set the fastest lap at the 2019 Austrian Grand Prix?", "2012 European GP result",
        "Order at the flag for the 2020 Styrian Grand Prix", "Which position did Stroll get in Baku 2023?",
        "Vettel at the 2018 German Grand Prix: classified or not?", "Who retired from the 2020 Sakhir Grand Prix?",
        "How did the 2016 Malaysian Grand Prix end?", "Third place at the 2022 Japanese Grand Prix",
    ],
    "circuit_facts": [
        "Where is the Hungaroring?", "How many races were held at Monza?", "In which country is Suzuka?",
        "When was the first race at Silverstone?", "Which driver has won the most at Spa?",
        "Which city is the Circuit Gilles Villeneuve in?", "How many Grands Prix took place at Interlagos?",
        "Who are the most successful drivers at Monaco?", "Info on the Yas Marina circuit",
        "When did Formula 1 last race at Istanbul Park?", "Circuit details for Imola",
        "Who won most often at Zandvoort?", "Number of Grands Prix at Sepang", "Baku track facts",
        "What years did F1 visit the Nurburgring?", "Location of Albert Park",
    ],
    "qualifying_grid": [
        "How many pole positions did Leclerc get in 2022?", "Who was on pole for the 2021 Italian Grand Prix?",
        "Which driver gained the most places from the grid at Monza in 2021?", "How many times did Albon reach Q3 in 2023?",
        "What was Russell's average qualifying position in 2022?", "Qualifying order of the 2019 Japanese Grand Prix",
        "Who had the most poles in 2020?", "How many places did Perez make up in the 2022 Saudi Arabian Grand Prix?",
        "Grid positions for the 2018 Hungarian Grand Prix", "Sainz qualifying stats for 2021",
        "Who lost the most positions at the 2020 Belgian Grand Prix?", "Pole count 2016",
        "Where did Ocon qualify at the 2021 Hungarian Grand Prix?", "Q1 eliminations for Williams drivers in 2019",
        "Who started last at the 2023 Las Vegas Grand Prix?", "Hamilton poles at Silverstone",
    ],
    "pit_stops": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?", "How many pit stops did Hamilton make in the 2021 Abu Dhabi Grand Prix?",
        "Average pit stop time in the 2019 Brazilian Grand Prix", "Which driver stopped the most times at the 2022 Monaco Grand Prix?",
        "How long was Verstappen's quickest stop in 2021?", "Pit stop summary for Norris in 2023",
        "Who had the slowest stops at the 2020 Austrian Grand Prix?", "How many stops per race did Alonso average in 2022?",
        "One-stop or two-stop: what did Russell do at the 2022 Dutch Grand Prix?", "Pit data 2018 Chinese Grand Prix",
        "Bottas cumulative stationary time across 2020", "Longest stop of the 2021 Monaco Grand Prix",
        "On which lap did Leclerc box at the 2022 Silverstone race?", "Pitstop count for Gasly in 2023",
        "Did anyone stop three times at the 2023 Bahrain Grand Prix?", "Stroll pit timings 2022",
    ],
    "season_standings": [
        "Who led the points in 2021?", "Which driver scored the most points in 2016?", "Top 5 drivers of 2019 by points",
        "Which team scored the most points in 2020?", "How many races were there in 2022?",
        "How many different drivers raced in 2018?", "Who won the most races in 2023?", "Constructor points ranking for 2017",
        "Which driver became champion in 2010?", "2007 drivers' standings", "Final constructors' table of 2014",
        "Season overview 2003", "Who were the top ten scorers in 2015?", "Title winner 1998",
        "Number of rounds in the 2011 season", "Points order of the teams in 2012",
    ],
    "team_history": [
        "Which drivers changed teams between 2020 and 2021?", "Which teams did Alonso drive for?",
        "Who drove for Ferrari in 2019?", "Who were Mercedes's drivers in 2014?", "What team was Vettel with in 2016?",
        "List the teams Sainz has raced for", "Which drivers moved to a new team from 2018 to 2019?",
        "Who was Hamilton's team in 2010?", "Williams driver line-up 2018", "Haas pairing for 2021",
        "Career teams of Kvyat", "Who partnered Hamilton at McLaren in 2007?", "Transfers between 2014 and 2015",
        "Which constructor did Button join in 2010?", "Driver moves going into 2019", "Toro Rosso drivers 2015",
    ],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix", "Will Leclerc finish on the podium in Monaco 2024?",
        "What are Verstappen's chances of a podium at the 2023 Dutch Grand Prix?", "Podium probability for Hamilton starting P5 in Silverstone 2024",
        "Can Piastri get a top 3 at the 2024 Italian Grand Prix?", "Run the podium model for Sainz in Australia 2024",
        "Would Russell make the podium from pole in Las Vegas 2023?", "Estimate Alonso's podium chance in Bahrain 2023",
        "Podium odds Perez 2024 Chinese Grand Prix", "Is a top three likely for Hulkenberg at the 2024 British Grand Prix?",
        "Model prediction: Ocon, 2024 Monaco Grand Prix, grid 10", "Would Stroll get on the podium if he started third?",
        "Predict the 2023 Austin result for Hamilton from P4", "Likelihood of a podium for Albon at the 2024 Canadian Grand Prix",
        "Top-three chance for Tsunoda, qualified 6th, 2024 Japanese Grand Prix", "Can Bottas reach the podium at the next race?",
    ],
    "out_of_scope": [
        "What is the capital of France?", "How much does Hamilton earn per year?", "What is the weather in Monaco tomorrow?",
        "Who will win the 2030 championship?", "Tell me a joke", "Who is the team principal of Ferrari?",
        "What tyre compound did Verstappen use?", "Recommend a good football team to support",
        "Which power unit supplier does McLaren have?", "Is Vettel married?", "Who is the greatest racer ever?",
        "Translate this sentence into Spanish", "What is the price of a Ferrari road car?", "How do I change a car tyre?",
        "Write a short story about a racing car", "What is the population of Japan?",
    ],
}

# ---------------------------------------------------------------------------------------------------------------
# Rule-based classifier: keyword / pattern scores per intent, plus entity signals. Paraphrase patterns are regexes
# over the normalised message (lower case, no punctuation). Each pattern is a general phrase family (a word and its
# synonyms / inflections), never a copy of an evaluation question.
# ---------------------------------------------------------------------------------------------------------------
import re

from .gazetteer import norm

PATTERNS = {
    "podium_prediction": [
        (r"\bpredict\w*\b", 5), (r"\b(forecast\w*|estimate\w*|projection)\b", 3),
        (r"\b(chance|chances|probability|odds|likely|likelihood|unlikely)\b", 3),
        (r"\b(will|would|could|can|might|going to|gonna)\b.*\b(podium|top (3|three)|on the box)\b", 4),
        (r"\bnext race\b", 3), (r"\bmodel\b", 3),
        (r"\b(what|how) (are|is|s)? ?(the )?(chances?|odds|probability|likely)\b", 2),
    ],
    "pit_stops": [
        (r"\bpit ?stops?\b", 4), (r"\bpit(s|ted|ting)?\b", 3), (r"\bstops?\b", 2), (r"\bstopped\b", 2),
        (r"\bpit ?lane\b", 2), (r"\b(box|boxed|boxing)\b", 2),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b", 3), (r"\bpole ?(position|sitter)s?\b", 4), (r"\bqualif\w*\b", 4), (r"\bq[123]\b", 4),
        (r"\b(places?|positions?|spots?) (gained|lost|made up)\b", 4),
        (r"\b(gained|made up|climbed|lost) (the )?(most )?(places?|positions?|spots?)\b", 4),
        (r"\b(climb|climbed|gains?|gained)\b", 2), (r"\bfrom the grid\b", 3), (r"\bfront ?row\b", 4),
        (r"\b(starting|start) (grid|position|positions|order|slot)s?\b", 3), (r"\bgrid\b", 2),
        (r"\bstarted (from|last|first)\b", 2),
    ],
    "head_to_head": [
        (r"\b(vs|versus|against)\b", 3), (r"\bteam ?mates?\b", 3), (r"\bhead ?to ?head\b", 5),
        (r"\b(compare|compared|comparison)\b", 3), (r"\b(ahead|in front)\b", 2),
        (r"\b(beat|beaten|outperform\w*|outscored|outqualif\w*|upper hand|on top|better|quicker|faster)\b", 2),
        (r"\b(battle|duel|rivalry)\b", 2),
    ],
    "race_result": [
        (r"\bwho won\b", 3), (r"\b(winner|won)\b", 2), (r"\b(came|finished|was|placed) (first|second|third|fourth|fifth|last|\d+\w*)\b", 3),
        (r"\b(first|second|third) place\b", 3),
        (r"\bfinishers\b", 3),
        (r"\b(finishing order|classification|classified|final (order|positions?)|results? (of|for)|top (3|three|5|five|10|ten) (of|at|in)|full result|order at the flag)\b", 3),
        (r"\bwhere did \w+ (finish|end up|come|place)\b", 3), (r"\b(what|which) position\b", 2),
        (r"\bdid \w+ finish\b", 3), (r"\bcrossed the line\b", 3), (r"\b(fastest|quickest) lap\b", 4),
        (r"\bpodium (of|at|in) the\b", 3), (r"\bon the podium (in|at)\b", 2), (r"\bretired from\b", 2),
        (r"\bhow did the\b.*\bend\b", 3),
    ],
    "circuit_facts": [
        (r"\bwhere is\b", 3), (r"\b(located|location|situated|based)\b", 3),
        (r"\b(which|what|in which|in what) (city|country|town|nation|place)\b", 3),
        (r"\bhow many (races|grands? prix|grand prix|times|events|editions)\b.*\b(held|hosted|staged|run|took place|host)\b", 4),
        (r"\b(held|hosted|staged|host|hosts|visit|visited)\b", 2),
        (r"\b(first|last|earliest|latest) (race|grand prix|season|year|time|event|edition)\b", 2),
        (r"\b(most successful|best record|most wins|won the most|won most|winners?)\b", 2),
        (r"\b(circuit|track|venue)\b", 1), (r"\b(tell me about|info on|details for|facts)\b", 2),
    ],
    "season_standings": [
        (r"\b(champion|champions|championship|title|standings|table|leader|led|topped|top of)\b", 3),
        (r"\b(most|highest) (points|wins|victories|race wins)\b", 3), (r"\btop (\d+|three|five|ten)\b", 2),
        (r"\b(ranking|ranked|points order|scorers)\b", 2),
        (r"\bhow many (races|rounds|grands prix|grand prix|weekends|events)\b(?! (did|do|does|has|have|had)\b)", 3),
        (r"\b(calendar|schedule)\b", 3),
        (r"\bhow many (different )?drivers\b", 3), (r"\b(competed|took part|entered)\b", 2),
        (r"\bseason\b", 1), (r"\b(constructors|teams|drivers)\b", 1),
    ],
    "team_history": [
        (r"\b(changed|switched|moved|swapped|transferred|left)\b.*\b(teams?|constructors?|outfits?|seats?|squads?)\b", 4),
        (r"\b(teams?|constructors?|outfits?|squads?|seats?)\b.*\b(drove|drive|driven|raced|race|racing|been part of|been with|employed|signed|joined)\b", 4),
        (r"\b(drove|drive|driving|raced|race|racing) (for|with)\b", 3),
        (r"\b(line ?up|pairing|pair|duo|two drivers|transfers?|partnered|driver moves)\b", 4),
        (r"\bdrivers? (of|for|at)\b", 2), (r"\b\w+ s drivers\b", 3), (r"\bwho (drove|raced|was driving)\b", 3),
        (r"\b(employed|joined|signed)\b", 3),
    ],
    "constructor_performance": [
        (r"\b(reliab\w*|dependab\w*|break(s|ing)? ?down|broke down|retire\w*|dnfs?|mechanical|failures?|finish(ing)? rate)\b", 3),
        (r"\bas a (team|constructor)\b", 3), (r"\bteam (results|points|wins|record|performance)\b", 3),
        (r"\bconstructor (record|stats|results)\b", 3), (r"\b(share|ratio|percentage)\b", 2),
    ],
    "driver_performance": [
        (r"\b(average|avg|typical|mean) (finish\w*|position|result|place)\b", 3),
        (r"\b(on average|averag\w*)\b.*\bfinish\w*\b", 3),
        (r"\b(best|top|highest|worst) (\w+ ){0,2}(result|finish|position|placing|place)s?\b", 3), (r"\b(stats|statistics|numbers)\b", 2),
        (r"\bhow did \w+ (do|perform|get on)\b", 2), (r"\b(career|overall|in total|total)\b", 1),
    ],
}

# Statistic words: they say "a performance question", the entities say whose (driver, team or whole season).
STAT_WORDS = re.compile(r"\b(points|wins|won|win|victories|podiums?|starts|races|entries|tally|haul|record|results?|"
                        r"finishes|count|summary|perform\w*|did \w+ do)\b")

# Explicit out-of-scope topics: refused even when an F1 name is present. General families, one per line.
OOS_PATTERNS = [
    r"\b(salary|salaries|earn\w*|wages?|paid|pay|payment|prize money|net worth|money|budget|costs?|price|prices|tickets?|contract)\b",
    r"\b(weather|rain|rainy|raining|temperature|sunny|windy|forecast for)\b",
    r"\b(team principal|principal|team boss|boss|ceo|owner|chairman|engineer|mechanic|manager|director)\b",
    r"\b(tyres?|tires?|compounds?|engines?|power units?|aero\w*|setup|livery|sponsors?|fuel|chassis|downforce)\b",
    r"\b(of all time|greatest|goat|best ever|overrated|underrated|favou?rite|opinion)\b",
    r"\b(football|soccer|fifa|world cup|nba|nfl|tennis|cricket|golf|olympics?|movies?|films?|music|songs?|"
    r"jokes?|recipes?|cook\w*|bake|baking|food|restaurants?|capital of|president|politics|stocks?|bitcoin|crypto|"
    r"population|translate)\b",
    # other sports, leagues and competitions (a "who won ... in <year>" question about them looks like a race question)
    r"\b(premier league|la liga|bundesliga|serie a|ligue 1|champions league|europa league|fa cup|league|laliga|"
    r"super bowl|nba|nfl|nhl|mlb|wnba|stanley cup|world series|march madness|"
    r"wimbledon|grand slam|us open|french open|roland garros|davis cup|ryder cup|masters tournament|"
    r"rugby|baseball|basketball|hockey|boxing|ufc|mma|wrestling|cycling|tour de france|marathon|snooker|darts|"
    r"swimming|athletics|badminton|volleyball|handball|ballon d.or|"
    r"cricket|ashes|ipl)\b",
    r"\b(write me|write a|compose|poem|story|essay|lyrics)\b",
    r"\b(dating|girlfriend|boyfriend|wife|husband|married|instagram|twitter|social media|birthday|height)\b",
    r"\b(lap ?times|lap by lap|sector times?|per lap|top speed|telemetry)\b",
    r"\bsprints?\b",
    r"\b(indycar|indy ?car|nascar|moto ?gp|moto[23]|superbikes?|formula e|e ?prix|formula (2|3|4|regional)|f[234]|wec|wrc|"
    r"rally|rallies|dakar|dtm|supercars|imsa|daytona|bathurst|touring cars?|endurance|long ?distance)\b",
    r"\b\d{1,2} ?(hours?|hrs?)\b|\b\d{2}h\b",
    r"\bnext (season|year)\b",
]

F1_WORDS = (r"\b(f1|formula ?1|formula one|grand prix|grands prix|gp|race|races|raced|racing|driver|drivers|team|teams|"
            r"constructor|constructors|circuit|track|podium|podiums|pole|poles|qualif\w*|grid|pit|pits|stops?|points|"
            r"wins|won|season|championship|champion|teammates?|finish\w*|standings|lap|laps)\b")

PREDICTION_CUE = 4

FUTURE_WORDS = re.compile(r"\b(will|going to|gonna|next|upcoming|predict\w*|forecast\w*|expected|expect|future|likely|chances?|"
                          r"projected|would)\b")

# team chronology: debut, first/last season, entering, leaving or returning to the sport
CHRONO = re.compile(r"\b(debut\w*|(first|last|final|earliest|latest) (season|year|appearance|entry|time)|"
                    r"(first|last) (enter|entered|appear|appeared|compete|competed|race|raced)|"
                    r"(enter|entered|join|joined|leave|left|withdraw|withdrew|quit|return|returned|exit|exited|stop|stopped|"
                    r"start|started|begin|began) (competing|racing|f1|formula one|formula 1|the (grid|sport|championship))|"
                    r"(return|returned|returning) (to|as)|appearance on the grid)\b")
# questions about the length of a race
LAPS_COUNT = re.compile(r"\b(how many laps|number of laps|laps? count|race distance|in laps|total laps|how long (was|is|did))\b")
COUNT_QUESTION = re.compile(r"^how many\b")

YEAR_ANY = re.compile(r"\b(19\d\d|20\d\d)\b")


class RuleIntentClassifier:
    """Keyword and paraphrase-pattern scoring. Returns (label, score, scores); label None = no confident intent."""

    def __init__(self, min_score=2, max_year=None):
        self.min_score = min_score
        self.compiled = {k: [(re.compile(p), w) for p, w in v] for k, v in PATTERNS.items()}
        self.oos = [re.compile(p) for p in OOS_PATTERNS]
        self.f1 = re.compile(F1_WORDS)
        if max_year is None:
            from .gazetteer import get_gazetteer
            max_year = get_gazetteer().max_year
        self.max_year = max_year

    def keyword_scores(self, text):
        """Pattern scores only (no entity signals); used by the follow-up detector."""
        t = norm(text)
        return {k: sum(w for p, w in pats if p.search(t)) for k, pats in self.compiled.items()}

    def scores(self, text, ents=None):
        t = norm(text)
        s = self.keyword_scores(text)
        stat = 2 if STAT_WORDS.search(t) else 0
        if s["podium_prediction"] >= PREDICTION_CUE:
            # a prediction cue (predict, going to, chances ...) means the outcome is not known yet: result
            # vocabulary in the same sentence ("podium at the ...") must not make it a race-result question
            s["race_result"] = max(0, s["race_result"] - 3)
        if ents is not None:
            n_drivers = len(ents.drivers) + (1 if ents.ambiguous_driver else 0)
            team =bool(ents.constructor or ents.ambiguous_constructor)
            place = bool(ents.gp or ents.circuit or ents.ambiguous_circuit)
            if n_drivers >= 2:
                s["head_to_head"] += 3
            if n_drivers == 1 or (ents.pronoun and not team):
                s["driver_performance"] += 1 + stat
            if team and not n_drivers:
                s["constructor_performance"] += 1 + stat
                s["team_history"] += 2 if re.search(r"\b(who|drivers?)\b", t) else 0
            if place and ents.year_from:
                s["race_result"] += 2
            if place and not (n_drivers or ents.year_from or team):
                s["circuit_facts"] += 2
            if ents.year_from and not (n_drivers or team or place):
                s["season_standings"] += 2 + (1 if stat else 0)
            if (ents.grid or ents.quali_pos) and n_drivers:
                s["podium_prediction"] += 2
            specific_race = place and ents.year_from
            only_one = (n_drivers == 1 and not team) or (team and not n_drivers)
            if COUNT_QUESTION.search(t) and n_drivers == 1 and not specific_race:
                # "how many races did X win / finish on the podium ...": a count over X's career, not one race or a season
                s["race_result"] = max(0, s["race_result"] - 3)
                s["driver_performance"] += 2
            if only_one and not ents.year_from and re.search(r"\b(champion\w*|title|standings|ranked|ranking)\b", t):
                # standings words about ONE driver or team with no season: that entity's record, not a season table
                s["season_standings"] = max(0, s["season_standings"] - 3)
                s["constructor_performance" if team else "driver_performance"] += 3
            if team and not n_drivers and CHRONO.search(t):
                s["team_history"] += 6
            if place and not n_drivers and LAPS_COUNT.search(t):
                s["circuit_facts"] += 6
            if n_drivers == 1 and re.search(r"\blaps? (completed|run|driven|covered)\b|\b(completed|covered) \d* ?laps\b", t):
                s["race_result"] += 3
        else:
            s["driver_performance"] += stat
        return s

    def explicit_oos(self, text):
        """Topics the graph cannot answer, whatever names appear: money, weather, staff, car parts, opinions,
        other subjects, private life, lap-by-lap timing, sprints, and years after the last season in the data."""
        t = norm(text)
        if any(p.search(t) for p in self.oos):
            return True
        return bool(FUTURE_WORDS.search(t)) and any(int(y) > self.max_year for y in YEAR_ANY.findall(t))

    def no_f1_content(self, text, ents):
        """No F1 name, year or pronoun and no F1 vocabulary at all."""
        if ents is not None and (ents.any_entity() or ents.year_from or ents.pronoun):
            return False
        return not self.f1.search(norm(text))

    def is_out_of_scope(self, text, ents):
        return self.explicit_oos(text) or self.no_f1_content(text, ents)

    def predict(self, text, ents=None):
        if self.is_out_of_scope(text, ents):
            return "out_of_scope", 99, {}
        s = self.scores(text, ents)
        ranked = sorted(s.items(), key=lambda kv: -kv[1])
        (label, best), (_, second) = ranked[0], ranked[1]
        if best < self.min_score or best == second:
            return None, best, s          # no confident intent (or a tie): the caller decides
        return label, best, s
