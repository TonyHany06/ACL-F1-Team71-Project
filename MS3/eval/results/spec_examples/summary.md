# Spec-examples check (step 8): 29/34 pass on the new phrasings, 0/2 on w12 and w19

Script: `python -m eval.spec_examples_check` (hybrid, fresh session per row, direct reading, no model called, Neo4j running).
Questions: `eval/spec_examples.csv` (2 new phrasings per example type of spec 2a, each below difflib ratio 0.8 against the QA test set,
the QA dev set, both intent sets and the qualitative questions, checked by the script before it runs). Full rows: `results.csv`;
entities, rule scores, embedding top two and the first rows per question: `diagnostics.json`. Commit at run time: 2a825c5.
Pass = predicted intent is the expected one, the turn is an answer, an expected template ran, and the first template has rows.
**Nothing was fixed.** A first run had five spurious failures caused by my own CSV (unquoted commas shifted the intent column); the file was
quoted and the whole check rerun, so the committed output is the second run.

Content caveat: PASS means the right template ran and returned rows. For s20, s23 and s24 (poles, Q3 appearances) the row contains the
asked column (`poles`, `q3_appearances`); s05/s06 (average finish at a circuit) the row contains `avg_finish_position` for the circuit. Whether
each number is correct was not re-derived here (the 8-item gold spot-check in `eval/results/spot_check/` covers other items).

## Failures (7 rows)
| id | question | predicted intent / kind | stage | cause |
|---|---|---|---|---|
| s07 | What did Ferrari end 2018 with in the constructors' table, points-wise? | season_standings / answer (10 constructors) | intent | rule 4 (season_standings) vs 3 (constructor_performance) with the words "constructors' table"; the embedding preferred constructor_performance (0.729 vs 0.64), but the rule is trusted from 3 with a margin of 1. The answer still lists Ferrari (2nd) with its points, so the user gets the figure, but the intent label is not the expected one. |
| s15 | What is the number of championship races run at Spa? | season_standings / clarify "Which season?" | intent | "championship" scores for season_standings: rule 3 vs circuit_facts 2. Embedding said circuit_facts (0.815). Spa was found as a circuit, but the wrong intent asks for a season. |
| s21 | At the 2018 Austrian Grand Prix, whose finish was furthest ahead of his grid slot? | none (abstain) / clarify "Which driver do you mean?" | intent | three-way rule tie at 2 and an embedding gap of 0.008 (race_result 0.691 vs qualifying_grid 0.683, below the 0.02 margin) so no label; the pipeline then reads "his" as a driver pronoun with nothing cached and asks the wrong question. |
| s26 | Hungary 2021: shortest time spent in the pit lane? | pit_stops / clarify "Which race?" | entity | the intent is right (rule 5), but "Hungary" (a country, not "Hungarian Grand Prix") is not resolved to a race, so only the season is found and the system asks for the race. A clarification, not a wrong answer. |
| s28 | How many stops per race did Max Verstappen average in 2021? | driver_performance / answer (driver_stats row) | intent | rule 3 (driver_performance: "per race", a driver and a year) vs 2 (pit_stops), trusted over the embedding, which was certain (pit_stops 1.0). The answer is a season summary with no stop count: a wrong-intent answer, the worst kind. |
| w12 | Compare Senna and Prost as teammates at McLaren. | head_to_head / empty "no data" | entity | "Senna" fits Ayrton and Bruno; the design rule "pick the only candidate active since 2010 when no year is given" chose **Bruno Senna** (2010-2012). Bruno and Prost never shared a team, so h2h_teammates and the fallback h2h_any return 0 rows and the user is told there is no data. The intent (head_to_head, rule 9) and the McLaren entity were right. The silent guess contradicts the spec's "ask instead of guessing"; the other driver's era (Prost, 1980s) was not used. |
| w19 | Which driver has the most victories at Interlagos? | season_standings / clarify "Which season?" | intent | "most victories" scores for season_standings: rule 3 vs circuit_facts 2, trusted by the hybrid (minimum 3, margin 1) although the embedding said circuit_facts (0.935). The circuit was found. With the right intent, circuit_winners lists the top winners at that circuit. |

## Pattern
Four of the seven failures share one mechanism (s07, s15, s28, w19): the hybrid rule threshold (3, margin 1, tuned on dev) trusts a one-point rule
lead built from generic words ("championship", "most victories", "constructors' table", "per race") over a confident embedding. s21 is the neighbouring
case: a three-way rule tie and an embedding gap under the margin, so the pipeline abstains and then misreads "his". One is the Senna disambiguation
rule (w12). One is a place name given as a country ("Hungary", s26). They were found after the evaluation was frozen, so they are reported, not fixed.
