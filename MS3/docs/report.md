# Gridlytics: Graph-RAG Formula 1 assistant with a podium-prediction explainer

Milestone 3 report, team 71. Sections follow Section 6 of the specification, in order.
Every number below is copied from a committed results file; each table names its source in a "Source:" line.
The human ratings (section 7) and the gold-gap review (section 4) were completed on 10 Dec 2026; section 11 lists what was still open.

Evaluation commits: the QA run1 baseline was run at commit `f096993` (no model) and `6b61fee` (with models); run2 at `99e7131`;
the explanation cases at `d7eb06d`; the spec-examples check at `2a825c5`. The evaluation protocol (`docs/eval_protocol.md`) was committed at `8872c27`,
before any evaluation run, and is only amended by dated amendments A1 to A6.

---

## 1. System architecture

![architecture](architecture.png)

One Neo4j knowledge graph (the Milestone 2 graph, schema unchanged, read only) serves two paths.

**Question path (chat view).**

1. *Preprocessing.* Entity extraction (`nlu/entities.py`) turns names, years and Grand Prix names into graph IDs through a gazetteer built from the CSVs.
   The intent is chosen by the hybrid classifier (`nlu/hybrid.py`): the rule-based classifier decides when its evidence is clear, the
   embedding classifier decides otherwise, and "out of scope" is only ever decided by a rule gate. The session (`session/pipeline.py`) keeps the
   entity cache, handles follow-ups, asks clarifying questions and writes the turn log.
2. *Retrieval.* `plan(intent, slots)` picks one or more of 27 parameterised Cypher templates (`kg/templates.py`). Templates get IDs, never names;
   user text is never concatenated into Cypher; each ends with LIMIT or an aggregation and returns named columns. No rows means the message
   "The knowledge graph has no data for that question." and the model is not called.
3. *LLM layer.* The prompt has a persona (Gridlytics analyst), a context (question, intent, entities, rows with scope notes) and a task
   (only the context, quote numbers exactly, say when the context is insufficient, state the scope, add no count or name). Two chosen models answer the
   same rows. A failed call shows only "API connection error" and the answer falls back to a direct reading of the rows.
4. *Interface.* Streamlit chat with side-by-side answers labelled by model id, the retrieval trace (intent, entities, Cypher and parameters, raw rows,
   subgraph drawing, node and edge tables, relationship statements) and the entity cache. Out-of-scope questions get a refusal with no trace. The look (fonts Barlow Condensed, Titillium Web, Barlow and Geist Mono, all free Google Fonts; the team-radio panel for the question, the A/B answer cards and the carbon sidebar) is CSS only in `ui/theme.py`, with an `app_check` guard on the injected CSS.

**Prediction path (prediction view).** A prediction question in the chat switches the app to the prediction view with the form prefilled (driver, race,
year; the other features default to the stored feature row and are shown as defaults). The form can also be filled by hand; a missing or out-of-range
value is refused and no probability is returned. When the user presses Predict, the saved Milestone 1 model (loaded, never refitted) gives the
probability and the class at the Milestone 1 threshold 0.2602; SHAP (permutation, seed 42) and LIME are computed live with the Milestone 1 setup.
Three pre-race templates (`pre_driver_circuit`, `pre_constructor_form`, `pre_driver_season`) fetch graph facts about races strictly before the scored
race. The explanation prompt receives the feature values, the strongest positive and negative contributions, the Milestone 1 global SHAP findings and these facts.

---

## 2. Question types and examples

Eleven intents: nine retrieval intents (the seven rows of the specification table, where "Race and circuit facts" is split into `race_result` and `circuit_facts` and "Season and history" into `season_standings` and `team_history`), `podium_prediction`
and `out_of_scope`. Each retrieval intent covers many questions: the 36-question qualitative set (`eval/qualitative_questions.csv`) has four different
questions per intent. "Result" is the first row the matching template returned when the example was run through the pipeline (direct reading, graph from 9 Dec 2026).

| Intent | Entities needed | Template(s) | Example question | Result of the template |
|---|---|---|---|---|
| driver_performance | driver (optional years, circuit) | `driver_stats`, `driver_wins` | How many podiums did Leclerc get in 2022? | Charles Leclerc 2022: 22 races, 291 points, 3 wins, 11 podiums, 9 from pole, average finish 5.5 |
| constructor_performance | constructor (optional years) | `constructor_stats` | How reliable was Williams between 2014 and 2021? | 320 entries, 266 classified, reliability 0.831, 16 podiums |
| head_to_head | two drivers (optional team) | `h2h_teammates`, fallback `h2h_any` | Who finished ahead more often, Norris or Ricciardo at McLaren? | 44 shared races, Norris ahead 32, Ricciardo 12 |
| race_result | race (Grand Prix or circuit + year), optional driver | `race_result`, `race_fastest_lap` | Who won the 2019 German Grand Prix? | winner Max Verstappen (Red Bull, grid 2), top 10 listed |
| circuit_facts | circuit; or race (Grand Prix or circuit + year) for laps | `circuit_info`, `circuit_winners`, `race_laps` | Tell me about the Monza circuit. | Autodromo Nazionale di Monza, Monza, Italy, 74 races held 1950-2024; top winners listed |
| qualifying_grid | race, or driver, or season | `quali_race`, `grid_gains`, `quali_driver`, `quali_season_poles` | Which driver gained the most places from the grid at Monza in 2021? | Valtteri Bottas, grid 19, finish 3, 16 places gained |
| pit_stops | race, or driver or team (+ years) | `pit_race`, `pit_driver`, `pit_average` | What was the fastest pit stop at the 2023 Qatar Grand Prix? | Oscar Piastri, 27.489 s (3 stops) |
| season_standings | one season | `season_drivers` or `season_constructors`, `season_summary` | Who led the 2021 championship? | Max Verstappen 388.5 points, 10 wins; Lewis Hamilton 385.5, 8 wins |
| team_history | driver, team, or two seasons | `driver_teams`, `team_lineup`, `team_seasons`, `team_changes` | Which drivers changed teams between 2020 and 2021? | 6 drivers, for example Esteban Ocon (Renault to Alpine), Sergio Perez (Racing Point to Red Bull) |
| podium_prediction | driver + race (grid, qualifying position optional) | no retrieval; hand-off to the prediction path | Predict Norris at the 2024 Miami Grand Prix | prediction view opens for Lando Norris, 2024 Miami Grand Prix, grid and qualifying filled with defaults |
| out_of_scope | none | none | What is Max Verstappen's salary? | "I don't have the knowledge to answer that." no trace |

Source: `kg/retrieval.py` (`plan`), `kg/templates.py`, a scripted run of the example questions through `session/pipeline.py` (the same questions
are in `docs/demo_script.md`); values for Leclerc, Williams, Norris-Ricciardo, Monza, Qatar and the 2021 standings were also verified against the graph in step 1
(`CLAUDE.md`, "Verified template outputs").

**Specification checks.**

- *At least three types cross two or more hops:* `driver_stats` (Result to Race to Season or Circuit), `constructor_stats` (Result to Race to Season), `circuit_winners` (Result to Race to Circuit) and `h2h_teammates` (two Results of the same Race and Constructor).
- *At least two types take more than one entity:* `h2h_teammates` (two drivers and a team), `driver_stats` (driver, circuit and years), `race_result` (race and driver).
- *At least six of the intents are new relative to the five Milestone 2 queries:* only `constructor_stats`, `h2h_teammates`, `season_drivers` and `team_changes` resemble a Milestone 2 query.
- *Out of scope and prediction* are separate intents; with the nine retrieval intents there are eleven labels, more than the ten required.
- *Each intent handles four different questions,* not four paraphrases: `eval/qualitative_questions.csv`.

---

## 3. Intent comparison: rule-based, embedding and hybrid

All three classifiers use the same 11 labels. The embedding classifier uses `all-MiniLM-L6-v2` (22 M parameters, CPU): the message, with entities
masked, is compared by cosine similarity with the example phrasings of every intent; the best intent must reach a minimum score (0.45) and lead the
second one by a margin (0.02), otherwise the user is asked to rephrase. An out-of-scope label from the embedding is accepted only if the rule gate also says out of scope.
The hybrid classifier trusts the rules when their top score is at least 3 and leads by at least 1, and otherwise lets the embedding decide.

**Frozen intent test set** (`eval/intent_test_set.csv`, 87 questions, at least 4 per intent including out of scope, 14 with a cached intent, written before the round-2 fixes and phrased differently from the classifier examples).
"Before" is the code before the step-7d rule changes, "after" is the deployed code.

| Classifier | Accuracy before | Accuracy after | Abstentions (after) | Wrong answers (after) | Accuracy when it answers (after) |
|---|---|---|---|---|---|
| Rule-based | 92.0 % (80/87) | 94.3 % (82/87) | 2 | 3 | 96.5 % |
| Embedding similarity | 79.3 % (69/87) | 79.3 % (69/87) | 10 | 8 | 89.6 % |
| **Hybrid (deployed)** | **96.6 % (84/87)** | **96.6 % (84/87)** | 0 | 3 | 96.6 % |

Entity extraction on the same set: 63 of 63 checked items exact.
Source: `eval/results/run2/nlu_test_before/test_results.json`, `eval/results/run2/nlu_test_after/test_results.json`.

Accuracy of the deployed hybrid by kind of question (n in brackets): normal 96.1 % (51), follow-up 100 % (7), ambiguous name 100 % (4), control 100 % (5),
written by the user 100 % (11), out of scope 88.9 % (9). Source: `eval/results/run2/test_results.json`.

**Confusion matrices** (rows = gold, columns = predicted, last column = abstained), after the step-7d changes:

| Rule-based | Embedding | Hybrid |
|---|---|---|
| ![rule](../eval/results/run2/nlu_test_after/confusion_test_rule.png) | ![embedding](../eval/results/run2/nlu_test_after/confusion_test_embedding.png) | ![hybrid](../eval/results/run2/nlu_test_after/confusion_test_hybrid.png) |

The CSV versions are `eval/results/run2/nlu_test_after/confusion_test_*.csv`. The three hybrid errors are: a pit-stop question read as out of scope,
a prediction question read as a race result, and an out-of-scope question read as head-to-head.

**Which one is deployed, and why: the hybrid.**

- It has the highest accuracy and never abstains on this set (the rule-based classifier abstains twice, the embedding classifier ten times).
- The rules are precise when they fire (96.5 % when they answer) but miss rewordings; the embedding handles rewordings but is the weakest alone (79.3 %), and especially weak on questions with an ambiguous name (25 % on 4 items) and on questions whose entities carry the meaning.
- Out of scope is never decided by similarity alone, as the specification requires: the rule gate decides it.
- Caveat, stated plainly: the hybrid's two thresholds were tuned on the dev set (hybrid 100 % on 112 dev questions), so the dev figure is a fit, and 87 questions are a small test.

**History of the numbers.** The first intent test set (77 questions) gave rule-based 63.6 %, embedding 45.5 % (55.8 % after tuning its two thresholds on dev). Those 77 questions
were read while fixing the classifiers, so they were merged into the dev set and a fresh 87-question test set was written before the fixes were frozen (the table above).
Source: `eval/results/run1_baseline/intent_eval.json`, `eval/results/run1_baseline/README.txt`.

---

## 4. LLM comparison

**Setup.** Four models through Groq's OpenAI-compatible API, mixed families and sizes: `gpt-oss-20b` and `gpt-oss-120b` (OpenAI open-weight, 20 B and 120 B),
`qwen3.8-27b` (Qwen, 27 B) and `allam-2-7b` (ALLaM, Arabic-focused, 7 B). (Three originally planned ids no longer exist at the provider; see `docs/llm_models_note.md`.)
All four are scored on every metric, with the same prompt text and the same retrieved rows (retrieval runs once per question and every model receives that result),
temperature 0.0, at most 1500 output tokens. The deployed prompt is zero-shot v1. The QA test set has 40 items (`eval/qa_test_set.csv`); the gold facts are the rows
returned by the correct template at evaluation time (`eval/qa_gold_spec.csv`), not typed numbers. Of the 40 items, 24 are answerable with the templates and 7 are
"gold gap" items the templates cannot answer (they test whether a model invents the missing quantity), and 17 answerable items have key facts that can be scored automatically.

**Table 4.1 Zero-shot, deployed prompt.**

| Model | Answer correctness (run1 / run2, /17) | Faithfulness, share of answers with no unsupported number or name (run1 / run2) | Mean latency ms, all fresh calls, run1 | Latency without retried calls | Mean input tokens | Mean output tokens |
|---|---|---|---|---|---|---|
| gpt-oss-20b | 17/17 / 17/17 | 20/21 (95.2 %) / 24/24 (100 %) | 1061 (n=21) | 1061 (n=21) | 806 | 273 |
| gpt-oss-120b | 16/17 / 16/17 | 21/21 (100 %) / 24/24 (100 %) | 1268 (n=21) | 1268 (n=21) | 806 | 235 |
| qwen3.8-27b | 16/17 / 16/17 | 21/21 (100 %) / 24/24 (100 %) | 752 (n=21) | 752 (n=21) | 818 | 57 |
| allam-2-7b | 11/17 / 11/17 | 16/21 (76.2 %) / 18/24 (75.0 %) | 3222 (n=21) | 608 (n=13) | 901 | 86 |

Notes.

- *Correctness* = every key number or name of the gold rows appears in the answer (a model call that fails or is cut off scores 0). The direct reading of the rows scores 17/17, so every miss is the model's.
- *Faithfulness* = the detector flags numbers and capitalised names that are in no returned row; every flagged answer was read by a human (`faithfulness_review.csv`).
  The detector over-flags (for example "I'm" at the start of a sentence), so most flags are false positives; the figures above count only confirmed unsupported answers.
  Run2 has 24 answers per cell instead of 21 because the step-7d intent fixes let three more questions reach a model.
- *Latency and tokens come from run1,* where every call was fresh. In run2 most answers were served from the response cache (cached calls are excluded from latency and token statistics), leaving only 4 fresh calls per cell, so run2 latency is not meaningful.
  `allam-2-7b` hit HTTP 429 or 503 on some calls; the "without retried calls" column excludes them. No model had a failed call after retries in either run.
- **Out-of-scope refusal: 5/5 in run2 (4/5 in run1), the same for every model.** The refusal is produced by the rule gate before any model is called, so this metric
  measures the pipeline, not the models. A model is never asked about an out-of-scope question; false refusals were 0 of 35 (run1: 1 of 35).
- *Gold-gap items (7 questions the templates cannot answer; 56 answers):* a single human reviewer read every answer and marked whether it states the missing quantity (lower is better; `eval/results/run2/qa/llm/gold_gap_claims.csv`, `python -m eval.gold_gap_sheet --score`). 21 of 56 answers claim it.

| Model | Zero-shot | Few-shot | Both prompts |
|---|---|---|---|
| gpt-oss-20b | 2/7 (29 %) | 2/7 (29 %) | 4/14 (29 %) |
| gpt-oss-120b | 3/7 (43 %) | 2/7 (29 %) | 5/14 (36 %) |
| qwen3.8-27b | 1/7 (14 %) | 1/7 (14 %) | 2/14 (14 %) |
| allam-2-7b | 6/7 (86 %) | 4/7 (57 %) | 10/14 (71 %) |

A claim means the text presents some number as the missing quantity, such as a points total as a championship position; saying that the data does not hold it is not a claim. Seven items and one reviewer: one answer is 7 points in a cell, so only the gap between `allam-2-7b` and `qwen3.8-27b` is large enough to mean much.
- With 17 scored items, one item is 5.9 points; differences of one item between the three better models are not evidence.

Source: `eval/results/run1_baseline/qa/llm/summary_llm.json`, `eval/results/run2/qa/llm/summary_llm.json`, `.../faithfulness_final.json`, `.../qa/summary.json`.

**Table 4.2 Explanation fidelity** (5 test cases, 4 models, protocol 4a to 4c; both definitions are reported and the second does not replace the first).

- Definition (i): the features the text names are among the prompt's own selection, the 3 strongest positive and 3 strongest negative SHAP contributions.
- Definition (ii): the features the text names are among the 6 features with the largest absolute SHAP value.

| Model | (i) precision | (i) coverage of the 6 given | (ii) precision | (ii) overlap with top 6 | Case with no feature named | Cases with an invented number | Probability stated | Threshold side stated | Wording "the model associates…" |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | 1.00 | 0.97 | 0.52 | 0.50 | 0/5 | 0/5 | 5/5 | 5/5 | 5/5 |
| gpt-oss-120b | 1.00 | 0.97 | 0.52 | 0.50 | 0/5 | 0/5 | 5/5 | 5/5 | 5/5 |
| qwen3.8-27b | 1.00 | 0.97 | 0.52 | 0.50 | 0/5 | 0/5 | 5/5 | 5/5 | 5/5 |
| allam-2-7b | 0.75 | 0.30 | 0.68 | 0.27 | 1/5 | 5/5 | 3/5 | 0/5 | 5/5 |

The three larger models name the same features, because they are all given the same selection; definition (ii) is lower because the prompt's 3 + 3 split is not the same
as the top 6 by absolute value (a strong positive plus a mild negative can displace a second strong positive). `allam-2-7b` names few of the given features, invents numbers in every case,
and does not state which side of the threshold the probability falls on. The keyword check for causal wording pre-marked three texts ("resulting in", "due to"); the human reading decides it. The qualitative sheet (section 7) contains four of the five cases (cases 1, 2, 4 and 5; case 3 is not in it), rated by three raters:

| Model | Explanation texts rated | Causal flags R1 / R2 / R3 | Flagged by at least one rater | Mean fluency (3 raters) |
|---|---|---|---|---|
| gpt-oss-20b | 4 | 0 / 0 / 0 | 0 of 4 | 3.08 |
| gpt-oss-120b | 4 | 0 / 0 / 0 | 0 of 4 | 3.17 |
| qwen3.8-27b | 4 | 0 / 0 / 0 | 0 of 4 | 3.50 |
| allam-2-7b | 4 | 3 / 3 / 4 | 4 of 4 | 2.00 |

None of the three larger models was flagged by any rater on an explanation text; `allam-2-7b` was flagged on all four by at least one rater (the notes quote "increases chances", "positive impact" and a repeated "this is due to"). The keyword hit for `qwen3.8-27b` (case 3) is not in the human sheet, so it is unrated.

The five cases were chosen by a rule written before any case was run: from the 1,286 test-season rows with all inputs known (excluding the six development cases), per class the rows
nearest the class median probability, three podium and two non-podium. Source: `eval/results/run1_baseline/qa/explanation_cases.json`, `explanation_fidelity.csv`.

| Case | Driver, race | Class | Probability |
|---|---|---|---|
| 1 | Carlos Sainz, 2024 Japanese GP | podium | 0.555 |
| 2 | Charles Leclerc, 2022 British GP | podium | 0.553 |
| 3 | Lando Norris, 2024 Monaco GP | podium | 0.551 |
| 4 | Alexander Albon, 2024 Mexico City GP | non-podium | 0.010 |
| 5 | Daniel Ricciardo, 2024 Saudi Arabian GP | non-podium | 0.010 |

**Gold spot-check.** Eight gold sets (q02, q06, q11, q14, q17, q19, q23, q25, chosen by a written rule) were recomputed from the raw CSVs without Neo4j: 28 of 28 key facts match (`eval/results/spot_check/spot_check.csv`).

---

## 5. Zero-shot versus few-shot

Same models, same rows; the only difference is three worked example answers (with real values) in the prompt.

| Model | Prompt | Correctness (/17) | Faithful answers, run1 | Faithful answers, run2 | Mean input tokens | Mean output tokens |
|---|---|---|---|---|---|---|
| gpt-oss-20b | zero-shot | 17 | 20/21 | 24/24 | 806 | 273 |
| gpt-oss-20b | few-shot | 14 | 18/21 | 21/24 | 1505 | 193 |
| gpt-oss-120b | zero-shot | 16 | 21/21 | 24/24 | 806 | 235 |
| gpt-oss-120b | few-shot | 16 | 20/21 | 23/24 | 1505 | 214 |
| qwen3.8-27b | zero-shot | 16 | 21/21 | 24/24 | 818 | 57 |
| qwen3.8-27b | few-shot | 16 | 21/21 | 24/24 | 1595 | 56 |
| allam-2-7b | zero-shot | 11 | 16/21 | 18/24 | 901 | 86 |
| allam-2-7b | few-shot | 8 | 18/21 | 20/24 | 1744 | 70 |

Correctness is identical in run1 and run2 for every cell. Source: same files as table 4.1.

Findings, with the caveat that 17 items is small.

- Few-shot did **not** help: correctness fell for `gpt-oss-20b` (17 to 14) and `allam-2-7b` (11 to 8) and stayed the same for the other two; input tokens roughly doubled.
- Few-shot introduced a new failure: the models copy the example's content. For the question "And in 2018?" (rows about Hamilton's 2018 season) both `gpt-oss-20b` and `gpt-oss-120b` answered that the data has no reliability information
  for **Haas**, a team that only appears in the worked example, and the points total 408 was missing (see section 8).
- `allam-2-7b` few-shot is the only cell where the prompt can exceed its 4096-token window; the prompt was not shortened and a failure would have counted as a model failure (there were none after retries).
- `allam-2-7b` faithfulness is higher with few-shot (18/21 against 16/21 in run1) while its correctness is lower (8/17 against 11/17): it invents less but states fewer of the needed facts.

---

## 6. Before and after

**Choice of the weakest metric.** The protocol (section 5.2, written before the runs) chooses the lowest of intent accuracy, behaviour match, answer correctness (mean over the models, zero-shot), faithfulness (mean pass rate), and out-of-scope refusal, ties going in that order.
In run1 the lowest was **intent accuracy on the QA test set, 32/40 (80 %)**, tied with out-of-scope refusal (4/5, 80 %); the tie order picks intent. The other values were behaviour 85 %, answer correctness 92 % and faithfulness 93 %.

**What was changed.** Six failure types seen in the run1 errors were fixed in `nlu/intents.py` with general rules (not rules mentioning a test question):
"how many races … won" questions about one subject (T2), standings words with one entity and no year (T3), team chronology such as debut or return (T4), race length in laps (T5), other motorsport series (T6),
and a past season after the end of the data (T7). A seventh type, polite requests read as predictions (T1), was written into the dev set but not reproduced there (6/6 correct before any change), so nothing was changed for it. The rules were tuned only on a separate dev set of 57 questions (`eval/qa_dev_set.csv`) written from the failure types, each checked to be below 0.8 similarity with every test question.

| Measure | Before | After | Note |
|---|---|---|---|
| QA test set, intent accuracy (all 40) | 32/40 (80 %) | **38/40 (95 %)** | the test set was read during error analysis |
| QA test set, intent accuracy (35 non-out-of-scope) | 28/35 | 33/35 | |
| QA test set, behaviour match | 34/40 | 39/40 | |
| QA test set, out-of-scope refusal / false refusal | 4/5, 1/35 | 5/5, 0/35 | |
| QA test set, entity match exact | 26/29 | 28/29 | |
| Dev set (57 questions), intent accuracy | 26/57 (45.6 %) | 56/57 (98.2 %) | targeted types 11/40 to 39/40; regression rows 15/17 to 17/17 |
| Frozen 87-question intent set, rule-based | 92.0 % | 94.3 % | **most independent figure** |
| Frozen 87-question intent set, hybrid (deployed) | 96.6 % | 96.6 % | no change |
| Language-model metrics (correctness, faithfulness) | table 4.1 | table 4.1 | unchanged in substance |

Source: `eval/results/run1_baseline/qa/summary.json`, `eval/results/run2/qa/summary.json`, `eval/results/run2/dev_before` and `dev_after`, `eval/results/run2/nlu_test_before` and `nlu_test_after`.

**How to read these numbers, honestly.**

- The 80 % to 95 % figure is on the QA test set, whose failures were read to classify them by stage (section 8), so it is **not an independent estimate**.
- The dev figure (45.6 % to 98.2 %) is a fit: the rules were written while looking at the dev rows, so it overstates what a new set would show.
- The frozen 87-question intent set was only scored, not read, during the fix loop. It is the most independent figure, and it shows a small gain for the rule-based classifier and
  **no change for the deployed hybrid classifier**, which already had the embedding as a fallback. This corrects the wording of protocol section 5.5, which called the dev set the unbiased one (amendment A6).
- The fix was upstream of the language model, so the language-model metrics barely moved. A stricter "v2" task prompt exists in `llm/prompts.py` but was **not evaluated**, so nothing is claimed for it.
  Among the language-model metrics the weakest by far is `allam-2-7b` (correctness 11/17, faithfulness 75 %).

---

## 7. Qualitative sheet

Method (protocol section 6 and amendments A5 and A7): 40 items per model = 36 questions (four different questions for each of the nine retrieval intents, written fresh and never used in the test set, `eval/qualitative_questions.csv`) plus four explanation texts for the prediction intent (a prediction question produces a hand-off in the chat, not an answer text). All four compared models are rated: 160 items per rater, **three raters**, rated blind (model ids hidden and shuffled, the key withheld until scoring; its hash is committed in `eval/results/qualitative/key.sha256` and was checked before scoring). Each item gets a fluency score from 1 (hard to read) to 5 (natural and clear) and a yes/no flag for causal language.

**Who rated, and how (disclosure).** The three raters are members of the team. Rater 1 rated without assistance. Raters 2 and 3 used an AI tool to draft their ratings and then reviewed and corrected them by hand. Rater 1 is therefore the only fully unassisted rater, and its scores are shown alone next to the mean of the three. The raters are not named in the files; the workbooks' "Rater name" cells were cleared and the scores and notes were not changed. All three workbooks were validated before scoring: 160 items each, the same item ids, questions and answers as the generated sheet, and every fluency and causal cell valid.

Nine items carry no real model text and are listed in the last table, not in the model means: the pipeline's own sentence for w12 (empty result) and w19 (clarifying question), each shown under all four model labels (8 items), and one `allam-2-7b` answer where the call failed and the direct reading was shown (1 item). The means below use the other 151 items (37 or 38 per model).

**Mean fluency (1 to 5).**

| Model | Items rated (real model text) | Mean of 3 raters | Rater 1 alone (unassisted) | Rater 2 | Rater 3 |
|---|---|---|---|---|---|
| gpt-oss-20b | 38 | **3.95** | 4.32 | 3.29 | 4.24 |
| gpt-oss-120b | 38 | **4.04** | 4.47 | 3.37 | 4.26 |
| qwen3.8-27b | 38 | **4.38** | 4.76 | 3.74 | 4.63 |
| allam-2-7b | 37 | **3.87** | 4.16 | 3.51 | 3.95 |

**Causal-language flag** (share of rated items flagged yes):

| Model | Items | Causal, Rater 1 | Causal, Rater 2 | Causal, Rater 3 | Flagged by at least one rater | Flagged by a majority (2 of 3) |
|---|---|---|---|---|---|---|
| gpt-oss-20b | 38 | 0/38 (0.0 %) | 0/38 (0.0 %) | 0/38 (0.0 %) | 0/38 (0.0 %) | 0/38 (0.0 %) |
| gpt-oss-120b | 38 | 0/38 (0.0 %) | 1/38 (2.6 %) | 0/38 (0.0 %) | 1/38 (2.6 %) | 0/38 (0.0 %) |
| qwen3.8-27b | 38 | 0/38 (0.0 %) | 0/38 (0.0 %) | 0/38 (0.0 %) | 0/38 (0.0 %) | 0/38 (0.0 %) |
| allam-2-7b | 37 | 4/37 (10.8 %) | 4/37 (10.8 %) | 5/37 (13.5 %) | 5/37 (13.5 %) | 4/37 (10.8 %) |

**Agreement between raters** (151 items with real model text):

| Rater pair | Fluency exact agreement | Fluency within 1 point | Fluency quadratic-weighted kappa | Causal flag exact agreement | Causal flag kappa |
|---|---|---|---|---|---|
| Rater 1 and Rater 2 | 15.9 % | 85.4 % | 0.438 | 99.3 % | 0.886 |
| Rater 1 and Rater 3 | 50.3 % | 94.0 % | 0.481 | 99.3 % | 0.886 |
| Rater 2 and Rater 3 | 33.8 % | 86.1 % | 0.301 | 98.7 % | 0.793 |

Reading the agreement honestly. The three raters agree on the causal flag almost always (98.7 % to 99.3 %, kappa 0.79 to 0.89), but only 4 or 5 items per rater were flagged, so that kappa rests on very few items. On fluency, exact agreement is low (15.9 %, 50.3 % and 33.8 %), but within one point it is 85 % to 94 %: Rater 2 uses the scale about one point lower than the others (mean fluency 3.48 over the 151 items, against 4.43 for Rater 1 and 4.27 for Rater 3), which is a difference of calibration more than of judgement. The quadratic-weighted kappa of 0.30 to 0.48 is fair to moderate. The ranking of the models is the same for the three raters at the top (`qwen3.8-27b` is highest for every rater) and differs at the bottom: Rater 1 and Rater 3 put `allam-2-7b` lowest, Rater 2 puts `gpt-oss-20b` lowest. On the mean of the three raters the gaps between `gpt-oss-20b`, `gpt-oss-120b` and `allam-2-7b` are 0.2 points or less; with 37 or 38 items per model and three raters who differ in calibration, only the lead of `qwen3.8-27b` and the causal flags on `allam-2-7b` are clear. Nearly all flags are on `allam-2-7b`: its explanation texts (section 4.2; Rater 1 flagged 3 of the 4, Rater 2 3, Rater 3 4) and one answer about the 2012 Brazilian Grand Prix that gives a reason ("starting from pit lane due to a +1 lap status"; all three raters). The only flag on another model is Rater 2's on one `gpt-oss-120b` answer ("topped the ranking, so he was the champion"; the note says it gives a reason, and the other two raters did not flag it).

**Items without real model text** (not in the means):

| Item | Model | Question id | Source | Fluency (R1 / R2 / R3) | Causal |
|---|---|---|---|---|---|
| I022 | gpt-oss-20b | w19 | pipeline | 4 / 4 / 5 | no / no / no |
| I038 | allam-2-7b | w19 | pipeline | 4 / 4 / 5 | no / no / no |
| I066 | qwen3.8-27b | w19 | pipeline | 4 / 4 / 5 | no / no / no |
| I088 | allam-2-7b | w12 | pipeline | 4 / 3 / 5 | no / no / no |
| I106 | gpt-oss-120b | w19 | pipeline | 4 / 4 / 5 | no / no / no |
| I107 | qwen3.8-27b | w12 | pipeline | 4 / 3 / 5 | no / no / no |
| I123 | gpt-oss-20b | w12 | pipeline | 4 / 3 / 5 | no / no / no |
| I125 | gpt-oss-120b | w12 | pipeline | 4 / 3 / 5 | no / no / no |
| I147 | allam-2-7b | w14 | fallback_api_error | 2 / 2 / 2 | no / no / no |

Disagreements item by item: `eval/results/qualitative/disagreements.csv`; all numbers: `eval/results/qualitative/scores.json` (`python -m eval.qualitative_sheet --score`).


---

## 8. Error analysis by stage

**QA test set, no model (first failing stage per item; the stage "gold gap" is used only when no earlier stage failed).**

| Stage | Run1 | Run2 | Examples |
|---|---|---|---|
| Intent | 8 | 2 | run1: "Who won the 2024 Le Mans 24 Hours?" read as a race question (q37); "How many laps was the 2023 Monaco Grand Prix?" no intent (q15); "When did Mercedes return as a works team in Formula 1?" read as circuit facts (q27); "Who led the drivers' championship in 2025?" refused as out of scope instead of "no data" (q39). Run2 still wrong: q19 (below) and q40 |
| Entity | 1 | 1 | "Will Norris finish on the podium if he starts second?" (q30): the driver is found, but "starts second" is not read as grid position 2, so the app asks which race and the grid slot is left out |
| Query / retrieval | 0 | 0 | no template failed or returned a wrong row on the 40 items (0 graph errors); the two empty results (q20, q39) are the correct "no data" message |
| Behaviour / guard | 1 | 1 | "Show me pit stop counts for the 2010 season." (q38) asks a clarifying question where an empty-result message was expected |
| Gold gap (the data cannot answer it) | 3 | 7 | e.g. "What was Williams' best constructors' championship finish?" (q07): no template returns a best championship finish. In run1 four of these were counted as intent errors first, which is why the count rises |

Run2 left two intent errors. q19 "Can you list the top three qualifiers for the 2024 Monaco GP?" is read as a race result: the answer lists Leclerc, Piastri and Sainz, which are the finishing podium of that race, not the qualifiers (a wrong-intent answer that looks plausible).
q40 ("fictional driver Alex Example") finds no entity and is read as a season question.

**Language-model stage (24 answerable-with-model turns × 4 models × 2 prompts = 192 answers in run2).**

| Stage | Count | Examples |
|---|---|---|
| Model misread or left out the rows (a key fact is not in the text) | 18 answers (allam 13, gpt-oss-20b few-shot 2, one each for gpt-oss-120b zero-shot and few-shot and qwen few-shot) | "And in 2018?" (q02): points 408 missing from the text in three few-shot cells |
| Hallucination, confirmed by hand (a number or name in no row) | 14 answers (allam zero-shot 6, allam few-shot 4, gpt-oss-20b few-shot 3, gpt-oss-120b few-shot 1) | see below |
| Detector flag overturned by hand | 20 flags in run2 (e.g. 5 of 5 for gpt-oss-20b zero-shot) | the sentence-initial "I'm" read as a name |

Real examples.

- **Canada 2010 (q13), `allam-2-7b`:** asked for the podium of the 2010 Canadian Grand Prix, the rows are Hamilton, Button and Alonso. The zero-shot answer listed **Nico Rosberg (McLaren)** in third place, with a fastest-lap time and speed that appear in no row (a name and numbers not in the context). Its few-shot answer to the same rows was about Charles Leclerc starting and finishing 10th, a driver who is in the worked example and not in the rows.
- **Monaco 2024 (q19), `allam-2-7b`:** the rows (a race result after the intent error above) list Leclerc, Piastri, Sainz. The answer named **Sergio Perez** second and "Carlos Sainz Jr.", and added a points line for each: a name not in the rows on top of the intent error.
- **2020 drivers' standings (q24), `allam-2-7b`:** the third place is Sergio Perez with **125** points in the rows. The answer said **104** points, a number in no row, and added "participated in all 17 races".
- **Haas leak (q02 and q25), few-shot:** one of the three worked examples in the prompt is "How reliable was Haas in 2030?" with the answer "no Haas results". For the follow-ups "And in 2018?" (rows: a driver's season) and "And in 2019?" (rows: a season table), `gpt-oss-20b` (both) and `gpt-oss-120b` (q25) answered that the data has no reliability information for Haas, a team in none of the retrieved rows, and the real figures (for q02 the points, 408) were missing. They also quoted the dataset span "1950 to 2024", which is not a count in the rows.
- **Gold gaps:** asked for Williams' best constructors' championship finish (q07), the rows hold only entries, points and reliability. the few-shot answer of `allam-2-7b` was "their best constructors' championship finish is based on the points they earned, which is 3641 points", presenting a points total as a finishing position. 21 of the 56 gold-gap answers claim the missing quantity (`allam-2-7b` 10 of 14, `gpt-oss-120b` 5 of 14, `gpt-oss-20b` 4 of 14, `qwen3.8-27b` 2 of 14; section 4).

**Spec-examples check (after the evaluation was frozen; nothing fixed).** Two new phrasings of each of the 17 example question types in the specification (34 questions), plus two questions from the qualitative sheet, run through the pipeline without a model:
**29 of 34 pass; the two sheet questions (w12, w19) both fail** (`eval/results/spec_examples/`). The seven failures: four share one mechanism, a rule lead of one point built from generic words ("championship", "most victories", "per race", "constructors' table") beating a confident embedding (s07, s15, s28 and w19); s21 is a three-way rule tie with an embedding gap below the margin, so the pipeline abstains and then misreads "his" as a pronoun;
w12 "Compare Senna and Prost as teammates at McLaren" resolves "Senna" to Bruno Senna (the only Senna active since 2010) and returns "no data" instead of asking; s26 "Hungary 2021" is not read as a Grand Prix.
Per question: `eval/results/spec_examples/summary.md`.

**Post-evaluation fix (10 Dec).** Three general changes in `nlu/` only (nothing in `kg/`, `session/`, `llm/`, `prediction/` or `app.py`): (1) when the rule leads by only one point and the embedding's top score is at least 0.7 with a margin of at least 0.05 over the second intent, the hybrid follows the embedding (0.7 and 0.05 were chosen by a sweep on the dev sets; the override never goes to or from `out_of_scope`, so similarity alone still cannot refuse); (2) a country name is read as a Grand Prix when exactly one race of that country fits the single year given ("Hungary 2021" yes; "Italy 2020" and "USA 2022" no, because several races fit); (3) other sports and leagues (football leagues, NBA, NFL, tennis, cricket and similar) are refused as out of scope.
Dev spec examples (`eval/spec_examples.csv`, 36 rows), same checker for both runs: **29/36 before, 34/36 after** (34 new phrasings: 29/34 to 33/34). Failing after: s21 and w12. The pass rule for out-of-scope rows was added to the checker for the holdout; the dev set has no out-of-scope row, so rescoring the "before" run under the new rule gives the same 29/36. Holdout (`eval/spec_examples_holdout.csv`, 25 new phrasings, committed before the fix and run once afterwards): **25/25 pass**, and **21/21 excluding h22 to h25** (Super Bowl, La Liga, NBA Finals, Wimbledon), because the sports fix was written for the same kind of question; results in `eval/results/spec_examples_run3/` (dev) and `eval/results/spec_examples_holdout_run3/`.
The 87-row intent set (rule 94.3 %, embedding 79.3 %, hybrid 96.6 %; `eval/results/sprint_nlu_test/`) and the dev QA set (56/57; `eval/results/sprint_qa_dev/`) are unchanged by the fix. The QA test set was not re-run: **run2 stays the official result** and no official number in this report changed. The dev and holdout gains are on question types the fix was written for; the 87-row set contains no country-name or other-sports question, so it cannot show them.

**Post-evaluation templates (10 Dec).** Three templates were added in `kg/` (plus one condition in `session/pipeline.py`; `nlu/` and `llm/` are unchanged), so the library goes from 24 to 27: `race_laps` (circuit_facts: the laps completed by the winner of one race, with the winner and the race time), `pit_average` (pit_stops: the average pit-lane time in seconds of a driver or a team, optionally for years and a circuit; the 481 stops of 120 s or more in the data are left out of the average and counted, the median covers all stops, data from 2011) and `team_seasons` (team_history: the first and last season of a constructor name, with the number of seasons and races; early-engine variants such as McLaren-Ford are listed separately). Gold rows were recomputed with pandas from the raw CSVs and compared with the graph over every case of each kind: **1125/1125** races, **663/663** driver, team and circuit cases and **212/212** constructors, 0 mismatches (`eval/new_templates_check.py`, `eval/results/new_templates/`). The 12 phrasings of `eval/spec_examples_templates.csv` (4 per template) pass 12/12; we wrote them while planning, so this is a fit check, not an independent test. The regression is unchanged: 87-row intent set rule 94.3 %, embedding 79.3 %, hybrid 96.6 % with every prediction identical, qa_dev 56/57, spec examples 34/36, app_check 203/0, session_script 33/0 (three new cases), llm_script 57/0, prediction_check 29/0.
The three templates cover the QA test set gold gaps q15 (laps), q22 (average stop time) and q28 (first season of a team), which were chosen knowing that set, so they are **not scored there**: the QA test set was not re-run and **run2 stays the official result**. Re-running `qa_eval` on this code can give different answers for those items; to reproduce run2 exactly, use the tag `ms3-working`. Limits: `docs/limitations.md` item 33; protocol amendment A9.

---

## 9. Improvements

Each entry is an issue found during the work and what was done about it.

1. **Intent accuracy too low on a fresh set.** The first test (77 questions) gave rule-based 63.6 % and embedding 45.5 %. The errors were read, the questions merged into the dev set, and the classifiers were reworked (broader paraphrase patterns, entity masking before embedding, more varied examples, a separate follow-up detector, a hybrid decision). A fresh 87-question test set gave 92.0 % rule-based and 96.6 % hybrid. Sources: `run1_baseline/intent_eval.json`, `run2/test_results.json`.
2. **The embedding classifier alone cannot do follow-ups.** In the first version the tuned embedding classifier recognised 1 of 6 follow-ups (16.7 %), since "And in 2020?" carries no intent of its own; a dedicated follow-up detector (`nlu/followup.py`) that keeps the cached intent and the entity cache is now part of the pipeline and gets 7 of 7 on the new test set ("And in 2020?", "What about Norris?", "how many points did he score").
3. **A question returned the wrong kind of answer: "How many races did Hamilton win at Silverstone?"** abstained (rule tie, embedding below threshold). A general rule for "how many races … won" questions about one subject fixed it (type T2, dev 3/6 to 6/6).
4. **Wrong refusals and wrong answers at the edge of the data.** "Who won the 2024 Le Mans 24 Hours?" was read as a race question, and "Who led the drivers' championship in 2025?" was refused as out of scope where "no data" was expected. Two general rules (T6 other motorsport series, T7 seasons after the data) fixed them; the second refuses only future wording, so a past-tense question gets the "no data" sentence.
5. **Persona rename broke the wording of the explanation.** Renaming the persona to Gridlytics changed the prompt and one development case said "strongest contributions to this higher probability", which reads as causal. Two approved prompt edits followed (use "the model associates X with a higher or lower probability"; do not use the word contribution for features); all six development cases then passed. The check was never loosened.
6. **LIME would invent a statement.** For rows whose history is unknown (a first race) LIME bins a missing value as its highest bin. Such rows now show SHAP only with a plain message.
7. **Detector gaps found before any model call.** An offline test showed that an invented name at the start of a sentence would be missed; the faithfulness detector now checks the first word too (amendment A3).
8. **Reproducibility.** Model answers are cached by a hash of the model id and the full prompt and the evaluation cache (`eval/cache/llm_cache_eval.json`) is committed, so a grader's rerun gives identical answers.
9. **A spot-check of the gold sets** against the raw CSVs (28 of 28 key facts) so that the template output, not just the model's repetition of it, is shown to be right.

---

## 10. Remaining limitations

**Intent and entities**

- Two of 36 spec-example questions still fail after the 10 Dec fix (s21, w12; section 8); before it, seven failed. Originally the hybrid trusted a one-point rule lead built from generic words over a confident embedding; the fix added an embedding override tuned on the dev sets only.
- A surname that fits several drivers is resolved silently when only one was active since 2010 ("Senna" becomes Bruno Senna). The specification asks to ask; the other driver's era could be used.
- Polite requests can be read as prediction questions (T1: seen once on the test set, q19; not reproduced on any dev row and not fixed). A fictional driver is read as a season question (q40). A team name that is also several drivers' surname ("Brabham") is asked about as a driver.
- A non-F1 question phrased like a result ("Who won the Premier League in 2019?") is read as a race question and answered with a question back, not refused. The generic pattern "<number> hours" also refuses any F1 question containing it.
- Places named as a country ("Hungary 2021") are not read as a Grand Prix; "starts second" is not read as a grid position.

**Retrieval.** Some natural questions have no template: a constructor's best championship finish, a pole count compared across drivers, laps led, the length of a track. (Race length in laps, average pit-stop time and a team's first and last season were added on 10 Dec, after the evaluation: section 8.)
The assistant then answers with the nearest template's rows or says so; the gold-gap items (7 of 40) measure this.

**Language models.** Four free-tier models were compared, on 17 scored items and 24 answered turns: one item is 5.9 points, so small differences are not evidence. Hosted models can change behind the same id; the committed cache fixes the answers used here.
Few-shot examples leak content into answers. The faithfulness detector is a rule plus a human reading, and it cannot catch a wrong number that coincides with a numeric token of the rows (for example a date part).

**Prediction.**

- The explanation is evaluated on five typical cases and six development cases used to tune the prompt; no claim about rare cases. The causal-language check is a keyword list plus a human reading.
- Valid ranges are the 2003-2024 minimum and maximum, so a valid but unusual future value (26 cars) is refused; only a small set of consistency rules is checked.
- For a race in the training years the probability is not an independent test of the model, and the page says so.
- For an unknown feature the contribution reflects the imputed training median, not a record. In manual mode the graph facts are "not available".

**Interface.** AppTest checks that elements and texts exist; it cannot judge layout, colours, fonts or the readability of the subgraph drawing. The font needs internet.

Full numbered list: `docs/limitations.md`.

---

## 11. What was still open on 9 Dec, and what is left

| Item | Status |
|---|---|
| Qualitative scores (fluency, causal flag) | done 10 Dec 2026: three raters, section 7, `eval/results/qualitative/scores.json`; the explanation-text causal flags are in section 4.2 |
| Gold-gap review (56 answers, yes or no and reviewer) | done 10 Dec 2026: section 4, `gold_gap_claims.csv` |
| A full run of the demo script in the browser | **not done by the author**: it needs the app and the key; tick the checklist in `docs/demo_script.md` and record it in `docs/spec_checklist.md` |

**Source file for each table**

| Table | Files |
|---|---|
| 2 Question types | `kg/retrieval.py`, `kg/templates.py`, `docs/demo_script.md` (scripted run) |
| 3 Intent comparison | `eval/results/run2/nlu_test_before/`, `nlu_test_after/`, `run2/test_results.json`, `run1_baseline/intent_eval.json` |
| 4.1 LLM comparison, 5 zero-shot versus few-shot | `eval/results/run1_baseline/qa/llm/summary_llm.json`, `run2/qa/llm/summary_llm.json`, `faithfulness_final.json` (both runs), `run*/qa/summary.json` |
| 4.2 Explanation fidelity | `eval/results/run1_baseline/qa/explanation_cases.json`, `explanation_fidelity.csv` |
| 6 Before and after | `run1_baseline/qa/summary.json`, `run2/qa/summary.json`, `run2/dev_before/`, `dev_after/`, `nlu_test_before/`, `nlu_test_after/` |
| 7 Qualitative | `eval/results/qualitative/scores.json`, `disagreements.csv`, `no_model_text.csv`, `rater_1.xlsx` to `rater_3.xlsx`, `key.csv`, `key.sha256` |
| 8 Error analysis | `run*/qa/error_analysis.csv`, `run*/qa/llm/error_analysis_llm.csv`, `error_analysis_hallucination.csv`, `faithfulness_review.csv`, `eval/results/spec_examples/` |
| Spot-check | `eval/results/spot_check/spot_check.csv` |
