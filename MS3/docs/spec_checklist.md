# Milestone 3 spec checklist

Source: `Milestone_3.pdf` (sentences quoted from it). Status as of 5 Dec 2026: **done** = implemented and tested;
**partial** = exists but untested or incomplete; **missing** = not started. "Where" = file / script / demo moment.
Update at the end of every step.

## Overview and hard rules (page 1)
| Spec sentence | Where | Status |
|---|---|---|
| "The system classifies the intent, extracts the entities, runs the matching Cypher query, and passes only the retrieved results to the language model." | `nlu/hybrid.py`, `nlu/entities.py`, `kg/retrieval.py`, `session/pipeline.py` | done (step 3b; scripted conversation passes; LLM step still missing) |
| "The user either asks the chat about a driver, which opens the prediction view with the extracted details pre-filled, or enters the pre-race features directly." | `prediction/`, `app.py: prediction_view` | done in 6b (chat hand-off button -> form prefilled from the data table; 'Enter manually' with training-median defaults; AppTest P1, P9; browser look = the team to check) |
| "You CANNOT rename or remove any label or relationship already in the Milestone 2 schema." | `kg/templates.py` only reads the MS2 schema; README statement | partial (no schema change made; README line pending, step 8) |
| "compute those features from the Milestone 1 CSVs with the same leakage rules as Milestone 1" | `artifacts/features_2003_2024.csv` (MS1 `build_features`) | done for the artifact; the app lookup is missing (step 5) |
| "Do not retrain the podium model inside the application. Load the saved model and its preprocessing from file." | `prediction/bundle.py` | done (`prediction/bundle.py` loads the saved pipeline, asserts sklearn 1.9.1 and the 0.708 check record; no fit call anywhere; recomputed test PR-AUC 0.7082 vs MS1 0.708) |

## 1.a Intent classification
| Spec sentence | Where | Status |
|---|---|---|
| "Rule-based classification: keyword and pattern matching, including paraphrase patterns" | `nlu/intents.py: PATTERNS, RuleIntentClassifier` | done |
| "Embedding similarity: embed the example phrasings of each intent once, then assign the message to the nearest intent by cosine similarity." | `nlu/intent_embed.py: EmbeddingIntentClassifier` (MiniLM, 16 masked examples/intent) | done |
| "Use a minimum score and a margin: if the best score is below the minimum, or too close to the second-best intent, ask the user to rephrase instead of guessing." | `nlu/intent_embed.py: decide()`; tuned values in `nlu/intent_params.json`; the rephrase prompt itself is session behaviour | done (rephrase message in `session/pipeline.py: REPHRASE`, tested: abstain turn) |
| "Handle follow-ups: a follow-up that does not name a new intent keeps the cached intent." | `session/pipeline.py`; `eval/session_script.py` (21 scripted turns, all PASS); `nlu/followup.py` | done (detector + session cache; script turns 'And in 2019?', 'What about Hamilton?') |
| "A message must not be marked out of scope by similarity alone in the case of embedding similarity." | `decide()` + `IntentPipeline.predict` (OOS only from the rule gate) | done |
| "Build a labelled set of at least 50 questions, at least 4 per intent, including out-of-scope questions. Phrase them differently from the examples used to build the classifiers." | `eval/intent_test_set.csv` (87 q), `eval/intent_dev_set.csv` (112 q), `eval/leakage_check.py` | done |
| "Report accuracy and a confusion matrix for each approach, and justify which one you deploy." | `eval/results/run2/` (`test_results.json`, `confusion_test_*.png/.csv`); justification in `docs/ta_questions.md` Q1 | partial (numbers done; README/report justification pending, step 8) |
| "The intent set is your question types from Section 2, plus an out-of-scope intent and a podium-prediction intent." | `nlu/intents.py: INTENTS` (11 labels) | done |

## 1.b Entity extraction
| Spec sentence | Where | Status |
|---|---|---|
| Entity types: drivers, constructors, circuits, races (Grand Prix name and year), seasons or year ranges | `nlu/entities.py`, `nlu/gazetteer.py` | done (63/63 annotated test rows) |
| "Accept a full name or surname, a constructor short name or compact alias (for example "redbull" or "mercedes amg"), and a circuit name or city." | `gazetteer.py: DRIVER_ALIASES, CONSTRUCTOR_ALIASES, circuit_phrases` | done (aliases checked on samples; no dedicated test per alias) |
| "If a required entity is missing, or a name matches more than one driver (e.g. "Schumacher"), ask the user instead of guessing." | `session/pipeline.py`; `eval/session_script.py` (21 scripted turns, all PASS) | done (Schumacher -> 3 numbered options -> reply 'Ralf'; British GP -> circuit; missing race/year; empty-cache 'he' asks which driver) |
| "Keep an entity cache for the session ... A follow-up reuses that cache and replaces only the slot the new message names." | `session/pipeline.py`; `eval/session_script.py` (21 scripted turns, all PASS) | done (`EntityCache`; elliptical = whole cache with one slot replaced, reference = only the referenced slots) |
| "And in 2020?" / "What about Norris?" / "2021?" / "How many points did he score in 2019?" reuse the cache | `session/pipeline.py`; `eval/session_script.py` (21 scripted turns, all PASS) | done (scripted: Singapore chain, German GP chain; head-to-head second-driver replacement untested) |
| "An out-of-domain question does not clear the cache." | `session/pipeline.py`; `eval/session_script.py` (21 scripted turns, all PASS) | done (script: weather question, cache unchanged, next 'And in 2018?' still works) |
| "Show the cache in the interface so a follow-up is traceable." | `app.py` | missing (step 6) |

## 2 Graph retrieval layer
| Spec sentence | Where | Status |
|---|---|---|
| "Support at least 10 question types (intents), with at least one in each row of the table" | 9 retrieval intents + prediction + OOS = 11; `kg/retrieval.py: plan` | done (27 templates in `kg/templates.py`: 24 question + 3 pre_*; all ran: `logs/template_check.json`) |
| "At least three types must cross two or more hops" | driver_stats, constructor_stats, h2h, circuit_winners ... | partial (claimed in handoff notes; not re-verified here) |
| "At least two types must take more than one entity." | h2h, driver_stats (circuit + years), race_result with driver | partial (same) |
| "At least six of the ten must be new relative to the five Milestone 2 verification queries." | only constructor_stats, h2h_teammates, season_drivers, team_changes resemble MS2 | partial (same) |
| "An out-of-scope intent ... receive a message saying that the assistant does not have the knowledge to answer them." | classifier done; the message is session behaviour | done (refusal text, no retrieval trace, script turns) |
| "A separate podium-prediction intent routes messages ... to the prediction path" | classifier done (5/5 + dev); routing = session | partial (hand-off with pre-filled driver/race/grid done and scripted; prediction view = steps 5-6) |
| "Each intent must handle 4 different questions, not 4 paraphrases of the same question." | intent test set has 5-10 per intent; retrieval-side coverage per intent still to demonstrate | partial |
| "Use query parameters and never concatenate user text into Cypher." | `kg/templates.py`, `kg/db.py` (parameters only) | done (by construction; code review item) |
| "Return named columns. End each template with LIMIT or with an aggregation" | `kg/templates.py` | done |
| "If the query returns no rows, say that the knowledge graph has no data for that question." | `session/pipeline.py`; `eval/session_script.py` (21 scripted turns, all PASS) | done (script: Haas 2010 -> 'The knowledge graph has no data for that question.') |
| Note to do: `race_result` must return the fastest-lap fields (`fastestLap`, `rank`, `fastestLapTime`, `fastestLapSpeed`) because "fastest lap" questions are in scope | `kg/templates.py: race_result` | done (columns added in step 3a; `race_fastest_lap` template; check in `eval/check_templates.py`) |

## 3 LLM layer
| Spec sentence | Where | Status |
|---|---|---|
| Prompt = persona + context (question, intent, entities, results) + task (only the context, exact numbers, say when insufficient, state scope) | `llm/prompts.py`, `llm/answer.py` | done for v1 zero-shot (ran on 9 intents x 2 models in `eval/llm_script.py`; few-shot / v2 not yet run) |
| "Compare at least three models on the same prompts and the same retrieved context." | `llm_models.json`, `eval/llm_smoke.py`, `eval/llm_script.py` | partial (4 models configured and each smoke-tested once; 2 of them in `eval/llm_script.py`; the comparison with metrics = step 7) |
| "compare zero-shot and few-shot prompting" | `llm/prompts.py: few_shot` | missing (step 7) |
| "Keep your API key out of the repository" | `.env` ignored by `.gitignore`; `.env.example` | done (no key committed; secret check before every commit) |
| "If a call fails, the interface shows only "API connection error". The answer then falls back to a direct reading of the retrieved results" | `llm/answer.py` | partial (done in the pipeline: `LLMAnswer.error` is exactly 'API connection error', text = `direct_reading`; tested with a wrong key and with the key removed; the interface display = step 6) |
| "Log every turn: the user message, the intent, the entities, the template, the Cypher, the retrieved results, the prompt, the answer, the model, the latency, and the token counts." | `session/logger.py` | done (prompt, model, per-model latency, input/output tokens, fallback flag added in step 4b; verified by `eval/llm_script.py`; key never logged) |

## 4 Podium prediction explainer
| Spec sentence | Where | Status |
|---|---|---|
| Two input modes (chat pre-fill with grey defaults; manual features with type, range, help text; invalid -> refused, no probability) | `prediction/`, `eval/prediction_check.py`; `app.py: render_form`, `run_prediction` | done in 6b (form grouped like the design; every value goes through `validate_inputs`; refused values show the validator's own message and run nothing; per-field caption 'from data / from your question / default (training median) / edited' replaces the design's grey text; AppTest P1, P3, P9). Emptying a number box is NOT testable with AppTest: check in the browser |
| "Return the podium probability and the class using the threshold you selected in Milestone 1" (0.2602) | bundle `threshold`; `app.py: render_result_summary` | done in 6b (probability, 'Predicted: podium / no podium', threshold 0.2602, actual finish and data split after Predict; AppTest P2 shows 70.8% for Norris Abu Dhabi 2024, P6 a non-podium case) |
| "Compute the local explanation (SHAP and/or LIME) live ... with the same explainer setup you used in Milestone 1." | `prediction/explain.py`, `eval/prediction_explain_check.py`; `app.py: render_explanations` | done (MS1 setup, live on Predict; measured SHAP 0.04 s warm / ~0.6 s first call, LIME ~0.05 s; the app prints the measured seconds; LIME unavailable for first-race rows: plain message, SHAP only; SHAP and LIME charts beside the explanation text; AppTest P2, P4. AppTest cannot see how the charts look) |
| Explanation prompt: feature values, strongest +/- contributions, SHAP global findings, pre-race graph facts strictly before the race date | templates `pre_driver_circuit`, `pre_constructor_form`, `pre_driver_season` | done in code, 6 DEVELOPMENT cases checked (prompt was tuned on them; not an independent test; `prediction/explanation_prompt.py` + `prediction/facts.py`; facts strictly before the race date, asserted on `latest_race_date` and with a one-day-later control); needs the interface to show it (step 6). Fidelity definition (prompt's 3 up + 3 down vs top 6 by absolute SHAP) will be fixed before the Step 7 test cases are run and both numbers reported (`docs/limitations.md`) |
| "Not present a feature contribution as a cause"; "Do not invent a feature, a value, or a fact" | prompt + evaluation (causal-language flag) | partial (prompt rules + automatic keyword check: no because/therefore/thus/hence/caused/due to/led to/result of; checked on 6 cases only; a keyword list cannot prove the wording is never causal; a human reading is still needed: 5.6-style qualitative sheet in step 7) |

## 5 User interface
| Spec sentence | Where | Status |
|---|---|---|
| Chat view: history with clarifying questions; two models side by side labelled with the model id; retrieval trace (intent, entities, subgraph drawing + node table + edge table + relationship statements, Cypher + parameters, raw results); out-of-domain refusal with no trace; entity cache visible | `app.py`, `eval/app_check.py` | partial (step 6a, `app.py`; 60 AppTest checks pass in `eval/app_check.py`: history incl. clarification, two models side by side labelled with model ids, trace with Cypher + parameters + rows + relationship statements + subgraph drawing (graphviz) + node/edge tables read from the stored turn, refusal without trace, entity cache visible, startup checks, empty-result sentence, 'API connection error'; AppTest cannot judge the look and cannot see the graph drawing itself, so the visual result must be looked at by a human; 6c (8 Dec): persona renamed to Gridlytics, answers rendered as markdown with normal spaces, null shown neutrally in the trace, drawing caption 'Showing the first N results of M' (N counted from the drawing, M from the table), palette, stat bar, kerb stripe, Titillium Web; AppTest S5-S7) |
| Prediction view: pre-filled or manual; probability, class, actual finish; plot beside the explanation | `app.py: prediction_view` | done in 6b, AppTest P1-P9 pass (141 checks in all); look and feel not judged by AppTest; 6c (8 Dec): friendly labels, 'unknown (no history yet)' tick boxes, 4-decimal display with exact values sent (Norris = 0.708 re-checked), result column sticky (CSS), SHAP chart shows the six features the explanation names first; AppTest S1-S7, 184 checks in all; the look is for a human to check in the browser |
| "There is no screenshot upload, no photo input, no voice input or output, and no generated-chart path." | design rule | done so far (nothing built) |

## 6 Experiments, results and improvements (report)
| Spec sentence | Where | Status |
|---|---|---|
| System architecture diagram | `docs/architecture.svg`, `docs/architecture.png`, report section 1, README | done (step 8) |
| Question types table (entities, example, template result) | `docs/report.md` section 2 | done (step 8; results from a scripted run of the example questions) |
| "Intent comparison: accuracy and a confusion matrix for the rule-based and the neural approach, and which one is deployed." | `eval/results/run2/`, `docs/ta_questions.md` | done (report section 3; hybrid deployed; confusion matrices embedded) |
| LLM comparison metrics (correctness, faithfulness, OOS refusal, explanation fidelity, latency, tokens) | `eval/results/run1_baseline/qa/`, `run2/qa/llm/`, report section 4 | done (4 models, same rows; both fidelity definitions; human causal flag on the explanation texts; run1 latency/tokens; gold-gap review 21 of 56 answers claim the missing quantity) |
| Qualitative sheet (1-5 fluency, two raters, causal-language flag, 40 items per model) | `eval/qualitative_sheet.py`, `eval/results/qualitative/`, report section 7 | done 10 Dec: three raters (Rater 1 unassisted; Raters 2 and 3 AI-drafted then reviewed by hand, amendment A7), 160 items each, 151 with real model text scored, 9 listed separately |
| Error analysis grouped by stage | `run*/qa/error_analysis.csv`, `run*/qa/llm/`, `eval/results/spec_examples/`, report section 8 | done (gold-gap claim count 21 of 56 filled in) |
| Before/after note (zero-shot vs few-shot; weakest metric improved) | report sections 5 and 6; `run1_baseline` vs `run2`, dev and frozen-set results | done (intent 80 % to 95 % on the QA test set, dev 26/57 to 56/57, frozen 87-set hybrid unchanged at 96.6 %; the test set was read, so only the frozen set is close to independent, amendment A6) |
| Improvements incl. at least one issue and the fix | report section 9 | done |
| Remaining limitations | `docs/limitations.md` (items 1-30), report section 10, README | done |
| "At least 30 question-answering items ... The gold facts are the results returned by the correct template at evaluation time" | `eval/qa_test_set.csv` (40 items), `eval/qa_gold_spec.csv`, gold rows saved per run | done (8 gold sets spot-checked against the raw CSVs, 28/28) |
| "At least 5 driver-and-race explanation cases, including one predicted podium and one predicted non-podium." | `eval/explanation_eval.py`, `eval/results/run1_baseline/qa/explanation_*` | done (3 podium + 2 non-podium, chosen by a rule written before running) |

## Submission
| Spec sentence | Where | Status |
|---|---|---|
| "Submit the GitHub repository on a branch named Milestone3" | branch `Milestone3`, pushed to `origin` | done (branch exists; form not yet submitted) |
| README: how to run; how pre-race features are computed; graph schema unchanged; which questions are refused | `MS3/README.md` | done (step 8, awaiting review) |
| "The repository must remain private. Change it to public during the first 5 minutes of your evaluation" | GitHub settings | to verify by the team (private status not checked) |
| Panel of TAs: every member explains the full pipeline | `docs/ta_questions.md` | in progress |
