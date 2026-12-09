# Gridlytics: live demo script

About 12 minutes. The "Expect" lines are what the pipeline returned when each question was run through `session/pipeline.py` with direct reading on 9 Dec 2026
(the facts, intents, templates and row counts). **Not verified by me:** how it looks in the browser, the model wording, and steps 12 and 13 (they need the app and the key);
run the whole script once in the browser before the evaluation and tick the boxes.

Before starting: Neo4j running, `streamlit run app.py`, the three startup checks green (Neo4j, model bundle with check value 0.708, key present). In the sidebar ("Garage") pick Model A and Model B (for example `gpt-oss-120b` and `qwen3.8-27b`) and leave the prompt on Zero-shot.
The retrieval trace is the "How I got this" expander under each answer; the entity cache is the "Race info" panel in the sidebar. Press **Clear** between blocks where a block says "new conversation", so the cache is empty.

## A. One question per intent (new conversation for each, except where noted)

| # | Type | Question | Expect |
|---|---|---|---|
| 1 | driver_performance | How many podiums did Leclerc get in 2022? | intent driver_performance (rule), template `driver_stats`, 1 row: 22 races, 291 points, 3 wins, 11 podiums, 9 from pole, average finish 5.5 |
| 2 | constructor_performance | How reliable was Williams between 2014 and 2021? | `constructor_stats`: 320 entries, 266 classified, reliability 0.831, 16 podiums |
| 3 | head_to_head | Who finished ahead more often, Norris or Ricciardo at McLaren? | `h2h_teammates`: 44 shared races, Norris 32, Ricciardo 12; two entities and a team in the trace |
| 4 | race_result | Who won the 2019 German Grand Prix? | `race_result`, 10 rows: Max Verstappen (Red Bull, grid 2) |
| 5 | circuit_facts | Tell me about the Monza circuit. | `circuit_info` + `circuit_winners`: Autodromo Nazionale di Monza, Italy, 74 races, 1950-2024 |
| 6 | qualifying_grid | Which driver gained the most places from the grid at Monza in 2021? | `grid_gains` (5 rows) + `quali_race` (10): Valtteri Bottas, grid 19, finish 3, 16 places |
| 7 | pit_stops | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `pit_race`: Oscar Piastri, 27.489 s (3 stops) |
| 8 | season_standings | Who led the 2021 championship? | `season_drivers` + `season_summary`: Verstappen 388.5 points / 10 wins, Hamilton 385.5 / 8 |
| 9 | team_history | Which drivers changed teams between 2020 and 2021? | `team_changes`, 6 rows (Ocon, Perez, Ricciardo, ...) |

Point at in the trace ("How I got this"): the detected intent and source, the entities, the Cypher with its parameters (IDs, never names), the raw rows, and the subgraph
(nodes, edges, relationship statements such as `(Result)-[:BY_DRIVER]->(Driver)`). For a scalar-like result, the value only.

## B. Follow-ups and the entity cache (one conversation)

| # | Message | Expect |
|---|---|---|
| 10 | How many podiums did Leclerc get in 2022? | as row 1; cache: driver Charles Leclerc, season 2022 |
| 11 | And in 2020? | source follow_up, same intent; **Leclerc 2020**: 17 races, 98 points, 2 podiums; cache shows season 2020 (driver kept) |
| 12 | What about Norris? | **Lando Norris 2020**: 17 races, 97 points, 1 podium; season kept, driver replaced |
| 13 | How many points did he score in 2019? | "he" = cached driver: **Lando Norris 2019**, 49 points |

## C. Ambiguous name and clarification (new conversation)

| # | Message | Expect |
|---|---|---|
| 14 | How many wins did Schumacher have? | a question in the same thread: "Did you mean Ralf Schumacher (1997-2007), Michael Schumacher (1991-2012) or Mick Schumacher (2021-2022)?" no trace, no model |
| 15 | Michael | answers for Michael Schumacher: 308 races, **91 wins**, 155 podiums |
| 16 | Predict Norris | (fresh conversation) blue flag: "Which race? Please give the Grand Prix (or circuit) and the year ..." the app does not switch views |

## D. Refusal, then the cache survives (new conversation)

| # | Message | Expect |
|---|---|---|
| 17 | How many podiums did Leclerc get in 2022? | answer, as before; "Race info": Leclerc, 2022 |
| 18 | What is his salary? | "I don't have the knowledge to answer that. ..." **no retrieval trace**, no model called |
| 19 | And in 2020? | answers again for Leclerc 2020: the refusal did not clear the cache |
| 20 | What is the capital of France? | refusal, no trace (a non-F1 question) |

Do **not** use "Who won the Premier League in 2019?" in the demo: it is read as a race question and the app asks "Which Grand Prix or circuit do you mean?" instead of refusing (a known gap, see the report).

## E. Empty result

| # | Message | Expect |
|---|---|---|
| 21 | Who made the fastest pit stop at the 2005 Monaco Grand Prix? | `pit_race` runs, 0 rows: "The knowledge graph has no data for that question. (Looked for: Monaco Grand Prix, 2005.)" No model is called, so there is no model-written text. (The graph has pit stops only from 2011.) |

## F. Prediction hand-off and the Prediction view

| # | Step | Expect |
|---|---|---|
| 22 | In a new conversation: "Predict Norris at the 2024 Miami Grand Prix" | the chat keeps one line ("Opening the prediction view for Lando Norris at the 2024 Miami Grand Prix. Grid and qualifying position were not given, so they are filled with defaults you can edit.") and the app **switches to the Prediction view by itself**; fields prefilled (driver, race 2024 Miami, round 6), the rest are stored values marked as defaults. The model has **not** run yet |
| 23 | Edit one value (for example grid), press **Predict** | probability, class at 0.2602, the actual finish (shown only after Predict), SHAP and LIME plot beside the language-model explanation ("the model associates ..."), pre-race graph facts before the race date |
| 24 | **Podium case:** "Predict Sainz at the 2024 Japanese Grand Prix", Predict | predicted **podium** (probability about 0.56 from the stored row; this case is also an evaluation case) |
| 25 | **Non-podium case:** "Predict Ricciardo at the 2024 Saudi Arabian Grand Prix", Predict | predicted **not podium** (probability about 0.01) |
| 26 | Manual input, invalid: in the form set grid to 40 (or leave a field empty), press Predict | refused with a clear message naming the field and its valid range; **no probability** shown |
| 27 | Use the sidebar "View" switch to return to the chat | history and entity cache are still there |

The sentence to say at 24 and 25: a high contribution means the model relies on that feature; it is not a cause of the podium.

## G. API failure fallback (do last; this needs a restart)

| # | Step | Expect |
|---|---|---|
| 28 | Stop the app. In `.env` blank the key (`GROQ_API_KEY=`). Restart `streamlit run app.py`. The startup check says the key is missing. | the app still starts |
| 29 | Ask: How many podiums did Leclerc get in 2022? | both columns show only "API connection error" plus the facts read directly from the retrieved rows; no technical reason, no traceback |
| 30 | Restore the key afterwards. | |

## Checklist (tick after the browser run)

- [ ] 1-9 each intent answered, trace readable
- [ ] 10-13 follow-ups use the cache, "Race info" panel changes
- [ ] 14-16 ambiguous name asked, reply "Michael" resolved; missing race asked
- [ ] 17-20 refusal without trace, cache survives, non-F1 refused
- [ ] 21 empty-result sentence
- [ ] 22-23 hand-off switches by itself, Predict runs the model only when pressed
- [ ] 24-25 one podium and one non-podium prediction
- [ ] 26 invalid manual value refused, no probability
- [ ] 28-29 key removed: "API connection error" and the direct reading
