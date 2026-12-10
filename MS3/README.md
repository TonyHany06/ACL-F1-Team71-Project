# Gridlytics: a Graph-RAG Formula 1 assistant with a podium-prediction explainer

Milestone 3 of the ACL project, team 71. Two capabilities share one Neo4j knowledge graph (the Milestone 2 graph):

1. **Grounded question answering.** A question is classified (intent), its entities are resolved to graph IDs, a parameterised Cypher
   template runs, and only the returned rows reach the language model, which turns them into a sentence.
2. **Prediction explainer.** The saved Milestone 1 podium model scores one driver at one race, SHAP / LIME are computed live, and a
   language model explains the result from the feature values, the strongest contributions, the Milestone 1 global SHAP findings and
   pre-race graph facts.

The knowledge graph and the podium model supply the facts. The language model only writes sentences. It never writes Cypher.

- **Report:** [docs/report.md](docs/report.md) (PDF: [docs/report.pdf](docs/report.pdf)). Architecture: [docs/architecture.png](docs/architecture.png).
- **Live demo script:** [docs/demo_script.md](docs/demo_script.md).
- Evaluation protocol written before the runs: [docs/eval_protocol.md](docs/eval_protocol.md). Limitations: [docs/limitations.md](docs/limitations.md).

![architecture](docs/architecture.png)

## Install and run

Requirements: Python 3.12, Neo4j Desktop (or any Neo4j 5+ server), a free Groq API key (only for the language-model answers; the app
still works without a key, see "If the key is missing").

```
cd MS3
pip install -r requirements.txt
```

`requirements.txt` pins **scikit-learn 1.9.1** because `artifacts/podium_model.joblib` was pickled with that version. The app checks it at startup.

1. **Build the graph once** (Milestone 2, from the repository root): copy `MS2/config.example.txt` to `MS2/config.txt`, fill in the Neo4j
   password, then `python MS2/Create_kg.py`. The expected graph has 51,113 nodes and 163,510 relationships.
2. **Connection settings:** copy `MS3/config.example.txt` to `MS3/config.txt` (URI, USERNAME, PASSWORD). If `neo4j://127.0.0.1:7687` gives
   "Unable to retrieve routing information", start the database in Neo4j Desktop, wait about 20 s, or set `URI=bolt://localhost:7687`.
3. **API key:** copy `.env.example` to `.env` and put the key after `GROQ_API_KEY=`. `.env` and `config.txt` are git-ignored; never commit them.
4. **Start the app:** `streamlit run app.py`.

On start the app checks three things and shows a plain message instead of crashing: Neo4j is reachable, the model bundle loads
(scikit-learn 1.9.1 and the stored check value 0.708 for Norris, Abu Dhabi 2024), and the API key is present.

The first run downloads the sentence-embedding model `all-MiniLM-L6-v2` (about 90 MB, internet needed once). The look (fonts Barlow Condensed, Titillium Web, Barlow and Geist Mono, all free Google Fonts; the team-radio panel for the question, the A/B answer cards and the carbon sidebar) is CSS only in `ui/theme.py`, with an `app_check` guard on the injected CSS. The fonts are loaded from Google Fonts and fall back to system fonts offline.

**If the key is missing or a call fails:** both answer columns still show the facts read directly from the retrieved rows, and a failed
call is reported only as "API connection error" (no technical reason is shown).

### The two views
- **Chat.** Ask a question; pick two of the four models to compare side by side (each answer is labelled with its model id); open the
  retrieval trace (intent, entities, Cypher and parameters, raw rows, and for graph-shaped results the subgraph drawing, node table,
  edge table and relationship statements); the entity cache is shown so a follow-up ("And in 2020?") is traceable. A prediction question
  ("Predict Norris at the 2024 Miami Grand Prix") switches the app to the Prediction view with the form prefilled.
- **Prediction.** Prefilled from the chat or typed by hand. Every field has a type, a valid range taken from the 2003-2024 data and a help
  text; a missing or out-of-range value is refused with a message and no probability. The model runs only when you press Predict.
  The page then shows the probability, the class at the Milestone 1 threshold 0.2602, the actual finish when that race is in the data,
  and the SHAP / LIME plot beside the written explanation.

## How the pre-race features are computed

The Milestone 1 model takes 17 inputs plus one derived value (`grid_minus_quali = grid - quali_pos`, computed, never asked for), 18 features in all:
`grid, no_grid_slot, field_size, quali_pos, gap_to_pole_pct, grid_minus_quali, drv_avg_finish_last5, drv_podium_rate_last5, drv_prior_races,
con_avg_finish_last5, con_podium_rate_last5, con_mech_dnf_rate_last10, drv_pos_before, drv_pts_share_before, con_pos_before,
con_pts_share_before, home_race, round`.

- They are **not read from the graph.** The graph has no standings. `artifacts/features_2003_2024.csv` is the Milestone 1 feature table
  (`model_df`, one row per race and driver, 2003-2024), produced by the unchanged Milestone 1 `build_features()` from the Milestone 1 CSVs
  with the Milestone 1 leakage rules (see `ms1_export/`). The app looks the row up for a known driver and race, or uses it for the defaults.
- **Leakage rules:** rolling form (last 5 / last 10 races) uses only earlier races (shift by one); the standings "before" values are the
  standings after the previous round of the same season (round 1: no standings, shares 0); `field_size` is the size of the entry list.
  With no grid slot, `grid = field_size` and `no_grid_slot = 1`.
- **Valid ranges in the manual form** are the 2003-2024 minimum and maximum of each feature (for example grid 1-24, field size 18-24,
  gap to pole 0-45.6 %, round 1-24).
- The model is **loaded, never refitted**: `artifacts/podium_model.joblib` holds the fitted pipeline (median imputer, scaler, MLP with
  hidden layers (64, 32)), the threshold 0.2602, and the SHAP background rows and LIME training rows of Milestone 1. SHAP uses the Milestone 1
  setup (permutation algorithm, independent masker, 100 background rows, seed 42); LIME uses 5000 samples with seed 42.
- **Pre-race graph facts** for the explanation come from three templates (`pre_driver_circuit`, `pre_constructor_form`, `pre_driver_season`),
  restricted to races whose date is strictly before the scored race. In manual mode they are marked "not available".

## The graph schema is unchanged

No label or relationship of the Milestone 2 schema was renamed, removed or added, and the graph is only read (no writes). Nodes: Driver,
Constructor, Circuit, Season, Status, Race, Result, Qualifying, PitStop. Relationships: AT_CIRCUIT, IN_SEASON, FOR_RACE, BY_DRIVER,
FOR_CONSTRUCTOR, HAS_STATUS. Standings-type features come from the Milestone 1 CSVs, as the specification requires.

## Which kinds of questions are refused or not answered

- **Refused as out of scope** (the message says the assistant does not have the knowledge; no retrieval trace is shown): anything outside
  Formula 1; salaries, prize money and other money questions; weather; team principals and other staff; tyres, engines and other car
  technology; lap times, sector times and telemetry; sprint races; opinions and "best ever" rankings; other motorsport series; and future
  seasons (the data covers 1950-2024). Out of scope is decided by a rule gate, never by embedding similarity alone.
- **Not refused, but answered with "the knowledge graph has no data for that question":** a valid question whose query returns no rows
  (for example pit stops at a race before pit-stop data exists). The language model is not called and cannot fill the gap.
- **Not refusals, a question back:** a missing required entity ("Which race?") or a name that fits several drivers ("Schumacher").
- Known gaps where a question is misread rather than refused are listed under Limitations and in the report.

## Project structure

```
MS3/
  app.py                    Streamlit app (chat view and prediction view)
  nlu/                      entities.py, gazetteer.py (names -> graph IDs), intents.py (rules + examples), intent_embed.py,
                            hybrid.py (deployed intent pipeline), followup.py, intent_params.json
  kg/                       db.py (Neo4j), templates.py (27 Cypher templates), retrieval.py (plan, run, subgraph)
  session/                  pipeline.py (cache, follow-ups, clarification, hand-off), logger.py (JSONL turn log)
  llm/                      clients.py (OpenAI-compatible client), prompts.py (persona, context, task, few-shot), answer.py (cache, fallback)
  prediction/               model loading and checks, validation of the form, SHAP / LIME, explanation prompt
  artifacts/                podium_model.joblib and features_2003_2024.csv (Milestone 1 exports)
  ms1_export/               the Milestone 1 notebook plus the export cell that produced the artifacts
  data/                     the nine Milestone 2 CSVs (entity name lists)
  eval/                     evaluation and check scripts, test sets, results, committed LLM evaluation cache
  docs/                     report, demo script, evaluation protocol, limitations, spec checklist, architecture, design files
  llm_models.json           the four compared models (Groq)
```

## Rerunning the evaluation

Run everything from the `MS3` folder as `python -m eval.<script>`. Neo4j must be running; scripts that call a model also need `.env`.

| Command | What it does | Output |
|---|---|---|
| `python -m eval.check_templates` | runs all 27 templates once | `logs/template_check.json` |
| `python -m eval.new_templates_check [template]` | gold check of the three templates added on 10 Dec (`race_laps`, `pit_average`, `team_seasons`): recomputed with pandas from `data/*.csv`, mismatches per template | `eval/results/new_templates/<template>.json` |
| `python -m eval.spec_examples_check --csv eval/spec_examples_templates.csv --out DIR` | the 12 development phrasings of the three new templates | `eval/results/new_templates/phrasings_after_c` |
| `python -m eval.intent_eval` | intent accuracy of rule / embedding / hybrid on the dev set (`--final` refuses to overwrite a final result) | `eval/results/` |
| `python -m eval.intent_eval --test-out DIR` | the frozen 87-row intent test set (before/after of step 7d) | `eval/results/run2/nlu_test_*` |
| `python -m eval.qa_eval --no-llm --out DIR` | QA test set (40 items) without a model: intent, entity, behaviour, direct-reading correctness | `eval/results/run1_baseline/qa`, `run2/qa` |
| `python -m eval.qa_eval --llm --out DIR` | the same with four models and zero-/few-shot prompts (needs the key or the cache) | `.../qa/llm/` |
| `python -m eval.qa_eval --llm --reuse-verdicts REVIEW_CSV` / `--finalize-faithfulness` | reuses hand verdicts for byte-identical answers (A4 in the protocol) / computes the faithfulness pass rate from the hand-filled review | `run2/qa/llm/` |
| `python -m eval.qa_dev_eval --out DIR` | dev-only intent accuracy on `eval/qa_dev_set.csv` | `eval/results/run2/dev_*` |
| `python -m eval.explanation_eval` | 5 explanation cases x 4 models, both fidelity definitions | `eval/results/run1_baseline/qa/explanation_*` |
| `python -m eval.spot_check_gold` | recomputes 8 gold sets from the raw CSVs (no Neo4j) | `eval/results/spot_check/` |
| `python -m eval.qualitative_sheet --generate` / `--score` | prints / scores the blind fluency and causal-language sheets (hand-filled) | `eval/results/qualitative/` |
| `python -m eval.gold_gap_sheet` / `--score` | hand review of answers to questions the rows cannot answer | `eval/results/run2/qa/llm/gold_gap_claims.csv` |
| `python -m eval.spec_examples_check` | two new phrasings of every spec example question type | `eval/results/spec_examples/` |
| `python -m eval.session_script`, `app_check`, `llm_script`, `prediction_check`, `prediction_explain_check` | software checks (pass/fail) | printed |

**Identical language-model numbers.** Every successful model response is cached by a hash of the model id and the full prompt in
`logs/llm_cache.json`, which is git-ignored. The entries of the evaluation runs are committed in `eval/cache/llm_cache_eval.json`
(no key, no headers, no logs). To reproduce the evaluation exactly, copy that file to `logs/llm_cache.json` before running; cached
answers are then served without any API call. Without it, a rerun makes fresh calls and the hosted models may word answers differently.
Seeds are fixed (SHAP and LIME seed 42, temperature 0.0, case selection is deterministic). Cached calls are excluded from the latency and
token statistics, which is why the latency and token columns of the report come from the first run, where every call was fresh.

## Limitations (summary; full list in [docs/limitations.md](docs/limitations.md) and the report)

- Small test sets (40 QA items, 87 intent questions, 5 explanation cases): one QA item is 2.5 points; small differences are not evidence.
- The intent rules were tuned on dev sets that were read while writing them; the unbiased check is the frozen 87-row intent set, on which
  the deployed hybrid classifier scores 96.6 %.
- Found after the evaluation and not fixed (see `eval/results/spec_examples/summary.md`): 7 of 36 spec-example questions fail, mostly
  because a one-point rule lead built from generic words ("championship", "most victories", "per race") overrides a confident embedding;
  "Senna" resolves to Bruno Senna without asking; a country name ("Hungary") is not read as a Grand Prix; a non-F1 "who won the Premier
  League in 2019" is read as a race question and answered with a question back instead of a refusal.
- The causal-language and faithfulness checks are keyword detectors plus human review; they cannot prove a text is never causal.
- The explanation fidelity cases are 5 typical cases; the six development cases were used to tune the prompt.
- AppTest checks that page elements exist; it cannot judge layout. The page was looked at in a browser by hand only where the checklist says so.
- Hosted models can change behind the same id; the committed cache is what makes reruns identical.
