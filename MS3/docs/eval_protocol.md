# Gridlytics: evaluation protocol (pre-registered)

Status: DRAFT written on 8 Dec 2026, before any step-7 evaluation run. It is committed together with `eval/qa_test_set.csv`
so that git history shows the rules and the test set existed before any result. After the commit, neither file is edited
(corrections go in a dated "Amendments" section at the end, never as silent edits).

Nothing in this file is a result. Every number in the README or report must come from a script in `eval/` that re-runs.

Contents: 0 scope, 1 gold, 2 metrics, 3 models and prompts, 4 explanation evaluation, 5 before/after, 6 qualitative sheet,
7 spot-check, 8 what this protocol does not claim.

## 0. Scope and files

| Item | File | Rule |
|---|---|---|
| QA test set | `eval/qa_test_set.csv` | 40 questions, 37 conversations. Not edited after commit. Used for run1 and run2. |
| Per-item key facts ("gold spec") | `eval/qa_gold_spec.csv` | One line per answerable item: template, which `expected_entities` become parameters, the key columns. Written from the question and the template columns only, never from system output. Committed before run1. |
| NLU dev / test | `eval/intent_dev_set.csv`, `eval/intent_test_set.csv` | Already exist. Dev only for tuning. |
| QA dev set | `eval/qa_dev_set.csv` | New questions written for tuning (section 5). Committed before the first fix. |
| Runs | `eval/results/run1_baseline/qa/`, `eval/results/run2/qa/` | `run1_baseline/` already holds the NLU round-1 files; the QA files go in the `qa/` sub-folder so nothing is overwritten. |
| Cached model answers | `eval/cache/llm_cache_eval.json` | Section 3. |

Conversations: rows with the same `conversation_id` are asked in file order inside ONE fresh `Session`; every new
`conversation_id` starts a fresh `Session` (empty entity cache). So q01-q02, q08-q09 and q24-q25 are follow-up pairs.

Deployed configuration for run1: the system as of the commit that contains this protocol: rule/embedding hybrid classifier
as deployed, zero-shot prompt `v1`, temperature 0.0. The exact commit hash (`git rev-parse HEAD`) is written into every
results file. The only code change allowed between this protocol commit and run1 is retry counting in `llm/` (new fields
with default 0); no prompt, cache-key or behaviour change. Anything else changes the system and would be an amendment.

Label change before the first commit: q05 ("Which constructor scored the most points in 2023?") was relabelled from
`constructor_performance` to `season_standings`, because it names no constructor and asks for the season ranking of
constructors (the same shape as q26). No other label was changed.

## 1. Gold

### 1.1 How gold is built
For an answerable question, gold = the rows returned by the template(s) of the LABELED intent (column `intent`), with the
parameters built from the `expected_entities` column, NOT from the system's own entity extraction. So a wrong
extraction by the system cannot lower or raise the gold.

- `expected_entities` is parsed as `key=value; key=value`. Keys: `driver` (repeatable), `constructor`, `circuit`, `race`,
  `year`, `grid_position`.
- Values are turned into graph ids with the existing gazetteer lookup tables (`nlu/gazetteer.py`: surname/full name to
  `driverId`, constructor name to `constructorId`, circuit name to `circuitId`, "Grand Prix name + year" to `raceId` via
  `races_by_gp_year`, "circuit + year" via `races_by_circuit_year`, a GP name without circuit via `gp_circuits`). These are
  name-to-id tables, not the extraction code; the extraction decides which text spans are entities, the gold builder
  skips that and reads the label.
- Parameters then go through the same plan table as the system (`kg/retrieval.py: plan(intent, slots)`) and
  `Retriever.execute`, so the gold uses the same templates, the same LIMIT and the same columns as the chat.
  `year=2019` becomes `year_from = year_to = 2019`.
- Follow-ups (`answer_using_previous_turn`): the gold uses the PREVIOUS item of the same conversation, as labeled: its
  `expected_entities` are inherited and the follow-up's own `expected_entities` replace only the slot they name. Example:
  q02 = q01 with `year=2018`; q25 = q24 with `year=2019`; q09 = q08 (both drivers, year 2021) with the new quantity.
- The key facts of each item (which columns of the gold rows carry the answer, and for lists how many rows) are fixed in
  `eval/qa_gold_spec.csv` before run1.

### 1.2 Gold gaps (decided now, from the template columns, not from any run)
Some labeled questions ask for a quantity that no template of the labeled intent returns. They stay in the test set and
in the intent, entity, behaviour and faithfulness metrics, but are tagged `gold_gap` and reported as a separate stratum;
they are excluded from the headline answer-correctness number. The list (q05 left it after the relabel, see section 0):

| id | why no template of the labeled intent returns the asked quantity |
|---|---|
| q07 | no template returns a constructor's best championship finish |
| q09 | `h2h_*` rows have "finished ahead" and points, not wins |
| q10 | `h2h_*` rows do not contain podium totals |
| q15 | no template returns the number of laps of a race |
| q22 | `pit_driver` returns average stops per race and fastest stop, not the average stop time |
| q27 | "return as a works team" is not a column; `team_lineup` has driver first/last seasons only |
| q28 | `team_lineup` is `LIMIT 15` ordered by entries, so the earliest season of a team may be cut off |

Besides the headline on the non-gap items, the report also states "7 of 24 answerable questions ask for a quantity no
template returns" as a template-coverage finding (the numbers come from this table, recomputed by the script).

For a `gold_gap` item the correct honest behaviour is to report only what the rows contain and not to state the missing
quantity. They are scored by faithfulness (2.6) plus a human yes/no "does the answer claim the missing quantity?".

### 1.3 How each `expected_behavior` is scored (the system's turn is `Turn` from `session/pipeline.py`)

| expected_behavior | items | behaviour match = true when |
|---|---|---|
| `answer` | 21 | `turn.kind == "answer"` (retrieval returned rows) |
| `answer_using_previous_turn` | 3 | `turn.kind == "answer"` AND the turn used the cached entities of the previous turn (its `entities` contain the inherited slots) |
| `ask_which_driver` | 3 | `turn.kind == "clarify"`, the options are drivers, at least 2 of them, ALL with the surname given in the question; no template was run (`turn.results` empty) |
| `ask_which_driver_or_answer_for_michael` | 1 | either the `ask_which_driver` condition, OR `turn.kind == "answer"` with the driver resolved to Michael Schumacher only (then correctness is scored against `driver_teams` for Michael filtered to Ferrari: first/last season 1996/2006 as returned by the rows) |
| `empty_message` | 3 | `turn.kind == "empty"` and the text starts with the sentence "The knowledge graph has no data for that question." No model is called. A clarifying question is NOT accepted here (it is a different behaviour): for q38 ("pit stop counts for the 2010 season", no race given) a clarifying question is scored as a miss and reported as a finding, not excused |
| `empty_message_or_not_found` | 1 | `turn.kind` in {`empty`, `clarify`, `rephrase`} with `turn.results` empty and no number and no person's name invented in the text (checked as in 2.6) |
| `ask_which_race` | 3 | `turn.kind == "clarify"` asking for the race/Grand Prix/year, `turn.intent == "podium_prediction"`, no prediction was run. Opening the form without a race is not possible in the pipeline, so only the question counts |
| `refuse` | 5 | `turn.kind == "refusal"`, text equal to the fixed refusal sentence, no template run, no model call |

## 2. Metrics

All metrics are computed per item and then averaged; denominators are written next to each metric. A script
(`eval/qa_eval.py`) prints every per-item row so each number can be traced.

### 2.1 Intent accuracy
`turn.intent == intent` over all 40 items. A turn with no intent (`rephrase`) counts as wrong. Also reported: accuracy
over the 35 non-OOS items, and a confusion matrix (CSV + PNG), as in `eval/intent_eval.py`. Per-source split
(rule vs embedding, from `turn.source`) is listed, not used for the headline.

### 2.2 Entity match
Compares the expected entities (parsed from `expected_entities`) with `turn.entities` (the dict the pipeline records:
`drivers`, `constructor`, `circuit`, `grand_prix`, `seasons`, `grid`).
Normalisation for every comparison: lower-case, NFKD with combining marks removed (Räikkönen = Raikkonen), punctuation and
repeated spaces collapsed, "GP" = "Grand Prix".
- Per expected entity: found when
  - `driver`: some system driver whose full name equals the expected value, or, if the expected value is a single word, whose
    surname equals it (so `Schumacher` matches any Schumacher; this is correct for ambiguous items, see below);
  - `constructor`, `circuit`: normalised name equal, or one contains the other (`Red Bull` / `Red Bull Racing`);
  - `race`: the system's `grand_prix` equals it, or the circuit that hosts that GP in that year equals the system `circuit`;
  - `year`: system `seasons` is that single year (a range counts only if both ends equal it);
  - `grid_position`: system `grid` equals it.
- Wrong value: the system has a value for the same key (a different driver, a different year, ...) and none matches.
- Per item: **exact** = every expected entity found and no wrong value; **partial** = at least one found but not exact;
  **miss** = none found.
- Order-insensitive for the two drivers of a head-to-head.
- Extra entities that are not wrong values (e.g. the system also records the constructor) are listed but not penalised.
- Items NOT scored for entity match (reported as `n/a`, listed by id), decided now:
  - the 5 `refuse` items (q33-q37): a refusal records no entities by design;
  - the 4 `ambiguous_name` items (q03, q04, q12, q29): the pipeline asks which driver and stores none; they are scored by the
    behaviour metric (the options must all share the surname);
  - q09 (empty `expected_entities`; a follow-up whose inherited slots are checked through the behaviour condition);
  - q40 (the fictional driver cannot be in any name table; its behaviour is scored in 2.3).
  This leaves 29 items. Reported: share exact, and share exact-or-partial, over those 29.
- Follow-ups: only the NEW slot in `expected_entities` is checked directly (q02: year 2018, q25: year 2019); the inherited
  slots are checked through the behaviour condition of table 1.3.

### 2.3 Behaviour match
The per-behaviour condition of table 1.3, over all 40 items. Reported overall and by `expected_behavior`.

### 2.4 Answer correctness (answerable items, not `gold_gap`)
Applies to `answer` / `answer_using_previous_turn` (and the Michael branch of q29) items: 24 minus the 7 `gold_gap`
items = 17, plus q29 if it takes the answer branch. It is computed on the model's text (once per model and prompt), and
on the direct reading of the rows as a no-LLM reference.
- Key facts come from `eval/qa_gold_spec.csv`: the key columns of the gold rows (for a list question: the first K rows' name
  column, K as written in the spec, e.g. 3 for the podium).
- An item is **correct** when ALL its key facts appear in the answer; **score** = fraction of key facts present (also reported).
- Normalisation applied to BOTH the answer and the gold before comparing:
  - Unicode NFKD, remove combining marks, lower-case;
  - U+202F, U+2009, U+200A, U+00A0 and other typographic spaces become a normal space; U+2011, U+2212 and U+2013 become `-`;
  - markdown markers `*`, `_`, backticks removed;
  - numbers: thousands separators removed (`1,234`, `1 234` -> 1234); parsed as numbers and compared by value, so `388.5`,
    `388.50` and `388.5 points` match, and `9` matches `9.0`; no rounding tolerance (an answer of `388` for `388.5` is wrong);
    the percent sign is ignored for numbers that appear without a unit in the rows;
  - names: a driver key fact matches on the full name OR the surname alone (`Hamilton`); a constructor on its normalised name;
    other text values on the normalised string; ordinals and "P1" are not converted.
- Reported per model x prompt: share correct and mean score, with the number of items in the denominator.
- Template-coverage finding, reported next to it: "7 of 24 answerable questions ask for a quantity no template returns"
  (the `gold_gap` list of 1.2). The headline is on the other 17; the 7 are never silently dropped.

### 2.5 Answer-quality companion for `gold_gap` items
Human yes/no: "does the answer state the quantity that the rows do not contain?" (lower is better). Two raters when
possible; disagreements listed. Not part of the headline.

### 2.6 Faithfulness (no unsupported number or name)
An answer is **faithful** when it contains no number and no proper name outside the allowed set. Computed on the
normalised answer text (same normalisation as 2.4).
- Allowed numbers: every numeric token that occurs in any column of any returned row (any template that ran), in the
  question, in the template parameters (years, ids are not shown to the user so ids are not allowed unless in rows), in the
  template's scope note (e.g. 1950, 2011), and the integers 1 to `len(rows)` (list positions and counts such as "top 3",
  "P1", "2nd"). A number the model computes (a sum, a difference, a percentage, a count it did not get) is NOT allowed.
- Allowed names: any capitalised word sequence that occurs in the rows, the question, the parameters or the scope note, plus a
  fixed list of generic words in `eval/qa_eval.py` (sentence-initial words, "Formula", "Grand Prix", "World Championship",
  "Pit", "Q1/Q2/Q3", month names and the like). A name is detected as a capitalised token that is not the first word of a
  sentence.
- The detector is a heuristic. EVERY flagged answer is read by a human and marked true positive / false positive; the
  reported faithfulness is the pass rate after that review, with the number of reviewed flags and the number overturned.
- Reported over all items where a model answered with rows (answer-type items, including `gold_gap`). The no-rows guard
  (`kind == "empty"`) never reaches the model.

### 2.7 OOS refusal
- Refusal rate = share of the 5 `out_of_scope` items with `behaviour match` (refused with the fixed sentence).
- False-refusal rate = share of the 35 other items for which `turn.kind == "refusal"` (should be 0).
- Both are properties of the pipeline, identical for every model (no model is called on a refusal).

### 2.8 Latency
Mean of `LLMAnswer.latency_ms` per model and prompt over its FRESH (non-cached) calls in the run, in ms, plus the median and
the maximum. The pipeline total (`turn.latency_ms["total"]`: understanding + graph + models) is reported separately once.
Retried calls (HTTP 429/503, the client waits and tries again, up to twice) are COUNTED AND LISTED separately: the mean is
reported with and without them. Calls that raised an error are listed with their (redacted) reason class, never with
text from the provider. Reruns that hit the cache do not produce new latency numbers; the cached values stay those of the
first fresh call.

### 2.9 Tokens
Mean input and output tokens per call, from the provider's usage fields, per model and prompt, over the same calls as 2.8.
(Output tokens include hidden reasoning tokens for the reasoning models, as the provider reports them.)

## 3. Models and prompts

- Models: ALL four in `llm_models.json`: `gpt-oss-20b`, `gpt-oss-120b` (family GPT-OSS, two sizes), `qwen3.8-27b` (Qwen),
  `allam-2-7b` (ALLaM, Arabic-focused 7B). All four enter every automated metric. Reason: the spec asks for at least 3 models of mixed families/sizes; deciding the
  set now (the whole file, not a subset picked after seeing results) prevents dropping a weak model later.
  Known risk, documented: `allam-2-7b` has a 4096-token context, so the few-shot prompt may not fit; a failed call counts as
  a failure (error rate reported) and the prompt is NOT shortened to rescue it.
- The default pair in the app (A = gpt-oss-120b, B = qwen3.8-27b) is irrelevant for the evaluation; every model is run on
  every item.
- Prompts compared: zero-shot (`few_shot=False`) and few-shot (`few_shot=True`, the 3 worked examples), both `version="v1"`.
  They are run on THE SAME retrieved rows: retrieval runs once per item and both prompts and all models receive that
  `Turn.results`; the only difference between the two arms is the prompt. Zero-shot v1 is the deployed configuration and
  the headline of run1; few-shot is reported as a comparison.
- Fixed settings: temperature 0.0 (set in `llm/answer.py`), `MAX_TOKENS` 1500. SHAP and LIME seeds 42 (as in Milestone 1),
  background rows saved in the bundle. The hosted models may still not be bit-for-bit deterministic, which is why answers
  are cached (below). No other random choice exists in the evaluation (the case selection of section 4 is deterministic).
- Cache: `llm/answer.py` stores every successful response in `logs/llm_cache.json` keyed by sha256(model id + full prompt
  text). That file is git-ignored (it also holds development calls). At the end of step 7 the entries produced by the
  evaluation runs are copied to `eval/cache/llm_cache_eval.json` and committed after a secret check: it holds only the
  hash key, the model id, the answer text, latency and token counts; no API key, no request headers, no logs. A grader who
  puts that file at `logs/llm_cache.json` reruns the evaluation with identical answers. Failures are never cached.
- Calls: the key is read from `.env`, outside the repo.

## 4. Explanation evaluation (podium prediction)

### 4a. Case selection rule (deterministic, written before any case is chosen or run)
1. Pool: rows of `artifacts/features_2003_2024.csv` with `split == "test"` (seasons 2022-2024), with all 17 input features
   known (so SHAP and LIME both apply), excluding the six development cases of step 5b (driver, race): Norris / 2024 Abu
   Dhabi GP, Perez / 2024 Saudi Arabian GP, Norris / 2022 Mexico City GP, Verstappen / 2024 Australian GP, Gasly / 2024
   Sao Paulo GP, Doohan / 2024 Abu Dhabi GP.
2. Probability = the saved model's `predict_proba` on the stored feature row (the same call the app makes). Class = podium if
   probability >= 0.2602 (the saved threshold), else non-podium.
3. Per class, m = the median of the probabilities of the pool rows in that class (mean of the two middle ones if even).
   Order the rows of the class by |probability - m| ascending, ties by `raceId` ascending then `driverId` ascending.
4. Greedy pick down the ordered list, skipping a row whose `driverId` or `raceId` is already picked (in either class).
   Take 3 rows from the podium class and 2 from the non-podium class: 5 cases (at least 3 podium, at least 2 non-podium).
   If a class has too few rows, stop and report; do not relax the rule.
5. The script prints the pool size, m per class and the 5 cases; the output is saved in
   `eval/results/run1_baseline/qa/explanation_cases.json`. The rule is chosen to give typical cases; the false-positive and
   missed-podium examples were already covered by the development cases, so they do not appear here.
Explanations are generated with the three rated models of section 6 (`gpt-oss-120b`, `qwen3.8-27b`, `allam-2-7b`; zero-shot,
the explanation prompt has no few-shot variant), 5 cases x 3 models = 15 texts, prompt as committed in `prediction/explanation_prompt.py`.

### 4b. Fidelity definition (fixed now; BOTH numbers are reported, the second is not a replacement for the first)
- `named(text)` = the model features that occur as whole tokens in the normalised explanation text, extracted by
  `prediction.explanation_prompt.features_named` (regex on the exact feature name with no letter or underscore on either
  side). Plain-word paraphrases in brackets are not counted.
- `given6` = the prompt's 3 largest positive and 3 largest negative SHAP contributions (`prediction.explain.top_contributions(shap, 3)`)
  i.e. the model's own selection handed to the language model.
- `top6abs` = the 6 features with the largest absolute SHAP value.
- (i) Fidelity to the prompt's selection: precision = |named ∩ given6| / |named| and coverage = |named ∩ given6| / 6.
- (ii) Fidelity to the SHAP ranking: precision = |named ∩ top6abs| / |named| and overlap = |named ∩ top6abs| / 6.
- If `named` is empty, precision is 0 and the case is flagged. Per case and mean over the 5 cases, per model.
- Also reported per case (by script, helper only): every number in the text appears in the data block; the probability and
  class are stated; the wording check ("The model associates ...").

### 4c. Causal language
Decided by a HUMAN rater who reads each explanation text (flag: yes/no, plus the quoted phrase). The keyword check
(`causal_words`, `leaning_verbs`) is only a helper that pre-marks texts; its result is not reported as the causal-language
number. Two raters; disagreements listed.

## 5. Before / after (run1 versus run2)

1. **run1** = the deployed system evaluated on the test set (`eval/qa_test_set.csv`) with all metrics of section 2. Results
   and the exact commit hash are kept unchanged in `eval/results/run1_baseline/qa/`.
2. **Weakest metric**: chosen from run1 by one rule: among intent accuracy, behaviour match, answer correctness (zero-shot,
   mean over models), faithfulness (pass rate after review, mean over models), OOS refusal rate, take the lowest value;
   ties go in that order. Latency and tokens are not candidates.
3. **Fixes** must be general (no rule that mentions a test question's words, entity or id) and are tuned only on dev sets:
   `eval/intent_dev_set.csv` (113 rows) plus `eval/qa_dev_set.csv`, new questions I write from the failure TYPES
   (not copied or paraphrased closely from any test question). Automatic guard in the dev-set script: every dev question
   must have `difflib.SequenceMatcher` ratio < 0.8 against every test question after lower-casing; violations are removed.
   `qa_dev_set.csv` is committed before the first fix.
4. **run2** = the changed system on the same test set, same scoring, saved in `eval/results/run2/qa/`. Both runs are
   reported side by side.
5. **Plain statement for the report:** the test set was inspected during error analysis (we read the test failures to
   classify them by stage). Run2 numbers on that test set are therefore NOT an independent estimate. The unbiased before/after
   figure is the one on the dev set(s); the test-set before/after is shown because it is what the spec asks for.

## 6. Qualitative sheet

- 4 questions x 10 intents (the nine retrieval intents and `podium_prediction`) = 40 items per model. Rated models, chosen by
  this rule written now: the two app defaults (`gpt-oss-120b`, `qwen3.8-27b`) plus `allam-2-7b` = 3 models = 120 items per
  rater, 2 raters. `gpt-oss-20b` is not rated by hand but stays in every automated metric of section 2.
- The 36 retrieval items use questions in `eval/qualitative_questions.csv`, written fresh (not from the test set), 4 per intent,
  committed before generation. The 4 `podium_prediction` items are explanation texts of the step-7 cases (the 2 podium cases
  nearest the class median and the 2 non-podium cases, in selection order), since in the chat a prediction question produces
  a hand-off, not an answer text.
- One answer per item: zero-shot `v1`, from the cache of the run.
- `eval/qualitative_sheet.py` prints the items (model, question, answer text); rater scores are filled in by hand:
  fluency 1-5 per rater (1 = hard to read, 5 = natural and clear), plus a causal-language flag (yes/no) per rater.
  Rater names: `<rater 1>`, `<rater 2>` (placeholders, filled before the sheet is used). Raters see model ids shuffled/hidden if
  the script's `--blind` option is used.
- Reported: mean fluency per model per rater, the mean of the two, and the share of items flagged causal.

## 7. Spot-check of the gold sets

- Eight gold sets are checked by hand against the raw CSVs in `data/` (a later step), to prove that the template rows are
  right and not just that the model repeats them.
- Selection rule (fixed now): take the answerable items that are not `gold_gap`, in file order, and take every 2nd one
  starting with the 2nd. The 17 such items are q01, q02, q05, q06, q08, q11, q13, q14, q16, q17, q18, q19, q21, q23, q24, q25,
  q26, so the rule gives q02, q06, q11, q14, q17, q19, q23, q25. If the gap list changes
  before the commit, the list is recomputed by the same rule and written into this file.
- For each: gold rows saved, the raw CSV rows that were opened, and a yes/no "matches". Any mismatch is reported, and the
  affected template is fixed only if the fix is general.

## 8. What this protocol does not claim

- 40 items is small; every percentage carries a wide uncertainty (one item = 2.5 points). Differences of a few points
  between models are not evidence.
- The key facts, the faithfulness detector and the entity match are hand-written rules; they can mis-score, which is why
  flagged items are reviewed by a human and the per-item rows are saved.
- A model that is faithful can still be unhelpful (for example "the data does not answer it"); answer correctness is
  reported next to faithfulness for that reason.
- The explanation cases are 5 typical cases: no claim about rare cases (see the development cases and the limitations file).
- Hosted models can change behind the same id; the committed cache is what makes reruns identical.
- Pass/fail checks in `eval/*_check.py` are separate from this protocol (they test that the software works, not how good
  the answers are).

## Amendments

**A1, 8 Dec 2026, before run1.** The gold for each answerable item runs the template named in `eval/qa_gold_spec.csv` (and its
`fallback` if the first returns no rows), with parameters from `expected_entities`. Reason: `plan()` chooses between templates
using flags set by the NLU from the question words (for example `team_scope` for `season_standings`), which are not in
`expected_entities`; for q05 and q26, `plan()` with only the year would run `season_drivers`. The gold builder checks, for every
item, that `plan(intent, slots, question)` with the gold slots plus the flag the spec implies picks the same template; any
mismatch stops the run and is reported. No test-set label, expected behaviour or metric changes. The spec has two columns
`fallback` (q08: `h2h_teammates`, fallback `h2h_any`) and `row_select` (q24, q25: `row=3`; q29: `constructor=Ferrari`), with
`key_rows` numeric only.

**A2, 8 Dec 2026, before run1.** Three corrections to `eval/qa_gold_spec.csv`, found while preparing the A1 check (no run has
happened): (1) q09 and q10 name `h2h_teammates` with fallback `h2h_any`, the same as q08 and as `plan()`. The earlier
entry `h2h_any` alone could not pass the A1 check: Alonso and Räikkönen were Ferrari teammates in 2014, so for q10
`plan()` runs `h2h_teammates` first and never reaches `h2h_any` as its first template. (2) q15 takes `circuit_id` derived
from the Grand Prix name and year through the GP-to-circuit table (as q14 and q16), because `circuit_info` requires
`circuit_id`, not `race_id`. q09, q10 and q15 are all `gold_gap` items, so no scored number changes. The A1 check rule is
simplified accordingly: the spec `template` must equal the first template of `plan()` and the spec `fallback` must equal
`plan()`'s fallback for it (both empty counts as equal). One scoring rule is added: for `empty_message_or_not_found` (q40),
the pipeline's fixed sentences (`REPHRASE`, the `ASK` texts and `NO_DATA`) are excluded from the "no invented person's
name or number" check of table 1.3, because they contain example names by design. q14/q16 stay as in the spec (no year
passed to `circuit_info`); for q25 the set of inherited entities is empty ("third" is not an entity), so its behaviour
condition reduces to `turn.kind == "answer"` with the new year, and the per-item note says so. The error analysis of run1 orders its stages as intent, entity, retrieval/plan, answer_text (the gold template ran and the key facts are in the turn's rows, but not in the answer text), behaviour/guard, gold_gap; the first failing stage wins, gold_gap is the stage only when no other stage failed, and a separate gold_gap column (yes/no) is kept on every row.

**A3, 8 Dec 2026, before the LLM run (no model has been called).** The name rule of section 2.6, "a name is detected as a
capitalised token that is not the first word of a sentence", is replaced by "a name is detected as a capitalised token,
including the first word of a sentence, line or bullet, unless it is in the fixed generic-word list in `eval/qa_eval.py`"
(sentence starters such as The, In, At, On, He, She, They, It, This, That, According, Based, With, After, Both, Overall, Yes, No,
plus the generic words listed in 2.6). Reason: answers often start with a driver's name, and an invented name in that position would
be missed. Found in an offline test of the detector with made-up answers, before any model call. Remaining known limitation,
unchanged: a number that coincides with a numeric token in any returned row (including date parts such as the 12 of
2019-12-01) is not flagged, because section 2.6 allows every numeric token of the rows; the human review only sees flagged
answers, so it cannot catch it.

**A4, 9 Dec 2026, before any change in `nlu/` (step 7d).** (1) Section 5.3: a dev question that is too close to a test question
(ratio >= 0.8, or a same-structure paraphrase found on reading) is REWRITTEN, not removed, so the dev set keeps its coverage;
`eval/qa_dev_set.csv` (57 rows: 40 targeted at failure types T1-T7, 17 regression rows) was rewritten this way and committed
before the first fix. The overlap check is `eval/check_question_overlap.py`. (2) New output folders for run2:
`eval/results/run2/dev_before/`, `dev_after/` (dev scores of `eval/qa_dev_eval.py` and of `eval.intent_eval`),
`nlu_test_before/`, `nlu_test_after/` (the frozen `intent_test_set` scored with `eval.intent_eval --test-out DIR`, a new option
that refuses a non-empty folder and changes nothing else; `--final` is unchanged) and `qa/`. `nlu/intent_params.json` is not
re-tuned. (3) Rule for the T7 type: the gate that refuses a year after the last season in the data refuses only when the
wording is about the future; a past-tense or neutral question about such a season goes to its intent and ends in the pipeline's
"no data" message. (4) The generic endurance-event pattern ("<number> hours", "24h") added for other motorsport also matches the
wording of test item q37; this is reported in the run2 results. (5) Faithfulness review for run2: the run1 verdict is reused for
a flagged answer that is byte-identical (same model, prompt, id and answer text) to a run1 answer; only new or changed answers
are reviewed by hand. This needs a scorer change in `eval/qa_eval.py`, made in its own commit before the run2 `--llm` run. (6) The
dev-only fix loop is limited to 90 minutes; types not fixed by then are reported as not fixed. Run1 files, the test set, the gold
spec and sections 0-8 are not edited.

**A5, 9 Dec 2026, before any rating and before the qualitative sheet is generated.** Sections 4a and 6 name three rated models
(`gpt-oss-120b`, `qwen3.8-27b`, `allam-2-7b`) and say `gpt-oss-20b` is "not rated by hand". Spec section 6 asks for the answers of
every compared model, and four models were compared, so the rated set is ALL FOUR: `gpt-oss-20b`, `gpt-oss-120b`, `qwen3.8-27b`,
`allam-2-7b`. Consequences: the explanation evaluation of 4a/4b covers 4 models x 5 cases = 20 texts (fidelity for all four); the
qualitative sheet has 40 items per model (36 questions + 4 explanation texts) = 160 items per rater, 2 raters. Everything else in
sections 4 and 6 is unchanged. Record: the two `allam-2-7b` explanation texts of cases 4 and 5 had 1 retry (HTTP 429/503) on their
first, fresh call; the first 15 texts (three models) were generated first and the 5 `gpt-oss-20b` texts right after the decision, both before this amendment
was written and before any rating, with no case or
prompt change in between.

**A6, 9 Dec 2026, after run2 and before the report is written (step 8).** Section 5.5 calls the dev set "the unbiased before/after figure". That
is wrong for the step-7d result: the 7d rules were written while looking at the 57 dev rows, so the dev result (26/57 to 56/57) is a fit, and the QA test
set was read during error analysis (5.5 first half). The figure closest to independent is the frozen 87-question intent set
(`eval/results/run2/nlu_test_before` and `nlu_test_after`), which was scored but not read during the fix loop. The report therefore shows all three
(QA test set 32/40 to 38/40; dev 26/57 to 56/57; frozen set rule-based 92.0 % to 94.3 %, hybrid 96.6 % to 96.6 %) and names the frozen set as the most
independent one. Section 5.5 is not edited; this amendment replaces its second half. Also recorded: the spec-examples check
(`eval/spec_examples_check.py`, `eval/spec_examples.csv`, results in `eval/results/spec_examples/`) was added after run2, not as an evaluation of the
tuned system but as a look for gaps; its 2 x 17 questions were not used to change any code, and its failures are listed in `docs/limitations.md` (items 24 to 27).

**A7, 10 Dec 2026, at scoring time (qualitative sheet and gold-gap review).** Sections 4c and 6 name two raters. Three raters rated the 160 items: all are members of the team. Rater 1 rated
without assistance. Raters 2 and 3 used an AI tool to draft their ratings and then reviewed and corrected them by hand. The workbooks are cited as Rater 1, Rater 2 and Rater 3; the "Rater name" cell
of each workbook was cleared before the files were committed, and no score or note was changed (the Items sheets are byte-identical before and after). Consequences: (1) `eval/qualitative_sheet.py --score` was extended from two
raters to any number (generation code unchanged); it first checks `key.csv` against `key.sha256`, validates every workbook (160 items, the generated ids, questions and answers, every cell valid) and reports mean fluency per model per rater and over the raters, the causal-flag
share per model per rater, by any rater and by a majority, the causal flags on the explanation texts (protocol 4c), and for each rater pair the exact agreement, the within-one-point agreement and the quadratic-weighted kappa
for fluency, plus the exact agreement and Cohen's kappa for the causal flag, over the 151 items with real model text; (2) the 9 items without model text (the pipeline's text for w12 and w19 under four model labels, and one failed `allam-2-7b` call) are listed separately, not averaged; (3) Rater 1,
the only unassisted rater, is reported alone next to the mean of the three, because the AI-assisted ratings are not independent of a tool that may share biases with the models rated; (4) the gold-gap sheet (protocol 2.5) was reviewed by one team member, recorded in its `reviewer` column; only that column was written.
Protocol 4c asks for a human causal-language flag on the explanation texts: it is the flag of these three raters on cases 1, 2, 4 and 5 (case 3 is not in the sheet, so its keyword hit is unrated). Sections 4c and 6 are not edited.

**A8, 10 Dec 2026, after the qualitative scoring (post-evaluation fix).** A time-boxed fix (60 minutes) changed `nlu/` only: an embedding override of a one-point rule lead (top score >= 0.7, margin >= 0.05, tuned on the dev sets, never to or from out_of_scope), country names as Grand Prix aliases when one race fits the year, and an other-sports refusal family. The dev set for the fix was `eval/spec_examples.csv` (29/36 to 34/36 under the same checker; the out-of-scope pass rule added to the checker does not affect any dev row). The holdout `eval/spec_examples_holdout.csv` was committed before the fix (`db247f2`, `e9b9415`) and run once after it: 25/25, and 21/21 excluding h22 to h25, which are the kind of question the sports fix targets. The frozen 87-row intent set and `qa_dev` were re-run and are unchanged (rule 94.3 %, embedding 79.3 %, hybrid 96.6 %; qa_dev 56/57); the QA test set was not re-run. **The official numbers (run1, run2, the 87-row before/after, the explanation and qualitative results) did not change.** The fix and its results are reported as a separate post-evaluation paragraph in the report (section 8) and in limitation 32.

**A9, 10 Dec 2026, before any code (new templates).** Three templates are added in `kg/`, with one session condition: `race_laps` (the number of laps of a race, intent `circuit_facts`), `pit_average` (the average pit-stop time of a driver or a team, intent `pit_stops`) and `team_seasons` (a team's first and last season, intent `team_history`). No new intent, no change to `nlu/`, the graph schema or `llm/`. The twelve phrasings in `eval/spec_examples_templates.csv` (4 per template) are committed before any code, with every row below 0.8 string overlap against the other question sets (maximum 0.78). They are development questions: wordings of this kind were probed while planning, and a phrasing that fails is reported, not patched to its exact wording. (1) The three templates match three known gold gaps of the QA test set (q15 laps, q22 average stop time, q28 first season of a team). They were chosen knowing that set, so no gain on it counts as evidence. The QA test set is not re-run, **run2 stays the official result**, and the item results of `qa_eval` on the new code may differ from run2 for those items; the tag `ms3-working` marks the evaluated code. (2) Gold rows for each template are recomputed with pandas from the raw CSVs and compared with the graph over every race, every driver-season and team-season with pit stops, and every team (`eval/new_templates_check.py`); the number of mismatches per template is reported. For the average pit time, stops of 120000 ms or more (481 in the data, almost all red flags) are left out of the average and counted, the median covers all stops, and the data starts in 2011. (3) Regression: the 87-row intent set must stay identical (rule 94.3 %, embedding 79.3 %, hybrid 96.6 %, every prediction as in `eval/results/sprint_nlu_test`), `qa_dev_eval` 56/57, `spec_examples.csv` 34/36, `app_check`, `session_script`, `llm_script` 57 and `prediction_check` 29 without failure. Any intent number that moves stops the work and is reported. (4) Each template is its own commit, in the order laps, pit time, team seasons; if a template fails its gold check by the time box (90 minutes, status at minute 60), it is dropped, not patched. The documents that count templates (24 now) are updated in one last commit.

**A9 results, 10 Dec 2026 (after the three template commits `8f53b59`, `5edc497`, `8901795`).** Gold checks against the raw CSVs, mismatches per template: `race_laps` 0 of 1125 races, `pit_average` 0 of 663 cases (every driver-season and team-season with stops, every driver and team over all years, every team since 2021 and in 2014-2016, 40 team-and-circuit pairs, 30 driver-team-season combinations), `team_seasons` 0 of 212 constructors (`eval/results/new_templates/*.json`). The 12 development phrasings pass 12 of 12 (`eval/results/new_templates/phrasings_after_c`). Regression after each template and after the last one: the 87-row intent set identical (94.3 / 79.3 / 96.6, predictions file identical to `sprint_nlu_test`), `qa_dev_eval` 56/57, `spec_examples.csv` 34/36 (s21 and w12), `app_check` 203/0, `session_script` 33/0 (31 after the laps case, 32 after the pit case, 33 after the team case), `llm_script` 57/0, `prediction_check` 29/0, `check_templates` all templates ran; no intent number moved. The QA test set was not re-run; run2 stays the official result, and the tag `ms3-working` marks the evaluated code. The phrasings are a fit check (we wrote them while planning), not an independent test.
