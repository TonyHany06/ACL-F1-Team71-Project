# Limitations (running list; copied into the README in step 8)

Prediction explanation (step 5b)
1. The six explanation cases (Norris Abu Dhabi 2024, Pérez Saudi Arabia 2024, Norris Mexico City 2022, Verstappen Australia 2024,
   Gasly São Paulo 2024, Doohan Abu Dhabi 2024) were used while the explanation prompt was being tuned. They are
   **development cases only**: a pass on them is not evidence of how the prompt behaves on new rows.
2. The explanation-fidelity definition is fixed before the Step 7 test cases are run: "features the text names are among
   the strongest local contributions" currently means the prompt's 3 strongest up + 3 strongest down (SHAP). The stricter
   measure, the 6 largest by absolute SHAP, is lower on the development cases (often 3 of 6). The Step 7 report will show both numbers.
3. LIME is not produced for rows with an unknown history value (first race etc.): LIME turns a missing value into its highest
   bin and would invent a statement; those rows show SHAP only plus a plain message.
4. The causal-language check is a keyword list; it cannot prove the wording is never causal. A human reading is still needed.
5. For an unknown feature, its SHAP contribution reflects the imputed training median plus the missing-value flag, not a record.

Prediction inputs (step 5a)
6. Valid ranges are the 2003-2024 minimum/maximum; a valid but unusual future value (e.g. 26 cars) is refused.
7. Only a small set of consistency rules is checked (grid and qualifying position at most the field size, no-grid-slot rule,
   driver form unknown only at a first race).

LLM layer (step 4)
8. Only the four Groq models that exist on 7 Dec 2026 are used (no Llama chat model left; see `docs/llm_models_note.md`).
9. The LLM response cache `logs/llm_cache.json` is git-ignored (it also holds development calls). The entries of the evaluation runs are committed in
   `eval/cache/llm_cache_eval.json`; a grader who copies that file to `logs/llm_cache.json` gets identical answers for the evaluation prompts. Any other
   question, or a rerun without the file, makes new calls and the hosted models may word answers differently.

Chat interface (step 6a)
10. FIXED in step 7d (type T2): "How many races did Hamilton win at Silverstone?" used to abstain (rule tie, embedding below the
    threshold). It now goes to driver_performance by the rules, like the "wins" and "Singapore" wordings. Remaining NLU limitations
    after step 7d (run2 intent 38/40 on the QA test set, 95%):
    - T1, polite requests ("Can you list the top three qualifiers ...?") can be read as a prediction question: the modal-plus-"top
      three" pattern ties with qualifying and the embedding then decides. Seen on a test item (q19), not reproduced on any dev row,
      and not fixed.
    - A question about a driver who is not in the data (q40, a fictional name) finds no entity, so the "one driver" rules cannot
      apply and it is read as a season question.
    - A name that is both a team and several drivers' surname (for example "Brabham") is reported as an ambiguous driver; the chat
      asks which one, so "When did Brabham leave Formula 1?" is not answered directly (dev row v23).
    - The step 7d rules were written while looking at the dev rows (qa_dev_set), so the dev result (56/57) is a fit to them. The
      QA test set was inspected during error analysis, so its before/after is not an independent estimate either.
    - The generic "<number> hours" / "24h" out-of-scope pattern also refuses any F1 question that contains such a phrase.
11. AppTest checks that elements and texts exist; it cannot judge layout, colours, fonts or whether the subgraph drawing is readable.
    The Titillium Web font is loaded from Google Fonts and needs internet (falls back to a sans-serif font offline).
12. "Understanding + other" time in the trace is derived (total minus query minus models), not measured separately.

Prediction view (step 6b)
13. The design's grey default values are replaced by a caption under each field ("from data", "from your question", "default (training
    median)", "edited"). The caption compares the last submitted values with the loaded ones, so it updates when Predict is pressed,
    not while typing (Streamlit forms send values only on submit).
14. AppTest cannot clear a number box (set_value(None) is ignored), so the "<field> needs a value" refusal is tested in
    eval/prediction_check.py but not through the page. The charts (SHAP / LIME) are counted, not looked at.
15. The data split line (train / validation / test) comes from the MS1 feature table. For a race in the training years, the probability is
    not an independent test of the model, and the page says so.
16. In manual mode the three pre-race facts are marked "not available (manual input)" and the explanation is written from the numbers
    only. If a driver/race pair is not in the 2003-2024 table, the form holds training medians and a blue flag says so.
17. The actual finish is shown only after Predict (never in the header or form).

Styling and fixes (step 6c)
18. AppTest cannot judge looks. Still to be looked at in a browser: the sticky result column on the Prediction view (CSS position: sticky;
    needs a browser that supports :has()), the width and readability of the subgraph drawing, the Titillium Web font (needs internet),
    the kerb stripe / stat bar, the spacing under the answers and the red/grey bars of the SHAP chart.
19. The persona was renamed Pit Wall -> Gridlytics in llm/prompts.py and prediction/explanation_prompt.py. This changed every prompt text,
    so all cached model answers were regenerated. After the rename, the check "contributions are worded as associations" failed for one
    development case (the model wrote "strongest contributions to this higher probability"). Two approved prompt edits in
    prediction/explanation_prompt.py followed: (a) a rule to use "the model associates <feature> with a higher/lower probability" and not
    contributes/drives/causes/leads to (this alone still failed, on another case); (b) in the numbered rule, "contributions" became
    "features" plus "do not use the word contribution(s) for features; start each statement with 'The model associates'". After (b) all
    six development cases pass. The wording is a model behaviour, not a guarantee: another model or a prompt edit can word it differently,
    and the check (and a human reader in step 7) is what catches it. The check was never loosened.
20. The drawing caption: N = distinct nodes of one label in the drawing (DRAW_RULES in app.py, per template), M = rows of the table (or the
    wins / shared_races column for driver_wins and h2h_teammates). circuit_winners has no total, so its caption gives N only. The
    drawing's own query (kg/templates.py, frozen) decides which rows are drawn; "first N" is claimed only where the drawing is the
    top of the table (race_result, quali_race, pit_race).
21. The prediction boxes show 4 decimals. If a box still holds the 4-decimal text of the loaded value, the exact loaded value is sent
    (so the display cannot change the model input). Consequence: a user who types exactly that rounded text gets the exact loaded value.
22. The "unknown (no history yet)" tick box replaces the empty number box. The number box stays visible (training median) and is ignored
    while the box is ticked. The labels restate the spec help text (they are short names, not new definitions).
23. Model answers are shown as markdown. Narrow no-break spaces (U+202F) and non-breaking hyphens (U+2011) are replaced by ordinary
    ones for display only; the stored and cached text is unchanged.

Found after the evaluation was frozen (step 8 spec-examples check, `eval/results/spec_examples/`; reported, not fixed)
24. 7 of 36 spec-example questions fail (29 of 34 new phrasings pass; w12 and w19 fail). Four (s07, s15, s28, w19) share one mechanism: the hybrid trusts a
    one-point rule lead built from generic words ("championship", "most victories", "constructors' table", "per race") over a confident embedding.
    s21 is a three-way rule tie plus an embedding gap below the margin: the pipeline abstains and then reads "his" as a pronoun and asks "Which driver do you mean?".
25. "Senna" with no year resolves to Bruno Senna (the only Senna active since 2010) and the pair Senna-Prost at McLaren returns "no data" (w12). The specification
    asks to ask when a name fits several drivers; the other driver's era (Prost, 1980s) is not used to disambiguate.
26. A country name used as a race name is read as a Grand Prix only when exactly one race of that country fits a single given year (fix of 10 Dec; "Italy 2020" and "USA 2022" still ask which race, "Hungary 2021" is resolved). "starts second" is not read as grid position 2 (q30).
    Post-evaluation fix (10 Dec, items 24, 26, 27): after it, 34 of 36 dev spec examples pass; s21 (clarifies instead of answering) and w12 (Senna becomes Bruno Senna) remain open (items 24 and 25).
27. Fixed on 10 Dec by an other-sports refusal pattern (before it, "Who won the Premier League in 2019?" was read as a race question and answered with "Which Grand Prix or circuit do you mean?"). Measured only on the spec examples (holdout h22 to h25) and two manual checks ("Who won the Premier League in 2021?" and "Who won La Liga in 2020?", both refused by the out-of-scope gate). The pattern is a keyword list, so sports or leagues it does not name can still get through.
28. Run1 vs run2 faithfulness percentages are not directly comparable: run2 has 24 answers per cell (21 in run1) because the step-7d intent fixes let three more questions reach a model.
    Latency and token figures in the report come from run1 (all calls fresh); run2 was mostly served from the cache.
29. A stricter "v2" task prompt exists in `llm/prompts.py` but was not evaluated; the before/after improvement of the report is on intent accuracy (the weakest run1 metric by the protocol rule).
30. The before/after figure that is closest to independent is the frozen 87-question intent set (the dev set and the QA test set were both read); see protocol amendment A6.
31. The qualitative ratings come from three raters, all team members: Rater 1 rated without assistance; Raters 2 and 3 drafted their ratings with an AI tool and then reviewed and corrected them by hand (amendment A7). Only Rater 1 is fully unassisted, so the report shows Rater 1 alone next to the mean of the three. Rater 2 uses the fluency scale about one point lower than the others (exact agreement 16 % to 50 %, quadratic-weighted kappa 0.30 to 0.48), the causal flags rest on 4 or 5 flagged items per rater, and the raters are not independent of the team that built the system.
32. The post-evaluation fix of 10 Dec (embedding override, country-to-GP, other-sports refusal) is measured only on the spec examples (dev: 29/36 to 34/36; holdout 25/25, 21/21 without the four sports rows h22-h25). The frozen 87-row set has no country-name or other-sports question, so it neither shows nor contradicts these fixes (it is unchanged); the QA test set was not re-run and run2 stays official (amendment A8).
33. Three templates were added on 10 Dec (amendment A9; 24 to 27 templates). `race_laps` gives the laps completed by the winner, which can be fewer than the scheduled distance (the data lists 1 lap for the 2021 Belgian Grand Prix); it is not laps led, laps behind a safety car or the length of a track. A "laps led" question ("How many laps did Hamilton lead at Monza in 2019?") is routed to pit_stops by the embedding (this was already so before) and returns pit-stop rows. A close question that no template covers (the length of Monaco in kilometres, "How many laps is Monza?" with no year) gets related rows, not the "no data" message: only an empty result gives that message. `pit_average` is the pit-lane time (entry to exit, not the stationary time) in seconds, from 2011; stops of 120 s or more (481, almost all red flags) are left out of the average and counted, and the median covers all stops. A Grand Prix named without a year is dropped silently in `pit_average` and `pit_driver`, so the answer covers all races, not only that Grand Prix (only a named circuit filters); a ranking question such as "which team had the fastest average stops" is not covered. `team_seasons` counts each constructor name separately (Williams from 1975, McLaren from 1968 with McLaren-Ford and other early engine variants listed separately; the "Lotus" variants can be a different organisation). Some chronology wordings are routed to constructor_performance by the embedding and get `constructor_stats`, which still gives the first and last season ("Which years did Minardi compete?"). These templates are checked against the raw CSVs (our own reading of the data) and with 12 phrasings we wrote, not on an independent set; the QA test set was not re-run and run2 stays official.
