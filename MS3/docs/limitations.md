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
9. The LLM response cache is git-ignored: a fresh run by a grader makes new calls and may word answers differently.

Chat interface (step 6a)
10. The intent classifier abstains on "How many races did Hamilton win at Silverstone?" (rule: no match, embedding: below the
    threshold), while "How many wins did Hamilton have at Silverstone?" and "How many races did Hamilton win in Singapore?" work.
    The first example button therefore uses the working wording. This is a real NLU gap found while building the example
    questions; it is not fixed (nlu/ is frozen) and is a candidate for the error analysis.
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
