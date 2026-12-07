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
