run1_baseline: the "before" numbers (round 1) for the report.
Produced by: python -m eval.intent_eval  (eval/intent_eval.py as first written; nlu/ rule + embedding classifiers before any fix)
Inputs: intent_dev_set_v1.csv (35 rows), intent_test_set_v1.csv (77 rows) -- copies of what was evaluated.
Headline (test, n=77): rule 63.6%, embedding default 45.5%, embedding tuned on dev 55.8%; entities 100/100.
After seeing the test errors, the 77 rows were merged into the dev set (no longer unseen) and a fresh test set was written.
