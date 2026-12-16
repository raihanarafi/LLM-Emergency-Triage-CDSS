# Phase 10: Testing, Evaluation and Clinical Validation

| File | Purpose |
| --- | --- |
| `phase10_evaluation.ipynb` | Runs the full evaluation on Google Colab (T4). Saves every case to Drive as it goes, so a disconnect loses nothing. |
| `phase10_eval.py` | Metrics, NEWS2 baseline, XGBoost leave-one-out CV, robustness, fairness and thesis figures. Runs on CPU. |
| `Test Case 1.pdf` | Ankle-sprain scenario (target ESI 4) used as the Phase 9 smoke test. |

**Test set.** 50 MIETIC cases (MIMIC-IV-ED). Three experts reviewed each label: the 36 marked RETAIN are the primary test set, and all 50 are secondary.

**Systems compared.** NEWS2 rule baseline; XGBoost with leave-one-out cross-validation (the deployed model was trained on all 50 cases, so it is not tested on them directly); Qwen with the narrative only (vitals removed); Qwen with narrative + vitals; full pipeline (the more urgent of cross-validated XGBoost and Qwen, plus RAG and guardrails).

**Metrics.** Accuracy with a 95% bootstrap CI, within-one-level agreement, macro-F1, quadratic weighted kappa, under- and over-triage, ESI 1–2 patients missed (under-triaged or no prediction), calibration (ECE), robustness to missing vitals, fairness by gender and age group, human-review rate, RAG citations and faithfulness, and latency.

**Data notes.** 9 of the 36 confirmed cases (all ESI 1) have no vital signs recorded, so NEWS2 cannot score them; this counts as a miss. Temperatures are in °F in the data and converted to °C.
