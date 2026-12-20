# Phase 5: Intelligent Emergency Triage Module Development

This phase builds the structured-data triage model, which predicts the ESI level from vital signs and basic patient information, and defines how its answer is combined with the language model's.

## Files

| File | What it is |
| --- | --- |
| `triage_ml_model.pkl` | The trained XGBoost classifier (a copy is used by Phase 8 in `models/`) |
| `Phase5_Triage_Module_Report.pdf` | Model comparison, feature selection and integration design |

## Features (11)

Age, temperature, heart rate, respiratory rate, SpO2, systolic and diastolic blood pressure and pain (all standardised in Phase 3), plus `gender_M`, `arrival_transport_UNKNOWN` and `arrival_transport_WALK IN` (0 or 1; ambulance arrival is the reference).

Information known only after triage (medications, procedures, ICU transfer, length of stay, disposition and the experts' opinions) was excluded, so the model cannot learn from the outcome it is meant to predict.

## Model selection

Stratified two-fold cross-validation on the 50 cases:

| Model | Accuracy | Weighted F1 |
| --- | --- | --- |
| XGBoost | 0.580 | 0.558 |
| Random forest | 0.600 | 0.557 |
| Decision tree | 0.480 | 0.463 |

XGBoost was chosen on weighted F1, because the ESI classes are imbalanced (22, 14, 7, 5 and 2 cases for ESI 1 to 5), and then retrained on all 50 cases. The model's classes are 0 to 4; adding 1 gives ESI 1 to 5.

Because the saved model has seen all 50 cases, its accuracy on them is not a fair test. Phase 10 evaluates it with leave-one-out cross-validation instead (53% on the 36 expert-confirmed cases).

## Combining with the language model

If XGBoost and the fine-tuned LLM agree, the level is accepted. If they disagree, the more urgent (lower) ESI level is kept and the case is flagged for clinician review. This rule is implemented in Phase 8 (`phase8_integration.py`).
