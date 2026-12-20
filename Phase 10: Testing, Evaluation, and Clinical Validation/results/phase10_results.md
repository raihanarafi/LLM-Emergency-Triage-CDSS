> **Correction (NEWS2 rows).** This file is the raw output of the Kaggle run. In it, the NEWS2 baseline wrongly gave ESI 4 to the 11 patients without vital signs. The corrected NEWS2 results, where those patients get no prediction, are in `fixed_table_EXPERT36.csv` and `fixed_table_ALL50.csv` and are the ones reported in the thesis. All other rows are unaffected.

# Phase 10 results

## Triage, expert-confirmed cases

| System | n | Accuracy | Accuracy 95% CI | Within 1 level | Macro-F1 | QWK | Under-triage | Missed ESI 1-2 | Over-triage | No output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NEWS2 rule | 36 | 0.19 | 0.08-0.33 | 0.61 | 0.14 | 0.03 | 0.72 | 0.96 | 0.08 | 0.00 |
| XGBoost (LOOCV) | 36 | 0.53 | 0.36-0.69 | 0.83 | 0.33 | 0.54 | 0.19 | 0.20 | 0.28 | 0.00 |
| Qwen, narrative only | 36 | 0.58 | 0.42-0.75 | 0.89 | 0.55 | 0.77 | 0.25 | 0.24 | 0.17 | 0.00 |
| Qwen, narrative + vitals | 36 | 0.50 | 0.33-0.67 | 0.92 | 0.37 | 0.67 | 0.33 | 0.40 | 0.17 | 0.00 |
| Full pipeline (CV) | 36 | 0.56 | 0.39-0.72 | 0.89 | 0.30 | 0.56 | 0.08 | 0.08 | 0.36 | 0.00 |

## Triage, all 50 cases

| System | n | Accuracy | Accuracy 95% CI | Within 1 level | Macro-F1 | QWK | Under-triage | Missed ESI 1-2 | Over-triage | No output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NEWS2 rule | 50 | 0.18 | 0.08-0.30 | 0.56 | 0.13 | 0.03 | 0.76 | 0.97 | 0.06 | 0.00 |
| XGBoost (LOOCV) | 50 | 0.50 | 0.38-0.64 | 0.80 | 0.31 | 0.40 | 0.24 | 0.28 | 0.26 | 0.00 |
| Qwen, narrative only | 50 | 0.50 | 0.36-0.64 | 0.92 | 0.49 | 0.74 | 0.34 | 0.36 | 0.16 | 0.00 |
| Qwen, narrative + vitals | 50 | 0.44 | 0.30-0.58 | 0.90 | 0.31 | 0.50 | 0.40 | 0.47 | 0.16 | 0.00 |
| Full pipeline (CV) | 50 | 0.54 | 0.42-0.68 | 0.86 | 0.28 | 0.43 | 0.14 | 0.17 | 0.32 | 0.00 |

## Robustness

| System | n | Accuracy | Accuracy 95% CI | Within 1 level | Macro-F1 | QWK | Under-triage | Missed ESI 1-2 | Over-triage | No output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost, all vitals | 36 | 0.53 | 0.36-0.69 | 0.83 | 0.33 | 0.54 | 0.19 | 0.20 | 0.28 | 0.00 |
| XGBoost, 30% vitals missing | 36 | 0.47 | 0.31-0.64 | 0.78 | 0.27 | 0.47 | 0.19 | 0.20 | 0.33 | 0.00 |
| XGBoost, 50% vitals missing | 36 | 0.47 | 0.31-0.64 | 0.86 | 0.24 | 0.50 | 0.14 | 0.20 | 0.39 | 0.00 |
| Qwen, all vitals | 36 | 0.50 | 0.33-0.67 | 0.92 | 0.37 | 0.67 | 0.33 | 0.40 | 0.17 | 0.00 |

## Fairness

| Group | Value | n | Accuracy | Under-triage | Over-triage | System |
| --- | --- | --- | --- | --- | --- | --- |
| gender | F | 15 | 0.40 | 0.07 | 0.53 | Full pipeline (CV) |
| gender | M | 21 | 0.67 | 0.10 | 0.24 | Full pipeline (CV) |
| age_group | <40 | 6 | 0.17 | 0.17 | 0.67 | Full pipeline (CV) |
| age_group | 40-65 | 16 | 0.56 | 0.12 | 0.31 | Full pipeline (CV) |
| age_group | >65 | 14 | 0.71 | 0.00 | 0.29 | Full pipeline (CV) |
| gender | F | 15 | 0.33 | 0.40 | 0.27 | Qwen, narrative + vitals |
| gender | M | 21 | 0.62 | 0.29 | 0.10 | Qwen, narrative + vitals |
| age_group | <40 | 6 | 0.17 | 0.17 | 0.67 | Qwen, narrative + vitals |
| age_group | 40-65 | 16 | 0.50 | 0.38 | 0.12 | Qwen, narrative + vitals |
| age_group | >65 | 14 | 0.64 | 0.36 | 0.00 | Qwen, narrative + vitals |

## Calibration

```
{
  "qwen_ece": 0.566096,
  "qwen_mean_conf": 0.991696,
  "qwen_accuracy": 0.44,
  "qwen_share_conf_below_0.70": 0.02,
  "xgb_ece": 0.3002313286066055
}
```

## Safety and grounding

```
{
  "human_review_rate": 0.92,
  "vitals_guardrail_rate": 0.12,
  "vitals_guardrail_sensitivity_true_esi1_2": 0.16666666666666666,
  "cases_with_citations": 1.0,
  "mean_citations": 4.0,
  "mean_faithfulness": 0.6451220000000001,
  "llm_guardrail_passed": 1.0,
  "cdss_parse_failures": 0,
  "latency_median_s": 51.480000000000004,
  "latency_p95_s": 67.11999999999999
}
```
