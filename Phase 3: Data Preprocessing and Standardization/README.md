# Phase 3: Data Preprocessing and Standardization

This phase turns the 50 expert-reviewed MIETIC cases (`prepared_dataset.csv` from Phase 2) into the numeric table that the Phase 5 triage model is trained on.

## Files

| File | What it is |
| --- | --- |
| `Data_Preprocessing_and_Standardization.ipynb` | The Colab notebook that does every step below |
| `preprocessed_dataset.csv` | The output: 50 rows, standardised and encoded, used by Phase 5 |

## Steps in the notebook

1. **Load** `prepared_dataset.csv` from Google Drive.
2. **Check missing values** in every column.
3. **Clean pain scores**: words such as "Critical", "UA" or "unable" (the patient could not rate pain) become missing, and the column becomes numeric.
4. **Fill missing vital signs and pain** with each column's median, which is robust to the extreme values common in emergency data.
5. **Remove duplicate rows** (none were found).
6. **Convert times** (`intime`, `outtime`) and compute length of stay and age group. Length of stay is known only after the visit, so Phase 5 does not use it.
7. **Encode categories**: one-hot encoding for gender, race, arrival transport and age group (`drop_first=True`, so ambulance arrival is the reference); label encoding for disposition and the expert panel's decision.
8. **Standardise** the continuous features (age, temperature, heart rate, respiratory rate, SpO2, systolic and diastolic blood pressure, pain) to mean 0 and standard deviation 1 with `StandardScaler`.
9. **Drop identifiers and times** and save `preprocessed_dataset.csv`.

## Notes

- Temperature in this data is in degrees Fahrenheit.
- The scaler's mean and standard deviation were not saved by the notebook. Phase 9 recovers them exactly from the raw and scaled values (`scaler_params.json`), so that new patients entered in the interface are scaled the same way.
- The medians and scaling were computed on all 50 rows. This does not affect the tree-based model of Phase 5, because standardisation does not change the order of values.
- Patients without recorded vital signs all receive the same median values, which the Phase 5 model can learn to recognise; see the thesis, Section 3.3.
