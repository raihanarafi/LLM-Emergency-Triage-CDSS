# Data pipeline and configuration of the triage framework

Branch `colab-support` · values read from the code, model files and data in this repository

This document follows one patient record from the raw data to the final output, and lists every dataset, setting and threshold the framework uses, with the file where each is defined. Where a value was not chosen in this project (library defaults, the team's Phase 4 training), it says so.

![Data pipeline of the framework](Thesis/fig_data_pipeline.png)

*The same diagram and the full settings table are in Section 3.10 of the thesis (`Thesis/LLMTriage_Aiman_thesis.pdf`).*

---

## 1. Datasets

Both datasets come from the **MIMIC-IV-Ext Triage Instruction Corpus (MIETIC)**, which is derived from MIMIC-IV emergency department records (Beth Israel Deaconess Medical Center, Boston). Access requires PhysioNet credentialing and a data use agreement.

### 1.1 Fine-tuning corpus: `Phase 1: Requirement Analysis and System Design/dataset/MIETIC.csv`

| Property | Value |
| --- | --- |
| Rows | 9,629 instruction–response pairs (9,630 rows minus one repeated header row; 2 pairs have an empty response) |
| Distinct narratives | 5,601 |
| Columns | `instruction`, `input` (the triage narrative), `output` (a written rationale) |
| Used for | Fine-tuning Qwen2.5-3B-Instruct (Phase 4) |

The instructions follow the ESI decision points:

| Instruction type | ESI decision point | Pairs |
| --- | --- | --- |
| Does the patient need an immediate life-saving intervention? | A | 3,001 |
| Is this a high-risk situation, new confusion or severe pain? | B | 3,001 |
| How many resources will the visit need? | C (resources) | 3,627 |

ESI levels mentioned in the responses are dominated by high acuity (about 2,900 ESI 2, 740 ESI 1, 230 ESI 3, 100 ESI 4, 2 ESI 5).

### 1.2 Evaluation set: `Phase 1: Requirement Analysis and System Design/dataset/MIETIC-validate-samples.csv`

| Property | Value |
| --- | --- |
| Rows | 50 emergency visits |
| Columns | 57 |
| Label | `acuity`: the ESI level recorded by the triage nurse (1 = most urgent) |
| Expert review | Three clinicians (`Expert 1–3 Opinion`) and a `Final Decision`: RETAIN 36, REMOVE 14 |
| Primary test set | The 36 RETAIN cases (labels confirmed by the experts) |

Column groups:

| Group | Columns |
| --- | --- |
| Identifiers and times | `subject_id`, `stay_id`, `hadm_id`, `intime`, `outtime` |
| Demographics and arrival | `age`, `gender`, `race`, `arrival_transport` |
| Triage vital signs | `temperature` (°F), `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain` |
| Narrative | `chiefcomplaint`, `tiragecase` (the full triage narrative; median 83 words) |
| Label | `acuity` |
| Post-triage outcomes (never used as inputs) | ventilation, transfers to surgery or ICU, death, medication tiers, transfusion, procedures, lab, imaging and consult counts, `resources_used`, `disposition` |
| Expert review | `Expert 1 Opinion`, `Expert 2 Opinion`, `Expert 3 Opinion`, `Final Decision` |

Class distribution:

| ESI | All 50 | 36 confirmed |
| --- | --- | --- |
| 1 | 22 | 14 |
| 2 | 14 | 11 |
| 3 | 7 | 5 |
| 4 | 5 | 4 |
| 5 | 2 | 2 |

Missing vital signs: 11 of 50 cases (9 of the 36, all ESI 1) have no vital signs at all, because the patients went straight to resuscitation; 19 of 50 miss at least one value.

Overlap with the fine-tuning corpus: the narratives of 12 of the 50 cases (10 of the 36) also occur in `MIETIC.csv`. Qwen was less accurate on these 10 cases (50%) than on the other 26 (62%).

### 1.3 Knowledge base: `Phase_07_RAG_Integration/`

| Source | File | Child passages | Parent passages |
| --- | --- | --- | --- |
| ESI Implementation Handbook, version 4 (2012 edition, AHRQ) | `books/GOVPUB-HE20_6500-PURL-gpo23161.pdf` | 287 (`esi_children.jsonl`) | 64 (`esi_parents.jsonl`) |
| Tintinalli's Emergency Medicine Manual, 8th edition | `books/Tintinallis_Emergency_Medicine_Manual.pdf` | 1,851 (`tint_children.jsonl`) | 499 (`tint_parents.jsonl`) |

Each child line holds `id`, `parent_id`, `source`, `chapter`, `section_title`, `page_number`, `type`, `text`. Small child passages are searched; their parent passage and neighbours give context.

---

## 2. Preprocessing (Phase 3)

Notebook: `Phase 3: Data Preprocessing and Standardization/Data_Preprocessing_and_Standardization.ipynb` · input `Phase 2/prepared_dataset.csv` · output `preprocessed_dataset.csv` (50 rows, 65 columns).

| Step | Detail |
| --- | --- |
| Pain cleaning | "Critical", "crit", "UA", "uta", "unable" → missing; column made numeric |
| Imputation | Median of each column for temperature, heart rate, respiratory rate, SpO2, SBP, DBP and pain |
| Duplicates | Checked; none |
| Derived fields | `ED_Length_of_Stay_Hours`, `Age_Group` (neither is used by the model) |
| One-hot encoding | `gender`, `race`, `arrival_transport`, `Age_Group`, with `drop_first=True` (ambulance is the reference for arrival) |
| Label encoding | `disposition`, `Final Decision` |
| Standardisation | `StandardScaler` on the 8 continuous features: z = (x − mean) / sd |

The notebook did not save the scaler. Phase 9 recovers it exactly by a linear fit between raw and scaled values (`build_scaler_params()` in `backend.py`; maximum fit error below 1e-13) and stores it in `Phase_9_.../scaler_params.json`:

| Feature | Mean | SD |
| --- | --- | --- |
| age (years) | 60.11 | 18.83 |
| temperature (°F) | 98.09 | 0.689 |
| temperature (°C, derived) | 36.72 | 0.383 |
| heartrate (/min) | 86.72 | 17.79 |
| resprate (/min) | 17.94 | 3.33 |
| o2sat (%) | 98.18 | 2.14 |
| sbp (mmHg) | 139.36 | 21.07 |
| dbp (mmHg) | 77.30 | 11.87 |
| pain (0–10) | 5.20 | 3.81 |

In the live system a missing value is set to 0 after scaling (the training mean) and the user is told (`standardize_raw()` in `phase8_integration.py`).

---

## 3. Structured triage model: XGBoost (Phase 5)

File: `Phase 5/triage_ml_model.pkl` (copy in `Phase_08_.../models/`) · library: XGBoost 3.x (`XGBClassifier`).

**Features (11, in this order):** `age`, `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain` (standardised), `gender_M`, `arrival_transport_UNKNOWN`, `arrival_transport_WALK IN` (0/1). Post-triage columns were excluded to prevent target leakage.

**Target:** `acuity − 1` (classes 0–4; prediction + 1 = ESI).

**Hyperparameters**, read from the saved model. Only `objective`, `eval_metric` and `random_state` were set; the rest are XGBoost defaults:

| Parameter | Value |
| --- | --- |
| objective | `multi:softprob` (5 classes) |
| eval_metric | `mlogloss` |
| random_state | 42 |
| n_estimators (boosting rounds) | 100 |
| learning_rate (eta) | 0.3 |
| max_depth | 6 |
| min_child_weight | 1 |
| subsample / colsample_bytree | 1 / 1 |
| reg_lambda / reg_alpha / gamma | 1 / 0 / 0 |
| tree_method | `hist` (auto), max_bin 256 |

**Model selection** (stratified 2-fold cross-validation, Phase 5 report): XGBoost accuracy 0.580, weighted F1 0.558; random forest 0.600 / 0.557; decision tree 0.480 / 0.463. XGBoost was chosen on weighted F1 and refitted on all 50 cases.

**Prediction:** ESI = argmax(class probabilities) + 1; confidence = the highest probability.

**Honest evaluation (Phase 10):** leave-one-out cross-validation with the same configuration (`xgb_loocv()`), retrained 50 times.

---

## 4. Language model: fine-tuned Qwen (Phase 4) and its use (Phase 9)

### 4.1 Model and adapter

| Setting | Value | Source |
| --- | --- | --- |
| Base model | `Qwen/Qwen2.5-3B-Instruct` (decoder-only transformer, ~3B parameters) | `adapter_config.json` |
| Fine-tuning method | LoRA (PEFT), task `CAUSAL_LM` | `adapter_config.json` |
| Rank r | 16 | `adapter_config.json` |
| lora_alpha | 32 (scaling α/r = 2) | `adapter_config.json` |
| lora_dropout | 0.05 | `adapter_config.json` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention) | `adapter_config.json` |
| Bias / DoRA / rsLoRA | none / no / no | `adapter_config.json` |
| Trainable parameters | about 7.4 million (adapter file 29.5 MB) | `adapter_model.safetensors` |
| Training data | `MIETIC.csv` (Section 1.1) | |
| Epochs, learning rate, batch size | Not recorded in this repository (Phase 4 team work) | |

### 4.2 Loading for inference (`load_qwen()` in `backend.py`)

| Setting | Value |
| --- | --- |
| Quantisation | 4-bit (`load_in_4bit=True`, bitsandbytes) |
| Quantisation type | NF4 (NormalFloat 4) |
| Compute dtype | float16 |
| Double quantisation | yes |
| Device | `device_map="auto"` on one NVIDIA T4 (16 GB) |
| Adapter | `PeftModel.from_pretrained(base, fine_tuned_qwen/)`; refuses to start if the file is a Git LFS pointer |

### 4.3 Triage prediction (`llm_predict_triage()`)

| Setting | Value |
| --- | --- |
| Prompt | System prompt listing ESI decision points A–D; user message = narrative + vitals sentence |
| Vitals sentence | Added by `vitals_sentence()` unless the narrative already mentions vitals; switch `CDSS_LLM_SEES_VITALS` (1 = on; 0 for the narrative-only experiment) |
| Decoding | Greedy (`do_sample=False`) for reproducibility |
| Reasoning length | up to 220 new tokens (`TRIAGE_REASONING_TOKENS`) |
| Answer cue | `"Final answer - ESI level (1-5):"` appended after the reasoning |
| ESI probabilities | Up to 8 further tokens; at the first token that is a digit 1–5, the softmax probabilities of the five digit tokens are read and renormalised |
| Prediction / confidence | Most probable digit / its probability |
| No prediction | If the five digits hold ≤ 5% of the probability mass |

### 4.4 Decision-support generation (`llm_generate_cdss()`)

| Setting | Value |
| --- | --- |
| Context | Top 3 Tintinalli passages for the patient |
| Output format | JSON with `possible_conditions`, `recommended_tests` (2–5 investigations, or "No investigations required"), `treatment_considerations`, `clinical_reasoning` (naming the guideline source and page); risk level and the review request come from the merged rule engine |
| Prefill | The answer is started as `{"possible_conditions": ["` |
| Length | up to 400 new tokens (`CDSS_MAX_TOKENS`), stopping at the closing brace |
| Recovery | `_parse_json()`, then `_salvage_json()` for a cut-off answer |
| Merge with rules | `merge_cdss()`: union of lists, more severe risk kept |

---

## 5. Retrieval (Phase 7, run in-process by `RAGEngine` in `backend.py`)

| Stage | Setting |
| --- | --- |
| Passage filter | Practice-case, competency-case, answers-and-discussion and post-test chapters excluded (2,066 of 2,138 kept); passages < 200 characters and reference lists not searched (1,691 searchable) |
| Query rewriting | Qwen writes one 8–15-word clinical query from the narrative (first 1,200 characters), guided by two worked examples; `clean_query()` keeps the first line, removes labels and quotes, cuts at a repeated 4-word phrase, max 18 words; cached (`lru_cache`, 512) |
| Dense search | `ncbi/MedCPT-Query-Encoder` (query, max 64 tokens) and `ncbi/MedCPT-Article-Encoder` (passages, max 512 tokens); [CLS] vector; L2-normalised; FAISS `IndexFlatIP` (= cosine similarity); top 30 per book |
| Index cache | Saved as `cache/medcpt_faiss_<sha1>.index`; rebuilt only if the passages change |
| Keyword search | BM25 (`rank_bm25.BM25Okapi`), tokens `[a-z0-9]+`; top 30 per book |
| Fusion | Reciprocal rank fusion, score = Σ 1 / (60 + rank) |
| Re-ranking | `ncbi/MedCPT-Cross-Encoder` on the top 20 fused passages (max 512 tokens) |
| Per-book search | Each source searched separately: 2 ESI Handbook + 2 Tintinalli passages per patient for the evidence panel; 3 Tintinalli passages in the decision-support prompt |
| Presentation | Book, chapter and section rebuilt from page headers (`rag_text.py`), page number, cleaned passage, neighbouring context, and a key excerpt of the most relevant sentences (cross-encoder, max 256 tokens) |

---

## 6. Explanations and safety (Phase 8)

| Component | File | Setting |
| --- | --- | --- |
| SHAP | `explainability_ml.py` | `shap.TreeExplainer` on XGBoost; SHAP values for the predicted class; top 5 features by absolute value; shown in real units in the interface |
| Vital-sign guardrails | `vitals_guardrails.py` | Alert if SpO2 < 90% (warning < 94%), SBP < 90 or > 180 mmHg, HR < 40 or > 130 /min, RR < 8 or > 30 /min. DBP > 110 and temperature < 35 / > 39 °C are defined but not evaluated. An alert adds a warning and a review flag; it does not change the ESI |
| Text guardrail | `llm_guardrails.py` | Regular expressions for dose instructions ("take N mg of"), "administer immediately", "you must take", "guarantee", "do not go to the hospital" |
| Grounding score | `citation_verifier.py` | Share of content words (stopwords removed, length > 2) of the LLM rationale that occur in the retrieved passages; threshold 0.35. A lexical proxy, not a measure of correctness |
| Confidence trigger | `llm_explainability.py` | LLM confidence < 0.70 |

---

## 7. Combination policy and review (`Phase8Pipeline.evaluate_patient_full()`)

1. **Two independent predictions:** XGBoost (11 features) and Qwen (narrative + vitals sentence).
2. **Final ESI = min(XGBoost ESI, Qwen ESI)**, the more urgent; XGBoost alone if Qwen gives no prediction.
3. **Confidence:** mean of the two if they agree, the lower if they disagree.
4. **Guardrails** on the raw vital signs; **SHAP** on the XGBoost input; **decision support** for the final ESI; **text guardrail** on all LLM text; **retrieval and grounding score**.
5. **Clinician review is requested** if any of these holds: vital-sign alert; final ESI 1 or 2; Qwen prediction missing; models disagree; Qwen confidence < 0.70; decision support requests review or could not be parsed; text guardrail fired; no citations.

---

## 8. Interface and deployment (Phases 9 and 11)

| Component | Detail |
| --- | --- |
| Interface | Streamlit (`app.py`), launched on Colab with `colab_launcher.ipynb` and a Cloudflare tunnel; median 51.5 s per patient on a T4 GPU |
| API | FastAPI (`api.py`): `POST /triage`, `POST /feedback`, `GET /metrics`, `GET /health`; `Dockerfile` provided |
| Monitoring log | SQLite (`monitoring.py`); patient ID stored as the first 16 characters of SHA-256(secret salt + ID); narrative stored only if `CDSS_STORE_NARRATIVE=1` |
| Drift | Population Stability Index per vital sign: 5 quantile bins from the reference data, add-0.5 smoothing, computed only once ≥ 30 cases are logged; alert if PSI > 0.25 |
| Retraining gate | `retrain.py`: a candidate model is accepted only if accuracy does not fall **and** the share of missed ESI 1–2 patients does not rise (dry run by default) |

---

## 9. Evaluation (Phase 10)

Files: `phase10_eval.py`, `phase10_evaluation.ipynb`, `results/` · one run on a Kaggle T4 GPU at commit `0b09cda`.

| Item | Setting |
| --- | --- |
| Test sets | 36 expert-confirmed cases (primary); all 50 (secondary) |
| Systems | NEWS2 baseline; XGBoost (leave-one-out); Qwen narrative only (vital-sign sentences removed by `strip_vitals()`); Qwen narrative + vitals; full pipeline with leave-one-out XGBoost |
| NEWS2 | Royal College of Physicians 2017 bands for RR, SpO2, SBP, HR, temperature; consciousness assumed alert, no supplemental oxygen. Mapping: ≥ 7 → ESI 1, 5–6 → ESI 2, 1–4 → ESI 3, 0 → ESI 4; any single parameter scoring 3 → at least ESI 2; no vital signs → no prediction |
| Metrics | Exact accuracy, within one level, macro-F1, quadratic weighted kappa, under-triage, over-triage, missed ESI 1–2 (under-triaged or no prediction), no-output rate |
| Confidence intervals | Bootstrap, 2,000 resamples, seed 0 |
| Calibration | Expected calibration error with 10 equal-width bins; reliability diagram with 5 bins |
| Robustness | XGBoost with 30% and 50% of the continuous test values hidden (set to 0 after scaling = the training mean) |
| Fairness | Accuracy, under- and over-triage by gender and age group (< 40, 40–65, > 65) |

Main results (36 cases): NEWS2 19% accuracy, missed 24/25 ESI 1–2; XGBoost 53% (95% CI 36–69%), missed 5/25; Qwen narrative only 58% (QWK 0.77), missed 6/25; Qwen narrative + vitals 50%, missed 10/25; full pipeline 56% (95% CI 39–72%), missed 2/25, over-triage 36%. Qwen mean confidence 0.99, ECE 0.57; 92% of all 50 patients flagged for review.
