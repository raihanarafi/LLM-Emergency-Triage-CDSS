# Thesis

*Large Language Models for Emergency Triage and Clinical Decision Support*. Aiman Yasha Naseem, MS Artificial Intelligence, NED University of Engineering and Technology.

- `LLMTriage_Aiman_thesis.pdf`: the thesis (69 pages, contents lists filled)
- `LLMTriage_Aiman_thesis.docx`: the same thesis in Word
- `fig_data_pipeline.png`: Figure 3.2, the data pipeline (source: `fig_data_pipeline_source.html`)

Added after the defense (21 December 2026), in Chapter 3:

- Section 3.10 **Data Pipeline and Configuration**: Figure 3.2, Table 3.3 (datasets and their use) and Table 3.4 (every hyperparameter and setting, with its source file)
- Section 3.9.1: a paragraph on why XGBoost and Qwen can be compared, and what the comparison does not show
- Ethical Considerations is now Section 3.11

Revised 22 December 2026:

- Figure 3.2 redrawn as a step-by-step data pipeline in three lanes: the structured path to XGBoost (Phase 3 cleaning, imputation, encoding and standardisation; Phase 5 feature selection and training), the text path to Qwen (vital-sign removal, the vital-sign sentence from raw values, the prompt, the model), and the fine-tuning of Qwen (Phase 4)
- Corrected corpus counts in Sections 3.2.1 and 3.10: 5,601 distinct narratives (not about 5,500), and the resources instruction is ESI decision point C (not D)
