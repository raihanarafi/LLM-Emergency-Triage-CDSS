# Phase 9: System Integration and User Interface Development
### Large Language Models for Emergency Triage and Clinical Decision Support
**NED University of Engineering & Technology**

---

## Overview
Phase 9 joins the earlier phases into one system with a Streamlit interface:

| Component | Phase | File |
| --- | --- | --- |
| XGBoost ESI triage (11 structured features) | 5 / 8 | `Phase_08_.../models/triage_ml_model.pkl` |
| Fine-tuned Qwen2.5-3B-Instruct (LoRA, 4-bit) | 4 / 6 | `Phase_04_.../fine_tuned_qwen/` |
| Rule-based risk and recommendation engine | 6 | `Phase 6 .../risk_assessment.py`, `recommendation_engine.py` |
| MedCPT + BM25 hybrid RAG with RRF (ESI Handbook, Tintinalli) | 7 | `Phase_07_.../vector_db/*.jsonl` |
| SHAP, vitals and LLM guardrails, citation checks | 8 | `Phase_08_.../backend/` |
| Integration backend + UI | 9 | `backend.py`, `app.py` |

The system is a **research prototype for decision support only**. Every output is meant for clinician review.

## Files in this folder

| File | Purpose |
| --- | --- |
| `backend.py` | All pipeline logic, no UI code. Imported by the UI and by the Phase 10 evaluation notebook. |
| `app.py` | Streamlit interface. |
| `colab_launcher.ipynb` | Runs everything on a free Google Colab T4 GPU, with a public link to the UI. |
| `scaler_params.json` | Phase 3 StandardScaler values, recovered exactly from the data (see below). |
| `requirements.txt` | Python dependencies (torch comes from Colab or pytorch.org). |

## Run on Google Colab (recommended, no local GPU needed)
1. Open `colab_launcher.ipynb` in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Add a `GITHUB_TOKEN` secret (🔑 icon): a classic GitHub token with the `repo` scope.
3. Run the cells in order. Step 5 prints a `https://….trycloudflare.com` link to the UI.

The RAG index and scaler are cached in Google Drive, so a Colab restart is quick.

## Run on a local GPU machine
```bash
git lfs install && git lfs pull            # fetch the real LoRA weights (see below)
python -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r "Phase_9_System Integration and User Interface Development/requirements.txt"
export PROJECT_ROOT=$(pwd)
streamlit run "Phase_9_System Integration and User Interface Development/app.py"
```
`CDSS_USE_LLM=0` starts a CPU-only mode (XGBoost + RAG + rules, no Qwen) for quick UI checks.

## What was fixed for Colab (December 2026)

| # | Problem in the first version | Fix |
| --- | --- | --- |
| 1 | Paths were built from the Phase 9 folder, but the model and RAG folders are at the repo root, so imports failed and RAG files loaded as empty lists without an error | All paths come from `PROJECT_ROOT`; `check_paths()` reports anything missing |
| 2 | The Phase 7 URL was a pasted markdown link, so every RAG validation call failed silently and no citations appeared | Plain `http://127.0.0.1:8002` |
| 3 | The ML model was fed made-up scaling values (and Celsius against Fahrenheit training data) | Real scaler recovered from the Phase 3 data (fit error < 1e-13); Celsius input converted exactly |
| 4 | Streamlit is unreachable on Colab | Cloudflare tunnel in `colab_launcher.ipynb` |
| 5 | MedCPT embeddings of all 2,066 chunks were recomputed at every start | FAISS index saved to the cache folder and reused |
| 6 | The LoRA adapter is stored with Git LFS; a ZIP download gives a 133-byte pointer, so the fine-tuned model cannot load | Launcher runs `git lfs pull`; the backend checks the file size and says so clearly |
| 7 | The Phase 6 rule engine was not used | Rule engine merged with the LLM output; the more conservative risk level is kept |
| + | LLM confidence was fixed at 0.90 and unreadable answers defaulted to ESI 2 | Confidence = token probability of the ESI digit; unreadable answers are marked invalid; greedy decoding |
| + | RAG scores were a constant 0.95 | Real reciprocal-rank-fusion scores |
| + | Qwen saw only the narrative, never the vital signs | A vitals sentence in the MIETIC style is added to Qwen's triage input (RQ II: narrative + vitals). `CDSS_LLM_SEES_VITALS=0` switches it off for the narrative-only ablation |

## Guideline retrieval (RAG)
1. **Query rewriting:** Qwen turns the narrative into a short clinical search query (MedCPT was trained on short queries; long narratives retrieved generic pages). Without the LLM, the first sentence is used.
2. **Hybrid search within each source:** MedCPT dense search and BM25, fused with reciprocal rank fusion. Reference lists and very short fragments are excluded.
3. **Re-ranking:** the MedCPT cross-encoder reads query and passage together and orders the top 20 by clinical relevance. It replaces the BGE re-ranker named in the Phase 7 design.
4. The pipeline calls the search engine directly. The old HTTP call had a 5-second timeout that silently returned no citations.

## User interface
Sidebar case loader (blank patient, two demo cases, 36 expert-confirmed MIETIC cases with the expert ESI shown for comparison); vitals can be left empty; colour-coded final ESI with its meaning; both models side by side with an explanation when they disagree; Qwen's probability for each ESI level; SHAP in real units; the search query and relevance-ranked guideline passages.
