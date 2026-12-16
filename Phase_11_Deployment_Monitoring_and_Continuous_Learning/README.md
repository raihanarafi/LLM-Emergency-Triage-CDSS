# Phase 11: Deployment, Monitoring and Continuous Learning
### Large Language Models for Emergency Triage and Clinical Decision Support
**NED University of Engineering & Technology**

Phase 11 takes the integrated CDSS from Phase 9 to a deployable research prototype: it can be served as an API, every request is logged for monitoring, clinicians can give feedback, and the triage model can be retrained only through a safety gate. It is **not** a clinical deployment: all outputs are decision support that need clinician review.

## Files

| File | Purpose |
| --- | --- |
| `api.py` | FastAPI service: `POST /triage`, `POST /feedback`, `GET /metrics`, `GET /health` (docs at `/docs`) |
| `monitoring.py` | SQLite request log, clinician feedback, summary metrics and data-drift detection (PSI) |
| `retrain.py` | Continuous-learning script for the XGBoost triage model, with a safety gate and a model registry |
| `Dockerfile` | GPU container for the API |
| `../Phase_9_.../pages/1_Monitoring.py` | Monitoring dashboard page in the Streamlit UI |

## Deployment options

| Option | Hardware | Use |
| --- | --- | --- |
| Colab + Cloudflare tunnel (`colab_launcher.ipynb`) | Free T4 GPU, session-limited | Demonstrations and the viva |
| Docker on a GPU host (`Dockerfile`) | Any NVIDIA GPU with ≥ 8 GB | Stable service; the UI or a hospital system calls the API |
| CPU mode (`CDSS_USE_LLM=0`) | Any computer | XGBoost + RAG + rules only, for low-resource fallback |

The Colab route is the main deployment: it shows the full system running on free hardware, which supports the thesis objective on resource-constrained settings.

## Monitoring

Every triage is written to `cdss_monitoring.sqlite` in the cache folder (Google Drive on Colab). Privacy by design:

- patient IDs are stored only as a salted SHA-256 pseudonym;
- the free-text narrative is **not** stored unless `CDSS_STORE_NARRATIVE=1` is set for de-identified research data;
- only vitals, model outputs, safety flags, citation counts and latency are kept.

The **Monitoring** page shows request volume, final ESI distribution, ML–LLM disagreement rate, human-review rate, median and 95th-percentile latency, clinician acceptance and corrections, and **data drift**: the population stability index (PSI) of each vital sign against the training data (below 0.10 stable, 0.10–0.25 moderate, above 0.25 alert). Drift is scored once 30 or more requests are logged.

## Continuous learning protocol

1. **Feedback.** After each result the clinician accepts the final ESI or corrects it (with an optional comment).
2. **Trigger.** Retraining is considered when 200 or more corrected cases have accumulated, or a drift alert persists.
3. **Candidate.** `retrain.py` trains a candidate XGBoost model with the deployed configuration on the original data plus the corrected cases.
4. **Safety gate.** Current and candidate models are compared with leave-one-out cross-validation. The candidate is deployed **only if** accuracy does not fall **and** the share of ESI 1–2 patients missed does not rise.
5. **Registry and rollback.** Every attempt writes a JSON report to `models/registry/`; a deployed update keeps the previous model for rollback.
6. **LLM and knowledge base.** The Qwen LoRA adapter is refreshed less often, offline, after review of the logged corrections; guideline updates are added to the RAG index, which is rebuilt automatically (its cache name changes with the content).

```bash
PROJECT_ROOT=$(pwd) python Phase_11_Deployment_Monitoring_and_Continuous_Learning/retrain.py --dry-run
```
