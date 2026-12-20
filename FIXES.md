# What was broken on `main`, and how this branch fixes it

**Branch:** `colab-support` · **Work by:** Aiman Yasha Naseem (MS Artificial Intelligence, NED University), December 2026

The code on `main` was written for a local GPU computer and had never been run end to end. When it was run on Google Colab (free T4 GPU), the Phase 9 application started, but several parts failed **silently**: the screen showed results while the guideline search, the fine-tuned model or the confidence values were not working. This branch finds those failures, fixes them, and adds the evaluation (Phase 10) and deployment (Phase 11) work.

Every fix below names the file and line on `main`, so it can be checked directly on GitHub.

## Defects on `main` and their fixes

| # | Defect on `main` | Where (on `main`) | What it caused | Fix on this branch | Commit |
| --- | --- | --- | --- | --- | --- |
| 1 | Paths built from the Phase 9 folder itself, not the project root | `Phase_9_.../app.py`, lines 22–27 (`BASE_DIR`) | The guideline files, ML model and LoRA adapter were looked for inside the Phase 9 folder, where they do not exist | `PROJECT_ROOT` detection and `check_paths()` in `backend.py` | `9f0b3e9` |
| 2 | Missing files silently ignored | `app.py`, lines 40–44 (`load_jsonl` returns `[]`) and line 58 | With the wrong paths, the search ran on "No reference data loaded." and returned no guideline passages, without any error | Paths fixed; the app now stops with a clear message if a file is missing | `9f0b3e9` |
| 3 | Guideline search address written as a Markdown link | `app.py`, line 342: `phase7_url="[http://127.0.0.1:8002](http://127.0.0.1:8002)"` | Every call to the search service failed; citations were empty | Plain URL, then an in-process search with no network call (`DirectRAG`) | `9f0b3e9`, `ba80c79` |
| 4 | 5-second time-out on the search call, errors swallowed | `Phase_08_.../rag_validation.py`, line 12 | Slow searches returned an empty list, so citations disappeared without a warning | `DirectRAG` calls the search engine directly | `9f0b3e9` |
| 5 | Fine-tuned model silently replaced by the base model | `app.py`, lines 216–219 (`else: model = base_model`) | The LoRA adapter is stored with Git LFS; a normal download gives a 133-byte placeholder, and the app ran the untuned model without saying so | Git LFS in the launcher; `lora_weights_ok()` refuses to start without the real 29.5 MB adapter | `9f0b3e9` |
| 6 | Guessed standardisation values, temperature in the wrong unit | `app.py`, lines 331–335 (`DEFAULT_SCALER`, temperature mean 36.8) | The training data store temperature in °F (mean 98.1); every input to XGBoost was distorted. XGBoost matched only 58% of its own training labels through the app | Exact mean and SD recovered from the Phase 3 data by a linear fit (error < 1e-13), with °C and °F versions (`scaler_params.json`): 86% through the app | `9f0b3e9`, `f93e930` |
| 7 | LLM confidence fixed at 0.90 for every patient | `app.py`, line 239: `"confidence": 0.90` | The "Model Confidence" shown and the low-confidence review rule meant nothing | Probabilities of ESI 1–5 read from the model at a fixed answer cue; confidence = probability of the chosen level | `9f0b3e9`, `3e8637a` |
| 8 | Phase 6 confidence taken from the first matching digit in the text | `Phase 6/llm_triage_inference.py`, lines 99–109 (`compute_confidence`) | For "24-year-old…", the confidence came from the "2" of 24 (0.83), not from the ESI answer | Same fix as 7 | `3e8637a` |
| 9 | Unreadable LLM answer silently became ESI 2 | `app.py`, line 235: `... if esi_match else 2` | A failed answer looked like a real ESI 2 prediction | Returns "no prediction"; the case falls back to XGBoost and is flagged for review | `9f0b3e9` |
| 10 | Decision-support JSON cut off | `app.py`, lines 282–288 (384 tokens, then regex for `{...}`) | Long answers lost their closing brace; conditions and tests came back empty | Answer started as JSON, generation stops at the closing brace, partial output recovered | `3e8637a` |
| 11 | Phase 6 rule engine not connected | `app.py`, lines 319–325 (risk from ESI only) | Red-flag vital signs and keyword rules never reached the output | Rules merged with the LLM output, more severe risk kept (`merge_cdss`) | `9f0b3e9` |
| 12 | Same generic search query for every patient | `app.py`, line 127 (the same ESI sentence put in front of every query) and `phase8_integration.py` (only the first 200 characters of the narrative) | The same general handbook pages came back for every patient | LLM query rewriting, separate search per book, MedCPT cross-encoder re-ranking | `ba80c79`, `a0765af` |
| 13 | Wrong chapter labels on passages | `Phase_07_.../vector_db/*.jsonl` (`chapter` field) | Citations showed chapters from elsewhere in the book | Chapter and section rebuilt from the page text (`rag_text.py`) | `969fa59`, `98f1f7c` |
| 14 | The LLM never saw the vital signs | `app.py`, line 227 (narrative only) | Research question II could not be tested | Vital signs added as a sentence in MIETIC style, with a switch for the narrative-only experiment | `55e135c` |
| 15 | Model evaluated on its own training data | Phase 5 plan | 100% accuracy on records the model had already seen | Leave-one-out cross-validation: 53% on the 36 expert-confirmed cases | `0aab7b5` |

Smaller fixes: the launcher keeps the Colab copy in step with GitHub (`f93e930`), reinstalls packages after a runtime reset (`55e135c`) and writes the tunnel output to a file so the public link does not stall (`10918b1`).

## Added on this branch

| Phase | Added | Commit |
| --- | --- | --- |
| 9 | `backend.py` (whole pipeline, reusable without the interface), redesigned `app.py`, `colab_launcher.ipynb`, monitoring page | `9f0b3e9`, `ba80c79` |
| 10 | `phase10_eval.py` and `phase10_evaluation.ipynb` (runs on Colab and Kaggle); results of the full run in `results/` | `0aab7b5`, `a01c13b`, `0b09cda`, `3171782` |
| 11 | FastAPI service, privacy-preserving monitoring log, drift detection, clinician feedback, retraining with a safety gate, Dockerfile | `e075659` |

## Result of the fixed system (Phase 10, 36 expert-confirmed cases)

| System | Accuracy | ESI 1–2 patients missed |
| --- | --- | --- |
| NEWS2 rule | 19% | 24 of 25 |
| XGBoost (leave-one-out) | 53% | 5 of 25 |
| Fine-tuned Qwen, narrative + vitals | 50% | 10 of 25 |
| **Full pipeline (this branch)** | **56%** | **2 of 25** |

## Check it yourself

```bash
git diff main colab-support --stat          # 33 files, about 3,600 lines changed
git log --oneline main..colab-support       # every commit on this branch, in order
git show main:"Phase_9_System Integration and User Interface Development/app.py" | sed -n '235,240p'   # defects 7 and 9
```

To run it: open `Phase_9_System Integration and User Interface Development/colab_launcher.ipynb` on Colab with a T4 GPU and run the cells in order.

## How the work was done

The defects were found by running the system on Colab, testing each component and comparing the outputs with the data. The code changes were written with the help of an AI coding assistant (Claude), which is why the commits carry its name as author; every change was run, tested and checked on Colab and Kaggle by Aiman Yasha Naseem.
