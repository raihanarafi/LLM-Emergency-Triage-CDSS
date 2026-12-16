"""
retrain.py - Phase 11 continuous learning for the XGBoost triage model, with a safety gate.

Protocol
  1. Collect clinician-corrected cases from the monitoring database (feedback with clinician_esi).
  2. Trigger: at least MIN_NEW corrected cases, or a persistent drift alert.
  3. Train a candidate on original data + corrected cases with the deployed hyperparameters.
  4. Gate: evaluate current and candidate with leave-one-out CV on the original expert set
     plus the new cases. Deploy ONLY IF accuracy does not fall AND the share of ESI 1-2 patients
     missed does not rise. Otherwise keep the current model and report why.
  5. Version every candidate in models/registry/ with its metrics, so each prediction can be
     traced to the model that made it.

Run:  PROJECT_ROOT=/path/to/repo python retrain.py [--min-new 200] [--dry-run]
"""

import os
import sys
import json
import argparse
import datetime as dt

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PROJECT_ROOT") or os.path.dirname(HERE)
for p in ("Phase_9_System Integration and User Interface Development", "Phase 10: Testing, Evaluation, and Clinical Validation",
          "Phase_08_Explainability_Safety_and_Validation/backend"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import monitoring                                     # noqa: E402
import phase10_eval as ev                             # noqa: E402
from phase8_integration import FEATURES, standardize_raw   # noqa: E402
import backend                                        # noqa: E402

MODEL_PATH = os.path.join(ROOT, "Phase_08_Explainability_Safety_and_Validation", "models", "triage_ml_model.pkl")
REGISTRY = os.path.join(HERE, "models", "registry")


def corrected_cases() -> pd.DataFrame:
    d = monitoring.load()
    fb = d["feedback"].dropna(subset=["clinician_esi"])
    return fb.merge(d["requests"], on="request_id", how="inner").drop_duplicates("request_id", keep="last")


def featurise(rows: pd.DataFrame) -> np.ndarray:
    scaler = backend.load_scaler_params("C")
    X = []
    for _, r in rows.iterrows():
        raw = {"age": r.age, "gender": r.gender, "heartrate": r.hr, "sbp": r.sbp, "dbp": r.dbp, "o2sat": r.spo2,
               "resprate": r.rr, "temperature": r.temp, "pain": r.pain, "arrival_transport": r.arrival}
        raw = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in raw.items()}
        s, _ = standardize_raw(raw, scaler)
        X.append([float(s[f]) for f in FEATURES])
    return np.array(X, dtype=float)


def loocv(model, X, y):
    preds = []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = clone(model).fit(X[tr], y[tr])
        pr = np.zeros(5); pr[m.classes_.astype(int)] = m.predict_proba(X[i:i + 1])[0]
        preds.append(int(np.argmax(pr)) + 1)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-new", type=int, default=int(os.environ.get("RETRAIN_MIN_NEW", "200")))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    new = corrected_cases()
    print(f"Clinician-corrected cases available: {len(new)} (trigger at {a.min_new})")
    if len(new) < a.min_new:
        print("Not enough new labelled cases: keeping the current model.")
        return

    pre = pd.read_csv(os.path.join(ROOT, "Phase 3: Data Preprocessing and Standardization", "preprocessed_dataset.csv"))
    X0, y0 = pre[FEATURES].astype(float).values, pre["acuity"].astype(int).values - 1
    Xn, yn = featurise(new), new["clinician_esi"].astype(int).values - 1
    X, y = np.vstack([X0, Xn]), np.concatenate([y0, yn])

    current = joblib.load(MODEL_PATH)
    # current model: its predictions on all cases with LOOCV on the original data only for its own rows
    cur_pred = loocv(current, X0, y0) + [int(p) + 1 for p in current.predict(Xn)]
    cand_pred = loocv(current, X, y)                       # candidate = same configuration, more data
    truth = list(y + 1)
    m_cur, m_cand = ev.triage_metrics(truth, cur_pred), ev.triage_metrics(truth, cand_pred)
    ok = m_cand["accuracy"] >= m_cur["accuracy"] and m_cand["missed_esi1_2"] <= m_cur["missed_esi1_2"]
    report = {"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "n_original": int(len(y0)),
              "n_new": int(len(yn)), "current": m_cur, "candidate": m_cand, "deployed": bool(ok and not a.dry_run),
              "gate_passed": bool(ok),
              "reason": ("candidate is at least as accurate and misses no more ESI 1-2 patients"
                         + (" (dry run: nothing deployed)" if a.dry_run else "")) if ok
                        else "candidate failed the safety gate: current model kept"}
    os.makedirs(REGISTRY, exist_ok=True)
    tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    json.dump(report, open(os.path.join(REGISTRY, f"report_{tag}.json"), "w"), indent=2)
    print(json.dumps({k: report[k] for k in ("n_new", "gate_passed", "deployed", "reason")}, indent=2))
    if ok and not a.dry_run:
        model = clone(current).fit(X, y)
        joblib.dump(current, os.path.join(REGISTRY, f"triage_ml_model_before_{tag}.pkl"))   # rollback copy
        joblib.dump(model, os.path.join(REGISTRY, f"triage_ml_model_{tag}.pkl"))
        joblib.dump(model, MODEL_PATH)
        print("New model deployed; previous model kept in the registry for rollback.")


if __name__ == "__main__":
    main()
