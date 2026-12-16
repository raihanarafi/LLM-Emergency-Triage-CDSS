"""
monitoring.py - Phase 11: request logging, clinician feedback and drift monitoring.

Storage is one SQLite file (on Colab: the Drive cache folder, so it survives restarts).
Privacy by design: patient IDs are stored only as a salted SHA-256 pseudonym, and the free-text
narrative is NOT stored unless CDSS_STORE_NARRATIVE=1 (research use with de-identified data).
"""

import os
import json
import sqlite3
import hashlib
import datetime as dt
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd

VITALS = ["age", "hr", "sbp", "dbp", "spo2", "rr", "temp", "pain"]
MODEL_VERSION = os.environ.get("CDSS_MODEL_VERSION", "v1.0-colab")
MIN_DRIFT_N = 30         # drift is only scored once this many cases are logged
PSI_ALERT = 0.25          # population stability index: <0.10 stable, 0.10-0.25 moderate, >0.25 significant shift


def db_path() -> str:
    base = os.environ.get("CDSS_CACHE_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "cdss_monitoring.sqlite")


def _conn():
    c = sqlite3.connect(db_path())
    c.execute("""CREATE TABLE IF NOT EXISTS requests (
        request_id TEXT PRIMARY KEY, ts TEXT, model_version TEXT, patient_pseudonym TEXT,
        age REAL, gender TEXT, arrival TEXT, hr REAL, sbp REAL, dbp REAL, spo2 REAL, rr REAL, temp REAL, pain REAL,
        narrative_words INTEGER, narrative TEXT,
        final_esi INTEGER, ml_esi INTEGER, llm_esi INTEGER, ml_conf REAL, llm_conf REAL,
        agree INTEGER, human_review INTEGER, vitals_alert INTEGER, llm_guardrail TEXT,
        n_citations INTEGER, faithfulness REAL, latency_s REAL, risk TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS feedback (
        request_id TEXT, ts TEXT, clinician_esi INTEGER, accepted INTEGER, comment TEXT)""")
    return c


def pseudonym(patient_id: str) -> str:
    salt = os.environ.get("CDSS_ID_SALT", "ned-cdss-thesis")
    return hashlib.sha256(f"{salt}:{patient_id}".encode()).hexdigest()[:16]


def log_request(patient: Dict[str, Any], narrative: str, result: Dict[str, Any]) -> str:
    t, cd, sf = result["triage_summary"], result["clinical_decision_support"], result["safety_and_guardrails"]
    rid = hashlib.sha1(f"{dt.datetime.utcnow().isoformat()}{patient.get('patient_id')}".encode()).hexdigest()[:12]
    row = dict(request_id=rid, ts=dt.datetime.utcnow().isoformat(timespec="seconds"), model_version=MODEL_VERSION,
               patient_pseudonym=pseudonym(str(patient.get("patient_id"))),
               age=patient.get("age"), gender=patient.get("gender"), arrival=patient.get("arrival_transport"),
               **{k: patient.get(k) for k in ("hr", "sbp", "dbp", "spo2", "rr", "temp", "pain")},
               narrative_words=len((narrative or "").split()),
               narrative=narrative if os.environ.get("CDSS_STORE_NARRATIVE") == "1" else None,
               final_esi=t["predicted_esi"], ml_esi=t["ml_prediction"], llm_esi=t.get("llm_prediction"),
               ml_conf=t.get("ml_confidence"), llm_conf=t.get("llm_confidence"), agree=int(bool(t.get("agreement"))),
               human_review=int(bool(t["human_review_required"])), vitals_alert=int(bool(sf.get("vitals_override_triggered"))),
               llm_guardrail=sf.get("llm_guardrail_status"), n_citations=len(result.get("rag_passages") or []),
               faithfulness=sf.get("faithfulness_score"), latency_s=result.get("latency_seconds"), risk=cd.get("risk_level"))
    with _conn() as c:
        c.execute(f"INSERT INTO requests ({','.join(row)}) VALUES ({','.join('?' * len(row))})", list(row.values()))
    return rid


def log_feedback(request_id: str, clinician_esi: Optional[int], accepted: bool, comment: str = "") -> None:
    with _conn() as c:
        c.execute("INSERT INTO feedback VALUES (?,?,?,?,?)",
                  (request_id, dt.datetime.utcnow().isoformat(timespec="seconds"),
                   None if clinician_esi is None else int(clinician_esi), int(accepted), comment[:500]))


def load() -> Dict[str, pd.DataFrame]:
    with _conn() as c:
        return {"requests": pd.read_sql("SELECT * FROM requests", c, parse_dates=["ts"]),
                "feedback": pd.read_sql("SELECT * FROM feedback", c, parse_dates=["ts"])}


# ---- drift --------------------------------------------------------------------------------------
def reference_vitals(project_root: str) -> pd.DataFrame:
    """Training-time distribution: the MIETIC cases the triage model was built on (temperature in °C)."""
    path = os.path.join(project_root, "Phase 1: Requirement Analysis and System Design", "dataset",
                        "MIETIC-validate-samples.csv")
    v = pd.read_csv(path, encoding="utf-8-sig")
    num = lambda s: pd.to_numeric(s, errors="coerce")
    return pd.DataFrame({"age": num(v.age), "hr": num(v.heartrate), "sbp": num(v.sbp), "dbp": num(v.dbp),
                         "spo2": num(v.o2sat), "rr": num(v.resprate), "temp": (num(v.temperature) - 32) / 1.8,
                         "pain": num(v.pain)})


def psi(reference: pd.Series, current: pd.Series, bins: int = 5) -> Optional[float]:
    """Population stability index with quantile bins from the reference data."""
    ref, cur = reference.dropna().astype(float), current.dropna().astype(float)
    if len(ref) < 10 or len(cur) < MIN_DRIFT_N or ref.nunique() < 3:
        return None                      # too few cases: empty bins would inflate PSI
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    # add-0.5 smoothing so an empty bin does not dominate the index
    rc, cc = np.histogram(ref, edges)[0] + 0.5, np.histogram(cur, edges)[0] + 0.5
    r, c = rc / rc.sum(), cc / cc.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(project_root: str, requests: pd.DataFrame) -> pd.DataFrame:
    ref = reference_vitals(project_root)
    rows = []
    for k in VITALS:
        val = psi(ref[k], requests[k]) if k in requests else None
        status = "not enough data" if val is None else ("ALERT: significant shift" if val > PSI_ALERT
                                                        else "moderate shift" if val > 0.10 else "stable")
        rows.append({"feature": k, "reference_median": float(ref[k].median()),
                     "current_median": float(requests[k].median()) if k in requests and requests[k].notna().any() else None,
                     "PSI": None if val is None else round(val, 3), "status": status})
    return pd.DataFrame(rows)


def summary(requests: pd.DataFrame, feedback: pd.DataFrame) -> Dict[str, Any]:
    if requests.empty:
        return {"requests": 0}
    fb = feedback.merge(requests[["request_id", "final_esi"]], on="request_id", how="left")
    corrected = fb[fb.clinician_esi.notna()]
    return {
        "requests": int(len(requests)),
        "esi_distribution": requests.final_esi.value_counts().sort_index().to_dict(),
        "ml_llm_disagreement_rate": float(1 - requests.agree.mean()),
        "human_review_rate": float(requests.human_review.mean()),
        "vitals_alert_rate": float(requests.vitals_alert.mean()),
        "median_latency_s": float(requests.latency_s.median()),
        "p95_latency_s": float(requests.latency_s.quantile(0.95)),
        "cases_with_citations": float((requests.n_citations > 0).mean()),
        "feedback_count": int(len(feedback)),
        "clinician_acceptance_rate": float(feedback.accepted.mean()) if len(feedback) else None,
        "clinician_corrections": int(len(corrected)),
        "under_triage_in_corrections": int((corrected.final_esi > corrected.clinician_esi).sum()),
    }
