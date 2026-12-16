"""
api.py - Phase 11 REST service for the CDSS (production-style split: this API does inference,
the Streamlit UI or any hospital system is a client).

Run:  PROJECT_ROOT=/path/to/repo uvicorn api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

import os
import sys
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PROJECT_ROOT") or os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "Phase_9_System Integration and User Interface Development"))
sys.path.insert(0, HERE)
import backend      # noqa: E402
import monitoring   # noqa: E402

USE_LLM = os.environ.get("CDSS_USE_LLM", "1") == "1"
app = FastAPI(title="LLM Emergency Triage CDSS", version=monitoring.MODEL_VERSION,
              description="Research prototype for decision support only. Every output needs clinician review.")


class Patient(BaseModel):
    patient_id: str = Field(..., examples=["PT-0001"])
    narrative: str = Field(..., min_length=10)
    age: Optional[float] = None
    gender: Optional[str] = Field(None, examples=["Female"])
    arrival_transport: Optional[str] = Field("WALK IN", examples=["WALK IN", "AMBULANCE"])
    hr: Optional[float] = None
    sbp: Optional[float] = None
    dbp: Optional[float] = None
    spo2: Optional[float] = None
    rr: Optional[float] = None
    temp: Optional[float] = Field(None, description="Celsius")
    pain: Optional[float] = None


class Feedback(BaseModel):
    request_id: str
    accepted: bool
    clinician_esi: Optional[int] = Field(None, ge=1, le=5)
    comment: str = ""


@app.on_event("startup")
def _load():
    backend.get_pipeline(load_llm=USE_LLM)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": monitoring.MODEL_VERSION, "llm": USE_LLM,
            "device": backend._device(), "paths": backend.check_paths()}


@app.post("/triage")
def triage(p: Patient):
    patient = p.model_dump(exclude={"narrative"})
    result = backend.evaluate_patient(patient, p.narrative, load_llm=USE_LLM)
    result["request_id"] = monitoring.log_request(patient, p.narrative, result)
    return result


@app.post("/feedback")
def feedback(f: Feedback):
    if not f.accepted and f.clinician_esi is None:
        raise HTTPException(422, "A correction needs clinician_esi")
    monitoring.log_feedback(f.request_id, f.clinician_esi, f.accepted, f.comment)
    return {"status": "recorded"}


@app.get("/metrics")
def metrics():
    d = monitoring.load()
    return {"summary": monitoring.summary(d["requests"], d["feedback"]),
            "drift": monitoring.drift_report(ROOT, d["requests"]).to_dict("records")}
