"""
app.py - Phase 9 Streamlit UI for the LLM Emergency Triage CDSS.

All model logic lives in backend.py; this file is only the interface.
Run on Colab with colab_launcher.ipynb, or locally with:
    PROJECT_ROOT=/path/to/repo streamlit run app.py
"""

import os
import re
import sys
import time

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backend  # noqa: E402
sys.path.insert(0, os.path.join(backend.PROJECT_ROOT, "Phase_11_Deployment_Monitoring_and_Continuous_Learning"))
try:
    import monitoring  # Phase 11: request log, feedback, drift
except Exception:      # the UI still works without monitoring
    monitoring = None

st.set_page_config(page_title="AI Emergency Triage CDSS", page_icon="🏥", layout="wide")

USE_LLM = os.environ.get("CDSS_USE_LLM", "1") == "1"

ESI_MEANING = {
    1: ("Immediate life-saving intervention needed", "#b42318"),
    2: ("High risk, confused/lethargic, or severe pain/distress", "#c4320a"),
    3: ("Stable, needs two or more resources", "#b54708"),
    4: ("Stable, needs one resource", "#027a48"),
    5: ("Stable, needs no resources", "#175cd3"),
}
FEATURE_LABELS = {  # SHAP feature -> (label, patient key, unit)
    "age": ("Age", "age", "years"), "temperature": ("Temperature", "temp", "°C"),
    "heartrate": ("Heart rate", "hr", "bpm"), "resprate": ("Respiratory rate", "rr", "/min"),
    "o2sat": ("SpO2", "spo2", "%"), "sbp": ("Systolic BP", "sbp", "mmHg"), "dbp": ("Diastolic BP", "dbp", "mmHg"),
    "pain": ("Pain score", "pain", "/10"), "gender_M": ("Gender", "gender", ""),
    "arrival_transport_WALK IN": ("Arrival", "arrival_transport", ""),
    "arrival_transport_UNKNOWN": ("Arrival", "arrival_transport", ""),
}

# ---- example cases -------------------------------------------------------------------------
DEMO_CASES = {
    "Demo: peanut anaphylaxis": dict(
        age=31, gender="Female", arrival_transport="WALK IN", hr=135, sbp=82, dbp=48, spo2=89, rr=32, temp=36.9,
        pain=None, narrative="31-year-old female ate food containing peanuts 20 minutes ago. Immediate lip swelling, "
                             "widespread urticaria, stridor and a severe sensation of throat closing. Distressed and "
                             "hypotensive.", expert_esi=None),
    "Demo: ankle sprain (Test Case 1)": dict(
        age=24, gender="Male", arrival_transport="WALK IN", hr=72, sbp=118, dbp=76, spo2=99, rr=14, temp=36.6,
        pain=5, narrative="24-year-old male twisted his right ankle playing football 2 hours ago. Swelling over the "
                          "lateral malleolus, able to bear weight with pain. No other injuries.", expert_esi=4),
}


@st.cache_data
def mietic_cases() -> dict:
    """Expert-confirmed MIETIC cases (label kept by the 3-expert panel), with temperatures in °C."""
    path = os.path.join(backend.PHASE1_DATA_DIR, "MIETIC-validate-samples.csv")
    v = pd.read_csv(path, encoding="utf-8-sig")
    out = {}
    num = lambda x: None if pd.isna(pd.to_numeric(x, errors="coerce")) else float(pd.to_numeric(x, errors="coerce"))
    for i, r in v.iterrows():
        if str(r["Final Decision"]).strip().upper() != "RETAIN":
            continue
        t = num(r["temperature"])
        out[f"MIETIC-{i:02d} · expert ESI {int(r['acuity'])} · {str(r['chiefcomplaint'])[:40]}"] = dict(
            age=num(r["age"]), gender="Male" if str(r["gender"]).upper().startswith("M") else "Female",
            arrival_transport=str(r["arrival_transport"]).upper(), hr=num(r["heartrate"]), sbp=num(r["sbp"]),
            dbp=num(r["dbp"]), spo2=num(r["o2sat"]), rr=num(r["resprate"]),
            temp=None if t is None else round(backend.f_to_c(t), 1), pain=num(r["pain"]),
            narrative=str(r["tiragecase"]), expert_esi=int(r["acuity"]))
    return out


FIELDS = ["age", "gender", "arrival_transport", "hr", "sbp", "dbp", "spo2", "rr", "temp", "pain", "narrative"]


def load_case(case: dict, case_name: str):
    for k in FIELDS:
        st.session_state[f"f_{k}"] = case.get(k)
    if case.get("age") is not None:
        st.session_state["f_age"] = int(case["age"])
    st.session_state["f_patient_id"] = case_name.split(" · ")[0] if case_name.startswith("MIETIC") else \
        "DEMO-" + re.sub(r"\W+", "-", case_name.split(":")[1].strip()).upper()[:20]
    st.session_state["expert_esi"] = case.get("expert_esi")
    st.session_state.pop("result", None)


def clear_form():
    for k in FIELDS:
        st.session_state[f"f_{k}"] = None
    st.session_state["f_gender"] = "Female"
    st.session_state["f_arrival_transport"] = "WALK IN"
    st.session_state["f_narrative"] = ""
    st.session_state["f_patient_id"] = f"PT-{time.strftime('%Y%m%d-%H%M%S')}"
    st.session_state["expert_esi"] = None
    st.session_state.pop("result", None)


if "f_patient_id" not in st.session_state:
    clear_form()

# ---- startup checks ----------------------------------------------------------------------------
paths = backend.check_paths()
if not all(ok for name, ok in paths.items() if USE_LLM or "LoRA" not in name):
    st.error(f"Missing files under PROJECT_ROOT = `{backend.PROJECT_ROOT}`")
    st.json(paths)
    st.stop()


@st.cache_resource(show_spinner="Loading XGBoost, MedCPT search index, Qwen2.5-3B and guardrails "
                                "(first start takes a few minutes)...")
def load_system(use_llm: bool):
    return backend.get_pipeline(load_llm=use_llm)


try:
    load_system(USE_LLM)
except Exception as e:
    st.error(f"System failed to load: {e}")
    st.stop()

# ---- sidebar: case loader ---------------------------------------------------------------------
with st.sidebar:
    st.header("Patient cases")
    options = ["— New patient —"] + list(DEMO_CASES) + list(mietic_cases())
    choice = st.selectbox("Load a case", options, help="MIETIC cases are real de-identified ED cases whose ESI "
                                                       "label was confirmed by a 3-expert panel.")
    c1, c2 = st.columns(2)
    if c1.button("Load", use_container_width=True, disabled=choice == options[0]):
        load_case({**DEMO_CASES, **mietic_cases()}[choice], choice)
        st.rerun()
    if c2.button("Clear form", use_container_width=True):
        clear_form()
        st.rerun()
    st.divider()
    st.caption(f"Device: `{backend._device().upper()}`")
    st.caption("Mode: full pipeline (XGBoost + Qwen2.5-3B + RAG + guardrails)" if USE_LLM
               else "Mode: CPU test (LLM disabled)")
    st.caption("Research prototype for decision support only. Every output needs clinician review.")

# ---- header + form ----------------------------------------------------------------------------
st.title("🏥 AI Emergency Triage & Clinical Decision Support")
st.caption("Enter a patient, or load one from the sidebar. Leave a vital sign empty if it was not recorded.")

with st.form("patient_form"):
    st.subheader("Patient")
    a, b, c, d = st.columns([1.4, 0.8, 1, 1.2])
    a.text_input("Patient ID", key="f_patient_id", help="Any identifier; a new one is generated for each new patient.")
    b.number_input("Age (years)", min_value=0, max_value=120, step=1, key="f_age", placeholder="e.g. 45")
    c.selectbox("Gender", ["Female", "Male"], key="f_gender")
    d.selectbox("Arrival", ["WALK IN", "AMBULANCE", "UNKNOWN", "OTHER"], key="f_arrival_transport")

    st.subheader("Vital signs at triage")
    v = st.columns(4)
    v[0].number_input("Heart rate (bpm)", min_value=20.0, max_value=250.0, step=1.0, key="f_hr", placeholder="not recorded")
    v[1].number_input("Systolic BP (mmHg)", min_value=40.0, max_value=300.0, step=1.0, key="f_sbp", placeholder="not recorded")
    v[2].number_input("Diastolic BP (mmHg)", min_value=20.0, max_value=200.0, step=1.0, key="f_dbp", placeholder="not recorded")
    v[3].number_input("SpO2 (%)", min_value=50.0, max_value=100.0, step=1.0, key="f_spo2", placeholder="not recorded")
    v = st.columns(4)
    v[0].number_input("Respiratory rate (/min)", min_value=4.0, max_value=70.0, step=1.0, key="f_rr", placeholder="not recorded")
    v[1].number_input("Temperature (°C)", min_value=30.0, max_value=43.0, step=0.1, format="%.1f", key="f_temp", placeholder="not recorded")
    v[2].number_input("Pain (0-10)", min_value=0.0, max_value=10.0, step=1.0, key="f_pain", placeholder="not recorded")

    st.subheader("Clinical narrative")
    st.text_area("Presenting complaint, history and findings in free text", key="f_narrative", height=130,
                 placeholder="e.g. 58-year-old man with 40 minutes of crushing central chest pain radiating to the "
                             "left arm, sweating and nausea. History of hypertension and smoking.")
    submitted = st.form_submit_button("🚨 Run triage evaluation", type="primary", use_container_width=True)

if submitted:
    narrative = (st.session_state["f_narrative"] or "").strip()
    if len(narrative.split()) < 5:
        st.warning("Please enter a clinical narrative of at least a few words: the language model triages from it.")
    else:
        patient = {"patient_id": st.session_state["f_patient_id"] or f"PT-{time.strftime('%H%M%S')}",
                   **{k: st.session_state[f"f_{k}"] for k in FIELDS if k != "narrative"}}
        with st.spinner("Running XGBoost, Qwen2.5-3B, guideline search and safety checks..."):
            res = backend.evaluate_patient(patient, narrative, load_llm=USE_LLM)
            try:
                res["request_id"] = monitoring.log_request(patient, narrative, res) if monitoring else None
            except Exception as e:
                res["request_id"] = None
                st.caption(f"Monitoring log unavailable: {e}")
            st.session_state["result"] = (patient, res)

# ---- results ----------------------------------------------------------------------------------
if "result" in st.session_state:
    patient, result = st.session_state["result"]
    tri, cdss = result["triage_summary"], result["clinical_decision_support"]
    exp, safety = result["explainability"], result["safety_and_guardrails"]
    llm_info = result.get("llm_details") or {}
    final = tri["predicted_esi"]
    meaning, colour = ESI_MEANING[final]
    expert = st.session_state.get("expert_esi")

    st.divider()
    st.subheader(f"Result for {result['patient_id']}")
    left, right = st.columns([1.1, 2])
    with left:
        st.markdown(f"""<div style="border-left:8px solid {colour};padding:12px 18px;border-radius:6px;
                    background:rgba(0,0,0,0.03)"><div style="font-size:0.9rem;opacity:0.7">Final triage level</div>
                    <div style="font-size:2.6rem;font-weight:700;color:{colour};line-height:1.1">ESI {final}</div>
                    <div style="font-size:0.95rem">{meaning}</div></div>""", unsafe_allow_html=True)
        if expert:
            match = "matches" if expert == final else ("is MORE urgent than" if final < expert else "is LESS urgent than")
            st.caption(f"Expert-confirmed ESI for this case: **ESI {expert}**. The system {match} the expert.")
        st.caption(f"Latency: {result['latency_seconds']} s")
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("XGBoost (vitals only)", f"ESI {tri['ml_prediction']}", f"{tri['ml_confidence']:.0%} probability",
                  delta_color="off")
        q = tri["llm_prediction"]
        m2.metric("Qwen (narrative + vitals)", f"ESI {q}" if q else "n/a",
                  f"{tri['llm_confidence']:.0%} probability" if q else None, delta_color="off")
        m3.metric("Human review", "Required" if tri["human_review_required"] else "Not flagged")
        probs = llm_info.get("esi_probabilities")
        if probs:
            st.caption("Qwen's probability for each ESI level")
            st.bar_chart(pd.DataFrame({"probability": [probs[str(k)] for k in range(1, 6)]},
                                      index=[f"ESI {k}" for k in range(1, 6)]), height=150, color="#257de0")
        if q and q != tri["ml_prediction"]:
            st.info(f"**Why the models differ:** XGBoost sees only vital signs, age, gender and arrival mode, and "
                    f"was trained on 50 cases. Qwen reads the full narrative. The system takes the **more urgent** "
                    f"level (ESI {final}) and asks for human review.")
    if tri["human_review_reasons"]:
        st.caption("Review reasons: " + "; ".join(tri["human_review_reasons"]))

    if safety.get("vitals_warnings"):
        with st.expander(f"🚨 Vital-sign alerts ({len(safety['vitals_warnings'])})", expanded=True):
            for w in safety["vitals_warnings"]:
                (st.error if w.upper().startswith("CRITICAL") else st.warning)(w)

    st.subheader("Clinical decision support")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**Risk level:** `{cdss['risk_level']}`")
        st.markdown("**Possible conditions**")
        for x in cdss["possible_conditions"] or ["—"]:
            st.markdown(f"- {x}")
    with c2:
        st.markdown("**Recommended tests**")
        for x in cdss["recommended_tests"] or ["None suggested"]:
            st.markdown(f"- {x}")
    with c3:
        st.markdown("**Treatment considerations**")
        for x in cdss["treatment_considerations"] or ["—"]:
            st.markdown(f"- {x}")
    if cdss["warnings"]:
        st.markdown("**Warnings:** " + " · ".join(f"⚠️ {w}" for w in cdss["warnings"]))

    st.subheader("Why: explanations and evidence")
    e1, e2 = st.columns([1, 1.25])
    with e1:
        st.markdown(f"**What drove the XGBoost result (SHAP)**: toward or away from its prediction, "
                    f"ESI {tri['ml_prediction']}")
        for f in exp["ml_top_features"]:
            label, key, unit = FEATURE_LABELS.get(f["feature"], (f["feature"], None, ""))
            val = patient.get(key) if key else f.get("value")
            shown = "not recorded" if val is None else (f"{val:g} {unit}".strip() if isinstance(val, (int, float)) else val)
            m = re.search(r"\(([+-][\d.]+)\)", str(f["impact"]))
            num = float(m.group(1)) if m else 0.0
            arrow = "toward" if num > 0 else "away from"
            st.markdown(f"- **{label}** = {shown} → pushes **{arrow}** ESI {tri['ml_prediction']} ({num:+.2f})")
        st.markdown("**Qwen's clinical reasoning**")
        st.info(exp["llm_reasoning"] or "—")
    with e2:
        st.markdown("**Guideline passages retrieved for this patient**")
        if result.get("rag_search_query"):
            st.caption(f"Search query written from the narrative: *{result['rag_search_query']}*")
        passages = result.get("rag_passages") or []
        if not passages:
            st.warning("No guideline passages retrieved.")
        for i, p in enumerate(passages, 1):
            where = " · ".join(x for x in (p.get("chapter"), p.get("section_title")) if x)
            st.markdown(f"**{i}. {p['book']}**, p. {p['page_number']}  \n"
                        f"<span style='opacity:0.75'>{where}</span>", unsafe_allow_html=True)
            st.markdown("> " + (p.get("excerpt") or "").replace("\n", " "))
            with st.expander("Full passage"):
                for line in (p.get("passage") or "").splitlines():
                    st.markdown(("- " + line) if " — " in line else line)
        st.caption(f"Grounding (share of the reasoning supported by these passages): "
                   f"{safety['faithfulness_score']:.0%} · LLM safety check: {safety['llm_guardrail_status']}")

    if monitoring and result.get("request_id"):
        st.subheader("Clinician feedback")
        with st.form("feedback_form"):
            f1, f2, f3 = st.columns([1.2, 1, 2])
            verdict = f1.radio("Is the final ESI correct?", ["Accept", "Correct it"], horizontal=True)
            corr = f2.selectbox("Correct ESI", [1, 2, 3, 4, 5], index=final - 1)
            note = f3.text_input("Comment (optional)")
            if st.form_submit_button("Save feedback"):
                monitoring.log_feedback(result["request_id"], None if verdict == "Accept" else corr,
                                        verdict == "Accept", note)
                st.success("Feedback saved. Corrections are used for retraining only after the safety gate.")

    with st.expander("Full JSON response"):
        st.json(result)
