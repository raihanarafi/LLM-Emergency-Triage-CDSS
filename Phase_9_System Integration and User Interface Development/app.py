"""
app.py - Phase 9 Streamlit UI for the LLM Emergency Triage CDSS.

All model logic lives in backend.py, so this file is only the interface.
Run on Colab with colab_launcher.ipynb, or locally with:
    PROJECT_ROOT=/path/to/repo streamlit run app.py
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backend  # noqa: E402

st.set_page_config(page_title="AI Emergency Triage CDSS", page_icon="🏥", layout="wide")
st.title("🏥 AI-Powered Emergency Department Triage & CDSS")
st.caption("Clinical decision support with explainability, safety guardrails and RAG grounding. "
           "Research prototype - not for clinical use. All outputs require clinician review.")

# ---- startup checks (shown, not hidden) --------------------------------------
USE_LLM = os.environ.get("CDSS_USE_LLM", "1") == "1"

paths = backend.check_paths()
if not all(ok for name, ok in paths.items() if USE_LLM or "LoRA" not in name):
    st.error(f"Missing files under PROJECT_ROOT = `{backend.PROJECT_ROOT}`")
    st.json(paths)
    st.stop()


@st.cache_resource(show_spinner="Loading XGBoost, MedCPT RAG index, Qwen2.5-3B and guardrails (first run takes a few minutes)...")
def load_system(use_llm: bool):
    return backend.get_pipeline(load_llm=use_llm)


try:
    load_system(USE_LLM)
except Exception as e:
    st.error(f"System failed to load: {e}")
    st.stop()

device = backend._device().upper()
mode = "Full pipeline (XGBoost + Qwen2.5-3B + RAG + guardrails)" if USE_LLM else "CPU test mode (LLM disabled)"
st.success(f"System ready - device `{device}` - {mode}")
st.divider()

# ---- inputs ------------------------------------------------------------------
col_in1, col_in2 = st.columns(2)
with col_in1:
    st.subheader("📋 Patient Demographics & Vitals")
    patient_id = st.text_input("Patient ID", value="TEST-06-ANAPHYLAXIS")
    age = st.number_input("Age", min_value=0, max_value=120, value=31)
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    arrival = st.selectbox("Arrival transport", ["WALK IN", "AMBULANCE", "UNKNOWN", "OTHER"])
    hr = st.number_input("Heart Rate (bpm)", min_value=20, max_value=250, value=135)
    sbp = st.number_input("Systolic BP (mmHg)", min_value=40, max_value=300, value=82)
with col_in2:
    dbp = st.number_input("Diastolic BP (mmHg)", min_value=20, max_value=200, value=48)
    spo2 = st.number_input("SpO2 (%)", min_value=50, max_value=100, value=89)
    rr = st.number_input("Respiratory Rate", min_value=4, max_value=70, value=32)
    temp = st.number_input("Temperature (°C)", min_value=30.0, max_value=43.0, value=36.9, step=0.1)
    pain = st.slider("Pain Score (0-10)", 0, 10, 0)

st.subheader("🗣️ Clinical Narrative / Chief Complaint")
narrative = st.text_area(
    "Enter Clinical Narrative", height=100,
    value=("31yo female ingested food containing peanuts 20 mins ago. Developed immediate lip swelling, "
           "widespread urticaria, stridor, and severe sensation of throat closing. Distressed and hypotensive."))

run = st.button("🚨 Run Clinical Triage Evaluation", type="primary", use_container_width=True)
st.divider()

# ---- results -----------------------------------------------------------------
if run:
    patient = {"patient_id": patient_id, "age": age, "gender": gender, "arrival_transport": arrival,
               "hr": hr, "sbp": sbp, "dbp": dbp, "spo2": spo2, "rr": rr, "temp": temp, "pain": pain}
    with st.spinner("Running XGBoost, Qwen2.5-3B, hybrid RAG and guardrails..."):
        result = backend.evaluate_patient(patient, narrative, load_llm=USE_LLM)

    triage = result["triage_summary"]
    cdss = result["clinical_decision_support"]
    exp = result["explainability"]
    safety = result["safety_and_guardrails"]

    st.subheader("1. Triage Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final ESI", f"ESI {triage['predicted_esi']}")
    c2.metric("XGBoost ESI", f"ESI {triage['ml_prediction']}", f"{triage['ml_confidence'] * 100:.0f}% conf.",
              delta_color="off")
    llm_esi = triage["llm_prediction"]
    c3.metric("Qwen ESI", f"ESI {llm_esi}" if llm_esi else "n/a",
              f"{triage['llm_confidence'] * 100:.0f}% conf." if llm_esi else None, delta_color="off")
    c4.metric("Models agree", "YES" if triage["agreement"] else "NO")
    c5.metric("Human review", "YES ⚠️" if triage["human_review_required"] else "NO ✅")
    if triage["human_review_reasons"]:
        st.caption("Review reasons: " + "; ".join(triage["human_review_reasons"]))

    if safety.get("vitals_override_triggered"):
        st.error("🚨 Critical vitals guardrail triggered")
        for w in safety.get("vitals_warnings", []):
            st.warning(w)

    st.subheader("2. Clinical Decision Support")
    d1, d2 = st.columns(2)
    with d1:
        st.write(f"**Risk level:** `{cdss['risk_level']}`")
        st.write("**Possible conditions:**")
        for c in cdss["possible_conditions"]:
            st.markdown(f"- {c}")
        st.write("**Recommended tests:**")
        for t in cdss["recommended_tests"]:
            st.markdown(f"- {t}")
    with d2:
        st.write("**Treatment considerations:**")
        for t in cdss["treatment_considerations"]:
            st.markdown(f"- {t}")
        if cdss["warnings"]:
            st.write("**Warnings:**")
            for w in cdss["warnings"]:
                st.markdown(f"- ⚠️ {w}")

    st.subheader("3. Explainability & Evidence")
    e1, e2 = st.columns(2)
    with e1:
        st.write("**Top XGBoost feature impacts (SHAP):**")
        for f in exp["ml_top_features"]:
            st.write(f"`{f['feature']}` = {f['value']} → **{f['impact']}**")
        st.write("**LLM clinical reasoning:**")
        st.info(exp["llm_reasoning"] or "—")
    with e2:
        st.write("**Retrieved guideline passages (hybrid RAG):**")
        if not exp["rag_citations"]:
            st.warning("No citations retrieved.")
        for cite in exp["rag_citations"]:
            with st.expander(f"📚 {cite['source']} — {cite.get('chapter') or 'Guideline'} (p. {cite.get('page')})"):
                st.write(f"**Section:** {cite.get('section_title') or '—'}")
                st.write(f"*{cite.get('snippet', '')}*")
        st.write(f"**RAG faithfulness score:** `{safety['faithfulness_score'] * 100:.1f}%`")
        st.write(f"**LLM guardrail check:** `{safety['llm_guardrail_status']}`")

    st.caption(f"Latency: {result['latency_seconds']} s")
    with st.expander("📄 Full JSON response"):
        st.json(result)
