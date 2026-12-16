"""Phase 11 monitoring dashboard: usage, safety signals, latency, clinician feedback and data drift."""
import os
import sys

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import backend  # noqa: E402
sys.path.insert(0, os.path.join(backend.PROJECT_ROOT, "Phase_11_Deployment_Monitoring_and_Continuous_Learning"))
import monitoring  # noqa: E402

st.set_page_config(page_title="CDSS monitoring", page_icon="📈", layout="wide")
st.title("📈 System monitoring")
st.caption(f"Model version `{monitoring.MODEL_VERSION}` · log: `{monitoring.db_path()}` · patient IDs stored only as "
           "pseudonyms; narratives not stored.")

d = monitoring.load()
req, fb = d["requests"], d["feedback"]
if req.empty:
    st.info("No requests logged yet. Run a few patients on the main page.")
    st.stop()

s = monitoring.summary(req, fb)
c = st.columns(5)
c[0].metric("Requests", s["requests"])
c[1].metric("Model disagreement", f"{s['ml_llm_disagreement_rate']:.0%}")
c[2].metric("Sent for human review", f"{s['human_review_rate']:.0%}")
c[3].metric("Median latency", f"{s['median_latency_s']:.1f} s", f"p95 {s['p95_latency_s']:.1f} s", delta_color="off")
c[4].metric("Clinician acceptance", "—" if s["clinician_acceptance_rate"] is None else f"{s['clinician_acceptance_rate']:.0%}",
            f"{s['clinician_corrections']} corrections", delta_color="off")

left, right = st.columns(2)
with left:
    st.subheader("Final ESI distribution")
    dist = req.final_esi.value_counts().reindex(range(1, 6), fill_value=0)
    st.bar_chart(pd.DataFrame({"cases": dist.values}, index=[f"ESI {i}" for i in dist.index]), color="#257de0", height=240)
with right:
    st.subheader("Requests per day")
    daily = req.set_index("ts").resample("D").size()
    st.line_chart(pd.DataFrame({"requests": daily}), color="#257de0", height=240)

st.subheader("Data drift against the training data")
st.caption("Population stability index (PSI) per input: below 0.10 stable, 0.10-0.25 moderate, above 0.25 an alert "
           "that the model may need review or retraining. Needs at least 30 logged cases.")
dr = monitoring.drift_report(backend.PROJECT_ROOT, req)
alerts = dr[dr.status.str.startswith("ALERT")]
if len(alerts):
    st.error("Drift alert: " + ", ".join(alerts.feature))
st.dataframe(dr, hide_index=True, use_container_width=True)

if s["under_triage_in_corrections"]:
    st.warning(f"{s['under_triage_in_corrections']} clinician corrections were cases the system under-triaged. "
               "Review these first.")
st.subheader("Recent requests")
st.dataframe(req.sort_values("ts", ascending=False).head(50).drop(columns=["narrative", "patient_pseudonym"]),
             hide_index=True, use_container_width=True)
