"""
phase10_eval.py - Phase 10: Testing, Evaluation and Clinical Validation.

Used by phase10_evaluation.ipynb. Everything except the Qwen runs works on CPU.

Data: MIETIC-validate-samples.csv (50 MIMIC-IV-ED cases).
  * label          = `acuity` (ESI 1-5)
  * expert set     = cases where the 3-expert panel's `Final Decision` is RETAIN (n = 36):
                     the label was confirmed. These are the primary test set.
  * all 50 cases   = secondary analysis.

Systems compared (RQ I, RQ II, RQ III):
  1. NEWS2 rule baseline   - conventional early-warning score mapped to ESI
  2. XGBoost (LOOCV)       - leave-one-out cross-validation; the deployed model was trained on all
                             50 cases, so testing it on them would measure training fit only
  3. Qwen, narrative only  - vitals removed from the narrative            (RQ II ablation)
  4. Qwen, narrative+vitals- one uniform vitals sentence appended          (RQ II)
  5. Full pipeline (LOOCV) - Phase 8 rule: the more urgent of XGBoost(LOOCV) and Qwen
"""

import os
import re
import json
import time
from typing import Dict, Any, List, Optional, Callable

import numpy as np
import pandas as pd

ESI_LEVELS = [1, 2, 3, 4, 5]

# =============================================================================
# DATA
# =============================================================================
_VITAL_SENTENCE = re.compile(
    r"[^.]*\b(?:vital signs?|BP\s*\d|blood pressure|HR\s*\d|heart rate|RR\s*\d|SpO2|O2 sat|temperature\s*\d|"
    r"pain (?:score|rated|of)\b)[^.]*\.", re.IGNORECASE)


_INLINE_VITAL = re.compile(
    r"\s*(?:with\s+)?\b(?:BP|blood pressure|HR|heart rate|RR|SpO2)\s*(?:at|of|was|is|:)?\s*\d{2,3}(?:/\d{2,3})?%?",
    re.IGNORECASE)


def strip_vitals(narrative: str) -> str:
    """Remove sentences that report vital signs, so the narrative-only condition really has no vitals."""
    out = _VITAL_SENTENCE.sub("", str(narrative or ""))
    out = _INLINE_VITAL.sub("", out)        # e.g. "urgency with BP at 180/104, headache" keeps the rest
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([,.])", r"\1", out)).strip()


def f_to_c(f):
    return None if f is None else (float(f) - 32) / 1.8


def _num(x):
    v = pd.to_numeric(x, errors="coerce")
    return None if pd.isna(v) else float(v)


def load_cases(project_root: str) -> pd.DataFrame:
    path = os.path.join(project_root, "Phase 1: Requirement Analysis and System Design", "dataset",
                        "MIETIC-validate-samples.csv")
    v = pd.read_csv(path, encoding="utf-8-sig")
    v.columns = [c.replace("﻿", "").replace("锘", "") for c in v.columns]
    df = pd.DataFrame({
        "case_id": [f"MIETIC-{i:02d}" for i in range(len(v))],
        "subject_id": v.get("subject_id", v.columns[0]),
        "esi_true": v["acuity"].astype(int),
        "expert_retained": v["Final Decision"].astype(str).str.upper().str.strip().eq("RETAIN"),
        "narrative": v["tiragecase"].astype(str),
        "age": v["age"].map(_num),
        "gender": v["gender"].astype(str),
        "arrival_transport": v["arrival_transport"].astype(str).str.upper(),
        "hr": v["heartrate"].map(_num), "sbp": v["sbp"].map(_num), "dbp": v["dbp"].map(_num),
        "spo2": v["o2sat"].map(_num), "rr": v["resprate"].map(_num),
        "temp": v["temperature"].map(_num).map(lambda t: None if t is None else f_to_c(t)),  # data is in F
        "pain": v["pain"].map(_num),
        "resources_used": v.get("resources_used"),
    })
    df["narrative_no_vitals"] = df["narrative"].map(strip_vitals)
    df["age_group"] = pd.cut(df["age"], [0, 40, 65, 200], labels=["<40", "40-65", ">65"], right=False)
    return df


def patient_dict(row) -> Dict[str, Any]:
    keys = ["age", "gender", "arrival_transport", "hr", "sbp", "dbp", "spo2", "rr", "temp", "pain"]
    p = {k: (None if pd.isna(row[k]) else row[k]) if not isinstance(row[k], str) else row[k] for k in keys}
    p["patient_id"] = row["case_id"]
    return p


# =============================================================================
# METRICS
# =============================================================================
def triage_metrics(y_true, y_pred) -> Dict[str, Any]:
    """Accuracy, macro-F1, quadratic weighted kappa, under/over-triage. Missing predictions count as errors."""
    from sklearn.metrics import f1_score, cohen_kappa_score
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray([np.nan if p is None else p for p in y_pred], dtype=float)
    valid = ~np.isnan(y_pred)
    yt, yp = y_true[valid].astype(int), y_pred[valid].astype(int)
    n = len(y_true)
    high = y_true <= 2
    under = (y_pred > y_true) & valid                       # predicted LESS urgent than true = unsafe
    out = {
        "n": int(n),
        "n_valid": int(valid.sum()),
        "accuracy": float((yp == yt).sum() / n),
        "within_1_level": float((np.abs(yp - yt) <= 1).sum() / n),
        "macro_f1": float(f1_score(yt, yp, labels=ESI_LEVELS, average="macro", zero_division=0)) if valid.any() else 0.0,
        "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic", labels=ESI_LEVELS)) if valid.sum() > 1 else float("nan"),
        "under_triage_rate": float(under.sum() / n),
        "over_triage_rate": float(((y_pred < y_true) & valid).sum() / n),
        "under_triage_esi1_2": float(under[high].sum() / max(high.sum(), 1)),
        # safety measure: an ESI 1-2 patient is MISSED if under-triaged OR given no answer at all
        "missed_esi1_2": float((under | ~valid)[high].sum() / max(high.sum(), 1)),
        "no_output_rate": float((~valid).sum() / n),
        "n_esi1_2": int(high.sum()),
    }
    return out


def bootstrap_ci(y_true, y_pred, metric="accuracy", n_boot=2000, seed=0):
    """95% bootstrap confidence interval for a metric (important with small n)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred, dtype=object)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(triage_metrics(y_true[idx], list(y_pred[idx]))[metric])
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def confusion(y_true, y_pred) -> pd.DataFrame:
    cm = pd.DataFrame(0, index=[f"true {e}" for e in ESI_LEVELS], columns=[f"pred {e}" for e in ESI_LEVELS] + ["none"])
    for t, p in zip(y_true, y_pred):
        col = "none" if p is None or (isinstance(p, float) and np.isnan(p)) else f"pred {int(p)}"
        cm.loc[f"true {int(t)}", col] += 1
    return cm


def expected_calibration_error(confidences, correct, n_bins=10) -> float:
    conf, corr = np.asarray(confidences, float), np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(ece)


# =============================================================================
# BASELINE: NEWS2 (conventional scoring, RQ I)
# =============================================================================
def news2(p: Dict[str, Any]) -> Optional[int]:
    """NEWS2 (Royal College of Physicians, 2017). Consciousness assumed Alert, no supplemental O2 (not recorded)."""
    def band(v, rules):
        if v is None:
            return 0
        for cond, pts in rules:
            if cond(v):
                return pts
        return 0
    if all(p.get(k) is None for k in ("rr", "spo2", "sbp", "hr", "temp")):
        return None
    s = 0
    s += band(p.get("rr"), [(lambda v: v <= 8, 3), (lambda v: v <= 11, 1), (lambda v: v <= 20, 0),
                            (lambda v: v <= 24, 2), (lambda v: True, 3)])
    s += band(p.get("spo2"), [(lambda v: v <= 91, 3), (lambda v: v <= 93, 2), (lambda v: v <= 95, 1)])
    s += band(p.get("sbp"), [(lambda v: v <= 90, 3), (lambda v: v <= 100, 2), (lambda v: v <= 110, 1),
                             (lambda v: v <= 219, 0), (lambda v: True, 3)])
    s += band(p.get("hr"), [(lambda v: v <= 40, 3), (lambda v: v <= 50, 1), (lambda v: v <= 90, 0),
                            (lambda v: v <= 110, 1), (lambda v: v <= 130, 2), (lambda v: True, 3)])
    s += band(p.get("temp"), [(lambda v: v <= 35.0, 3), (lambda v: v <= 36.0, 1), (lambda v: v <= 38.0, 0),
                              (lambda v: v <= 39.0, 1), (lambda v: True, 2)])
    return s


def news2_to_esi(score: Optional[int], p: Dict[str, Any]) -> Optional[int]:
    """
    Mapping used as the conventional baseline (stated in the thesis as an assumption):
      NEWS2 >= 7 -> ESI 1 (emergency response), 5-6 -> ESI 2 (urgent), 1-4 -> ESI 3, 0 -> ESI 4.
    A single parameter scoring 3 ("red score") is at least ESI 2, as NEWS2 guidance escalates it.
    """
    if score is None:
        return None
    red = any(news2({k: (p.get(k) if k == key else None) for k in ("rr", "spo2", "sbp", "hr", "temp")}) == 3
              for key in ("rr", "spo2", "sbp", "hr", "temp") if p.get(key) is not None)
    esi = 1 if score >= 7 else 2 if score >= 5 else 3 if score >= 1 else 4
    return min(esi, 2) if red else esi


# =============================================================================
# XGBOOST: leave-one-out cross-validation (honest estimate)
# =============================================================================
def xgb_loocv(project_root: str, features: List[str], model_path: str,
              drop_frac: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """
    Retrain the deployed XGBoost configuration 50 times, each time leaving one case out.
    drop_frac > 0 hides that share of the 8 vital/continuous values in the TEST case
    (set to 0 = the training median after standardisation, as Phase 3 filled gaps) - robustness test.
    """
    import joblib
    from sklearn.base import clone
    pre = pd.read_csv(os.path.join(project_root, "Phase 3: Data Preprocessing and Standardization",
                                   "preprocessed_dataset.csv"))
    X = pre[features].astype(float).values
    y = pre["acuity"].astype(int).values - 1
    base = joblib.load(model_path)
    rng = np.random.default_rng(seed)
    cont_idx = [features.index(c) for c in ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]
                if c in features]
    preds, confs, probs = [], [], []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = clone(base)
        m.fit(X[tr], y[tr])
        x = X[i:i + 1].copy()
        if drop_frac > 0:
            k = int(round(drop_frac * len(cont_idx)))
            for j in rng.choice(cont_idx, size=k, replace=False):
                x[0, j] = 0.0
        pr = m.predict_proba(x)[0]
        full = np.zeros(5)
        full[m.classes_.astype(int)] = pr
        preds.append(int(np.argmax(full)) + 1)
        confs.append(float(full.max()))
        probs.append(full.round(4).tolist())
    return pd.DataFrame({"row": np.arange(len(y)), "esi_true": y + 1, "xgb_cv_pred": preds,
                         "xgb_cv_conf": confs, "xgb_cv_probs": probs})


# =============================================================================
# QWEN RUNS (GPU) with resume, so a Colab disconnect loses nothing
# =============================================================================
def run_cases(df: pd.DataFrame, fn: Callable[[pd.Series], Dict[str, Any]], out_csv: str,
              label: str = "") -> pd.DataFrame:
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
    done_ids = set(done["case_id"]) if len(done) else set()
    rows = done.to_dict("records") if len(done) else []
    todo = df[~df["case_id"].isin(done_ids)]
    t_start = time.time()
    for k, (_, row) in enumerate(todo.iterrows(), 1):
        t0 = time.time()
        try:
            res = fn(row)
        except Exception as e:                                   # one failure must not stop the run
            res = {"error": str(e)[:300]}
        res.update({"case_id": row["case_id"], "seconds": round(time.time() - t0, 2)})
        rows.append({k2: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k2, v in res.items()})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        eta = (time.time() - t_start) / k * (len(todo) - k)
        print(f"\r{label} {len(done_ids) + k}/{len(df)} done, about {eta / 60:.0f} min left   ", end="")
    print()
    return pd.DataFrame(rows)


def summary_table(results: Dict[str, pd.Series], y_true: pd.Series, subset: pd.Series) -> pd.DataFrame:
    """One row per system with metrics and a 95% CI for accuracy."""
    rows = []
    for name, pred in results.items():
        yt, yp = y_true[subset].tolist(), [None if pd.isna(x) else int(x) for x in pred[subset]]
        m = triage_metrics(yt, yp)
        lo, hi = bootstrap_ci(yt, yp, "accuracy")
        rows.append({"System": name, "n": m["n"], "Accuracy": m["accuracy"], "Accuracy 95% CI": f"{lo:.2f}-{hi:.2f}",
                     "Within 1 level": m["within_1_level"], "Macro-F1": m["macro_f1"], "QWK": m["qwk"],
                     "Under-triage": m["under_triage_rate"], "Missed ESI 1-2": m["missed_esi1_2"],
                     "Over-triage": m["over_triage_rate"], "No output": m["no_output_rate"]})
    return pd.DataFrame(rows)


def fairness_table(df: pd.DataFrame, pred_col: str, groups=("gender", "age_group")) -> pd.DataFrame:
    rows = []
    for g in groups:
        for val, sub in df.groupby(g, observed=True):
            m = triage_metrics(sub["esi_true"].tolist(), [None if pd.isna(x) else int(x) for x in sub[pred_col]])
            rows.append({"Group": g, "Value": str(val), "n": m["n"], "Accuracy": m["accuracy"],
                         "Under-triage": m["under_triage_rate"], "Over-triage": m["over_triage_rate"]})
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, floatfmt="{:.2f}") -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(d.columns) + " |\n| " + " | ".join("---" for _ in d.columns) + " |\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.values)


# =============================================================================
# FIGURES (static PNG for the thesis; default validated palette, white surface)
# =============================================================================
BLUE, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style(ax):
    import matplotlib.pyplot as plt  # noqa: F401
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_system_comparison(table: pd.DataFrame, path: str, title: str):
    """Two panels sharing the system axis: accuracy (higher is better) and ESI 1-2 under-triage (lower is better)."""
    import matplotlib.pyplot as plt
    t = table.iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.55 * len(t) + 1.4), sharey=True, dpi=200)
    for ax, col, label in ((axes[0], "Accuracy", "Accuracy (higher is better)"),
                           (axes[1], "Missed ESI 1-2", "ESI 1-2 patients missed (lower is better)")):
        vals = t[col].astype(float).values
        ax.barh(t["System"], vals, height=0.5, color=BLUE, edgecolor="white", linewidth=2)
        for y, v in enumerate(vals):
            ax.text(v + 0.02, y, f"{v:.0%}", va="center", fontsize=9, color=TEXT)
        ax.set_xlim(0, 1.12)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.set_title(label, fontsize=10, color=TEXT, loc="left")
        _style(ax)
    axes[0].tick_params(axis="y", labelsize=9, colors=TEXT)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.02, "Missed = under-triaged or no prediction (e.g. NEWS2 cannot score patients with no recorded vitals).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_confusions(cms: Dict[str, pd.DataFrame], path: str, title: str):
    """Small multiples of confusion matrices, one blue scale shared by all panels."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    vmax = max(int(cm.values.max()) for cm in cms.values())
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.6), dpi=200)
    axes = np.atleast_1d(axes)
    show_none = any(int(cm["none"].sum()) > 0 for cm in cms.values())
    ncol = 6 if show_none else 5
    for ax, (name, cm) in zip(axes, cms.items()):
        m = (cm if show_none else cm[[c for c in cm.columns if c != "none"]]).values
        ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(5):
            for j in range(ncol):
                if m[i, j]:
                    ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if m[i, j] > vmax * 0.55 else TEXT)
        ax.set_xticks(range(ncol), ESI_LEVELS + (["none"] if show_none else []))
        ax.set_yticks(range(5), ESI_LEVELS)
        ax.set_xlabel("Predicted ESI", fontsize=9, color=TEXT2)
        ax.set_ylabel("Expert ESI", fontsize=9, color=TEXT2)
        ax.set_title(name, fontsize=9.5, color=TEXT)
        ax.tick_params(colors=TEXT2, labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        # cells right of the diagonal = under-triage (less urgent than the expert)
        ax.plot([-0.5, 4.5], [-0.5, 4.5], color=TEXT2, linewidth=0.6, linestyle=":")
    fig.suptitle(title, fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Cells right of the dotted diagonal are under-triage (less urgent than the expert)."
             + ("  'none' = no prediction." if show_none else ""), fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_reliability(conf, correct, path: str, title: str, n_bins: int = 5):
    """Calibration: stated confidence vs observed accuracy per confidence bin."""
    import matplotlib.pyplot as plt
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean()); ys.append(correct[m].mean()); ns.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=200)
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle="--")
    ax.text(0.62, 0.55, "perfect calibration", color=TEXT2, fontsize=8, rotation=40)
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    for x, y, n in zip(xs, ys, ns):
        ax.text(x, y + 0.05, f"n={n}", ha="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.08)
    ax.set_xlabel("Model confidence", fontsize=9, color=TEXT2)
    ax.set_ylabel("Observed accuracy", fontsize=9, color=TEXT2)
    ece = expected_calibration_error(conf, correct)
    ax.set_title(f"{title}\nECE = {ece:.2f}", fontsize=10, color=TEXT, loc="left")
    _style(ax); ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
