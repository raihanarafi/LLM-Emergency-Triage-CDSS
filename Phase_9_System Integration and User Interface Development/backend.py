"""
backend.py - Phase 9 integrated CDSS backend (no Streamlit dependency).

Used by:
  * app.py                        (Streamlit UI, Phase 9)
  * phase10_evaluation.ipynb      (batch evaluation, Phase 10)

Runs on Google Colab (T4 GPU) or a local GPU machine. Every path comes from
PROJECT_ROOT, so the same file works on both.

Fixes over the original Phase 9 app.py
  1. Paths: PROJECT_ROOT env variable (Drive copy of the repo); falls back to
     the repo root, not the Phase 9 folder.
  2. Phase 7 URL: plain "http://127.0.0.1:8002" (was a pasted markdown link,
     which made every RAG call fail silently).
  3. Scaler: the real Phase 3 StandardScaler values are recovered from the data
     and saved to scaler_params.json. Temperature is converted to Celsius so the
     UI, the guardrails and the ML model all use the same unit.
  5. FAISS index: built once, saved to CACHE_DIR, loaded on later starts.
  7. Phase 6 rule-based risk engine is merged with the LLM output, keeping the
     higher (more conservative) risk level.
  +  LLM triage: confidence comes from the token probability of the ESI digit
     (was a fixed 0.90); an unreadable answer is marked invalid (was a silent
     default of ESI 2). Decoding is greedy for reproducibility.
"""

import os
import re
import sys
import json
import time
import hashlib
import logging
import threading
from functools import lru_cache
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd

log = logging.getLogger("cdss_backend")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for _noisy in ("httpx", "httpx2", "faiss.loader", "huggingface_hub"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# =============================================================================
# 1. PATHS
# =============================================================================
PHASE9_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get("PROJECT_ROOT") or os.path.dirname(PHASE9_DIR)
CACHE_DIR = os.environ.get("CDSS_CACHE_DIR") or os.path.join(PHASE9_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

PHASE1_DATA_DIR      = os.path.join(PROJECT_ROOT, "Phase 1: Requirement Analysis and System Design", "dataset")
PHASE3_DIR           = os.path.join(PROJECT_ROOT, "Phase 3: Data Preprocessing and Standardization")
PHASE6_DIR           = os.path.join(PROJECT_ROOT, "Phase 6: Clinical Decision Support System Development")
PHASE7_VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, "Phase_07_RAG_Integration", "vector_db")
PHASE8_BACKEND_DIR   = os.path.join(PROJECT_ROOT, "Phase_08_Explainability_Safety_and_Validation", "backend")
PHASE8_MODEL_PATH    = os.path.join(PROJECT_ROOT, "Phase_08_Explainability_Safety_and_Validation", "models", "triage_ml_model.pkl")
QWEN_LORA_PATH       = os.path.join(PROJECT_ROOT, "Phase_04_LLM_Selection_and_Fine_Tuning", "fine_tuned_qwen")
SCALER_PATH          = os.path.join(PHASE9_DIR, "scaler_params.json")

PHASE7_PORT = int(os.environ.get("PHASE7_PORT", "8002"))
PHASE7_URL = f"http://127.0.0.1:{PHASE7_PORT}"

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
MEDCPT_QUERY = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE = "ncbi/MedCPT-Article-Encoder"


def check_paths() -> Dict[str, bool]:
    """Report which required files and folders exist (fail loudly, not silently)."""
    required = {
        "Phase 1 dataset": PHASE1_DATA_DIR,
        "Phase 3 folder": PHASE3_DIR,
        "Phase 6 folder": PHASE6_DIR,
        "Phase 7 vector_db": PHASE7_VECTOR_DB_DIR,
        "Phase 8 backend": PHASE8_BACKEND_DIR,
        "Phase 8 XGBoost model": PHASE8_MODEL_PATH,
        "Phase 4 LoRA adapter": QWEN_LORA_PATH,
    }
    status = {name: os.path.exists(path) for name, path in required.items()}
    status["LoRA weights downloaded (not a Git LFS pointer)"] = lora_weights_ok()
    return status


def lora_weights_ok() -> bool:
    """The adapter is stored with Git LFS: a plain clone/zip gives a ~130-byte pointer file."""
    p = os.path.join(QWEN_LORA_PATH, "adapter_model.safetensors")
    return os.path.exists(p) and os.path.getsize(p) > 1_000_000


for _p in (PHASE8_BACKEND_DIR, PHASE6_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

# =============================================================================
# 2. SCALER (fix 3)
# =============================================================================
CONTINUOUS = ["age", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]


def f_to_c(temp_f: float) -> float:
    return (float(temp_f) - 32.0) / 1.8


def c_to_f(temp_c: float) -> float:
    return float(temp_c) * 1.8 + 32.0


def build_scaler_params(save: bool = True) -> Dict[str, Any]:
    """
    Recover the Phase 3 StandardScaler (it was never saved).

    preprocessed_dataset.csv = MIETIC-validate-samples.csv after z = (x - mean) / std,
    so a straight-line fit between matching rows gives mean and std exactly.
    The dataset stores temperature in Fahrenheit; a Celsius copy is added so that
    the model can take Celsius input with identical z-scores.
    """
    key = "tiragecase"
    raw = pd.read_csv(os.path.join(PHASE1_DATA_DIR, "MIETIC-validate-samples.csv"))
    std = pd.read_csv(os.path.join(PHASE3_DIR, "preprocessed_dataset.csv"))
    pairs = (raw.drop_duplicates(key, keep=False)[[key] + CONTINUOUS]
             .merge(std.drop_duplicates(key, keep=False)[[key] + CONTINUOUS], on=key, suffixes=("_raw", "_std")))
    params, report = {}, {}
    for f in CONTINUOUS:
        # text entries such as "Critical" were median-filled in Phase 3, so only numeric rows are used
        x = pd.to_numeric(pairs[f + "_raw"], errors="coerce")
        z = pd.to_numeric(pairs[f + "_std"], errors="coerce")
        ok = x.notna() & z.notna()
        if ok.sum() < 3 or x[ok].nunique() < 2:
            report[f] = "not enough numeric rows"
            continue
        slope, intercept = np.polyfit(x[ok], z[ok], 1)
        err = float(np.max(np.abs(z[ok] - (slope * x[ok] + intercept))))
        params[f] = {"mean": float(-intercept / slope), "std": float(1.0 / slope)}
        report[f] = f"max fit error {err:.2e} on {int(ok.sum())} rows"

    missing = [f for f in CONTINUOUS if f not in params]
    if missing:
        raise RuntimeError(f"Could not recover scaler for {missing}: {report}")

    t = params["temperature"]
    params_c = dict(params)
    params_c["temperature"] = {"mean": f_to_c(t["mean"]), "std": t["std"] / 1.8}

    out = {
        "source": "Recovered from MIETIC-validate-samples.csv vs preprocessed_dataset.csv (Phase 3)",
        "temperature_unit_in_training_data": "F",
        "fit_report": report,
        "params_fahrenheit": params,
        "params_celsius": params_c,
    }
    if save:
        with open(SCALER_PATH, "w") as f:
            json.dump(out, f, indent=2)
        log.info("Saved scaler to %s", SCALER_PATH)
    return out


def load_scaler_params(unit: str = "C") -> Dict[str, Dict[str, float]]:
    """Scaler for raw inputs in the given temperature unit ('C' for the UI)."""
    data = None
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH) as f:
            data = json.load(f)
    else:
        data = build_scaler_params(save=True)
    return data["params_celsius"] if unit.upper() == "C" else data["params_fahrenheit"]


# =============================================================================
# 3. PHASE 7 HYBRID RAG (fix 5: cached FAISS index)
# =============================================================================
EXCLUDED_CHAPTER_KEYWORDS = ["practice case", "competency case", "answers and discussion", "post-test"]
TOKEN_RE = r"[a-z0-9]+(?:\.[0-9]+)?"


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"RAG chunk file missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class RAGEngine:
    """MedCPT dense search + BM25, fused with reciprocal rank fusion (RRF)."""

    def __init__(self):
        import torch
        from rank_bm25 import BM25Okapi
        from transformers import AutoTokenizer, AutoModel

        children = (_load_jsonl(os.path.join(PHASE7_VECTOR_DB_DIR, "esi_children.jsonl"))
                    + _load_jsonl(os.path.join(PHASE7_VECTOR_DB_DIR, "tint_children.jsonl")))
        parents = (_load_jsonl(os.path.join(PHASE7_VECTOR_DB_DIR, "esi_parents.jsonl"))
                   + _load_jsonl(os.path.join(PHASE7_VECTOR_DB_DIR, "tint_parents.jsonl")))
        self.children = [c for c in children
                         if not any(k in c.get("chapter", "").lower() for k in EXCLUDED_CHAPTER_KEYWORDS)]
        self.parent_by_id = {p["id"]: p for p in parents}
        self.texts = [c["text"] for c in self.children]
        log.info("RAG: %d child chunks, %d parent chunks", len(self.children), len(self.parent_by_id))

        self.device = _device()
        self.q_tok = AutoTokenizer.from_pretrained(MEDCPT_QUERY)
        self.q_enc = AutoModel.from_pretrained(MEDCPT_QUERY).to(self.device).eval()
        self.a_tok = AutoTokenizer.from_pretrained(MEDCPT_ARTICLE)
        self.a_enc = AutoModel.from_pretrained(MEDCPT_ARTICLE).to(self.device).eval()
        self._torch = torch

        self.index = self._load_or_build_index()
        self.bm25 = BM25Okapi([re.findall(TOKEN_RE, t.lower()) for t in self.texts])

    # -- embeddings -------------------------------------------------------------
    def _embed(self, texts, tok, enc, max_length, batch_size, progress=False):
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                if progress and i % (batch_size * 50) == 0:
                    log.info("RAG: embedded %d / %d chunks", i, len(texts))
                inputs = tok(texts[i:i + batch_size], truncation=True, padding=True,
                             max_length=max_length, return_tensors="pt").to(self.device)
                out.append(enc(**inputs).last_hidden_state[:, 0, :].float().cpu())
        return torch.cat(out, dim=0).numpy().astype("float32")

    def _load_or_build_index(self):
        import faiss
        digest = hashlib.sha1("\n".join(self.texts).encode("utf-8")).hexdigest()[:12]
        path = os.path.join(CACHE_DIR, f"medcpt_faiss_{digest}.index")
        if os.path.exists(path):
            log.info("RAG: loading cached FAISS index %s", path)
            return faiss.read_index(path)
        log.info("RAG: building FAISS index for %d chunks (first run only)...", len(self.texts))
        t0 = time.time()
        batch = 32 if self.device == "cuda" else 4      # small batches avoid running out of RAM on CPU
        emb = self._embed(self.texts, self.a_tok, self.a_enc, 512, batch, progress=True)
        faiss.normalize_L2(emb)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        faiss.write_index(index, path)
        log.info("RAG: index built in %.0fs and saved to %s", time.time() - t0, path)
        return index

    # -- search -----------------------------------------------------------------
    def dense_search(self, query: str, top_k: int = 20):
        import faiss
        q = self._embed([query], self.q_tok, self.q_enc, 64, 1)
        faiss.normalize_L2(q)
        scores, idx = self.index.search(q, top_k)
        return [int(i) for i in idx[0] if i >= 0]

    def bm25_search(self, query: str, top_k: int = 20):
        scores = self.bm25.get_scores(re.findall(TOKEN_RE, query.lower()))
        return [int(i) for i in np.argsort(scores)[::-1][:top_k]]

    @staticmethod
    def rrf(dense_ids, bm25_ids, k: int = 60):
        fused = {}
        for ranked in (dense_ids, bm25_ids):
            for rank, idx in enumerate(ranked):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def hybrid_search(self, query: str, source_filter: Optional[str] = None,
                      top_k: int = 5, candidate_pool: int = 40) -> List[Dict[str, Any]]:
        if source_filter == "ESI_Handbook":
            query = f"ESI triage level criteria and decision algorithm for a patient presenting with: {query}"
        fused = self.rrf(self.dense_search(query, candidate_pool), self.bm25_search(query, candidate_pool))
        if source_filter:
            fused = [(i, s) for i, s in fused if self.children[i].get("source") == source_filter]
        results = []
        for idx, score in fused[:top_k]:
            child = self.children[idx]
            parent = self.parent_by_id.get(child.get("parent_id"), {})
            results.append({
                "score": round(float(score), 5),          # real RRF score (was a fixed 0.95)
                "source": child.get("source", "Medical Reference"),
                "chapter": child.get("chapter", ""),
                "section_title": child.get("section_title", ""),
                "page_number": int(child.get("page_number") or 0),
                "type": child.get("type", "guideline"),
                "matched_snippet": child.get("text", ""),
                "context_text": parent.get("text", child.get("text", "")),
            })
        return results


@lru_cache(maxsize=1)
def get_rag_engine() -> RAGEngine:
    return RAGEngine()


# -- Phase 7 REST service (the Phase 8 validator calls it over HTTP) ----------
_server_lock = threading.Lock()


def _phase7_alive() -> bool:
    import requests
    try:
        return requests.get(PHASE7_URL + "/health", timeout=1).status_code == 200
    except Exception:
        return False


def start_phase7_service() -> str:
    """Start the search API in a background thread once; returns its URL."""
    with _server_lock:
        if _phase7_alive():
            return PHASE7_URL
        import uvicorn
        from fastapi import FastAPI
        from pydantic import BaseModel

        engine = get_rag_engine()
        api = FastAPI(title="Phase 7 Medical Reference Search Service")

        class SearchRequest(BaseModel):
            query: str
            source_filter: Optional[str] = None
            top_k: int = 5

        @api.get("/health")
        def health():
            return {"status": "ok", "chunks": len(engine.children)}

        @api.post("/search")
        def search(req: SearchRequest):
            return engine.hybrid_search(req.query, source_filter=req.source_filter, top_k=req.top_k)

        t = threading.Thread(target=uvicorn.run, args=(api,),
                             kwargs={"host": "127.0.0.1", "port": PHASE7_PORT, "log_level": "error"},
                             daemon=True)
        t.start()
        for _ in range(30):
            if _phase7_alive():
                log.info("Phase 7 search service running at %s", PHASE7_URL)
                return PHASE7_URL
            time.sleep(0.5)
        raise RuntimeError(f"Phase 7 search service did not start on {PHASE7_URL}")


# =============================================================================
# 4. FINE-TUNED QWEN2.5-3B (4-bit on GPU)
# =============================================================================
@lru_cache(maxsize=1)
def load_qwen():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, quantization_config=bnb,
                                                 device_map="auto", trust_remote_code=True)
    if not lora_weights_ok():
        raise RuntimeError(f"LoRA weights missing or a Git LFS pointer in {QWEN_LORA_PATH}. "
                           "Run `git lfs install && git lfs pull` in the repo folder.")
    model = PeftModel.from_pretrained(model, QWEN_LORA_PATH)
    log.info("Loaded LoRA adapter from %s", QWEN_LORA_PATH)
    model.eval()
    return tok, model


def _chat(system: str, user: str) -> str:
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


def _generate(prompt: str, max_new_tokens: int, want_scores: bool = False):
    import torch
    tok, model = load_qwen()
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             return_dict_in_generate=True, output_scores=want_scores,
                             pad_token_id=tok.eos_token_id)
    new_ids = out.sequences[0][inputs["input_ids"].shape[1]:]
    text = tok.decode(new_ids, skip_special_tokens=True)
    return text, new_ids, (out.scores if want_scores else None), tok


TRIAGE_SYSTEM = ("You are an expert emergency department triage clinician. Read the patient narrative "
                 "and assign an Emergency Severity Index (ESI) level from 1 (most urgent) to 5 "
                 "(least urgent). Reply with JSON only: "
                 '{"predicted_esi": <1-5>, "reason": "<one or two sentences>"}')


def parse_esi(text: str) -> Optional[int]:
    """Read an ESI level from model text; None if not readable."""
    for pat in (r'"predicted_esi"\s*:\s*"?([1-5])', r"\bESI\s*(?:level)?\s*[:=]?\s*([1-5])\b",
                r"\blevel\s*([1-5])\b"):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def llm_predict_triage(narrative: str) -> Dict[str, Any]:
    import torch
    text, new_ids, scores, tok = _generate(_chat(TRIAGE_SYSTEM, narrative), 128, want_scores=True)
    esi = parse_esi(text)
    confidence = 0.0
    if esi is not None:
        # probability the model gave to the ESI digit at the step it wrote it
        digit_ids = {d: tok.convert_tokens_to_ids(str(d)) for d in range(1, 6)}
        for step, tid in enumerate(new_ids.tolist()):
            if tid in digit_ids.values():
                probs = torch.softmax(scores[step][0].float(), dim=-1)
                confidence = float(probs[tid].item())
                break
    return {"predicted_esi": esi, "confidence": round(confidence, 4),
            "valid": esi is not None, "reason": text.strip()}


CDSS_SYSTEM = """You are an Emergency Medicine Clinical Decision Support System (CDSS).
Use ONLY the retrieved guideline passages and the patient data. Output one valid JSON object, no markdown:
{"possible_conditions": [...], "recommended_tests": [...], "treatment_considerations": [...],
 "clinical_reasoning": "<rationale that names the guideline source>"}

RETRIEVED GUIDELINES:
"""


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None
    s = re.sub(r",\s*([}\]])", r"\1", m.group(0))
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def rule_based_cdss(clinical_input: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 6 deterministic engine (risk_assessment + recommendation_engine)."""
    from recommendation_engine import generate_recommendations
    return generate_recommendations({**clinical_input,
                                     "narrative": clinical_input.get("symptoms", "")})


def merge_cdss(llm_part: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    """Fix 7: merge LLM + rules; keep the more conservative risk level."""
    order = {"Unknown": 0, "Low": 1, "Moderate": 2, "High": 3, "Critical": 4}

    def merge(a, b):
        seen, out = set(), []
        for item in (a or []) + (b or []):
            if isinstance(item, str) and item.strip() and item.strip().lower() not in seen:
                seen.add(item.strip().lower())
                out.append(item.strip())
        return out

    llm_risk, rule_risk = llm_part.get("risk_level", "Unknown"), rules.get("risk_level", "Unknown")
    risk = llm_risk if order.get(llm_risk, 0) >= order.get(rule_risk, 0) else rule_risk
    return {
        "risk_level": risk,
        "risk_level_sources": {"esi_based": llm_risk, "rule_engine": rule_risk},
        "possible_conditions": merge(llm_part.get("possible_conditions"), rules.get("possible_conditions")),
        "recommended_tests": merge(llm_part.get("recommended_tests"), rules.get("recommended_tests")),
        "treatment_considerations": merge(llm_part.get("treatment_considerations"),
                                          rules.get("treatment_considerations")),
        "warnings": merge(llm_part.get("warnings"), rules.get("warnings")),
        "clinical_reasoning": llm_part.get("clinical_reasoning", ""),
        "requires_human_review": bool(llm_part.get("requires_human_review") or rules.get("requires_human_review")),
        "valid": bool(llm_part.get("valid")),
        "raw_output": llm_part.get("raw_output", ""),
    }


def llm_generate_cdss(clinical_input: Dict[str, Any]) -> Dict[str, Any]:
    esi = int(clinical_input.get("triage", {}).get("esi", 3))
    symptoms = str(clinical_input.get("symptoms") or "")
    vitals = clinical_input.get("vitals", {})

    # retrieve guideline passages for the prompt (direct call, no HTTP needed)
    context = ""
    try:
        hits = get_rag_engine().hybrid_search(f"{symptoms[:200]} emergency evaluation and management",
                                              source_filter="Tintinalli_Manual", top_k=3)
        context = "\n\n".join(f"[{h['source']}, p.{h['page_number']}] {h['matched_snippet']}" for h in hits)
    except Exception as e:
        log.error("RAG retrieval for CDSS prompt failed: %s", e)

    user = f"Patient symptoms: {symptoms}\nVitals: {json.dumps(vitals)}\nFinal triage ESI: {esi}"
    text, *_ = _generate(_chat(CDSS_SYSTEM + (context or "None retrieved."), user), 384)
    parsed = _parse_json(text)

    llm_part = {
        "risk_level": "High" if esi <= 2 else "Moderate" if esi == 3 else "Low",
        "possible_conditions": (parsed or {}).get("possible_conditions", []),
        "recommended_tests": (parsed or {}).get("recommended_tests", []),
        "treatment_considerations": (parsed or {}).get("treatment_considerations", []),
        "clinical_reasoning": (parsed or {}).get("clinical_reasoning", text.strip()),
        "warnings": [] if parsed else ["LLM output was not valid JSON; rule-based items shown."],
        "requires_human_review": esi <= 2 or parsed is None,
        "valid": parsed is not None,
        "raw_output": text,
    }
    return merge_cdss(llm_part, rule_based_cdss(clinical_input))


# =============================================================================
# 5. FULL PIPELINE (Phase 8)
# =============================================================================
@lru_cache(maxsize=1)
def get_pipeline(load_llm: bool = True):
    """Build the Phase 8 pipeline once. load_llm=False gives an ML/RAG-only pipeline for CPU tests."""
    from phase8_integration import Phase8Pipeline

    missing = [k for k, ok in check_paths().items() if not ok and (load_llm or "LoRA" not in k)]  # noqa: E501
    if missing:
        raise FileNotFoundError(f"Missing under PROJECT_ROOT={PROJECT_ROOT}: {missing}")

    url = start_phase7_service()
    if load_llm:
        load_qwen()
        triage_fn, cdss_fn = llm_predict_triage, llm_generate_cdss
    else:
        triage_fn = lambda narrative: {"predicted_esi": None, "confidence": 0.0, "valid": False,
                                       "reason": "LLM disabled (CPU test mode)"}
        cdss_fn = lambda ci: merge_cdss({"risk_level": "Unknown", "valid": False}, rule_based_cdss(ci))

    return Phase8Pipeline(ml_model_path=PHASE8_MODEL_PATH, predict_triage_llm=triage_fn,
                          generate_cdss_llm=cdss_fn, phase7_url=url,
                          scaler_params=load_scaler_params("C"))


def evaluate_patient(patient: Dict[str, Any], narrative: str, load_llm: bool = True) -> Dict[str, Any]:
    """
    patient keys: patient_id, age, gender, hr, sbp, dbp, spo2, rr, temp (Celsius), pain,
                  arrival_transport (optional, default "WALK IN")
    """
    raw = {
        "age": patient.get("age"), "gender": patient.get("gender"),
        "heartrate": patient.get("hr"), "sbp": patient.get("sbp"), "dbp": patient.get("dbp"),
        "o2sat": patient.get("spo2"), "resprate": patient.get("rr"),
        "temperature": patient.get("temp"), "pain": patient.get("pain"),
        "arrival_transport": patient.get("arrival_transport", "WALK IN"),
    }
    t0 = time.time()
    result = get_pipeline(load_llm).evaluate_from_raw(patient.get("patient_id", "UNKNOWN"), raw, narrative)
    result["latency_seconds"] = round(time.time() - t0, 2)
    return result
