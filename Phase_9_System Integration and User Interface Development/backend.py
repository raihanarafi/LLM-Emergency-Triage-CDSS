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
import contextvars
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
MEDCPT_CROSS = "ncbi/MedCPT-Cross-Encoder"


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
        import rag_text
        self._rt = rag_text
        self.meta = rag_text.build_metadata(self.children)       # chapter/section rebuilt from the text
        # skip passages that carry no clinical content: references, reading lists, very short fragments
        junk = re.compile(r"further reading|references|bibliography|^\s*\|?\s*table of contents", re.I)
        self.useful = np.array([len(t) >= 200 and not junk.search((c.get("chapter") or "") + " " + t[:80])
                                for c, t in zip(self.children, self.texts)])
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
    def _source_mask(self, source_filter: Optional[str]) -> np.ndarray:
        if not source_filter:
            return self.useful
        return self.useful & np.array([c.get("source") == source_filter for c in self.children])

    def dense_search(self, query: str, top_k: int = 30, source_filter: Optional[str] = None):
        """MedCPT query encoder (trained on short queries: 64 tokens), searched within the chosen source."""
        import faiss
        q = self._embed([query], self.q_tok, self.q_enc, 64, 1)
        faiss.normalize_L2(q)
        scores, idx = self.index.search(q, self.index.ntotal)        # 2k vectors: exhaustive is instant
        mask = self._source_mask(source_filter)
        return [int(i) for i in idx[0] if i >= 0 and mask[i]][:top_k]

    def bm25_search(self, query: str, top_k: int = 30, source_filter: Optional[str] = None):
        scores = self.bm25.get_scores(re.findall(TOKEN_RE, query.lower()))
        scores = np.where(self._source_mask(source_filter), scores, -np.inf)
        return [int(i) for i in np.argsort(scores)[::-1][:top_k] if np.isfinite(scores[i])]

    @staticmethod
    def rrf(dense_ids, bm25_ids, k: int = 60):
        fused = {}
        for ranked in (dense_ids, bm25_ids):
            for rank, idx in enumerate(ranked):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def _load_reranker(self):
        if getattr(self, "ce_model", None) is None:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.ce_tok = AutoTokenizer.from_pretrained(MEDCPT_CROSS)
            self.ce_model = AutoModelForSequenceClassification.from_pretrained(MEDCPT_CROSS).to(self.device).eval()

    def rerank(self, query: str, ids: List[int]) -> List[tuple]:
        """MedCPT cross-encoder: reads query and passage together and scores clinical relevance."""
        if not ids:
            return []
        self._load_reranker()
        torch = self._torch
        pairs = [[query, self.texts[i]] for i in ids]
        with torch.no_grad():
            enc = self.ce_tok(pairs, truncation=True, padding=True, max_length=512,
                              return_tensors="pt").to(self.device)
            logits = self.ce_model(**enc).logits.squeeze(dim=1).float().cpu().numpy()
        return sorted(zip(ids, logits.tolist()), key=lambda x: x[1], reverse=True)

    def hybrid_search(self, query: str, source_filter: Optional[str] = None,
                      top_k: int = 5, candidate_pool: int = 30, use_reranker: bool = True) -> List[Dict[str, Any]]:
        """
        1. dense (MedCPT) + BM25 candidates, each searched within the chosen source
        2. reciprocal rank fusion
        3. MedCPT cross-encoder re-ranks the top 20 by clinical relevance to the full query
        (The old version prefixed ESI queries with a generic sentence, so the same general
        handbook pages came back for every patient.)
        """
        fused = self.rrf(self.dense_search(query, candidate_pool, source_filter),
                         self.bm25_search(query, candidate_pool, source_filter))
        ranked = self.rerank(query, [i for i, _ in fused[:20]]) if use_reranker else fused
        results = []
        for idx, score in ranked[:top_k]:
            child, meta = self.children[idx], self.meta[idx]
            passage = self._rt.clean_text(child.get("text", ""))
            results.append({
                "score": round(float(score), 4),
                "score_type": "MedCPT cross-encoder" if use_reranker else "RRF",
                "source": child.get("source", "Medical Reference"),
                "book": meta["book"],
                "chapter": meta["chapter"],
                "section_title": meta["section"],
                "page_number": int(child.get("page_number") or 0),
                "type": child.get("type", "guideline"),
                "excerpt": self.key_excerpt(query, passage) if use_reranker else passage[:500],
                "passage": passage,
                "matched_snippet": passage,
                # wider context = this passage and its neighbours in the same book
                # (the stored parent_id links point to text from other chapters)
                "context_text": self.neighbour_context(idx),
            })
        return results

    def neighbour_context(self, idx: int) -> str:
        src = self.children[idx].get("source")
        parts = [self.children[j]["text"] for j in (idx - 1, idx, idx + 1)
                 if 0 <= j < len(self.children) and self.children[j].get("source") == src]
        return self._rt.clean_text("\n".join(parts))

    def key_excerpt(self, query: str, passage: str, k: int = 3) -> str:
        """The sentences or table rows most relevant to the patient, scored by the MedCPT cross-encoder."""
        us = self._rt.units(passage)[:40]
        if len(us) <= k:
            return " … ".join(us) or passage[:500]
        self._load_reranker()
        torch = self._torch
        with torch.no_grad():
            enc = self.ce_tok([[query, u] for u in us], truncation=True, padding=True, max_length=256,
                              return_tensors="pt").to(self.device)
            scores = self.ce_model(**enc).logits.squeeze(dim=1).float().cpu().tolist()
        return self._rt.excerpt([(i, u, sc) for i, (u, sc) in enumerate(zip(us, scores))], k=k)


@lru_cache(maxsize=1)
def get_rag_engine() -> RAGEngine:
    return RAGEngine()


# -- query rewriting: narrative -> short clinical search query ------------------------------
_LLM_READY = False                      # set once the LLM has loaded
_QUERY_SUFFIX = " emergency evaluation and management"
REWRITE_SYSTEM = ("You write search queries for an emergency medicine textbook. Given a patient narrative, "
                  "reply with ONE search query of 8-15 words that names the most likely diagnosis or problem "
                  "and the key findings, including clues from the history. Do not copy the narrative, do not "
                  "repeat words, no patient age, no punctuation at the end.")


def _first_sentence_query(text: str) -> str:
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return " ".join(first.split()[:25])


_current_narrative = contextvars.ContextVar("cdss_current_narrative", default=None)
REWRITE_EXAMPLES = [
    ("79-year-old man on warfarin had an unwitnessed fall and hit his head. Now confused and vomiting.",
     "head injury on anticoagulation with new confusion and vomiting, intracranial haemorrhage"),
    ("31-year-old woman ate peanuts 20 minutes ago, lip swelling, urticaria, stridor and hypotension.",
     "anaphylaxis after food allergen with stridor, urticaria and hypotension"),
]


def make_search_query(narrative: str) -> str:
    """
    Phase 8 passes only the first 200 characters of the narrative; when the full narrative of the
    patient being evaluated is known, it is used instead, so late clues (e.g. heavy menstrual
    periods) reach the query. Both RAG calls for one patient share one cached rewrite.
    """
    text = narrative.replace(_QUERY_SUFFIX, "").strip()
    full = _current_narrative.get()
    if full and full.strip().startswith(text[:150]):
        text = full.strip()
    return _rewrite_query(text[:1200])


def clean_query(q: str, max_words: int = 18) -> str:
    """First line only, no label or quotes, repetition cut, length capped."""
    q = q.strip().splitlines()[0] if q.strip() else ""
    q = re.sub(r"^(search query|query)\s*:\s*", "", q, flags=re.I).strip(' "\'.')
    words = q.split()
    seen = set()
    for i in range(len(words) - 3):                       # cut at the first repeated 4-word phrase
        gram = " ".join(w.lower() for w in words[i:i + 4])
        if gram in seen:
            words = words[:i]
            break
        seen.add(gram)
    return " ".join(words[:max_words]).rstrip(",;")


@lru_cache(maxsize=512)
def _rewrite_query(text: str) -> str:
    """
    The MedCPT encoders were trained on short queries, so a long narrative retrieves poorly.
    With the LLM loaded, Qwen rewrites the narrative into a short clinical query (two worked
    examples guide it); otherwise the first sentence is used.
    """
    if not _LLM_READY:
        return _first_sentence_query(text)
    try:
        prompt = f"<|im_start|>system\n{REWRITE_SYSTEM}<|im_end|>\n"
        for u, a in REWRITE_EXAMPLES:
            prompt += f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
        prompt += f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        q = clean_query(_generate(prompt, 40))
        return q if 3 <= len(q.split()) else _first_sentence_query(text)
    except Exception as e:
        log.error("Query rewriting failed, using first sentence: %s", e)
        return _first_sentence_query(text)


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
            q = make_search_query(req.query)
            hits = engine.hybrid_search(q, source_filter=req.source_filter, top_k=req.top_k)
            for h in hits:
                h["search_query"] = q
            return hits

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
    global _LLM_READY
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    test_model = os.environ.get("CDSS_TEST_MODEL")
    if test_model:
        # code-path testing only (e.g. Qwen/Qwen2.5-0.5B-Instruct on CPU); never used for results
        log.warning("CDSS_TEST_MODEL=%s: running a small base model WITHOUT the LoRA adapter", test_model)
        tok = AutoTokenizer.from_pretrained(test_model)
        model = AutoModelForCausalLM.from_pretrained(test_model, dtype=torch.float32).eval()
        _LLM_READY = True
        return tok, model

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    if not lora_weights_ok():
        raise RuntimeError(f"LoRA weights missing or a Git LFS pointer in {QWEN_LORA_PATH}. "
                           "Run `git lfs install && git lfs pull` in the repo folder.")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, quantization_config=bnb,
                                                 device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(model, QWEN_LORA_PATH)
    log.info("Loaded LoRA adapter from %s", QWEN_LORA_PATH)
    model.eval()
    _LLM_READY = True
    return tok, model


def _chat(system: str, user: str) -> str:
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


class _StopAtJSONEnd:
    """Stop generating once the JSON object opened by the prefill is closed."""

    def __init__(self, tok, prompt_len: int, prefill: str):
        self.tok, self.prompt_len, self.prefill = tok, prompt_len, prefill

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        text = self.prefill + self.tok.decode(input_ids[0][self.prompt_len:], skip_special_tokens=True)
        return _json_end(text) is not None


def _json_end(text: str) -> Optional[int]:
    """Index just after the first balanced top-level {...}, ignoring braces inside strings."""
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _generate(prompt: str, max_new_tokens: int, stop_json_prefill: Optional[str] = None) -> str:
    import torch
    from transformers import StoppingCriteriaList
    tok, model = load_qwen()
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    plen = inputs["input_ids"].shape[1]
    stopping = (StoppingCriteriaList([_StopAtJSONEnd(tok, plen, stop_json_prefill)])
                if stop_json_prefill is not None else None)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             stopping_criteria=stopping, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][plen:], skip_special_tokens=True)


# ---- LLM triage: reason first, then read the model's probability for ESI 1-5 -----------------
TRIAGE_SYSTEM = ("You are an expert emergency department triage clinician using the Emergency Severity "
                 "Index (ESI, version 4). Read the patient narrative and reason briefly (under 120 words) "
                 "through the ESI decision points: (A) immediate life-saving intervention needed -> ESI 1; "
                 "(B) high-risk situation, confusion/lethargy, severe pain or distress -> ESI 2; "
                 "(C) number of resources needed: two or more -> ESI 3, one -> ESI 4, none -> ESI 5; "
                 "(D) danger-zone vital signs may raise ESI 3 to ESI 2.")
TRIAGE_REASONING_TOKENS = int(os.environ.get("TRIAGE_REASONING_TOKENS", "220"))
FINAL_ESI_CUE = "\n\nFinal answer - ESI level (1-5):"


def _digit_token_ids(tok) -> Dict[int, List[int]]:
    """Token ids that spell each ESI digit, with and without a leading space."""
    ids = {}
    for d in range(1, 6):
        cands = set()
        for s in (str(d), " " + str(d)):
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                cands.add(enc[0])
        ids[d] = sorted(cands)
    return ids


def esi_distribution(prompt_with_cue: str, max_steps: int = 8) -> Dict[int, float]:
    """
    Generate a few tokens after the cue and stop at the first ESI digit (1-5) the model writes.
    At that step, read the probability of each digit (renormalised over 1-5). This works
    whether the model answers "4", " 4" or "ESI-4".
    """
    import torch
    tok, model = load_qwen()
    inputs = tok(prompt_with_cue, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_steps, do_sample=False,
                             return_dict_in_generate=True, output_scores=True,
                             pad_token_id=tok.eos_token_id)
    digit_ids = _digit_token_ids(tok)
    id_to_digit = {i: d for d, ids in digit_ids.items() for i in ids}
    new_ids = out.sequences[0][inputs["input_ids"].shape[1]:].tolist()
    for step, tid in enumerate(new_ids):
        if tid in id_to_digit:
            probs = torch.softmax(out.scores[step][0].float(), dim=-1)
            raw = {d: float(sum(probs[i].item() for i in ids)) for d, ids in digit_ids.items()}
            mass = sum(raw.values())
            dist = {d: p / mass for d, p in raw.items()}
            dist["_digit_mass"] = mass
            return dist
    dist = {d: 0.0 for d in range(1, 6)}
    dist["_digit_mass"] = 0.0
    return dist


def parse_esi(text: str) -> Optional[int]:
    """Read an ESI level from free text (used only for logging and comparison)."""
    for pat in (r'"predicted_esi"\s*:\s*"?([1-5])', r"\bESI[\s\-]*(?:level)?\s*[:=]?\s*([1-5])\b",
                r"\blevel\s*([1-5])\b"):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def llm_predict_triage(narrative: str) -> Dict[str, Any]:
    """
    Step 1: the fine-tuned model writes its reasoning (its trained style).
    Step 2: the prompt is extended with "Final ESI level:" and ONE forward pass gives the
            probability of each digit 1-5. Prediction = most likely level; confidence = its
            probability. (The old version scored the first digit in the text, e.g. the "2" of
            "24-year-old", so its confidence was not the ESI confidence.)
    """
    prompt = _chat(TRIAGE_SYSTEM, narrative)
    reasoning = _generate(prompt, TRIAGE_REASONING_TOKENS).strip()
    dist = esi_distribution(prompt + reasoning + FINAL_ESI_CUE)
    mass = dist.pop("_digit_mass")
    esi = max(dist, key=dist.get)
    return {
        "predicted_esi": esi if mass > 0.05 else None,
        "confidence": round(dist[esi], 4),
        "esi_probabilities": {str(d): round(p, 4) for d, p in dist.items()},
        "digit_probability_mass": round(mass, 4),
        "esi_stated_in_reasoning": parse_esi(reasoning),
        "valid": mass > 0.05,
        "reason": reasoning,
    }


# ---- LLM CDSS: answer is started as JSON so it cannot be lost after long prose -------------
CDSS_SYSTEM = """You are an Emergency Medicine Clinical Decision Support System (CDSS).
Use ONLY the retrieved guideline passages and the patient data. ESI meaning: 1 = immediate
life-saving intervention, 2 = high risk, 3 = two or more resources, 4 = one resource, 5 = none.
recommended_tests must list 2-5 specific investigations (for example ECG, troponin, CT head, X-ray),
or "No investigations required" when none are indicated. Answer with ONE JSON object and nothing else:
{"possible_conditions": [...], "recommended_tests": [...], "treatment_considerations": [...],
 "clinical_reasoning": "<two or three sentences that name the guideline source and page>"}

RETRIEVED GUIDELINES:
"""
CDSS_PREFILL = '{"possible_conditions": ["'
CDSS_MAX_TOKENS = int(os.environ.get("CDSS_MAX_TOKENS", "400"))
CDSS_LIST_KEYS = ("possible_conditions", "recommended_tests", "treatment_considerations")


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    start = cleaned.find("{")
    if start < 0:
        return None
    end = _json_end(cleaned[start:])
    if end is None:
        return None
    s = re.sub(r",\s*([}\]])", r"\1", cleaned[start:start + end])
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _salvage_json(text: str) -> Dict[str, Any]:
    """Recover whatever list items and reasoning were written before the output was cut off."""
    out: Dict[str, Any] = {}
    for key in CDSS_LIST_KEYS:
        m = re.search(rf'"{key}"\s*:\s*\[(.*?)(\]|$)', text, re.DOTALL)
        if m:
            out[key] = [s.strip() for s in re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1)) if s.strip()]
    m = re.search(r'"clinical_reasoning"\s*:\s*"((?:[^"\\]|\\.)*)', text, re.DOTALL)
    if m:
        out["clinical_reasoning"] = m.group(1).strip()
    return out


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

    if llm_part.get("possible_conditions"):
        # the rule engine's "no pattern matched" placeholder is noise when the LLM listed conditions
        rules = {**rules, "possible_conditions": [c for c in rules.get("possible_conditions", [])
                                                  if not str(c).startswith("No specific rule-based pattern")]}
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
        "parse_status": llm_part.get("parse_status", "n/a"),
        "raw_output": llm_part.get("raw_output", ""),
    }


def llm_generate_cdss(clinical_input: Dict[str, Any]) -> Dict[str, Any]:
    esi = int(clinical_input.get("triage", {}).get("esi", 3))
    symptoms = str(clinical_input.get("symptoms") or "")
    vitals = clinical_input.get("vitals", {})

    # retrieve guideline passages for the prompt (direct call, no HTTP needed)
    context = ""
    try:
        hits = get_rag_engine().hybrid_search(make_search_query(symptoms[:400]),
                                              source_filter="Tintinalli_Manual", top_k=3)
        context = "\n\n".join(f"[{h['source']}, p.{h['page_number']}] {h['matched_snippet']}" for h in hits)
    except Exception as e:
        log.error("RAG retrieval for CDSS prompt failed: %s", e)

    user = f"Patient symptoms: {symptoms}\nVitals: {json.dumps(vitals)}\nFinal triage ESI: {esi}"
    prompt = _chat(CDSS_SYSTEM + (context or "None retrieved."), user) + CDSS_PREFILL
    text = CDSS_PREFILL + _generate(prompt, CDSS_MAX_TOKENS, stop_json_prefill=CDSS_PREFILL)
    parsed = _parse_json(text)
    status = "complete"
    if parsed is None:
        parsed = _salvage_json(text)
        status = "partial (output cut off; items recovered)" if any(parsed.get(k) for k in CDSS_LIST_KEYS) else "failed"

    llm_part = {
        "risk_level": "High" if esi <= 2 else "Moderate" if esi == 3 else "Low",
        "possible_conditions": parsed.get("possible_conditions", []),
        "recommended_tests": parsed.get("recommended_tests", []),
        "treatment_considerations": parsed.get("treatment_considerations", []),
        "clinical_reasoning": parsed.get("clinical_reasoning", ""),
        "warnings": [] if status == "complete" else [f"LLM CDSS output {status}."],
        "requires_human_review": esi <= 2 or status == "failed",
        "valid": status != "failed",
        "parse_status": status,
        "raw_output": text,
    }
    return merge_cdss(llm_part, rule_based_cdss(clinical_input))


# ---- vitals for the LLM (RQ II: narrative + structured vitals) -----------------------------
import contextvars
_current_patient = contextvars.ContextVar("cdss_current_patient", default=None)
_last_llm = contextvars.ContextVar("cdss_last_llm", default=None)
LLM_SEES_VITALS = os.environ.get("CDSS_LLM_SEES_VITALS", "1") == "1"   # set "0" for the narrative-only ablation


def vitals_sentence(p: Dict[str, Any]) -> str:
    """Vitals written the way MIETIC (the fine-tuning data) writes them inside the narrative."""
    def num(k):
        v = p.get(k)
        try:
            return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        except (TypeError, ValueError):
            return None

    parts = []
    if num("sbp") is not None and num("dbp") is not None:
        parts.append(f"blood pressure {num('sbp'):.0f}/{num('dbp'):.0f}")
    for key, label, fmt in (("hr", "heart rate", "{:.0f}"), ("rr", "respiratory rate", "{:.0f}"),
                            ("spo2", "SpO2", "{:.0f}%")):
        if num(key) is not None:
            parts.append(f"{label} {fmt.format(num(key))}")
    if num("temp") is not None:
        parts.append(f"temperature {num('temp'):.1f} °C ({c_to_f(num('temp')):.1f} °F)")
    if num("pain") is not None:
        parts.append(f"pain {num('pain'):.0f}/10")
    if not parts:
        return ""
    body = parts[0] if len(parts) == 1 else (" and ".join(parts) if len(parts) == 2
                                             else ", ".join(parts[:-1]) + ", and " + parts[-1])
    s = f"On arrival, vital signs were {body}."
    transport = str(p.get("arrival_transport") or "").strip().upper()
    if transport == "AMBULANCE":
        s += " The patient was transported by ambulance."
    elif transport == "WALK IN":
        s += " The patient walked in."
    return s


_VITALS_MENTION = re.compile(r"\b(BP|blood pressure|HR|heart rate|RR|respiratory rate|SpO2|O2 sat|vital signs)\b",
                             re.IGNORECASE)


def narrative_has_vitals(narrative: str) -> bool:
    """True when the narrative already reports vitals (e.g. 'Initial vital signs were BP 166/72, HR 68...')."""
    return len(set(m.lower() for m in _VITALS_MENTION.findall(narrative or ""))) >= 2


def _llm_triage_with_vitals(narrative: str) -> Dict[str, Any]:
    p = _current_patient.get()
    text = narrative
    if LLM_SEES_VITALS and p and not narrative_has_vitals(narrative):
        vs = vitals_sentence(p)
        if vs:
            text = f"{narrative.rstrip()} {vs}"
    out = llm_predict_triage(text)
    out["llm_input"] = text
    _last_llm.set(out)
    return out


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
        triage_fn, cdss_fn = _llm_triage_with_vitals, llm_generate_cdss
    else:
        triage_fn = lambda narrative: {"predicted_esi": None, "confidence": 0.0, "valid": False,
                                       "reason": "LLM disabled (CPU test mode)"}
        cdss_fn = lambda ci: merge_cdss({"risk_level": "Unknown", "valid": False}, rule_based_cdss(ci))

    pipe = Phase8Pipeline(ml_model_path=PHASE8_MODEL_PATH, predict_triage_llm=triage_fn,
                          generate_cdss_llm=cdss_fn, phase7_url=url,
                          scaler_params=load_scaler_params("C"))
    pipe.rag = DirectRAG()        # no HTTP round trip, so no 5-second timeout that silently drops citations
    return pipe


_last_rag = contextvars.ContextVar("cdss_last_rag", default=None)


class DirectRAG:
    """Same interface as Phase 8's RAGRetrievalValidator, but calls the search engine in-process."""

    def query_phase7_api(self, query: str, source_filter: Optional[str] = None, top_k: int = 3):
        q = make_search_query(query)
        try:
            hits = get_rag_engine().hybrid_search(q, source_filter=source_filter, top_k=top_k)
        except Exception as e:
            log.error("RAG search failed for %r: %s", q, e)
            return []
        for h in hits:
            h["search_query"] = q
        _last_rag.set((_last_rag.get() or []) + hits)
        return hits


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
    token = _current_patient.set(patient)          # lets the LLM triage step see this patient's vitals
    ntoken = _current_narrative.set(narrative)     # lets retrieval see the full narrative
    try:
        result = get_pipeline(load_llm).evaluate_from_raw(patient.get("patient_id", "UNKNOWN"), raw, narrative)
    finally:
        _current_patient.reset(token)
    result["latency_seconds"] = round(time.time() - t0, 2)
    # extra detail for the UI and Phase 10: Qwen's ESI probabilities and the RAG search query
    llm = _last_llm.get() or {}
    result["llm_details"] = {k: llm.get(k) for k in ("esi_probabilities", "esi_stated_in_reasoning", "llm_input")}
    _last_llm.set(None)
    result["rag_search_query"] = make_search_query(narrative[:200])
    _current_narrative.reset(ntoken)
    result["rag_passages"] = [{k: h.get(k) for k in ("book", "chapter", "section_title", "page_number", "score",
                                                     "excerpt", "passage", "source")} for h in (_last_rag.get() or [])]
    _last_rag.set(None)
    return result
