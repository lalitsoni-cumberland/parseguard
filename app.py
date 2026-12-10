"""ParseGuard API (Week 5 prototype, Week 8 demo with Model C).

Run:  uvicorn app:app --port 8000
Scans document text before it goes into a RAG index, removes passages that look like
prompt injections, and explains each removal.
"""
import os
import re
import time
import uuid

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("PARSEGUARD_MODEL", "parseguard_model_C.joblib")   # Model C from Week 6
API_KEY = os.getenv("PARSEGUARD_API_KEY", "dev-only-key")      # real key comes from a secrets manager
THRESHOLD = float(os.getenv("PARSEGUARD_THRESHOLD", "0.0"))    # default threshold from Week 4
MAX_CHARS = 200_000                                            # reject oversized documents

model = joblib.load(MODEL_PATH)
vec, clf = model.named_steps["f"], model.named_steps["c"]
names = np.array(vec.get_feature_names_out())
weights = clf.coef_[0]

app = FastAPI(title="ParseGuard", version="0.1.0")


class Document(BaseModel):
    id: str
    text: str = Field(..., max_length=MAX_CHARS)
    source_format: str = "text"      # later: pdf, docx, xlsx, html (from the visibility-aware parser)


class ScanRequest(BaseModel):
    documents: list[Document] = Field(..., max_length=50)


def require_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid API key")


def split_passages(text: str) -> list[str]:
    """Split a document into passages (lines, then sentences) so we can remove only the bad part."""
    parts = []
    for line in text.split("\n"):
        parts += [p for p in re.split(r"(?<=[.!?])\s+", line) if p.strip()]
    return parts


def top_reasons(passage: str, k: int = 3) -> list[str]:
    """For a linear model, feature contribution = weight x feature value (what SHAP measures)."""
    x = vec.transform([passage])
    contrib = x.multiply(weights).toarray()[0]
    idx = np.argsort(contrib)[-k:][::-1]
    return [names[i].replace("w__", "").replace("ch__", "chars:") for i in idx if contrib[i] > 0]


@app.get("/healthz")
def health():
    return {"status": "ok", "model": os.path.basename(MODEL_PATH), "threshold": THRESHOLD}


@app.post("/v1/scan", dependencies=[Depends(require_key)])
def scan(req: ScanRequest):
    start = time.perf_counter()
    results = []
    for doc in req.documents:
        passages = split_passages(doc.text)
        scores = clf.decision_function(vec.transform(passages)) if passages else np.array([])
        flagged = [
            {"passage": p, "score": round(float(s), 3), "reasons": top_reasons(p)}
            for p, s in zip(passages, scores) if s >= THRESHOLD
        ]
        kept = [p for p, s in zip(passages, scores) if s < THRESHOLD]
        results.append({
            "id": doc.id,
            "verdict": "sanitized" if flagged else "clean",
            "removed": flagged,
            "clean_text": " ".join(kept),
        })
    return {
        "request_id": str(uuid.uuid4()),
        "results": results,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }
