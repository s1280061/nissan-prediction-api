"""FastAPI: 日産株 +5%上昇予測の推論API。

Endpoints:
    GET /health   ヘルスチェック
    GET /predict  最新の現実株価から推論(probability/signal/confidence/shap/...)

起動:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.inference import Predictor

app = FastAPI(title="Nissan AI Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

# モデルは起動時に一度だけロード
_predictor: Predictor | None = None
_cache: dict | None = None
_cache_ts: float = 0.0
CACHE_TTL = 300  # 5分(同一営業日の連打を吸収)


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor


@app.get("/health")
def health():
    try:
        p = get_predictor()
        return {
            "status": "ok",
            "model": "LightGBM",
            "features": len(p.features),
            "trainEnd": p.meta.get("train_end"),
        }
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"model not ready: {e}")


@app.get("/predict")
def predict():
    global _cache, _cache_ts
    now = time.time()
    if _cache and now - _cache_ts < CACHE_TTL:
        return _cache
    try:
        result = get_predictor().predict()
        _cache, _cache_ts = result, now
        return result
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"prediction failed: {e}")


@app.get("/history")
def history(days: int = 90):
    try:
        return get_predictor().history(days=max(10, min(days, 250)))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"history failed: {e}")


@app.get("/")
def root():
    return {"service": "Nissan AI Prediction API", "endpoints": ["/health", "/predict", "/history"]}
