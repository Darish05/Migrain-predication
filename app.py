from datetime import datetime
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from migraine_models_enhanced import EnhancedMigrainePredictor


app = FastAPI(
    title="Migraine Prediction API",
    description="Professional API for migraine risk and severity prediction",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = EnhancedMigrainePredictor()


class PatientInput(BaseModel):
    age: int = Field(..., ge=10, le=100)
    gender: int = Field(..., ge=0, le=1)
    sleep_hours: float = Field(..., ge=0, le=24)
    sleep_quality: int = Field(..., ge=1, le=10)
    stress_level: int = Field(..., ge=1, le=10)
    hydration: int = Field(..., ge=0, le=10)
    exercise: int = Field(..., ge=0, le=7)
    screen_time: float = Field(..., ge=0, le=24)
    caffeine_intake: int = Field(..., ge=0, le=10)
    alcohol_intake: int = Field(..., ge=0, le=10)
    weather_changes: int = Field(..., ge=0, le=1)
    menstrual_cycle: int = Field(..., ge=0, le=1)
    dehydration: int = Field(..., ge=0, le=1)
    bright_light: int = Field(..., ge=0, le=1)
    loud_noises: int = Field(..., ge=0, le=1)
    strong_smells: int = Field(..., ge=0, le=1)
    missed_meals: int = Field(..., ge=0, le=1)
    specific_foods: int = Field(..., ge=0, le=1)
    physical_activity: int = Field(..., ge=0, le=1)
    neck_pain: int = Field(..., ge=0, le=1)
    weather_pressure: float
    humidity: float = Field(..., ge=0, le=100)
    temperature_change: float


@app.on_event("startup")
async def startup_event() -> None:
    # Try to load pre-trained models; if not found, models will train on-demand
    try:
        predictor.load_models()
    except Exception:
        pass  # Models will be trained on first prediction if needed


@app.get("/")
async def root() -> Dict[str, Any]:
    return {
        "name": "Migraine Prediction API",
        "version": "3.0.0",
        "mode": "prediction-focused",
        "endpoints": ["/predict", "/health", "/models-info", "/retrain", "/generate-synthetic"],
    }


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    loaded = predictor.bundle is not None or predictor.load_models()
    return {
        "status": "healthy" if loaded else "degraded",
        "timestamp": datetime.utcnow().isoformat(),
        "models_loaded": loaded,
    }


@app.get("/models-info")
async def models_info() -> Dict[str, Any]:
    if predictor.bundle is None and not predictor.load_models():
        raise HTTPException(status_code=404, detail="Model bundle not found. Train models first.")
    assert predictor.bundle is not None
    return {
        "best_models": predictor.bundle["best_models"],
        "metrics": predictor.bundle["metrics"],
        "data": predictor.bundle["data"],
        "trained_at": predictor.bundle["trained_at"],
    }


@app.post("/predict")
async def predict(patient: PatientInput) -> Dict[str, Any]:
    result = predictor.predict(patient.model_dump())
    if result is None:
        raise HTTPException(status_code=500, detail="Prediction failed: models unavailable")

    return {
        "success": True,
        "prediction": result,
    }


@app.post("/retrain")
async def retrain() -> Dict[str, Any]:
    try:
        predictor.generate_synthetic_data(multiplier=0.5)
        bundle = predictor.train_models(include_synthetic=True)
        return {
            "success": True,
            "message": "Training complete",
            "best_models": bundle["best_models"],
            "metrics": bundle["metrics"],
            "data": bundle["data"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/generate-synthetic")
async def generate_synthetic(multiplier: float = 0.5) -> Dict[str, Any]:
    try:
        syn_df = predictor.generate_synthetic_data(multiplier=multiplier)
        return {
            "success": True,
            "rows_generated": int(len(syn_df)),
            "path": str(predictor.synthetic_path),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)