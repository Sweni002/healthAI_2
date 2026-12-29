import json
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import FEATURE_NAMES_PATH
from .predict import predict_disease

app = FastAPI(title="Prédiction de maladie API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# SCHÉMAS
# =====================================================
class SymptomInput(BaseModel):
    symptoms: List[str] = Field(..., min_length=1, examples=[["fever", "cough", "headache"]])
    top_k: int = Field(3, ge=1, le=10)


# =====================================================
# UTILS
# =====================================================
def load_symptom_list() -> List[str]:
    with open(FEATURE_NAMES_PATH, encoding="utf-8") as f:
        return json.load(f)


# =====================================================
# ROUTES
# =====================================================
@app.get("/")
def root():
    return {"status": "ok", "message": "API de prédiction de maladie"}


@app.get("/symptoms")
def list_symptoms():
    """Liste des symptômes reconnus par le modèle."""
    try:
        symptoms = load_symptom_list()
        return {"count": len(symptoms), "symptoms": symptoms}
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Modèle non entraîné : lancez `python -m src.train`.")


@app.post("/predict")
def predict_endpoint(data: SymptomInput):
    symptoms = [s.strip() for s in data.symptoms if s and s.strip()]
    if not symptoms:
        raise HTTPException(status_code=400, detail="Veuillez fournir au moins un symptôme.")

    known = set(load_symptom_list())
    recognized = [s for s in symptoms if s.lower() in known]
    unknown = [s for s in symptoms if s.lower() not in known]

    if not recognized:
        raise HTTPException(
            status_code=422,
            detail={"message": "Aucun symptôme reconnu.", "unknown_symptoms": unknown},
        )

    try:
        result = predict_disease(recognized, top_k=data.top_k)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Modèle non entraîné : lancez `python -m src.train`.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    top_k = [{"disease": d, "probability": p} for d, p in (result["top_k"] or [])]

    return {
        "prediction": result["prediction"],
        "top_k": top_k,
        "recognized_symptoms": recognized,
        "unknown_symptoms": unknown,
        "warning": result["warning"],
        "disclaimer": result["disclaimer"],
    }