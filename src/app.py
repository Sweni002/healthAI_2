from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .predict import predict_disease, load_symptom_list

app=FastAPI(title=" Prédiction de maladie API", version="1.0.0")

class SymptomInput(BaseModel):
    symptoms: List[str]
    
    @app.post("/predict")
    def predict_endpoint(data: SymptomInput):
        if not data.symptoms:
            raise HTTPException(status_code=400, detail="Veuillez fournir au moins un symptôme.")
        try:
            result = predict_disease(data.symptoms)
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
