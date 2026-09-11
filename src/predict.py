import json
import sys

import joblib
import numpy as np
import pandas as pd

from config import BEST_MODEL_PATH, LABEL_ENCODER_PATH, FEATURE_NAMES_PATH, DISCLAIMER

# --- Chargement des artefacts (une seule fois, au chargement du module) -----
_model = None
_label_encoder = None
_feature_cols = None


def _load_artifacts():
    """Charge paresseusement le modèle, l'encodeur et la liste des features."""
    global _model, _label_encoder, _feature_cols
    if _model is None:
        _model = joblib.load(BEST_MODEL_PATH)
        _label_encoder = joblib.load(LABEL_ENCODER_PATH)
        with open(FEATURE_NAMES_PATH) as f:
            _feature_cols = json.load(f)
    return _model, _label_encoder, _feature_cols


def symptoms_to_vector(present_symptoms: list) -> pd.DataFrame:
    """
    Convertit une liste de symptômes (noms de colonnes, ex: "headache") en un
    vecteur binaire aligné exactement sur l'ordre des 230 features utilisées
    à l'entraînement. Les symptômes inconnus (mal orthographiés, absents du
    dataset) sont ignorés et signalés.
    """
    _, _, feature_cols = _load_artifacts()

    vector = {col: 0 for col in feature_cols}
    unknown = []
    for symptom in present_symptoms:
        key = symptom.strip().lower()
        if key in vector:
            vector[key] = 1
        else:
            unknown.append(symptom)

    if unknown:
        print(f"[Attention] Symptômes non reconnus et ignorés : {unknown}")

    # DataFrame à une ligne, colonnes dans le même ordre que le training
    return pd.DataFrame([vector], columns=feature_cols)


def predict_disease(present_symptoms: list, top_k: int = 3) -> dict:
   
    model, label_encoder, _ = _load_artifacts()
    X_new = symptoms_to_vector(present_symptoms)

    pred_encoded = model.predict(X_new)[0]
    prediction = label_encoder.inverse_transform([pred_encoded])[0]

    top_k_results = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_new)[0]
        top_indices = np.argsort(proba)[::-1][:top_k]
        top_k_results = [
            (label_encoder.inverse_transform([i])[0], round(float(proba[i]), 4))
            for i in top_indices
        ]

    return {
        "prediction": prediction,
        "top_k": top_k_results,
        "disclaimer": DISCLAIMER,
    }


def main():
    """Permet un test rapide en ligne de commande."""
    if len(sys.argv) < 2:
        print("Usage : python src/predict.py \"symptome 1\" \"symptome 2\" ...")
        sys.exit(1)

    symptoms = sys.argv[1:]
    result = predict_disease(symptoms)

    print(f"\nSymptômes fournis : {symptoms}")
    print(f"Maladie prédite    : {result['prediction']}")
    if result["top_k"]:
        print("\nTop probabilités :")
        for disease, proba in result["top_k"]:
            print(f"  - {disease:40s} {proba:.2%}")
    print(f"\n{result['disclaimer']}")


if __name__ == "__main__":
    main()

import pandas as pd
import joblib
from pathlib import Path

data_clean_file = Path("data/processed/dataset_clean.csv")
model_path=Path("models/model.pkl")

def load_symptom_list():
    
    df=pd.read.csv(data_clean_file)
    symptom_column = [column for column in df.columns if column!="diseases"  ]
    return symptom_column

def predict_disease(input_symptoms: list):
    
    # predire la maladie a partir liste de symptome
    
    if not model_path.exists():
        raise FileNotFoundError(f"Le modèle est introuvable à l'emplacement : {model_path}")
    
    model = joblib.load(model_path)
    all_symptom_columns=load_symptom_list()
    
    input_data={col:0 for col in all_symptom_columns}
    matched_symptoms = []
    
    for symptom in input_symptoms:
        symptom_clean = symptom.strip().lower()
        for col in all_symptom_columns:
            if col.strip().lower() == symptom_clean:
                input_data[col] = 1
                matched_symptoms.append(col)
                break
    X_input=pd.DataFrame([input_data])
    prediction = model.predict(X_input)[0]
    
    probs = {}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_input)[0]
        classes = model.classes_
        top_indices = probabilities.argsort()[::-1][:3]
        probs={
            str(classes[i]): round(float(probabilities[i])*100, 2) 
            for i in top_indices
        }
    return{
        "predicted_disease": prediction,
        "matched_symptoms": matched_symptoms,
        "probabilities": probs
    }
