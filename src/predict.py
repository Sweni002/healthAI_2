import json
import sys

import joblib
import numpy as np
import pandas as pd

from .config import (
    BEST_MODEL_PATH,
    LABEL_ENCODER_PATH,
    FEATURE_NAMES_PATH,
    DISCLAIMER,
    MIN_RELIABLE_SYMPTOMS,
)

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
    à l'entraînement. Les symptômes inconnus sont ignorés et signalés.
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

    return pd.DataFrame([vector], columns=feature_cols)


def predict_disease(present_symptoms: list, top_k: int = 3) -> dict:
    """
    Prédit la maladie et les top_k hypothèses.
    Lève ValueError si aucun symptôme n'est reconnu. La clé "warning" contient un
    message si trop peu de symptômes sont reconnus, sinon None.
    """
    model, label_encoder, _ = _load_artifacts()
    X_new = symptoms_to_vector(present_symptoms)

    n_recognized = int(X_new.values.sum())
    if n_recognized == 0:
        raise ValueError("Aucun symptôme reconnu : prédiction impossible.")

    warning = None
    if n_recognized < MIN_RELIABLE_SYMPTOMS:
        warning = (
            f"Résultat peu fiable : {n_recognized} symptôme(s) reconnu(s), "
            f"au moins {MIN_RELIABLE_SYMPTOMS} recommandés."
        )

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
        "warning": warning,
        "disclaimer": DISCLAIMER,
    }


def main():
    """Permet un test rapide en ligne de commande."""
    if len(sys.argv) < 2:
        print('Usage : python -m src.predict "symptome 1" "symptome 2" ...')
        sys.exit(1)

    symptoms = sys.argv[1:]
    try:
        result = predict_disease(symptoms)
    except ValueError as e:
        sys.exit(f"Erreur : {e}")

    print(f"\nSymptômes fournis : {symptoms}")
    print(f"Maladie prédite    : {result['prediction']}")
    if result["top_k"]:
        print("\nTop probabilités :")
        for disease, proba in result["top_k"]:
            print(f"  - {disease:40s} {proba:.2%}")
    if result["warning"]:
        print(f"\n[Attention] {result['warning']}")
    print(f"\n{result['disclaimer']}")


if __name__ == "__main__":
    main()