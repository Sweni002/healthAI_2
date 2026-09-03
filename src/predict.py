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