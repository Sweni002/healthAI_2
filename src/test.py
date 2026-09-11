from predict import predict_disease

if __name__ == "__main__":
   
    input_symptoms = ["fever", "cough", "headache"]
    result = predict_disease(input_symptoms)
    print(f"Symptomes detectés : {result['matched_symptoms']}")
    print(f"Maladie prédite : {result['predicted_disease']}")
    print(f"Probabilités : {result['probabilities']}")