from src.predict import predict_disease

if __name__ == "__main__":
    input_symptoms =["sharp abdominal pain", "nausea", "vomiting", "diarrhea", "fever", "decreased appetite", "stomach bloating", "upper abdominal pain"]
    result = predict_disease(input_symptoms, top_k=3)

    print(f"Symptômes fournis : {input_symptoms}")
    print(f"Maladie prédite   : {result['prediction']}")

    if result["top_k"]:
        print("\nTop probabilités :")
        for disease, proba in result["top_k"]:
            print(f"  - {disease:40s} {proba:.2%}")

    print(f"\n{result['disclaimer']}")