import gradio as gr

from src.config import FEATURE_NAMES_PATH, DISCLAIMER
from src.predict import predict_disease


# Charger la liste des symptômes reconnus
with open(FEATURE_NAMES_PATH, encoding="utf-8") as f:
    SYMPTOMS = sorted(__import__("json").load(f))


def predict(symptoms):
    """Prédit une maladie à partir des symptômes sélectionnés."""

    if not symptoms:
        return "Veuillez sélectionner au moins un symptôme.", ""

    try:
        result = predict_disease(symptoms, top_k=3)

        prediction = f"### Résultat du modèle\n**Classe prédite :** {result['prediction']}"

        if result["top_k"]:
            details = "\n".join(
                f"- **{disease}** : {probability:.2%}"
                for disease, probability in result["top_k"]
            )
        else:
            details = "Les probabilités ne sont pas disponibles pour ce modèle."

        return prediction, details

    except Exception as exc:
        return (
            "La prédiction n'a pas pu être effectuée.",
            f"Erreur technique : {exc}",
        )


with gr.Blocks(title="healthAI — Prédiction expérimentale") as demo:
    gr.Markdown(
        """
       
        ### Prédiction expérimentale à partir de symptômes

        Sélectionnez les symptômes observés, puis cliquez sur **Prédire**.
        """
    )

    symptoms_input = gr.Dropdown(
        choices=SYMPTOMS,
        multiselect=True,
        label="Symptômes",
        info="Vous pouvez rechercher et sélectionner plusieurs symptômes.",
    )

    predict_button = gr.Button("Prédire", variant="primary")

    prediction_output = gr.Markdown(label="Prédiction")
    details_output = gr.Markdown(label="Autres résultats du modèle")

    predict_button.click(
        fn=predict,
        inputs=symptoms_input,
        outputs=[prediction_output, details_output],
    )

    gr.Markdown(f"### Avertissement\n{DISCLAIMER}")


if __name__ == "__main__":
    demo.launch()