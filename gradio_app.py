"""Interface Gradio de healthAI (déploiement Hugging Face Spaces, matériel ZeroGPU).

Lancement local : python gradio_app.py  ->  http://127.0.0.1:7860
"""
import json

import gradio as gr

from src.config import DISCLAIMER, FEATURE_NAMES_PATH
from src.predict import predict_disease

# ZeroGPU exige au moins une fonction décorée @spaces.GPU au démarrage.
# Le modèle (régression logistique) tourne sur CPU : cette fonction n'est jamais
# appelée, donc aucun quota GPU n'est consommé. Hors Hugging Face, `spaces`
# est absent et ce bloc est ignoré.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except ImportError:
    pass

LOW_CONFIDENCE = 0.30  # en dessous, la première hypothèse est peu fiable

with open(FEATURE_NAMES_PATH, encoding="utf-8") as f:
    SYMPTOMS = sorted(json.load(f))


def predict(symptoms, top_k):
    if not symptoms:
        raise gr.Error("Sélectionnez au moins un symptôme.")

    try:
        result = predict_disease(symptoms, top_k=int(top_k))
    except ValueError as e:
        raise gr.Error(str(e))
    probas = {disease: proba for disease, proba in result["top_k"]}
    best = result["top_k"][0][1]

    summary = f"### Hypothèse principale : **{result['prediction']}**"
    if result["warning"]:  # trop peu de symptômes (seuil MIN_RELIABLE_SYMPTOMS)
        summary += f"\n\n⚠️ {result['warning']}"
    if best < LOW_CONFIDENCE:
        summary += (
            f"\n\n⚠️ Confiance faible ({best:.1%}). Les symptômes fournis ne "
            "suffisent pas à départager les maladies : ajoutez-en d'autres."
        )
    return probas, summary


with gr.Blocks(title="healthAI — Prédiction de maladies") as demo:
    gr.Markdown(
        "# 🩺 healthAI — Prédiction de maladies à partir de symptômes\n"
        "Régression logistique entraînée sur 96 088 cas, 230 symptômes et "
        "100 maladies. Accuracy Top-1 : 89,9 % — Top-3 : 98,5 %."
    )
    with gr.Row():
        with gr.Column():
            symptoms_in = gr.Dropdown(
                choices=SYMPTOMS,
                multiselect=True,
                label="Symptômes (en anglais, tapez pour rechercher)",
            )
            top_k_in = gr.Slider(1, 10, value=3, step=1, label="Nombre d'hypothèses")
            button = gr.Button("Prédire", variant="primary")
        with gr.Column():
            summary_out = gr.Markdown()
            probas_out = gr.Label(label="Hypothèses les plus probables")

    gr.Examples(
        examples=[
            [["sharp abdominal pain", "nausea", "vomiting", "diarrhea", "fever",
              "decreased appetite", "stomach bloating", "upper abdominal pain"], 3],
            [["cough", "shortness of breath", "wheezing"], 3],
            [["headache", "dizziness", "nausea"], 5],
        ],
        inputs=[symptoms_in, top_k_in],
    )
    gr.Markdown(DISCLAIMER)

    button.click(
        predict,
        inputs=[symptoms_in, top_k_in],
        outputs=[probas_out, summary_out],
        api_name="predict",
    )


if __name__ == "__main__":
    demo.launch()
