
from pathlib import Path

# --- Arborescence du projet -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent  # racine de Health_IA/
DATA_PATH = BASE_DIR / "data" / "raw" / "Diseases_and_Symptoms_dataset.csv"
MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

# --- Fichiers de sortie ------------------------------------------------------
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"          # meilleur modèle optimisé
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"    # encodeur des classes (maladies)
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"      # ordre exact des 230 symptômes
COMPARISON_RESULTS_PATH = MODELS_DIR / "model_comparison.csv"  # tableau comparatif des modèles
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix_top20.png"
CLASSIFICATION_REPORT_PATH = MODELS_DIR / "classification_report.txt"

# --- Constantes ML -----------------------------------------------------------
TARGET_COLUMN = "diseases"
TEST_SIZE = 0.2

RANDOM_STATE = 42  # fixé pour la reproductibilité (split identique dans tous les scripts)

# En dessous de ce nombre de symptômes reconnus, la prédiction est signalée comme
# peu fiable (accuracy mesurée : ~37 % avec 2 symptômes, ~69 % avec 3, ~82 % avec 4).
MIN_RELIABLE_SYMPTOMS = 4

DISCLAIMER = (
    "⚠️ Ce projet est réalisé dans un cadre académique. La prédiction fournie est une "
    "aide à la décision statistique basée sur des symptômes déclarés ; elle ne constitue "
    "en aucun cas un diagnostic médical. Toute décision de santé doit être prise par un "
    "professionnel de santé qualifié."
)
