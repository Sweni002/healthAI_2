import json

import joblib
import matplotlib
matplotlib.use("Agg")  # pas d'affichage interactif nécessaire
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from .config import (
    TARGET_COLUMN,
    BEST_MODEL_PATH,
    LABEL_ENCODER_PATH,
    FEATURE_NAMES_PATH,
    CONFUSION_MATRIX_PATH,
    CLASSIFICATION_REPORT_PATH,
)
from .data import load_dataset


def evaluate_model(model, X_test, y_test):
    """Calcule Accuracy / Precision / Recall / F1 (macro) pour un modèle donné."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    return metrics, y_pred


def plot_confusion_matrix_top_n(y_test, y_pred, label_encoder, n=20, save_path=CONFUSION_MATRIX_PATH):
    """
    Avec 100 classes, une matrice de confusion complète (100x100) est illisible.
    On affiche donc la matrice de confusion restreinte aux N maladies les plus
    fréquentes du jeu de test, ce qui reste interprétable visuellement.
    """
    values, counts = np.unique(y_test, return_counts=True)
    top_classes = values[np.argsort(counts)[::-1][:n]]

    mask_test = np.isin(y_test, top_classes)
    y_test_top = np.array(y_test)[mask_test]
    y_pred_top = y_pred[mask_test]

    cm = confusion_matrix(y_test_top, y_pred_top, labels=top_classes)
    class_names = label_encoder.inverse_transform(top_classes)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Réel")
    ax.set_title(f"Matrice de confusion — {n} maladies les plus fréquentes (test set)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Matrice de confusion (top {n} classes) sauvegardée -> {save_path}")


def print_evaluation(metrics, y_test, y_pred, label_encoder):
    """Affiche un résumé des métriques + rapport de classification détaillé."""
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision_macro']:.4f} (macro)")
    print(f"Recall    : {metrics['recall_macro']:.4f} (macro)")
    print(f"F1-score  : {metrics['f1_macro']:.4f} (macro)")

    report = classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        zero_division=0,
    )
    with open(CLASSIFICATION_REPORT_PATH, "w") as f:
        f.write(report)
    print(f"\nRapport de classification complet sauvegardé -> {CLASSIFICATION_REPORT_PATH}")

    plot_confusion_matrix_top_n(y_test, y_pred, label_encoder)


def main():
    """Recharge le modèle sauvegardé et le réévalue sur le jeu de test."""
    print("Chargement du modèle sauvegardé...")
    model = joblib.load(BEST_MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    with open(FEATURE_NAMES_PATH) as f:
        feature_cols = json.load(f)

    df = load_dataset()
    df["_disease_encoded"] = label_encoder.transform(df[TARGET_COLUMN])

    from sklearn.model_selection import train_test_split
    from .config import TEST_SIZE, RANDOM_STATE
    X = df[feature_cols]
    y = df["_disease_encoded"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    metrics, y_pred = evaluate_model(model, X_test, y_test)
    print_evaluation(metrics, y_test, y_pred, label_encoder)


if __name__ == "__main__":
    main()
