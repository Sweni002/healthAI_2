import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import joblib

from .config import (
    TARGET_COLUMN,
    RANDOM_STATE,
    BEST_MODEL_PATH,
    LABEL_ENCODER_PATH,
    FEATURE_NAMES_PATH,
    COMPARISON_RESULTS_PATH,
)
from .data import load_dataset, split_data
from .evaluate import evaluate_model, print_evaluation

def quick_dataset_check(df: pd.DataFrame) -> None:
    """Vérifications rapides : forme, valeurs manquantes, équilibre des classes."""
    print("=" * 70)
    print("1. ANALYSE RAPIDE DU DATASET")
    print("=" * 70)
    print(f"Dimensions            : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print(f"Valeurs manquantes    : {df.isnull().sum().sum()}")
    print(f"Lignes dupliquées     : {df.duplicated().sum()}")
    print(f"Nombre de maladies    : {df[TARGET_COLUMN].nunique()}")

    counts = df[TARGET_COLUMN].value_counts()
    print(
        f"Effectif par classe   : min={counts.min()}, max={counts.max()}, "
        f"moyenne={counts.mean():.0f}"
    )
    # Le dataset est raisonnablement équilibré (min ~800, max ~1220 par classe),
    # ce qui justifie l'usage de métriques macro sans pondération supplémentaire.
    print()


def build_candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=30,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=1,
        ),
    }


def compare_models(models: dict, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    print("=" * 70)
    print("3. ENTRAINEMENT ET COMPARAISON DES MODELES")
    print("=" * 70)

    results = []
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred = model.predict(X_test)
        predict_time = time.time() - t0

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        print(f"\n{name}")
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Precision : {prec:.4f} (macro)")
        print(f"  Recall    : {rec:.4f} (macro)")
        print(f"  F1-score  : {f1:.4f} (macro)")
        print(f"  Temps     : train={train_time:.1f}s, predict={predict_time:.1f}s")

        results.append(
            {
                "model": name,
                "accuracy": acc,
                "precision_macro": prec,
                "recall_macro": rec,
                "f1_macro": f1,
                "train_time_s": round(train_time, 2),
                "predict_time_s": round(predict_time, 2),
            }
        )

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    results_df.to_csv(COMPARISON_RESULTS_PATH, index=False)
    print(f"\nTableau comparatif sauvegardé -> {COMPARISON_RESULTS_PATH}")
    return results_df


def get_param_grid(model_name: str) -> dict:
    grids = {
        "Logistic Regression": {
            "C": [0.1, 1.0, 10.0],
            "solver": ["lbfgs"],
        },
        "Decision Tree": {
            "max_depth": [15, 25, None],
            "min_samples_leaf": [1, 3, 5],
        },
        "Random Forest": {
            "n_estimators": [100, 150],
            "max_depth": [20, 30],
            "min_samples_leaf": [1, 2],
        },
        "KNN": {
            "n_neighbors": [3, 5, 7],
            "weights": ["uniform", "distance"],
        },
    }
    return grids[model_name]


def build_base_estimator(model_name: str):

    builders = {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": lambda: RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=1
        ),
        "KNN": lambda: KNeighborsClassifier(n_jobs=1),
    }

    return builders[model_name]()


def tune_best_model(model_name: str, X_train, y_train):
    print("\n" + "=" * 70)
    print(f"5. OPTIMISATION DES HYPERPARAMETRES ({model_name})")
    print("=" * 70)

    estimator = build_base_estimator(model_name)
    param_grid = get_param_grid(model_name)

    # n_jobs=1 pour la même raison que build_candidate_models : un seul coeur
    # CPU est disponible dans cet environnement, paralléliser ne ferait que
    # dupliquer la mémoire utilisée sans accélérer le calcul.
    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=3,
        n_jobs=1,
        verbose=1,
    )

    t0 = time.time()
    grid_search.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"\nMeilleurs hyperparamètres : {grid_search.best_params_}")
    print(f"Meilleur score CV (F1 macro) : {grid_search.best_score_:.4f}")
    print(f"Temps de recherche : {elapsed:.1f}s")

    return grid_search.best_estimator_, grid_search.best_params_


def main():

    df = load_dataset()
    quick_dataset_check(df)

    print("=" * 70)
    print("2. SEPARATION X / y ET SPLIT TRAIN / TEST")
    print("=" * 70)
    label_encoder = LabelEncoder()
    df["_disease_encoded"] = label_encoder.fit_transform(df[TARGET_COLUMN])

    feature_cols = [
        c for c in df.columns if c not in (TARGET_COLUMN, "_disease_encoded")
    ]
    X = df[feature_cols]
    y = df["_disease_encoded"]

    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train : {X_train.shape[0]} lignes | Test : {X_test.shape[0]} lignes")
    print(f"Nombre de classes encodées : {len(label_encoder.classes_)}\n")

    models = build_candidate_models()
    results_df = compare_models(models, X_train, X_test, y_train, y_test)

    best_model_name = results_df.iloc[0]["model"]
    print("\n" + "=" * 70)
    print("4. SELECTION DU MEILLEUR MODELE")
    print("=" * 70)
    print(f"Modèle retenu : {best_model_name} (F1 macro le plus élevé)")
    print(results_df.to_string(index=False))

    tuned_model, best_params = tune_best_model(best_model_name, X_train, y_train)

    print("\n" + "=" * 70)
    print("6. REEVALUATION DU MODELE OPTIMISE SUR LE TEST SET")
    print("=" * 70)
    metrics, y_pred = evaluate_model(tuned_model, X_test, y_test)
    print_evaluation(metrics, y_test, y_pred, label_encoder)

    print("\n" + "=" * 70)
    print("7. SAUVEGARDE DU MODELE")
    print("=" * 70)
    joblib.dump(tuned_model, BEST_MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(feature_cols, f)

    meta = {
        "model_name": best_model_name,
        "best_params": best_params,
        "n_features": len(feature_cols),
        "n_classes": len(label_encoder.classes_),
    }
    with open(f"{BEST_MODEL_PATH.parent}/model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Modèle sauvegardé          -> {BEST_MODEL_PATH}")
    print(f"Encodeur de labels sauvegardé -> {LABEL_ENCODER_PATH}")
    print(f"Liste des features sauvegardée -> {FEATURE_NAMES_PATH}")
    print("\nEntraînement terminé avec succès.")


if __name__ == "__main__":
    main()
