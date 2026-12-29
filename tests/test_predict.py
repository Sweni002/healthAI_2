"""Artefacts, inférence et performance minimale du modèle."""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

import main
from src.config import DISCLAIMER, MIN_RELIABLE_SYMPTOMS, TARGET_COLUMN
from src.data import get_feature_columns, split_data
from src.predict import predict_disease, symptoms_to_vector

ABDO = ["sharp abdominal pain", "nausea", "vomiting", "diarrhea", "fever",
        "decreased appetite", "stomach bloating", "upper abdominal pain"]


# --- Artefacts ---------------------------------------------------------------
def test_artefacts_coherents(artifacts):
    model, encoder, features = artifacts
    assert len(features) == 230 == model.n_features_in_
    assert len(encoder.classes_) == 100 == len(model.classes_)


def test_ordre_des_features_identique_au_dataset(df, artifacts):
    assert artifacts[2] == get_feature_columns(df)


# --- Vectorisation -----------------------------------------------------------
def test_vecteur_aligne(artifacts):
    features = artifacts[2]
    v = symptoms_to_vector(["cough", "fever"])
    assert list(v.columns) == features
    assert v.shape == (1, 230)
    assert v.values.sum() == 2
    assert v["cough"].iloc[0] == 1 and v["fever"].iloc[0] == 1


def test_casse_et_espaces_ignores(artifacts):
    assert symptoms_to_vector(["  COUGH "])["cough"].iloc[0] == 1


def test_symptome_inconnu_ignore(artifacts, capsys):
    v = symptoms_to_vector(["cough", "symptome_inexistant"])
    assert v.values.sum() == 1
    assert "symptome_inexistant" in capsys.readouterr().out


# --- Prédiction --------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 3, 5])
def test_top_k_format(artifacts, k):
    res = predict_disease(["cough", "fever"], top_k=k)
    assert len(res["top_k"]) == k
    probas = [p for _, p in res["top_k"]]
    assert probas == sorted(probas, reverse=True)
    assert all(0 <= p <= 1 for p in probas)
    assert res["prediction"] == res["top_k"][0][0]
    assert res["disclaimer"] == DISCLAIMER


def test_cas_clinique_appendicite(artifacts):
    res = predict_disease(ABDO)
    assert res["prediction"] == "appendicitis"


def test_prediction_deterministe(artifacts):
    assert predict_disease(ABDO) == predict_disease(ABDO)


def test_aucun_symptome_reconnu_leve_une_erreur(artifacts):
    with pytest.raises(ValueError):
        predict_disease(["symptome_inexistant"])


def test_avertissement_si_peu_de_symptomes(artifacts):
    assert predict_disease(["cough", "cough", "fever"])["warning"]  # doublon compté une fois
    assert predict_disease(ABDO[:MIN_RELIABLE_SYMPTOMS - 1])["warning"]
    assert predict_disease(ABDO[:MIN_RELIABLE_SYMPTOMS])["warning"] is None


def test_cli_refuse_symptome_inconnu(artifacts, monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "predict", "symptome_inexistant"])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code not in (0, None)


# --- Performance (test de non-régression) -----------------------------------
@pytest.fixture(scope="module")
def test_set_scores(df, artifacts):
    model, encoder, features = artifacts
    _, X_test, _, y_test, _ = split_data(df)
    y = encoder.transform(y_test)
    proba = model.predict_proba(X_test[features])
    return y, proba, model.classes_


def test_accuracy_minimale(test_set_scores):
    y, proba, _ = test_set_scores
    assert accuracy_score(y, proba.argmax(1)) >= 0.85


def test_f1_macro_minimal(test_set_scores):
    y, proba, _ = test_set_scores
    assert f1_score(y, proba.argmax(1), average="macro") >= 0.85


def test_top3_accuracy_minimale(test_set_scores):
    y, proba, classes = test_set_scores
    assert top_k_accuracy_score(y, proba, k=3, labels=classes) >= 0.95


def test_bat_la_baseline_classe_majoritaire(df, test_set_scores):
    y, proba, _ = test_set_scores
    baseline = df[TARGET_COLUMN].value_counts(normalize=True).iloc[0]
    assert accuracy_score(y, proba.argmax(1)) > 10 * baseline
