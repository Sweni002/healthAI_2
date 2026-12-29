"""Qualité des données et protocole de split."""
import numpy as np
import pytest

from src.config import TARGET_COLUMN, TEST_SIZE
from src.data import get_feature_columns, split_data


def test_dimensions(df):
    assert df.shape[1] == 231
    assert len(get_feature_columns(df)) == 230
    assert df[TARGET_COLUMN].nunique() == 100


def test_pas_de_valeurs_manquantes(df):
    assert df.isna().sum().sum() == 0


def test_symptomes_binaires(df):
    values = np.unique(df[get_feature_columns(df)].values)
    assert set(values.tolist()) <= {0, 1}


def test_chaque_ligne_a_au_moins_un_symptome(df):
    assert (df[get_feature_columns(df)].sum(axis=1) > 0).all()


def test_classes_raisonnablement_equilibrees(df):
    counts = df[TARGET_COLUMN].value_counts()
    assert counts.max() / counts.min() < 2


def test_split_taille_et_disjonction(df):
    X_train, X_test, y_train, y_test, _ = split_data(df)
    assert len(X_test) == pytest.approx(len(df) * TEST_SIZE, abs=1)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_stratifie(df):
    _, _, y_train, y_test, _ = split_data(df)
    p_train = y_train.value_counts(normalize=True)
    p_test = y_test.value_counts(normalize=True).reindex(p_train.index)
    assert (p_train - p_test).abs().max() < 0.001


def test_split_reproductible(df):
    a = split_data(df)[1].index
    b = split_data(df)[1].index
    assert a.equals(b)


def test_fuite_limitee_entre_train_et_test(df):
    """Part des lignes de test dont le vecteur de symptômes exact existe en train."""
    X_train, X_test, *_ = split_data(df)
    sig_train = set(map(bytes, X_train.values.astype(np.int8)))
    overlap = np.mean([bytes(r) in sig_train for r in X_test.values.astype(np.int8)])
    assert overlap < 0.10
