import json
import warnings

import joblib
import pytest
from sklearn.exceptions import InconsistentVersionWarning

from src.config import (
    BEST_MODEL_PATH,
    DATA_PATH,
    FEATURE_NAMES_PATH,
    LABEL_ENCODER_PATH,
)
from src.data import load_dataset

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

requires_data = pytest.mark.skipif(not DATA_PATH.exists(), reason="dataset absent de data/raw/")
requires_model = pytest.mark.skipif(not BEST_MODEL_PATH.exists(), reason="modèle non entraîné")


@pytest.fixture(scope="session")
def df():
    if not DATA_PATH.exists():
        pytest.skip("dataset absent de data/raw/")
    return load_dataset()


@pytest.fixture(scope="session")
def artifacts():
    if not BEST_MODEL_PATH.exists():
        pytest.skip("modèle non entraîné")
    model = joblib.load(BEST_MODEL_PATH)
    encoder = joblib.load(LABEL_ENCODER_PATH)
    with open(FEATURE_NAMES_PATH, encoding="utf-8") as f:
        features = json.load(f)
    return model, encoder, features
