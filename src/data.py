import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE


def load_dataset() -> pd.DataFrame:
    """Charge le dataset tel quel (déjà nettoyé, pas de transformation)."""
    df = pd.read_csv(DATA_PATH)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Retourne la liste des 230 colonnes de symptômes (toutes sauf la cible)."""
    return [c for c in df.columns if c != TARGET_COLUMN]


def split_data(df: pd.DataFrame):
    """
    Sépare le dataset en X (symptômes) / y (maladie), puis en train/test.
    stratify=y garantit que chaque maladie garde la même proportion
    dans le train et le test, ce qui est essentiel avec 100 classes.
    """
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, feature_cols
