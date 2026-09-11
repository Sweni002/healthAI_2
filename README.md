# healthAI — Prédiction de maladies à partir de symptômes

Classification multi-classes (100 maladies, 230 symptômes binaires) avec
`RandomForestClassifier`, assortie d'un protocole d'évaluation protégé contre
la fuite de données.

> **Avertissement.** Ce projet est un exercice d'apprentissage automatique. Il
> ne pose aucun diagnostic et ne remplace pas un avis médical. La sortie doit
> être lue comme une liste d'hypothèses d'orientation (Top-3), jamais comme une
> conclusion.

---

## Installation

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Sous Linux ou macOS :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place ensuite `Diseases_and_Symptoms_dataset.csv` dans `data/raw/`.

## Utilisation

```bash
# Entraînement simple
python -m src.train

# Avec baseline, mesure de la fuite et validation croisée
python -m src.train --baseline --leakage-check --cv

# Inférence
python -m src.predict "cough" "shortness of breath" "wheezing"

# Chercher un nom de symptôme
python -m src.predict --search pain

# Tests
pytest tests/ -v
```

## Structure

```
healthAI/
├── data/raw/           # CSV source, jamais modifié
├── data/processed/     # données nettoyées
├── notebooks/          # exploration et soutenance
├── src/                # code réutilisable et testé
│   ├── config.py       # chemins, hyperparamètres, RANDOM_STATE
│   ├── data.py         # chargement, déduplication, groupes anti-fuite
│   ├── train.py        # split, entraînement, sauvegarde du bundle
│   ├── evaluate.py     # métriques Top-k, confusions, importances
│   └── predict.py      # DiseasePredictor
├── models/             # bundle .pkl (non versionné)
├── reports/figures/    # graphiques générés
└── tests/              # pytest
```

Le notebook importe depuis `src/` plutôt que de dupliquer le code : c'est ce
qui évite que les cellules divergent de ce qui tourne réellement.

---

## Note méthodologique : la fuite de données

C'est le point central du projet et la principale correction apportée à la
version initiale.

Avec seulement 230 features binaires, de nombreuses lignes partagent
exactement le même vecteur de symptômes. Un `train_test_split` classique place
alors les mêmes vecteurs des deux côtés : le modèle reconnaît les lignes de
test au lieu de généraliser.

La parade tient en deux étapes, implémentées dans `data.py` et `train.py` :

1. Suppression des doublons **complets** (symptômes *et* maladie identiques).
2. Calcul d'une **signature** par vecteur de symptômes, utilisée comme clé de
   groupe par `StratifiedGroupKFold` — un même vecteur ne peut donc jamais se
   retrouver à la fois en train et en test.

Les lignes aux symptômes identiques mais à la maladie différente sont
conservées : elles traduisent une ambiguïté réelle du dataset et fixent une
borne supérieure à l'accuracy atteignable. Aucun modèle ne peut départager
deux lignes identiques portant des labels différents.

L'option `--leakage-check` chiffre l'écart entre split naïf et split groupé :
c'est le nombre à présenter en soutenance.

## Autres choix à défendre

- **`class_weight` omis** — les classes sont quasi équilibrées (ratio max/min
  ≈ 1,5). `'balanced'` n'aurait aucun effet utile et fausserait la lecture des
  probabilités.
- **Top-3 plutôt que Top-1** — le Top-1 plafonne autour de 85 % quand le Top-3
  dépasse 95 %. La sortie utile est donc une liste ordonnée d'hypothèses.
- **Baseline linéaire systématique** — si la régression logistique fait jeu
  égal avec la forêt, le problème est essentiellement linéaire et la complexité
  n'est pas justifiée. C'est une conclusion à défendre, pas un échec.
- **`feature_columns` dans le bundle** — à l'inférence, le vecteur d'entrée
  doit être reconstruit dans l'ordre exact des colonnes d'entraînement. Un
  mauvais ordre ne lève aucune exception : le modèle prédit simplement
  n'importe quoi.

## Pistes d'amélioration

- Réduction de features : supprimer les symptômes d'importance quasi nulle.
- `RandomizedSearchCV` sur `max_depth`, `min_samples_leaf`, `max_features`,
  avec le même `StratifiedGroupKFold`.
- `HistGradientBoostingClassifier` ou XGBoost, souvent meilleurs que la forêt
  sur des features binaires creuses.
- Regroupement hiérarchique des maladies systématiquement confondues.
- `CalibratedClassifierCV` pour que les probabilités affichées soient
  interprétables — indispensable si une interface les montre à l'utilisateur.
