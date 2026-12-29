---
title: healthAI
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: gradio_app.py
short_description: Prédiction de maladies à partir de symptômes
---

# healthAI — Prédiction de maladies à partir de symptômes

Classification multi-classes : 100 maladies prédites à partir de 230 symptômes
binaires. Quatre modèles sont comparés ; le meilleur (régression logistique) est
optimisé, évalué, puis exposé via une ligne de commande et une API FastAPI.

> **Avertissement.** Ce projet est un exercice d'apprentissage automatique. Il
> ne pose aucun diagnostic et ne remplace pas un avis médical. La sortie doit
> être lue comme une liste d'hypothèses d'orientation (Top-3), jamais comme une
> conclusion.

---

## Résultats

Jeu de test : 20 % du dataset (19 218 lignes), split stratifié, `random_state=42`.

| Modèle              | Accuracy | F1 macro | Entraînement | Prédiction |
|---------------------|---------:|---------:|-------------:|-----------:|
| **Logistic Regression** | **0,899** | **0,899** | 14,2 s | 0,04 s |
| KNN (k=5)           | 0,873 | 0,872 | 0,1 s | 32,7 s |
| Random Forest       | 0,865 | 0,867 | 22,9 s | 2,8 s |
| Decision Tree       | 0,856 | 0,854 | 5,0 s | 0,05 s |

Modèle retenu : **régression logistique** (`alpha=1.0`, soit `C=1.0`, `solver="lbfgs"`), après
`GridSearchCV` (3 folds, score F1 macro).

| Métrique du modèle final | Valeur |
|---|---|
| Accuracy (Top-1) | 89,9 % |
| F1 macro | 89,9 % |
| Top-3 accuracy | 98,5 % |
| Accuracy avec split groupé (aucun vecteur commun entre train et test) | 89,3 % |

Les fichiers détaillés sont générés dans `models/` :
`model_comparison.csv`, `classification_report.txt`, `confusion_matrix_top20.png`.

---

## Installation

Python ≥ 3.12 (exigé par scikit-learn 1.10, version figée dans `requirements.txt`).

```powershell
python -m venv .venv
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

Placer ensuite `Diseases_and_Symptoms_dataset.csv` dans `data/raw/`.

## Utilisation

Toutes les commandes se lancent depuis la racine du projet.

### Point d'entrée unique : `main.py`

```bash
python main.py                         # entraîne si aucun modèle, puis lance l'API
python main.py train                   # entraînement complet
python main.py evaluate                # réévaluation du modèle sauvegardé
python main.py predict "cough" "fever" -k 5   # prédiction Top-5
python main.py api --port 8000 --reload       # API (docs sur http://127.0.0.1:8000/docs)
python main.py test                    # tests pytest (options transmises, ex. -q)
python main.py --help
```

### Modules individuels

```bash
# Entraînement complet : comparaison des 4 modèles, GridSearch, évaluation, sauvegarde
python -m src.train

# Réévaluer le modèle sauvegardé sur le jeu de test
python -m src.evaluate

# Prédiction en ligne de commande (noms de symptômes en anglais, voir models/feature_names.json)
python -m src.predict "cough" "shortness of breath" "wheezing"

# Exemple de cas clinique prédéfini
python -m src.test

# API REST (documentation interactive sur http://127.0.0.1:8000/docs)
uvicorn src.app:app --reload

# Tests automatisés
pytest tests -v
```

### API

| Méthode | Route | Rôle |
|---|---|---|
| GET  | `/`         | état de l'API |
| GET  | `/symptoms` | liste des 230 symptômes reconnus |
| POST | `/predict`  | prédiction Top-k |

```json
POST /predict
{ "symptoms": ["cough", "fever", "headache"], "top_k": 3 }
```

La réponse contient la maladie prédite, les `top_k` probabilités, les symptômes
reconnus et ignorés, un champ `warning` (renseigné si moins de 4 symptômes sont
reconnus, sinon `null`) et l'avertissement médical. Erreurs : `400` si la liste
est vide après nettoyage, `422` si aucun symptôme n'est reconnu ou si `top_k`
sort de l'intervalle [1, 10].

### Interface web Gradio

```bash
python gradio_app.py      # http://127.0.0.1:7860
```

Sélection des symptômes avec recherche, nombre d'hypothèses réglable, exemples
prêts à l'emploi, et alerte quand la confiance de la première hypothèse est
inférieure à 30 %.

## Déploiement sur Hugging Face Spaces

Le Space utilise le SDK **Gradio** sur le matériel **ZeroGPU**, gratuit pour
les comptes personnels (jusqu'à 2 Spaces ; e-mail vérifié et compte de plus de
30 jours requis). La configuration du Space est l'en-tête YAML en haut de ce
README.

1. Créer le Space sur https://huggingface.co/new-space : SDK **Gradio**,
   matériel **ZeroGPU**.
2. Envoyer les fichiers :

   ```powershell
   pip install -U huggingface_hub
   hf auth login        # token "Write" : huggingface.co/settings/tokens
   hf upload VOTRE_PSEUDO/healthAI . . --repo-type=space `
     --exclude ".venv/*" "data/*" ".git/*" "__pycache__/*" "*.pyc"
   ```

Le modèle tourne sur CPU : la fonction `@spaces.GPU` de `gradio_app.py` n'est
qu'un marqueur exigé par ZeroGPU et n'est jamais appelée, donc aucun quota GPU
n'est consommé. Après chaque réentraînement, relancer `hf upload`.

## Structure

```
healthAI_2/
├── main.py                  # point d'entrée : train / evaluate / predict / api / test
├── gradio_app.py            # interface web Gradio (Hugging Face Spaces)
├── Dockerfile               # image de l'API FastAPI (hébergement Docker)
├── data/
│   ├── raw/                 # CSV source, jamais modifié
│   └── processed/           # sortie optionnelle de prepare.py
├── models/                  # modèle, encodeur, features, rapports générés
├── reports/figures/         # figures (vide pour l'instant)
├── workflow.jpg             # schéma du workflow MLOps visé
├── src/
│   ├── config.py            # chemins, constantes, RANDOM_STATE, avertissement
│   ├── data.py              # chargement et split train/test stratifié
│   ├── prepare.py           # nettoyage optionnel (doublons, typage) -> data/processed/
│   ├── train.py             # comparaison des modèles, GridSearch, sauvegarde
│   ├── evaluate.py          # métriques, rapport de classification, matrice de confusion
│   ├── predict.py           # vectorisation des symptômes et prédiction Top-k
│   ├── app.py               # API FastAPI
│   └── test.py              # exemple de prédiction sur un cas clinique
└── tests/                   # pytest : données, prédiction, API
```

Artefacts sauvegardés par `src.train` :

| Fichier | Contenu |
|---|---|
| `best_model.joblib` | modèle optimisé |
| `label_encoder.joblib` | correspondance indice ↔ nom de maladie |
| `feature_names.json` | ordre exact des 230 colonnes d'entraînement |
| `model_meta.json` | nom du modèle, hyperparamètres, dimensions |

## Tests

36 tests `pytest`, répartis en trois fichiers :

- `test_data.py` : dimensions, absence de valeurs manquantes, valeurs binaires,
  équilibre des classes, split disjoint, stratifié et reproductible, fuite limitée.
- `test_predict.py` : cohérence des artefacts, ordre des features, gestion de la
  casse et des symptômes inconnus, avertissement si peu de symptômes, format du Top-k, cas clinique, et seuils de
  non-régression (accuracy ≥ 85 %, F1 macro ≥ 85 %, Top-3 ≥ 95 %).
- `test_api.py` : routes, réponses valides et entrées invalides.

Les tests sont ignorés automatiquement si le dataset ou le modèle est absent.

---

## Note méthodologique : fuite de données et doublons

Avec 230 features binaires, on peut craindre que des lignes identiques se
retrouvent à la fois en train et en test, ce qui gonflerait artificiellement
le score. L'analyse du dataset (96 088 lignes) montre que ce risque est faible :

- **0 doublon complet** (mêmes symptômes et même maladie).
- 8 924 lignes (9,3 %) partagent leur vecteur de symptômes avec au moins une autre
  ligne, toujours d'une maladie différente.
- Après le split, **7,3 %** seulement des lignes de test ont un vecteur déjà
  présent en train.
- Avec un split groupé par vecteur (`StratifiedGroupKFold`, un pli de 20 %), donc
  sans aucun vecteur commun, l'accuracy est de **89,3 %** contre 89,9 % : la
  fuite gonfle le score d'environ un demi-point seulement.

Attention à une mesure trompeuse : dans le split classique, l'accuracy sur les
seules lignes jamais vues atteint 94,2 %. Ce sous-ensemble écarte une grande
partie des cas ambigus, donc les plus difficiles ; il ne faut pas le présenter
comme la performance de généralisation.

Le split utilisé est donc un `train_test_split` stratifié classique. Un
`StratifiedGroupKFold` groupé par vecteur de symptômes reste une amélioration
possible (voir plus bas) : la mesure ci-dessus a été faite à part, elle n'est pas
implémentée dans `src/`.

**Borne supérieure.** 4 046 vecteurs de symptômes sont associés à plusieurs
maladies différentes. Aucun modèle ne peut départager deux lignes identiques
portant des labels différents : sur ce dataset, le Top-1 ne peut pas dépasser
environ **94,9 %**. Le modèle est à 89,9 %, et le Top-3 atteint 98,5 %.

## Choix à défendre

- **Comparaison de quatre familles de modèles** — linéaire, arbre, ensemble,
  voisinage. La régression logistique l'emporte : le problème est
  essentiellement linéaire et la complexité supplémentaire n'est pas justifiée.
  Elle est aussi la plus rapide en prédiction et la plus légère (≈ 180 Ko).
- **F1 macro comme critère de sélection** — chaque maladie pèse autant, quelle
  que soit sa fréquence.
- **Pas de `class_weight`** — les classes sont quasi équilibrées (803 à 1 219
  lignes par maladie, ratio ≈ 1,5).
- **Top-3 plutôt que Top-1** — la sortie utile est une liste ordonnée
  d'hypothèses, pas une réponse unique.
- **`feature_names.json`** — à l'inférence, le vecteur est reconstruit dans
  l'ordre exact des colonnes d'entraînement. Un mauvais ordre ne lève aucune
  exception : le modèle prédirait simplement n'importe quoi.
- **Matrice de confusion limitée aux 20 classes les plus fréquentes** — une
  matrice 100 × 100 serait illisible.

## Limites connues

- **Peu fiable avec peu de symptômes.** Accuracy mesurée (split groupé) : environ
  37 % avec 2 symptômes, 69 % avec 3, 82 % avec 4, 88 % avec 5. En dessous de 4
  symptômes reconnus, l'API et la ligne de commande affichent un avertissement ;
  si aucun symptôme n'est reconnu, la prédiction est refusée.
- **Données probablement synthétiques ou filtrées.** Au-dessus de 80 % de
  confiance, trois modèles différents ne font aucune erreur sur le jeu de test,
  ce qui est anormal pour de vraies données médicales. Les scores ne sont donc
  pas transposables à de vrais patients.
- **Probabilités non calibrées.** Elles servent à ordonner les hypothèses, pas
  à être lues comme des probabilités réelles.
- **Symptômes en anglais uniquement**, avec le nom exact des colonnes du
  dataset (insensible à la casse et aux espaces autour).
- **Version de scikit-learn.** Le modèle fourni a été sauvegardé avec
  scikit-learn 1.10.0 ; le charger avec une autre version affiche un
  avertissement. L'entraînement échoue avec une version antérieure à la 1.10
  (paramètre `alpha` absent).

## Pistes d'amélioration

- Avertir aussi sous un seuil de confiance, pas seulement de nombre de symptômes.
- `StratifiedGroupKFold` groupé par vecteur de symptômes, pour une validation
  strictement sans recouvrement.
- `CalibratedClassifierCV` pour des probabilités interprétables.
- Tester `HistGradientBoostingClassifier` ou XGBoost.
- Recherche de symptômes par mot-clé dans la CLI et l'API.
- Regroupement des maladies systématiquement confondues.
