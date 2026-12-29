"""Point d'entrée unique du projet healthAI.

Exemples :
    python main.py                       # entraîne si besoin, puis lance l'API
    python main.py train                 # entraînement complet
    python main.py evaluate              # réévaluation du modèle sauvegardé
    python main.py predict cough fever   # prédiction en ligne de commande
    python main.py api --port 8000       # API FastAPI (docs sur /docs)
    python main.py test                  # tests pytest
"""
import argparse
import sys

from src.config import BEST_MODEL_PATH


def cmd_train(_args):
    from src.train import main
    main()


def cmd_evaluate(_args):
    from src.evaluate import main
    main()


def cmd_predict(args):
    from src.predict import predict_disease

    try:
        result = predict_disease(args.symptoms, top_k=args.top_k)
    except ValueError as e:
        sys.exit(f"Erreur : {e}")
    print(f"\nSymptômes fournis : {args.symptoms}")
    print(f"Maladie prédite   : {result['prediction']}")
    if result["top_k"]:
        print(f"\nTop {args.top_k} :")
        for disease, proba in result["top_k"]:
            print(f"  - {disease:45s} {proba:.2%}")
    if result["warning"]:
        print(f"\n[Attention] {result['warning']}")
    print(f"\n{result['disclaimer']}")


def cmd_api(args):
    import uvicorn

    if not BEST_MODEL_PATH.exists():
        print("Aucun modèle trouvé : entraînement préalable...\n")
        cmd_train(args)
    print(f"\nAPI disponible sur http://{args.host}:{args.port}/docs\n")
    uvicorn.run("src.app:app", host=args.host, port=args.port, reload=args.reload)


def cmd_test(args):
    import pytest

    sys.exit(pytest.main(["tests", "-v", *args.pytest_args]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="healthAI — prédiction de maladies à partir de symptômes.",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("train", help="comparer les modèles, optimiser et sauvegarder le meilleur") \
        .set_defaults(func=cmd_train)
    sub.add_parser("evaluate", help="réévaluer le modèle sauvegardé sur le jeu de test") \
        .set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="prédire une maladie à partir de symptômes")
    p.add_argument("symptoms", nargs="+", help='symptômes en anglais, ex. "sharp chest pain"')
    p.add_argument("-k", "--top-k", type=int, default=3, help="nombre d'hypothèses (défaut : 3)")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("api", help="lancer l'API FastAPI (entraîne d'abord si aucun modèle)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true", help="rechargement auto (développement)")
    p.set_defaults(func=cmd_api)

    sub.add_parser("test", help="lancer les tests pytest (options supplémentaires transmises à pytest)") \
        .set_defaults(func=cmd_test)

    return parser


def main():
    parser = build_parser()
    args, extra = parser.parse_known_args()
    if args.command is None:  # aucune commande : lancement par défaut de l'API
        args, extra = parser.parse_known_args(["api", *extra])
    if args.command == "test":
        args.pytest_args = extra
    elif extra:
        parser.error(f"arguments non reconnus : {' '.join(extra)}")
    args.func(args)


if __name__ == "__main__":
    main()
