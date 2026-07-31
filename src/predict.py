"""Pipeline de inferência em tempo real: carrega o modelo treinado e classifica
novas notícias, com CLI para uso via linha de comando ou modo interativo."""

import argparse
import sys

import joblib
import numpy as np

from src.config import LABELS_PT, MODEL_PATH
from src.preprocessing import clean_text

_model = None


def _get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado em {MODEL_PATH}. Rode antes: python -m src.train"
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_news(text: str) -> dict:
    """Classifica uma notícia e retorna categoria prevista + score de confiança
    por classe (normalizado via softmax sobre a decision_function/log-proba)."""
    model = _get_model()
    cleaned = clean_text(text)

    classes = model.classes_
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba([cleaned])[0]
    else:
        raw = model.decision_function([cleaned])[0]
        raw = np.atleast_1d(raw)
        exp = np.exp(raw - np.max(raw))
        scores = exp / exp.sum()

    order = np.argsort(scores)[::-1]
    ranking = [
        {"categoria": LABELS_PT.get(classes[i], classes[i]), "confianca": round(float(scores[i]), 4)}
        for i in order
    ]
    return {
        "texto": text,
        "categoria_prevista": ranking[0]["categoria"],
        "confianca": ranking[0]["confianca"],
        "ranking": ranking,
    }


def _print_result(result: dict) -> None:
    print(f"\nCategoria prevista: {result['categoria_prevista']}  (confiança: {result['confianca']:.1%})")
    for item in result["ranking"]:
        print(f"  - {item['categoria']:<12} {item['confianca']:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classifica notícias em política, esporte ou tecnologia.")
    parser.add_argument("--texto", "-t", type=str, help="Texto da notícia a classificar.")
    parser.add_argument("--interativo", "-i", action="store_true", help="Modo interativo (REPL).")
    args = parser.parse_args()

    if args.interativo or not args.texto:
        print("Modo interativo — digite o texto da notícia (ou 'sair' para encerrar):")
        while True:
            try:
                text = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"sair", "exit", "quit"} or not text:
                break
            _print_result(predict_news(text))
    else:
        _print_result(predict_news(args.texto))


if __name__ == "__main__":
    sys.exit(main() or 0)
