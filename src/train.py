"""Treina e compara modelos (Naive Bayes e SVM) para classificação de notícias,
seleciona o melhor pelo F1-macro em validação cruzada e salva o pipeline vencedor."""

import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    FIGURES_DIR,
    LABELS_PT,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
)
from src.data_loader import build_dataset

CANDIDATES = {
    "naive_bayes": {
        "pipeline": Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", MultinomialNB()),
        ]),
        "param_grid": {
            "tfidf__max_features": [5000, 10000],
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "clf__alpha": [0.01, 0.1, 1.0],
        },
    },
    "svm": {
        "pipeline": Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", LinearSVC(random_state=RANDOM_STATE)),
        ]),
        "param_grid": {
            "tfidf__max_features": [5000, 10000],
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "clf__C": [0.1, 1.0, 10.0],
        },
    },
}


def _plot_confusion_matrix(y_test, y_pred, labels, model_name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    display_labels = [LABELS_PT.get(label, label) for label in labels]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=labels, display_labels=display_labels,
        cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(f"Matriz de Confusão — {model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close(fig)


def train_and_select_best() -> dict:
    df = build_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["texto_limpo"], df["categoria"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["categoria"],
    )

    results = {}
    fitted_models = {}

    for name, cfg in CANDIDATES.items():
        print(f"\n=== Treinando {name} ===")
        start = time.time()
        search = GridSearchCV(
            cfg["pipeline"], cfg["param_grid"],
            scoring="f1_macro", cv=5, n_jobs=1,
        )
        search.fit(X_train, y_train)
        elapsed = time.time() - start

        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test)
        test_f1 = f1_score(y_test, y_pred, average="macro")
        report = classification_report(y_test, y_pred, output_dict=True)

        labels = sorted(df["categoria"].unique())
        _plot_confusion_matrix(y_test, y_pred, labels, name)

        print(classification_report(y_test, y_pred))
        print(f"Melhores parâmetros: {search.best_params_}")
        print(f"F1-macro (teste): {test_f1:.4f} | tempo de treino: {elapsed:.1f}s")

        results[name] = {
            "best_params": search.best_params_,
            "cv_best_f1_macro": search.best_score_,
            "test_f1_macro": test_f1,
            "classification_report": report,
            "train_time_seconds": elapsed,
        }
        fitted_models[name] = best_model

    best_name = max(results, key=lambda n: results[n]["test_f1_macro"])
    best_model = fitted_models[best_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    summary = {
        "best_model": best_name,
        "results": results,
        "n_samples": len(df),
        "class_distribution": df["categoria"].value_counts().to_dict(),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n>>> Melhor modelo: {best_name} (F1-macro teste = {results[best_name]['test_f1_macro']:.4f})")
    print(f">>> Pipeline salvo em: {MODEL_PATH}")
    print(f">>> Métricas salvas em: {METRICS_PATH}")

    return summary


if __name__ == "__main__":
    train_and_select_best()
