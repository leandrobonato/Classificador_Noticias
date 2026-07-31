"""Testes básicos do pipeline de pré-processamento e inferência."""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import MODEL_PATH
from src.preprocessing import clean_text


def test_clean_text_lowercases_and_strips_punctuation():
    result = clean_text("Hello, World! Visit http://example.com or email me@test.com 123")
    assert result == result.lower()
    assert "http" not in result
    assert "@" not in result
    assert "123" not in result
    assert "," not in result and "!" not in result


def test_clean_text_collapses_whitespace():
    assert clean_text("a    b\n\nc") == "a b c"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Modelo ainda não treinado (rode `python -m src.train`).")
def test_predict_news_returns_valid_category():
    from src.predict import predict_news

    result = predict_news(
        "The team won the championship game last night after a thrilling final."
    )
    assert result["categoria_prevista"] in {"Política", "Esporte", "Tecnologia"}
    assert 0.0 <= result["confianca"] <= 1.0
    assert len(result["ranking"]) == 3
