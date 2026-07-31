"""Funções de limpeza e normalização de texto para o classificador de notícias."""

import re

_URL_RE = re.compile(r"http\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_NON_ALPHA_RE = re.compile(r"[^a-zA-ZÀ-ÿ\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normaliza um texto bruto de notícia: minúsculas, sem URLs/e-mails/números/pontuação."""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def clean_series(series):
    """Aplica clean_text a uma pandas Series de textos."""
    return series.astype(str).map(clean_text)
