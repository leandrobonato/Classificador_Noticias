"""Demo interativa (Streamlit) do classificador de notícias em tempo real.

Executar com:  streamlit run app/app_streamlit.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import MODEL_PATH
from src.predict import predict_news

st.set_page_config(page_title="Classificador de Notícias", page_icon="📰", layout="centered")

st.title("📰 Classificador de Notícias (NLP)")
st.caption("TF-IDF + Machine Learning — classifica um texto em Política, Esporte ou Tecnologia em tempo real.")

if not MODEL_PATH.exists():
    st.error(
        "Modelo ainda não treinado. Rode `python -m src.train` no terminal antes de usar a demo."
    )
    st.stop()

exemplos = {
    "Selecione um exemplo...": "",
    "Exemplo — Esporte": (
        "The home team clinched the championship after a dramatic overtime goal "
        "in the final period, sending the crowd into a frenzy."
    ),
    "Exemplo — Tecnologia": (
        "The new graphics card features a faster GPU architecture and improved "
        "driver support for high resolution displays."
    ),
    "Exemplo — Política": (
        "The senator proposed a new bill regulating firearm sales, sparking "
        "intense debate among lawmakers about gun control policy."
    ),
}

escolha = st.selectbox("Ou carregue um exemplo:", list(exemplos.keys()))
texto = st.text_area(
    "Cole o texto da notícia:",
    value=exemplos[escolha],
    height=180,
    placeholder="Digite ou cole aqui o conteúdo da notícia...",
)

if st.button("Classificar", type="primary", use_container_width=True):
    if not texto.strip():
        st.warning("Digite algum texto antes de classificar.")
    else:
        resultado = predict_news(texto)
        st.success(f"**Categoria prevista:** {resultado['categoria_prevista']}")
        st.metric("Confiança", f"{resultado['confianca']:.1%}")

        df_ranking = pd.DataFrame(resultado["ranking"]).set_index("categoria")
        st.bar_chart(df_ranking["confianca"])

st.divider()
st.caption(
    "Projeto de portfólio — Pipeline de NLP com TF-IDF, Naive Bayes e SVM. "
    "Dataset: 20 Newsgroups (scikit-learn)."
)
