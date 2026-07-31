"""Carregamento do dataset 20 Newsgroups e mapeamento para as categorias do projeto."""

import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.utils import shuffle

from src.config import CATEGORY_MAP, DATA_RAW_DIR, DATASET_CSV_PATH, RANDOM_STATE
from src.preprocessing import clean_series


def load_raw_dataframe() -> pd.DataFrame:
    """Baixa (ou usa cache local, salvo dentro da pasta do projeto em
    data/raw/) o 20 Newsgroups e retorna um DataFrame com as colunas `texto`
    e `categoria`, já mapeadas para politica / esporte / tecnologia."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    categories = list(CATEGORY_MAP.keys())
    bunch = fetch_20newsgroups(
        data_home=str(DATA_RAW_DIR),
        subset="all",
        categories=categories,
        remove=("headers", "footers", "quotes"),
        random_state=RANDOM_STATE,
    )
    target_names = bunch.target_names
    df = pd.DataFrame({
        "texto": bunch.data,
        "categoria_original": [target_names[t] for t in bunch.target],
    })
    df["categoria"] = df["categoria_original"].map(CATEGORY_MAP)

    # remove documentos vazios/curtos demais após remoção de headers/quotes
    df = df[df["texto"].str.strip().str.len() > 20].reset_index(drop=True)
    return df


def balance_classes(df: pd.DataFrame, label_col: str = "categoria",
                     random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Faz undersampling das classes majoritárias para igualar o tamanho da
    classe minoritária, evitando viés do modelo em favor da classe mais frequente."""
    min_count = df[label_col].value_counts().min()
    parts = [
        group.sample(min_count, random_state=random_state)
        for _, group in df.groupby(label_col)
    ]
    balanced = pd.concat(parts, ignore_index=True)
    return shuffle(balanced, random_state=random_state).reset_index(drop=True)


def build_dataset(save_csv: bool = True) -> pd.DataFrame:
    """Pipeline completo: baixa dados brutos, limpa o texto, balanceia as
    classes e (opcionalmente) salva um CSV processado em data/processed/."""
    df = load_raw_dataframe()
    df["texto_limpo"] = clean_series(df["texto"])
    df = df[df["texto_limpo"].str.split().str.len() >= 5].reset_index(drop=True)
    df = balance_classes(df)

    if save_csv:
        DATASET_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATASET_CSV_PATH, index=False)

    return df


if __name__ == "__main__":
    dataset = build_dataset()
    print(dataset["categoria"].value_counts())
    print(f"Total de registros: {len(dataset)}")
    print(f"Salvo em: {DATASET_CSV_PATH}")
