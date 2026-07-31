"""Configurações centrais do projeto (caminhos e parâmetros)."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "pipeline_classificador.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
DATASET_CSV_PATH = DATA_PROCESSED_DIR / "noticias.csv"

RANDOM_STATE = 42

# Mapeamento das categorias originais do 20 Newsgroups para as 3 categorias
# de negócio do projeto (política, esporte, tecnologia).
CATEGORY_MAP = {
    "talk.politics.guns": "politica",
    "talk.politics.mideast": "politica",
    "talk.politics.misc": "politica",
    "rec.sport.baseball": "esporte",
    "rec.sport.hockey": "esporte",
    "comp.graphics": "tecnologia",
    "comp.os.ms-windows.misc": "tecnologia",
    "comp.sys.ibm.pc.hardware": "tecnologia",
    "comp.sys.mac.hardware": "tecnologia",
    "comp.windows.x": "tecnologia",
    "sci.electronics": "tecnologia",
}

LABELS_PT = {
    "politica": "Política",
    "esporte": "Esporte",
    "tecnologia": "Tecnologia",
}
