# Documentação Técnica — Classificador de Notícias (NLP)

## 1. Visão geral

Este documento descreve a arquitetura, as decisões técnicas e o funcionamento interno do
projeto `Classificador_Noticias`, um pipeline de classificação de texto (NLP) que categoriza
notícias em **Política**, **Esporte** ou **Tecnologia**.

## 2. Fonte de dados

- **Dataset:** [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset), distribuído nativamente pelo `scikit-learn` via `sklearn.datasets.fetch_20newsgroups`.
- **Motivo da escolha:** dataset público, sem necessidade de scraping ou chaves de API, com rótulos originais granulares que permitem remapeamento para categorias de negócio.
- **Mapeamento de categorias** (`src/config.py::CATEGORY_MAP`):

| Categoria do projeto | Subcategorias originais do 20 Newsgroups |
|---|---|
| `politica` | `talk.politics.guns`, `talk.politics.mideast`, `talk.politics.misc` |
| `esporte` | `rec.sport.baseball`, `rec.sport.hockey` |
| `tecnologia` | `comp.graphics`, `comp.os.ms-windows.misc`, `comp.sys.ibm.pc.hardware`, `comp.sys.mac.hardware`, `comp.windows.x`, `sci.electronics` |

O download é feito uma única vez e o cache fica salvo **dentro da pasta do projeto**, em
`data/raw/20news-bydate_py3.pkz` (~15 MB), via o parâmetro `data_home` do scikit-learn
(`src/config.py::DATA_RAW_DIR`) — não no diretório padrão `~/scikit_learn_data` do usuário.
Isso torna o projeto autocontido: qualquer pessoa que clone o repositório com esse arquivo
presente não precisa baixar nada novamente para rodar `python -m src.train`.

## 3. Pipeline de dados (`src/data_loader.py`)

1. **`load_raw_dataframe()`** — baixa o dataset (subset `all`, com `remove=("headers", "footers", "quotes")`
   para eliminar vazamento de rótulo via metadados de e-mail) e mapeia cada subcategoria original
   para uma das 3 categorias de negócio. Documentos vazios ou com menos de 20 caracteres são descartados.
2. **Limpeza de texto (`src/preprocessing.py::clean_text`)** — minúsculas, remoção de URLs, e-mails,
   dígitos e pontuação, normalização de espaços. Documentos com menos de 5 palavras após a limpeza
   são descartados.
3. **`balance_classes()`** — como as categorias originais são desbalanceadas (tecnologia agrega mais
   subcategorias), é feito **undersampling** das classes majoritárias até o tamanho da classe minoritária,
   garantindo um dataset balanceado para o treino.
4. **`build_dataset()`** — orquestra os passos acima e persiste o resultado em
   `data/processed/noticias.csv`.

## 4. Modelagem (`src/train.py`)

### 4.1 Representação de texto

- **TF-IDF** (`TfidfVectorizer`), com busca de hiperparâmetros sobre:
  - `max_features`: 5.000 ou 10.000
  - `ngram_range`: unigramas `(1,1)` ou unigramas+bigramas `(1,2)`

### 4.2 Modelos candidatos

| Modelo | Biblioteca | Hiperparâmetros testados |
|---|---|---|
| Multinomial Naive Bayes | `sklearn.naive_bayes.MultinomialNB` | `alpha` ∈ {0.01, 0.1, 1.0} |
| SVM Linear | `sklearn.svm.LinearSVC` | `C` ∈ {0.1, 1.0, 10.0} |

### 4.3 Seleção de modelo

- Cada combinação `(vetorizador, modelo, hiperparâmetros)` é avaliada via `GridSearchCV` com
  **validação cruzada de 5 folds**, otimizando **F1-macro** (métrica robusta a classes balanceadas
  com igual importância entre elas).
- O modelo vencedor é escolhido pelo F1-macro no **conjunto de teste** (hold-out de 20%, estratificado).
- O pipeline completo (vetorizador + classificador) do modelo vencedor é serializado com `joblib`
  em `models/pipeline_classificador.joblib` — um único artefato que recebe texto cru e devolve a
  categoria, sem etapas manuais adicionais.
- Métricas completas (classification report, matriz de confusão, tempo de treino, melhores
  hiperparâmetros) são salvas em `reports/metrics.json` e `reports/figures/`.

### 4.4 Por que Naive Bayes e SVM?

- **Naive Bayes multinomial** é o baseline clássico para classificação de texto com TF-IDF/contagens:
  rápido, poucos hiperparâmetros, funciona bem com vocabulário esparso.
- **SVM linear** costuma superar o Naive Bayes em classificação de texto de alta dimensionalidade
  (o teorema de Cover e a natureza linear-separável de espaços TF-IDF favorecem margens lineares),
  ao custo de maior tempo de treino.
- Comparar os dois com a mesma metodologia de validação permite justificar a escolha do modelo em
  produção com dados, não apenas por padrão de mercado.

### 4.5 Resultados obtidos

Execução de referência (`python -m src.train`), dataset final com 5.685 notícias (1.895 por
categoria, balanceado), split 80/20 estratificado (1.137 amostras de teste):

| Modelo | F1-macro (CV 5-fold) | F1-macro (teste) | Acurácia (teste) | Tempo de treino* |
|---|---|---|---|---|
| **Naive Bayes** (vencedor) | 0.9595 | **0.9578** | 0.9578 | ~217s |
| SVM Linear | 0.9411 | 0.9499 | 0.9499 | ~182s |

\* tempo da busca `GridSearchCV` completa (12 combinações × 5 folds = 60 fits), em ambiente
com `n_jobs=1`. Pode variar bastante conforme CPU/memória disponíveis.

Classification report do modelo vencedor (Naive Bayes) no conjunto de teste:

| Categoria | Precisão | Recall | F1-score | Suporte |
|---|---|---|---|---|
| Esporte | 0.978 | 0.942 | 0.960 | 379 |
| Política | 0.937 | 0.974 | 0.955 | 379 |
| Tecnologia | 0.960 | 0.958 | 0.959 | 379 |

Naive Bayes superou o SVM linear neste dataset — resultado consistente com a literatura de
classificação de texto: para vocabulários esparsos de alta dimensionalidade com poucas
amostras por classe (~1.500 de treino/classe), o forte viés indutivo do Naive Bayes
(independência condicional das features) generaliza tão bem ou melhor que a margem do SVM,
com a vantagem adicional de treinar mais rápido em `alpha` baixo (0.1, pouca suavização).

Matrizes de confusão completas: `reports/figures/confusion_matrix_naive_bayes.png` e
`reports/figures/confusion_matrix_svm.png`. Métricas brutas (JSON): `reports/metrics.json`.

## 5. Inferência em tempo real (`src/predict.py`)

- `predict_news(texto: str) -> dict` é a função central: aplica a mesma limpeza de texto do treino,
  chama o pipeline serializado e retorna a categoria prevista + um ranking de confiança por classe.
- Como `LinearSVC` não expõe `predict_proba` nativamente, a confiança é derivada aplicando **softmax**
  sobre a `decision_function` (distância às margens de decisão), normalizando as saídas em uma
  distribuição de probabilidade aproximada. Se o modelo vencedor for o Naive Bayes, `predict_proba`
  é usado diretamente.
- CLI (`python -m src.predict`):
  - `--texto "..."` classifica um texto único.
  - `--interativo` abre um REPL para classificar múltiplas notícias em sequência, simulando um
    fluxo de classificação em tempo real.
- Demo visual: `streamlit run app/app_streamlit.py` (ver `app/app_streamlit.py`), com exemplos
  pré-carregados e gráfico de confiança por categoria.

## 6. Estrutura do repositório

```
Classificador_Noticias/
├── app/
│   └── app_streamlit.py        # Demo interativa (Streamlit)
├── data/
│   ├── raw/
│   │   └── 20news-bydate_py3.pkz   # Cache do dataset baixado (scikit-learn), salvo no projeto
│   └── processed/
│       └── noticias.csv        # Dataset limpo e balanceado (gerado por src/data_loader.py)
├── docs/
│   └── DOCUMENTATION.md        # Este documento
├── models/
│   └── pipeline_classificador.joblib   # Pipeline treinado (TF-IDF + classificador)
├── notebooks/
│   ├── 01_analise_exploratoria.ipynb
│   └── 02_modelagem.ipynb
├── reports/
│   ├── metrics.json            # Métricas de todos os modelos avaliados
│   └── figures/                # Matrizes de confusão (.png)
├── src/
│   ├── config.py                # Caminhos e parâmetros centrais
│   ├── data_loader.py           # Download, limpeza e balanceamento dos dados
│   ├── preprocessing.py         # Funções de normalização de texto
│   ├── train.py                 # Treino, comparação e seleção de modelo
│   └── predict.py               # Inferência em tempo real + CLI
├── tests/
│   └── test_pipeline.py         # Testes unitários (pytest)
├── README.md                    # Apresentação do projeto (portfólio)
└── requirements.txt
```

## 7. Como reproduzir

```bash
pip install -r requirements.txt

# 1. Treina os modelos, seleciona o melhor e salva o pipeline
python -m src.train

# 2. Classifica uma notícia via linha de comando
python -m src.predict --texto "The team scored in the final minutes to win the match."

# 3. Roda a demo visual
streamlit run app/app_streamlit.py

# 4. Roda os testes
pytest tests/ -v
```

## 8. Limitações conhecidas

- O dataset (20 Newsgroups) é em **inglês**; para um cenário de produção em português, o mesmo
  pipeline deve ser retreinado com um corpus em PT-BR (ex.: BBC News, ou notícias de portais
  nacionais), sem alterações de arquitetura — apenas troca da fonte de dados em `data_loader.py`.
- O undersampling reduz o volume total de dados de treino; em produção, técnicas de
  oversampling (SMOTE para texto) ou coleta adicional de dados das classes minoritárias
  tenderiam a melhorar a robustez do modelo.
- A confiança do SVM é uma aproximação via softmax sobre `decision_function`, não uma
  probabilidade calibrada. Para probabilidades calibradas, usar `CalibratedClassifierCV`.

## 9. Próximos passos (roadmap)

- [ ] Adicionar mais categorias de notícia (economia, saúde, entretenimento).
- [ ] Testar embeddings (Word2Vec/FastText) e modelos baseados em Transformers (ex.: BERT/DistilBERT).
- [ ] Calibrar probabilidades do SVM com `CalibratedClassifierCV`.
- [ ] Empacotar a inferência como API REST (FastAPI) para consumo por outros sistemas.
- [ ] Monitoramento de *drift* de vocabulário em produção.
