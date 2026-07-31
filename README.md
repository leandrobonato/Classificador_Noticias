# 📰 Classificador de Notícias (NLP)

Pipeline de Machine Learning que classifica automaticamente notícias em **Política**, **Esporte**
ou **Tecnologia**, usando técnicas clássicas e consagradas de NLP (TF-IDF + Naive Bayes / SVM).
Projeto construído do zero: da coleta de dados à demo interativa em tempo real.

> Projeto de portfólio em Data Science — foco em pipeline completo e reprodutível, não apenas em notebook exploratório.

---

## ✨ Destaques

- **Pipeline automatizado ponta a ponta**: dados → limpeza → treino → seleção de modelo → inferência, tudo orquestrado por código, sem passos manuais.
- **Comparação justa entre modelos**: Naive Bayes e SVM Linear, ambos com busca de hiperparâmetros (`GridSearchCV`) e validação cruzada estratificada — o melhor modelo é escolhido por dados, não por padrão.
- **Classificação em tempo real**: CLI interativa e demo web (Streamlit) que classificam qualquer texto colado na hora.
- **Tratamento de desbalanceamento de classes** com undersampling, documentado na análise exploratória.
- **Artefato único de produção**: `models/pipeline_classificador.joblib` — um pipeline scikit-learn serializado que recebe texto cru e devolve categoria, pronto para ser plugado em qualquer serviço.

## 🧠 Stack técnica

`Python` · `scikit-learn` · `pandas` · `TF-IDF` · `Naive Bayes` · `SVM (LinearSVC)` · `Streamlit` · `Jupyter` · `pytest`

## 🗂️ Dataset

[20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)
(via `scikit-learn`), com subcategorias remapeadas para 3 categorias de negócio:

| Categoria | Subcategorias originais |
|---|---|
| **Política** | talk.politics.guns, talk.politics.mideast, talk.politics.misc |
| **Esporte** | rec.sport.baseball, rec.sport.hockey |
| **Tecnologia** | comp.graphics, comp.os.ms-windows.misc, comp.sys.ibm.pc.hardware, comp.sys.mac.hardware, comp.windows.x, sci.electronics |

## 🏗️ Arquitetura do pipeline

```mermaid
flowchart LR
    A[20 Newsgroups\nscikit-learn] --> B[Limpeza de texto\nsrc/preprocessing.py]
    B --> C[Balanceamento de classes\nundersampling]
    C --> D[TF-IDF Vectorizer]
    D --> E{GridSearchCV\n5-fold CV}
    E --> F1[Naive Bayes]
    E --> F2[SVM Linear]
    F1 --> G[Seleção pelo\nF1-macro]
    F2 --> G
    G --> H[Pipeline salvo\n.joblib]
    H --> I[CLI / Streamlit\nclassificação em tempo real]
```

## 📊 Resultados

Dataset final (após limpeza e balanceamento): **5.685 notícias**, 1.895 por categoria — split 80/20 estratificado (1.137 no conjunto de teste).

| Modelo | F1-macro (CV, 5-fold) | F1-macro (teste) | Acurácia (teste) | Melhores hiperparâmetros |
|---|---|---|---|---|
| **Naive Bayes** ⭐ | 0.9595 | **0.9578** | 0.9578 | `alpha=0.1`, `max_features=10000`, `ngram_range=(1,1)` |
| SVM Linear | 0.9411 | 0.9499 | 0.9499 | `C=1.0`, `max_features=10000`, `ngram_range=(1,1)` |

O **Naive Bayes multinomial** venceu a comparação (F1-macro de teste 0,958 vs. 0,950 do SVM) e foi
o modelo salvo em produção (`models/pipeline_classificador.joblib`).

**Classification report (Naive Bayes, conjunto de teste):**

| Categoria | Precisão | Recall | F1-score |
|---|---|---|---|
| Esporte | 0.978 | 0.942 | 0.960 |
| Política | 0.937 | 0.974 | 0.955 |
| Tecnologia | 0.960 | 0.958 | 0.959 |

![Matriz de confusão - Naive Bayes](reports/figures/confusion_matrix_naive_bayes.png)

Detalhes completos (hiperparâmetros testados, classification report completo, matrizes de
confusão de ambos os modelos) em [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md) e
[`reports/metrics.json`](reports/metrics.json).

## 🚀 Como rodar

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Treinar os modelos e salvar o melhor pipeline
python -m src.train

# 3. Classificar uma notícia via linha de comando
python -m src.predict --texto "The team scored in the final minutes to win the match."

# 4. Ou usar o modo interativo
python -m src.predict --interativo

# 5. Demo web em tempo real
streamlit run app/app_streamlit.py

# 6. Rodar os testes
pytest tests/ -v
```

## 📁 Estrutura do projeto

```
├── app/                  # Demo interativa (Streamlit)
├── data/processed/       # Dataset limpo e balanceado
├── docs/                 # Documentação técnica detalhada
├── models/                # Pipeline treinado (.joblib)
├── notebooks/             # Análise exploratória e modelagem
├── reports/               # Métricas e matrizes de confusão
├── src/                   # Código-fonte do pipeline (dados, treino, inferência)
└── tests/                 # Testes automatizados (pytest)
```

Documentação técnica completa: [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md).

## 🔮 Próximos passos

- API REST (FastAPI) para servir o modelo em produção
- Modelos baseados em Transformers (BERT/DistilBERT) para comparação
- Suporte a notícias em português (ex.: BBC News PT, portais nacionais)
- Calibração de probabilidades do SVM (`CalibratedClassifierCV`)

---

**Autor:** Leandro Miozzo Bonato
[LinkedIn](#) · [GitHub](#)
