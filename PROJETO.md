# Projeto ML: Previsão de Aluguel no Brasil

## Visão geral

O projeto prevê o valor do aluguel de imóveis em cinco cidades brasileiras com modelos de regressão e entrega o resultado em uma aplicação web feita em Streamlit. É o trabalho da disciplina Aprendizagem de Máquina (ADS-UFRN, Prof. Josenalde Oliveira).

**Pergunta central:** quanto deve custar o aluguel de um imóvel, dados a cidade, a área, os quartos, as vagas e as outras características?

**Entregáveis:**
1. Notebook de análise (`notebooks/analise.ipynb`) com EDA, modelagem, análise de resíduos e comparação de modelos.
2. Código de treino reutilizável (`src/`) que gera o melhor modelo salvo em `models/`.
3. Aplicação Streamlit com exploração dos dados, comparação de modelos e um simulador de aluguel.
4. `README.md` explicando como rodar o projeto.

Conteúdos da disciplina que o projeto demonstra: regressão linear múltipla, transformação log do alvo, análise de resíduos (normalidade, homocedasticidade, autocorrelação), Ridge, Lasso e Elastic Net, gradiente descendente (SGDRegressor), escalonamento de features, comparação de regressores com GridSearchCV e as métricas MAE, RMSE e R².

## Dataset

Dataset "Brazilian houses to rent" do Kaggle, arquivo `houses_to_rent_v2.csv`: cerca de 10.700 imóveis de São Paulo, Rio de Janeiro, Belo Horizonte, Porto Alegre e Campinas. Baixado à mão e colocado em `data/raw/houses_to_rent_v2.csv`.

| Coluna | Tipo | Uso no projeto |
|---|---|---|
| city | categórica | feature (one-hot) |
| area | numérica (m²) | feature |
| rooms | numérica | feature |
| bathroom | numérica | feature |
| parking spaces | numérica | feature |
| floor | texto (tem "-") | feature, convertida para número ("-" = 0, térreo/casa) |
| animal | categórica (acept / not acept) | feature binária |
| furniture | categórica (furnished / not furnished) | feature binária |
| hoa (R$) | numérica | feature (condomínio) |
| property tax (R$) | numérica | feature (IPTU) |
| rent amount (R$) | numérica | alvo (y) |
| fire insurance (R$) | numérica | remover: calculado a partir do aluguel (vazamento) |
| total (R$) | numérica | remover: soma que inclui o aluguel (vazamento) |

**Limpeza obrigatória:**
- Renomear as colunas para snake_case sem "(R$)".
- Converter `floor` para inteiro.
- Tratar outliers extremos com uma regra documentada (ex.: remover acima do percentil 99,5) e registrar quantas linhas saíram.
- Remover linhas duplicadas.

## Estrutura de pastas

```
previsao-aluguel/
├── data/
│   ├── raw/houses_to_rent_v2.csv      # original, nunca editado
│   └── processed/aluguel_limpo.csv    # gerado por src/data.py
├── notebooks/analise.ipynb
├── src/
│   ├── config.py      # caminhos, RANDOM_STATE = 42, nomes das colunas
│   ├── data.py        # carregar, limpar, salvar o CSV processado
│   ├── features.py    # ColumnTransformer (escala + one-hot)
│   ├── models.py      # dicionário de modelos + grades do GridSearch
│   ├── train.py       # treina, compara, salva modelo e métricas
│   └── diagnostics.py # testes de resíduos (statsmodels/scipy)
├── models/
│   ├── melhor_modelo.joblib
│   └── resultados.json
├── app/
│   ├── Home.py
│   └── pages/ 1_Exploracao.py, 2_Modelos.py, 3_Simulador.py, 4_Diagnostico.py
├── requirements.txt
└── README.md
```

## Pipeline de ML

1. **EDA:** estatísticas descritivas, histograma do aluguel, boxplot por cidade, matriz de correlação, dispersão área × aluguel; mostrar a assimetria à direita do alvo.
2. **Divisão:** 80/20 com `train_test_split(random_state=42)`. Teste só na avaliação final.
3. **Pré-processamento:** `ColumnTransformer` dentro de um `Pipeline`: `StandardScaler` nas numéricas, `OneHotEncoder(handle_unknown="ignore")` na cidade. Animal e mobília 0/1.
4. **Modelo base:** `LinearRegression` com o alvo original.
5. **Resíduos do modelo base (statsmodels OLS):** resíduos × preditos + Breusch-Pagan; QQ-plot, Shapiro-Wilk (até 5.000) e Jarque-Bera; Durbin-Watson.
6. **Transformação log:** `log1p` no alvo, `expm1` nas predições, via `TransformedTargetRegressor`; repetir a análise de resíduos.
7. **GridSearchCV** (KFold 5, `neg_root_mean_squared_error`): LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, KNeighbors, DecisionTree, RandomForest, GradientBoosting, MLP.
8. **Avaliação no teste:** MAE, RMSE, R² em reais, MAPE; IC 95% do RMSE por bootstrap.
9. **Interpretação:** coeficientes Lasso/Ridge e importância das features do melhor modelo de árvore.
10. **Salvar:** `models/melhor_modelo.joblib` e `models/resultados.json`.

## Aplicação Streamlit

Roda com `streamlit run app/Home.py`; só lê o CSV processado, o modelo salvo e os JSONs. Páginas: Home, Exploração, Modelos, Simulador, Diagnóstico. `@st.cache_data` / `@st.cache_resource`, textos em português, valores em R$ 1.234,56, uma frase de interpretação abaixo de cada gráfico.

## Requisitos técnicos

Python 3.11+, `RANDOM_STATE = 42`, sem vazamento (sem `fire insurance`/`total`, pré-processamento dentro do Pipeline), mesmo modelo no notebook e no app, predições sempre em reais, funções pequenas com docstrings em português, sem caminhos absolutos, treino em poucos minutos (`n_jobs=-1`).

## Fases de implementação

| Fase | O que fazer | Critério de aceite |
|---|---|---|
| 1. Base | pastas, requirements.txt, src/config.py, src/data.py | `python -m src.data` gera o CSV processado e imprime quantas linhas saíram |
| 2. Treino | features.py, models.py, diagnostics.py, train.py | `python -m src.train` gera melhor_modelo.joblib e resultados.json |
| 3. Notebook | notebooks/analise.ipynb reutilizando src/ | roda do início ao fim sem erro, com texto explicativo |
| 4. App | Home e quatro páginas | `streamlit run app/Home.py` funciona; Simulador devolve R$ |
| 5. Fechamento | README.md | uma pessoa nova consegue rodar só pelo README |

## Roteiro da apresentação (8 a 10 min)

1. Problema. 2. Dados (e as duas colunas removidas por vazamento). 3. Exploração. 4. Modelo base e resíduos. 5. Transformação log. 6. Comparação de modelos. 7. Demonstração: apartamento em SP vs. Porto Alegre. 8. Limitações (data drift, só cinco cidades, sem bairro) e monitoramento/retreino.
