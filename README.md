# Previsão de Aluguel no Brasil

Trabalho da disciplina **Aprendizagem de Máquina** (ADS-UFRN, Prof. Josenalde Oliveira).

O projeto prevê o valor do aluguel de imóveis em cinco cidades brasileiras (São Paulo, Rio de Janeiro, Belo Horizonte, Porto Alegre e Campinas) com modelos de regressão, e entrega o resultado em um aplicativo web feito em Streamlit, com exploração dos dados, comparação de modelos, diagnóstico de resíduos e um simulador de aluguel.

**Pergunta central:** quanto deve custar o aluguel de um imóvel, dados a cidade, a área, os quartos, as vagas e as outras características?

## Acesse o aplicativo

**https://previsao-de-aluguel.onrender.com**

<img src="docs/qrcode.png" alt="QR code para o aplicativo" width="180">

Aponte a câmera do celular para o QR code para abrir o app. Ele está hospedado no plano gratuito do Render, então o primeiro acesso pode levar até um minuto enquanto o servidor acorda.

## Resultados principais

| Modelo | RMSE no teste | MAE | R² | MAPE |
|---|---|---|---|---|
| Gradient Boosting (menor RMSE na validação) | R$ 2.029 (IC 95%: 1.900 a 2.156) | R$ 1.240 | 0,62 | 31,9% |
| **HistGradientBoosting monotônico** (usado no app) | R$ 2.030 (IC 95%: 1.905 a 2.163) | R$ 1.249 | 0,62 | 32,4% |
| Random Forest | R$ 2.032 | R$ 1.237 | 0,62 | 31,9% |
| MLP | R$ 2.111 | R$ 1.285 | 0,59 | 33,0% |
| Regressão linear sem log (base) | R$ 2.140 | R$ 1.479 | 0,58 | 48,3% |
| Regressão linear com log (e Ridge, Lasso, Elastic Net, SGD) | ~R$ 2.245 | ~R$ 1.375 | 0,54 | ~36% |

- **Escolha do modelo:** feita na validação cruzada (KFold de 5 dobras); o conjunto de teste (20%, 2.040 imóveis) só confirma o desempenho. Usamos a **regra de 1 erro-padrão**: o boosting monotônico (RMSE de validação R$ 2.011) empata com o Gradient Boosting (R$ 2.006 ± 32) e é preferido porque suas previsões são coerentes. Sem a restrição, o Gradient Boosting chegava a prever aluguel *menor* para um imóvel maior; no monotônico, mais área, banheiros, vagas, condomínio ou IPTU nunca baixam o preço.
- **Faixa do Simulador:** proporcional ao valor previsto (de 0,62× a 1,64×), calibrada com validação cruzada só no treino. No teste, o aluguel real caiu dentro dela em 79% dos casos (81% até R$ 2.000, 82% entre R$ 2.000 e 5.000, 79% entre R$ 5.000 e 8.000, 61% acima de R$ 8.000). Uma faixa fixa de ± MAE cobria 93% dos imóveis baratos e só 11% dos caros.
- **Transformação log:** treinar com `log1p(aluguel)` reduz muito a violação dos pressupostos da regressão linear (Jarque-Bera cai de 5.947 para 120 e Breusch-Pagan de 1.281 para 200) e diminui o erro percentual (MAPE de 48% para 36%).
- **O que mais pesa no preço:** área, mobília, cidade (São Paulo e Rio mais caras), banheiros, IPTU e condomínio.
- **Limitações:** os dados são de **março de 2020** (o modelo prevê preços daquela época, e em produção seria preciso monitorar o *data drift* e retreinar), só há cinco cidades e não há informação de bairro, o que limita o R² a cerca de 0,62. A limpeza remove aluguéis acima de R$ 15.000 (percentil 99,5) e modelos de árvore não extrapolam, então o modelo não serve para imóveis de alto luxo; acima de R$ 8.000 ele já tende a subestimar.

## Estrutura

```
├── data/
│   ├── raw/houses_to_rent_v2.csv      # dataset original (você baixa, ver abaixo)
│   └── processed/aluguel_limpo.csv    # gerado por src/data.py
├── notebooks/analise.ipynb            # narrativa completa: EDA, modelagem, resíduos, comparação
├── src/
│   ├── config.py       # caminhos, RANDOM_STATE = 42, nomes das colunas
│   ├── data.py         # carregar, limpar e salvar o CSV processado
│   ├── features.py     # pré-processamento (ColumnTransformer) e pipeline com log no alvo
│   ├── models.py       # modelos e grades do GridSearchCV
│   ├── train.py        # treina, compara e salva o melhor modelo e as métricas
│   └── diagnostics.py  # testes de resíduos (statsmodels/scipy)
├── models/             # gerado por src/train.py
│   ├── melhor_modelo.joblib    # pipeline completo do modelo usado no app
│   ├── resultados.json         # métricas de todos os modelos
│   ├── diagnostico.json        # testes e pontos dos gráficos de resíduos
│   └── predicoes_teste.csv     # real × previsto no teste
├── app/
│   ├── Home.py         # navegação + página inicial (painel com o Simulador)
│   ├── simulador.py    # formulário, previsão, faixa e avisos do Simulador
│   ├── utils.py        # estilo, componentes visuais e carregamento em cache
│   ├── assets/logo.svg
│   └── pages/          # Exploração, Modelos, Diagnóstico
├── .streamlit/config.toml  # tema visual do app (cores, fonte, cantos)
├── requirements.txt      # dependências do app e do treino (versões fixas)
├── requirements-dev.txt  # + Jupyter, para o notebook
├── render.yaml         # configuração de deploy no Render
├── docs/qrcode.png     # QR code com o link do app
└── PROJETO.md          # especificação do trabalho
```

## Como instalar

Requisito: **Python 3.11 ou mais novo** (o projeto foi testado no 3.13).

```bash
# 1. Entre na pasta do projeto
cd "previsão de aluguel"

# 2. (Recomendado) crie e ative um ambiente virtual
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt
# (opcional) para usar o notebook:
pip install -r requirements-dev.txt
```

## Como obter os dados

O arquivo usado é o `houses_to_rent_v2.csv` do dataset **Brazilian houses to rent**, publicado originalmente no Kaggle por Rubens Junior (`rubenssjr/brasilian-houses-to-rent`). A página do Kaggle não está mais disponível, então o projeto usa uma cópia idêntica publicada no GitHub (13 colunas, 10.692 imóveis):

```bash
curl -L -o data/raw/houses_to_rent_v2.csv https://raw.githubusercontent.com/marcos-s1/Aluguel/master/houses_to_rent_v2.csv
```

Se preferir, baixe o arquivo pelo navegador no mesmo endereço e salve em `data/raw/houses_to_rent_v2.csv`.

## Como rodar

Todos os comandos são executados **na raiz do projeto**, nesta ordem:

```bash
# 1. Limpar os dados (gera data/processed/aluguel_limpo.csv)
python -m src.data

# 2. Treinar e comparar os modelos (gera os arquivos em models/; leva cerca de 3 minutos)
python -m src.train

# 3. Abrir o aplicativo (abre em http://localhost:8501)
streamlit run app/Home.py
```

O notebook é opcional para usar o app, mas é onde está a análise completa. Para abri-lo:

```bash
jupyter notebook notebooks/analise.ipynb
```

Ou, para executá-lo inteiro pela linha de comando (cerca de 4 minutos):

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/analise.ipynb
```

**Dicas:**

- Se o comando `streamlit` não for encontrado, use `python -m streamlit run app/Home.py` (o mesmo vale para `jupyter`).
- Se o app mostrar "Arquivos não encontrados", rode os passos 1 e 2 antes.
- No Windows, ao final do treino ou do notebook podem aparecer mensagens `KeyError` do `joblib`/`loky`: são avisos do encerramento dos processos paralelos e não afetam os resultados.

## Deploy no Render

O app está publicado em https://previsao-de-aluguel.onrender.com. O repositório já traz os dados limpos e o modelo treinado (`data/` e `models/`), então o app sobe sem precisar treinar. O arquivo `render.yaml` configura tudo:

1. No Render, escolha **New > Blueprint** e aponte para este repositório (ou **New > Web Service** e preencha os campos abaixo).
2. **Build command:** `pip install -r requirements.txt`
3. **Start command:** `streamlit run app/Home.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
4. **Variável de ambiente:** `PYTHON_VERSION = 3.13.7`

As versões em `requirements.txt` são fixas porque o modelo salvo precisa da mesma versão do scikit-learn usada no treino. Se mudar alguma versão, rode `python -m src.train` de novo antes de publicar.

## Metodologia

1. **Limpeza** (`src/data.py`): colunas em snake_case; `floor` convertido para número (`"-"` = 0, térreo ou casa); animal e mobília em 0/1; remoção de **`fire insurance` e `total`**, que são calculadas a partir do aluguel (vazamento de dados); remoção de 360 duplicadas; remoção de outliers acima do **percentil 99,5** em área, condomínio, IPTU e aluguel, e de andares acima de 50. No total saem 493 linhas (4,6%), restando 10.199 imóveis.
2. **Divisão:** 80% treino e 20% teste com `random_state=42`.
3. **Pré-processamento** dentro de um `Pipeline` do scikit-learn (ajustado só no treino): `log1p` + `StandardScaler` em área, condomínio e IPTU (variáveis assimétricas); `StandardScaler` nas demais numéricas; `OneHotEncoder(handle_unknown="ignore")` na cidade.
4. **Alvo em log:** `TransformedTargetRegressor` com `log1p`/`expm1`, de modo que todas as métricas são calculadas e exibidas **em reais**.
5. **Diagnóstico de resíduos** (OLS do statsmodels): Breusch-Pagan, Shapiro-Wilk, Jarque-Bera e Durbin-Watson, antes e depois do log.
6. **Comparação** de 11 regressores com `GridSearchCV` (KFold 5, `neg_root_mean_squared_error`): os 10 da especificação (LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, KNN, Árvore de Decisão, Random Forest, Gradient Boosting e MLP) mais um `HistGradientBoostingRegressor` com restrições monotônicas, além do modelo base sem log.
7. **Escolha do modelo do app:** regra de 1 erro-padrão sobre o RMSE de validação, preferindo o boosting monotônico em caso de empate estatístico.
8. **Avaliação no teste:** MAE, RMSE, R² e MAPE, com intervalo de 95% do RMSE por bootstrap (1.000 reamostragens).
9. **Faixa do Simulador:** percentis 10 e 90 da razão real/previsto em validação cruzada no treino.
10. **Interpretação:** coeficientes do Lasso e do Ridge e importância das features do melhor modelo de árvore.

**O app:** a página inicial reúne o Simulador (formulário, aluguel previsto, faixa provável, avisos quando condomínio ou IPTU são atípicos para a área, e o mesmo imóvel nas cinco cidades) e um painel com os números principais. As páginas Exploração, Modelos e Diagnóstico aprofundam a análise.

Reprodutibilidade: `RANDOM_STATE = 42` em toda divisão, validação cruzada e modelo aleatório. O app carrega exatamente o pipeline salvo por `src/train.py`, sem reimplementar o pré-processamento.
