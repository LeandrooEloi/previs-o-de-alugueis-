"""Exploração dos dados: distribuição do aluguel, cidades e correlações."""
import numpy as np
import plotly.express as px
import streamlit as st

from utils import (COR, CORES_CIDADES, NOMES_FEATURES, cabecalho, guia, kpis, carregar_dados,
                   checar_arquivos, grafico, legenda, numero, reais)
from src import config

checar_arquivos()
cabecalho("Análise exploratória", "Exploração dos dados",
          "Como o aluguel se distribui, quanto muda entre as cidades e quais características andam junto com o preço.")
guia(['Escolha as cidades no filtro', 'Navegue pelas abas de gráficos', 'Leia a nota azul abaixo de cada gráfico'])

df = carregar_dados()
cidades = list(CORES_CIDADES)
escolhidas = st.pills("Filtrar cidades", cidades, selection_mode="multi", default=cidades)
if not escolhidas:
    st.info("Selecione pelo menos uma cidade.", icon=":material/filter_alt:")
    st.stop()
dados = df[df["city"].isin(escolhidas)]

kpis([
    ("home_work", "Imóveis", numero(len(dados)), f"{len(escolhidas)} de 5 cidades", "azul"),
    ("payments", "Aluguel mediano", reais(dados["rent_amount"].median(), 0), "valor do meio da lista", "verde"),
    ("straighten", "Área mediana", f"{numero(dados['area'].median())} m²", "tamanho típico", "ambar"),
    ("square_foot", "Aluguel por m²", reais((dados["rent_amount"] / dados["area"]).median(), 2),
     "mediana do preço por m²", "roxo"),
])

st.write("")
aba1, aba2, aba3, aba4 = st.tabs(["Distribuição", "Por cidade", "Área × aluguel", "Correlações"])

with aba1:
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(dados, x="rent_amount", nbins=60, color_discrete_sequence=[COR],
                           labels={"rent_amount": "Aluguel (R$)"}, title="Escala original")
        fig.update_layout(yaxis_title="Imóveis", bargap=0.05)
        grafico(fig, 360)
    with col2:
        fig = px.histogram(x=np.log1p(dados["rent_amount"]), nbins=60, color_discrete_sequence=[COR],
                           labels={"x": "log(1 + aluguel)"}, title="Escala log")
        fig.update_layout(yaxis_title="Imóveis", bargap=0.05)
        grafico(fig, 360)
    legenda("O aluguel é assimétrico à direita: muitos imóveis baratos e poucos muito caros. Em log a "
            "distribuição fica quase simétrica, por isso os modelos são treinados em log(1 + aluguel).")

with aba2:
    ordem = dados.groupby("city")["rent_amount"].median().sort_values(ascending=False).index.tolist()
    fig = px.box(dados, x="city", y="rent_amount", color="city", category_orders={"city": ordem},
                 color_discrete_map=CORES_CIDADES, labels={"city": "", "rent_amount": "Aluguel (R$)"})
    fig.update_layout(showlegend=False)
    fig.update_traces(marker=dict(size=3, opacity=0.4))
    grafico(fig, 420)
    medianas = dados.groupby("city")["rent_amount"].median().sort_values(ascending=False)
    if len(medianas) == 1:
        legenda(f"Em {medianas.index[0]}, metade dos imóveis tem aluguel abaixo de {reais(medianas.iloc[0], 0)}. "
                "Selecione mais cidades para comparar.")
    else:
        razao = medianas.iloc[0] / medianas.iloc[-1]
        legenda(f"{medianas.index[0]} tem a maior mediana ({reais(medianas.iloc[0], 0)}) e {medianas.index[-1]} a "
                f"menor ({reais(medianas.iloc[-1], 0)}): {numero(razao, 1)} vezes mais. A cidade sozinha já muda "
                "bastante o preço esperado.")

with aba3:
    escala_log = st.toggle("Escalas logarítmicas", value=True)
    amostra = dados.sample(min(len(dados), 4000), random_state=config.RANDOM_STATE)
    fig = px.scatter(amostra, x="area", y="rent_amount", color="city", opacity=0.55,
                     color_discrete_map=CORES_CIDADES, log_x=escala_log, log_y=escala_log,
                     labels={"area": "Área (m²)", "rent_amount": "Aluguel (R$)", "city": "Cidade"})
    fig.update_traces(marker_size=5)
    grafico(fig, 460)
    legenda("O aluguel cresce com a área, mas a dispersão aumenta nos imóveis maiores (heterocedasticidade). "
            "Em escalas log a relação fica mais linear e a nuvem, mais uniforme.")

with aba4:
    colunas = config.FEATURES_NUMERICAS + config.FEATURES_BINARIAS + [config.ALVO]
    corr = dados[colunas].corr().rename(index=NOMES_FEATURES, columns=NOMES_FEATURES)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(coloraxis_colorbar=dict(thickness=10, outlinewidth=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    grafico(fig, 520)
    com_alvo = corr["Aluguel"].drop("Aluguel").sort_values(ascending=False)
    fortes = ", ".join(f"{n} ({numero(v, 2)})" for n, v in com_alvo.head(3).items())
    fracas = " e ".join(com_alvo.abs().sort_values().head(2).index)
    legenda(f"As variáveis mais correlacionadas com o aluguel são {fortes}. {fracas} quase não têm relação "
            "linear com o preço. Correlação não é causa: o IPTU, por exemplo, só acompanha o valor do imóvel.")
