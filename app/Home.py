"""Ponto de entrada do app: navegação e painel inicial com o Simulador.

Uso: streamlit run app/Home.py
"""
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from simulador import mostrar_simulador
from utils import (CORES_CIDADES, aplicar_estilo, carregar_dados, carregar_resultados, checar_arquivos, grafico,
                   guia, hero, icone, kpis, legenda, metricas_do_melhor, numero, passos, reais, secao)

st.set_page_config(page_title="Previsão de Aluguel", page_icon=":material/home_work:", layout="wide")
aplicar_estilo()
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")

PAGINAS = {
    "exploracao": st.Page("pages/1_Exploracao.py", title="Exploração", icon=":material/insights:"),
    "modelos": st.Page("pages/2_Modelos.py", title="Modelos", icon=":material/leaderboard:"),
    "diagnostico": st.Page("pages/3_Diagnostico.py", title="Diagnóstico", icon=":material/troubleshoot:"),
}

CARTOES = [
    ("exploracao", "insights", "Exploração", "Veja como o preço varia entre cidades e com a área."),
    ("modelos", "leaderboard", "Modelos", "Compare os algoritmos e entenda o que pesa no preço."),
    ("diagnostico", "troubleshoot", "Diagnóstico", "Confira os pressupostos estatísticos da regressão."),
]


def nome_curto(modelo: str) -> str:
    """Nome do modelo sem o sufixo 'Regressor', para chips e textos curtos."""
    return modelo.replace("Regressor", "")


def grafico_medianas(df):
    """Barras horizontais com o aluguel mediano de cada cidade."""
    med = df.groupby("city")["rent_amount"].median().sort_values()
    fig = go.Figure(go.Bar(
        x=med.values, y=med.index, orientation="h",
        marker_color=[CORES_CIDADES[c] for c in med.index],
        text=[reais(v, 0) for v in med.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: R$ %{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(xaxis=dict(visible=False), yaxis=dict(showgrid=False), margin=dict(l=10, r=70, t=10, b=10))
    return fig


def cartao_modelo(resultados: dict, melhor: dict):
    """Cartão do modelo usado no app, com o motivo da escolha."""
    m = melhor["teste"]
    base = next(r for r in resultados["modelos"] if r["modelo"] == "LinearRegression (sem log)")["teste"]
    empatado = resultados.get("menor_rmse_cv") not in (None, melhor["modelo"])
    motivo = (f"Empatado com o {nome_curto(resultados['menor_rmse_cv'])} na validação cruzada e escolhido por "
              "garantir previsões coerentes: mais área, banheiros, vagas, condomínio ou IPTU nunca baixam o preço."
              if empatado else "Menor erro na validação cruzada.")
    st.markdown(
        f'<span class="selo">{icone("emoji_events", tamanho="0.95rem")} Modelo do app</span>'
        f'<p class="cartao-titulo destaque">{melhor["modelo"]}</p><p class="cartao-texto">{motivo} Testado em '
        f'{numero(resultados["n_teste"])} imóveis que ele nunca viu.</p>',
        unsafe_allow_html=True,
    )
    a, b = st.columns(2)
    a.metric("R² (explica)", f"{numero(m['r2'] * 100)}%", help="Parte da variação dos aluguéis explicada.")
    b.metric("Erro percentual", f"{numero(m['mape'] * 100, 1)}%",
             delta=f"-{numero((base['mape'] - m['mape']) * 100, 1)} p.p.", delta_color="inverse",
             help="Erro percentual médio. A seta mostra quanto ele caiu em relação à regressão linear simples.")


def inicio():
    """Painel inicial: destaque, Simulador, visão geral, como funciona e atalhos."""
    checar_arquivos()
    df = carregar_dados()
    resultados = carregar_resultados()
    melhor = metricas_do_melhor(resultados)
    m = melhor["teste"]
    n_modelos = len(resultados["modelos"])

    hero(
        "Aprendizagem de Máquina · ADS-UFRN",
        "Quanto deve custar um aluguel?",
        "Um modelo de Machine Learning treinado com mais de 10 mil anúncios de cinco grandes cidades "
        "brasileiras estima o aluguel de um imóvel a partir das suas características. Experimente logo abaixo.",
        chips=[("location_city", "5 cidades"), ("model_training", f"{n_modelos} modelos comparados"),
               ("verified", f"Modelo do app: {nome_curto(melhor['modelo'])}")],
    )

    secao("Simule um aluguel")
    guia(["Preencha as características do imóvel", "Clique em Prever aluguel",
          "Compare o resultado entre as cidades"])
    mostrar_simulador()

    secao("Visão geral dos dados")
    kpis([
        ("home_work", "Imóveis analisados", numero(len(df)), "após limpeza dos dados", "azul"),
        ("payments", "Aluguel mediano", reais(df["rent_amount"].median(), 0), "valor do meio da lista", "verde"),
        ("straighten", "Área mediana", f"{numero(df['area'].median())} m²", "tamanho típico do imóvel", "ambar"),
        ("target", "Erro médio do modelo", reais(m["mae"], 0),
         f"erro percentual médio: {numero(m['mape'] * 100)}%", "roxo"),
    ])

    st.write("")
    col1, col2 = st.columns([3, 2], gap="medium")
    with col1, st.container(border=True):
        st.markdown('<p class="cartao-titulo">Aluguel mediano por cidade</p>', unsafe_allow_html=True)
        grafico(grafico_medianas(df), 260)
        legenda("São Paulo é a cidade mais cara; Campinas e Porto Alegre, as mais baratas.")
    with col2, st.container(border=True):
        cartao_modelo(resultados, melhor)

    secao("Como funciona")
    passos([
        ("Coleta e limpeza", "10.692 anúncios de março de 2020. Removemos duplicatas, outliers e as colunas que "
                             "entregavam a resposta (seguro e total)."),
        ("Preparação", "Aplicamos log no aluguel e nas variáveis assimétricas, padronizamos os números e "
                       "transformamos a cidade em colunas 0/1."),
        ("Treino e comparação", f"{n_modelos} modelos testados com validação cruzada em 5 dobras. O app usa o "
                                f"{nome_curto(melhor['modelo'])}."),
        ("Previsão", "O modelo recebe as características do imóvel e devolve o aluguel estimado, com uma faixa "
                     "onde caem cerca de 8 em cada 10 imóveis parecidos."),
    ])

    secao("Explore o projeto")
    colunas = st.columns(3)
    for coluna, (chave, nome_icone, titulo, texto) in zip(colunas, CARTOES):
        with coluna, st.container(border=True):
            st.markdown(f'<div class="nav-icone">{icone(nome_icone)}</div>'
                        f'<p class="cartao-titulo">{titulo}</p><p class="cartao-texto">{texto}</p>',
                        unsafe_allow_html=True)
            st.page_link(PAGINAS[chave], label="Abrir", icon=":material/arrow_forward:")


pagina_inicial = st.Page(inicio, title="Início", icon=":material/space_dashboard:", default=True)
navegacao = st.navigation([pagina_inicial, *PAGINAS.values()])

with st.sidebar:
    st.caption("Trabalho de Aprendizagem de Máquina  \nADS-UFRN · dados de março de 2020")

navegacao.run()
