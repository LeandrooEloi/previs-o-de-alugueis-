"""Simulador de aluguel (componente exibido na página inicial)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import (COR, COR_CLARA, carregar_dados, carregar_modelo, carregar_resultados, grafico, legenda, numero,
                   reais, sem_cifrao)
from src import config


@st.cache_data
def faixas_tipicas() -> dict:
    """Faixas mais comuns (percentis 10 a 90) de condomínio e IPTU por m², para avisar combinações atípicas."""
    df = carregar_dados()
    saida = {}
    for coluna in ["hoa", "property_tax"]:
        razao = df.loc[df[coluna] > 0, coluna] / df.loc[df[coluna] > 0, "area"]
        saida[coluna] = (float(razao.quantile(0.10)), float(razao.quantile(0.90)))
    return saida


def avisos_de_coerencia(imovel: dict) -> list:
    """Mensagens quando condomínio ou IPTU são incomuns para a área informada."""
    avisos, tipicas = [], faixas_tipicas()
    for coluna, nome in [("hoa", "condomínio"), ("property_tax", "IPTU")]:
        valor = imovel[coluna]
        if valor == 0:
            continue
        lo, hi = tipicas[coluna]
        por_m2 = valor / imovel["area"]
        if por_m2 < lo or por_m2 > hi:
            sugestao = f"{reais(lo * imovel['area'], 0)} e {reais(hi * imovel['area'], 0)}"
            avisos.append(f"O {nome} de {reais(valor, 0)} é atípico para {numero(imovel['area'])} m²: em 8 de "
                          f"cada 10 imóveis da base ele fica entre {sugestao}. Como o modelo usa condomínio e IPTU "
                          "como pista do padrão do imóvel, a previsão pode ficar menos confiável.")
    return avisos


def formulario() -> dict:
    """Formulário com as características do imóvel; devolve a linha de entrada do modelo."""
    with st.form("simulador", border=True):
        st.markdown('<p class="cartao-titulo">Localização e tamanho</p>', unsafe_allow_html=True)
        a, b = st.columns(2)
        cidade = a.selectbox("Cidade", config.CIDADES, index=config.CIDADES.index("São Paulo"))
        area = b.number_input("Área (m²)", min_value=15, max_value=800, value=70, step=5)
        a, b, c = st.columns(3)
        quartos = a.number_input("Quartos", min_value=1, max_value=10, value=2)
        banheiros = b.number_input("Banheiros", min_value=1, max_value=10, value=1)
        vagas = c.number_input("Vagas", min_value=0, max_value=10, value=1)

        st.markdown('<p class="cartao-titulo" style="margin-top:0.8rem">Custos mensais</p>',
                    unsafe_allow_html=True)
        a, b, c = st.columns(3)
        condominio = a.number_input("Condomínio (R$)", min_value=0, max_value=6300, value=600, step=50,
                                    help="Use 0 para casa ou imóvel sem condomínio.")
        iptu = b.number_input("IPTU (R$/mês)", min_value=0, max_value=3500, value=100, step=10)
        andar = c.number_input("Andar", min_value=0, max_value=50, value=5, help="Use 0 para casa ou térreo.")

        st.markdown('<p class="cartao-titulo" style="margin-top:0.8rem">Características</p>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        animal = a.segmented_control("Aceita animal?", ["Sim", "Não"], default="Sim")
        mobiliado = b.segmented_control("Mobiliado?", ["Não", "Sim"], default="Não")

        st.form_submit_button("Prever aluguel", type="primary", icon=":material/calculate:", width="stretch")

    return {
        "area": area, "rooms": quartos, "bathroom": banheiros, "parking_spaces": vagas, "floor": andar,
        "hoa": condominio, "property_tax": iptu, "animal": int(animal != "Não"),
        "furniture": int(mobiliado == "Sim"), "city": cidade,
    }


def cartao_resultado(imovel: dict, previsto: float, faixa: dict):
    """Cartão com o aluguel previsto, a faixa provável e os custos mensais."""
    inferior, superior = previsto * faixa["inferior"], previsto * faixa["superior"]
    cobertura = faixa["cobertura_teste"]["geral"]
    with st.container(border=True):
        st.markdown(sem_cifrao(
            f'<p class="resultado-rotulo">Aluguel previsto · {imovel["city"]}</p>'
            f'<p class="resultado-valor">{reais(previsto)}</p>'
            f'<p class="resultado-faixa">Faixa provável: <b>{reais(inferior, 0)}</b> a <b>{reais(superior, 0)}</b></p>'
        ), unsafe_allow_html=True)
        st.divider()
        a, b = st.columns(2)
        a.metric("Condomínio + IPTU", reais(imovel["hoa"] + imovel["property_tax"], 0))
        b.metric("Aluguel + taxas", reais(previsto + imovel["hoa"] + imovel["property_tax"], 0),
                 help="Aluguel previsto + condomínio + IPTU. Não inclui seguro incêndio.")
        st.markdown(sem_cifrao(
            f'<p class="resultado-faixa" style="font-size:0.85rem">Em imóveis de teste que o modelo nunca viu, '
            f'o aluguel real ficou dentro de uma faixa assim em cerca de {numero(cobertura * 100)}% dos casos '
            f'({numero(cobertura * 10)} em cada 10).</p>'
        ), unsafe_allow_html=True)
    for aviso in avisos_de_coerencia(imovel):
        st.warning(aviso, icon=":material/warning:")
    st.info("Preços de março de 2020, quando os dados foram coletados.", icon=":material/schedule:")


def grafico_cidades(imovel: dict, modelo):
    """Barras com a previsão do mesmo imóvel em cada cidade."""
    comparacao = pd.DataFrame([{**imovel, "city": c} for c in config.CIDADES])
    comparacao["previsto"] = modelo.predict(comparacao)
    comparacao = comparacao.sort_values("previsto")
    fig = go.Figure(go.Bar(
        x=comparacao["previsto"], y=comparacao["city"], orientation="h",
        marker_color=[COR if c == imovel["city"] else COR_CLARA for c in comparacao["city"]],
        text=[reais(v, 0) for v in comparacao["previsto"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: R$ %{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(xaxis=dict(visible=False), yaxis_showgrid=False, margin=dict(l=10, r=70, t=10, b=10))
    return fig


def mostrar_simulador():
    """Formulário à esquerda, resultado à direita e comparação entre cidades embaixo."""
    modelo = carregar_modelo()
    faixa = carregar_resultados()["faixa_simulador"]

    col_form, col_res = st.columns([3, 2], gap="large")
    with col_form:
        imovel = formulario()
    previsto = float(modelo.predict(pd.DataFrame([imovel]))[0])
    with col_res:
        cartao_resultado(imovel, previsto, faixa)

    with st.container(border=True):
        st.markdown('<p class="cartao-titulo">O mesmo imóvel em outras cidades</p>', unsafe_allow_html=True)
        grafico(grafico_cidades(imovel, modelo), 260)
        legenda("Mesmas características, trocando só a cidade: mostra quanto a localização pesa no preço segundo "
                "o modelo. A cidade escolhida está destacada.")
