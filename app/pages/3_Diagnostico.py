"""Diagnóstico: resíduos antes e depois do log e real × previsto no teste."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import (COR, COR_2, altura_tabela, cabecalho, guia, carregar_diagnostico, carregar_predicoes_teste,
                   carregar_resultados, checar_arquivos, grafico, legenda, numero, reais)

checar_arquivos()
cabecalho("Pressupostos da regressão", "Diagnóstico dos resíduos",
          "Regressão linear ajustada com o statsmodels (OLS) no treino, com o aluguel original e com log(1 + aluguel). "
          "Os gráficos usam uma amostra de 3.000 resíduos.")
guia(['Alterne entre sem log e com log', 'Compare os testes estatísticos', 'Veja real × previsto no teste'])

diag = carregar_diagnostico()
ROTULOS = {"sem_log": "Sem log", "com_log": "Com log"}


def grafico_residuos(pontos: dict, unidade: str) -> go.Figure:
    """Dispersão resíduos × valores preditos."""
    fig = go.Figure(go.Scattergl(x=pontos["preditos"], y=pontos["residuos"], mode="markers",
                                 marker=dict(size=4, color=COR, opacity=0.3),
                                 hovertemplate="Predito: %{x:,.2f}<br>Resíduo: %{y:,.2f}<extra></extra>"))
    fig.add_hline(y=0, line_color=COR_2, line_width=1.5)
    fig.update_layout(title="Resíduos × preditos", xaxis_title=f"Valor predito ({unidade})", yaxis_title="Resíduo")
    return fig


def grafico_qq(pontos: dict) -> go.Figure:
    """QQ-plot dos resíduos padronizados contra a normal."""
    teo, amo = pontos["qq_teorico"], pontos["qq_amostral"]
    lim = [min(teo), max(teo)]
    fig = go.Figure([
        go.Scattergl(x=teo, y=amo, mode="markers", marker=dict(size=4, color=COR, opacity=0.5), name="Resíduos"),
        go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=COR_2, width=1.5), name="Normal"),
    ])
    fig.update_layout(title="QQ-plot", xaxis_title="Quantis teóricos (normal)",
                      yaxis_title="Resíduos padronizados", showlegend=False)
    return fig


aba1, aba2, aba3 = st.tabs(["Resíduos", "Testes estatísticos", "Real × previsto"])

with aba1:
    escolha = st.segmented_control("Modelo", list(ROTULOS.values()), default="Sem log")
    chave = "com_log" if escolha == "Com log" else "sem_log"
    c1, c2 = st.columns(2)
    with c1:
        grafico(grafico_residuos(diag[chave]["pontos"], "log" if chave == "com_log" else "R$"), 400)
    with c2:
        grafico(grafico_qq(diag[chave]["pontos"]), 400)
    if chave == "sem_log":
        legenda("Os resíduos abrem em funil (a variância cresce com o valor predito) e o QQ-plot foge da reta nas "
                "caudas: o modelo viola homocedasticidade e normalidade. Troque para <b>Com log</b> para comparar.")
    else:
        legenda("Em log o funil quase some e os pontos do QQ-plot ficam bem mais próximos da reta.")

with aba2:
    TESTES = [
        ("Shapiro-Wilk", "shapiro_wilk", "Normalidade (amostra de 5.000)"),
        ("Jarque-Bera", "jarque_bera", "Normalidade"),
        ("Breusch-Pagan", "breusch_pagan", "Homocedasticidade"),
        ("Durbin-Watson", "durbin_watson", "Autocorrelação (ideal ≈ 2)"),
    ]

    def fmt(valor, casas=3):
        """Número no padrão brasileiro."""
        return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")

    linhas = []
    for nome, chave_t, o_que in TESTES:
        linha = {"Teste": nome, "Verifica": o_que}
        for k, rotulo in ROTULOS.items():
            t = diag[k]["testes"][chave_t]
            linha[f"Estatística · {rotulo}"] = fmt(t["estatistica"])
            p = t.get("p_valor")
            linha[f"p-valor · {rotulo}"] = "—" if p is None else ("< 0,001" if p < 0.001 else fmt(p))
        linhas.append(linha)
    st.dataframe(pd.DataFrame(linhas), width="stretch", hide_index=True, height=altura_tabela(len(linhas)))
    legenda("Com o log, Jarque-Bera e Breusch-Pagan caem drasticamente. Os p-valores seguem abaixo de 0,05 porque, "
            "com mais de 8 mil imóveis, os testes acusam qualquer desvio mínimo; o que importa é a grande melhora. "
            "Durbin-Watson perto de 2 indica ausência de autocorrelação.")

with aba3:
    pred = carregar_predicoes_teste()
    melhor = carregar_resultados()["melhor_modelo"]
    coluna = st.segmented_control("Modelo", [melhor, "LinearRegression (sem log)"], default=melhor,
                                  key="modelo_real")
    y = pred["previsto"] if coluna != "LinearRegression (sem log)" else pred["previsto_base"]
    lim = [0, float(max(pred["real"].max(), y.max()))]
    fig = go.Figure([
        go.Scattergl(x=pred["real"], y=y, mode="markers", marker=dict(size=4, color=COR, opacity=0.35),
                     text=pred["city"], name="Imóveis",
                     hovertemplate="%{text}<br>Real: R$ %{x:,.0f}<br>Previsto: R$ %{y:,.0f}<extra></extra>"),
        go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=COR_2, width=1.5, dash="dash"),
                   name="Predição perfeita"),
    ])
    fig.update_layout(xaxis_title="Aluguel real (R$)", yaxis_title="Aluguel previsto (R$)",
                      xaxis_tickformat=",.0f", yaxis_tickformat=",.0f")
    grafico(fig, 480)
    erro = (y - pred["real"]).abs().mean()
    razao = y / pred["real"]
    baratos = razao[pred["real"] <= 2000].median()
    caros = razao[pred["real"] > 8000].median()
    legenda(f"Erro absoluto médio: <b>{reais(erro, 0)}</b>. Nos aluguéis até R$ 2.000 o previsto fica, em mediana, "
            f"em {numero(baratos * 100)}% do real; acima de R$ 8.000, em {numero(caros * 100)}%. O modelo puxa os "
            "extremos para o meio: o preço dos imóveis caros depende muito do bairro, informação que a base não tem.")
