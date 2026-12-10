"""Comparação dos regressores: ranking, hiperparâmetros e interpretação."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import (COR, COR_2, COR_CLARA, altura_tabela, cabecalho, guia, carregar_resultados, checar_arquivos,
                   grafico, legenda, metricas_do_melhor, nome_feature, numero, reais, sem_cifrao)

checar_arquivos()
res = carregar_resultados()
melhor = res["melhor_modelo"]
m_melhor = metricas_do_melhor(res)["teste"]

cabecalho("Modelagem", "Comparação de modelos",
          f"{len(res['modelos'])} regressores ajustados com GridSearchCV (KFold de 5 dobras, otimizando o RMSE). "
          "Todos usam o aluguel em log, exceto o modelo base. Métricas no conjunto de teste, em reais.")
guia(['Veja o modelo escolhido no cartão', 'Compare o erro de todos no Ranking',
      'Descubra o que pesa no preço na última aba'])

with st.container(border=True):
    esq, dir_ = st.columns([2, 3], vertical_alignment="center")
    esq.markdown(sem_cifrao(f'<span class="selo">Modelo do app</span><p class="cartao-titulo destaque">{melhor}</p>'
                            f'<p class="cartao-texto">Critério: {res["criterio_escolha"]}.</p>'),
                 unsafe_allow_html=True)
    a, b, c = dir_.columns(3)
    a.metric("RMSE", reais(m_melhor["rmse"], 0))
    b.metric("MAE", reais(m_melhor["mae"], 0))
    c.metric("R²", numero(m_melhor["r2"], 3))

st.write("")
modelos = sorted(res["modelos"], key=lambda m: m["teste"]["rmse"])
aba1, aba2, aba3 = st.tabs(["Ranking", "Hiperparâmetros", "O que pesa no preço"])

with aba1:
    fig = go.Figure(go.Bar(
        x=[m["teste"]["rmse"] for m in modelos],
        y=[m["modelo"] for m in modelos],
        orientation="h",
        marker_color=[COR if m["modelo"] == melhor else COR_CLARA for m in modelos],
        error_x=dict(
            type="data", symmetric=False, color="#94A3B8", thickness=1.2, width=4,
            array=[m["ic95_rmse_teste"][1] - m["teste"]["rmse"] for m in modelos],
            arrayminus=[m["teste"]["rmse"] - m["ic95_rmse_teste"][0] for m in modelos],
        ),
        hovertemplate="%{y}<br>RMSE: R$ %{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(yaxis=dict(autorange="reversed", showgrid=False), xaxis_title="RMSE no teste (R$)",
                      xaxis_tickprefix="R$ ", xaxis_tickformat=",.0f", margin=dict(t=10))
    grafico(fig, 440)
    legenda("Barras com intervalo de 95% por bootstrap. Os três modelos de boosting e o Random Forest erram menos "
            "e ficam praticamente empatados (os intervalos se sobrepõem). O app usa o boosting monotônico porque, "
            "no empate, ele garante que mais área, banheiros, vagas, condomínio ou IPTU nunca baixem o preço. "
            "Os lineares regularizados quase não diferem da regressão linear simples.")

    tabela = pd.DataFrame([{
        "Modelo": m["modelo"],
        "RMSE": reais(m["teste"]["rmse"], 0),
        "MAE": reais(m["teste"]["mae"], 0),
        "R²": numero(m["teste"]["r2"], 3),
        "Erro percentual": f"{numero(m['teste']['mape'] * 100, 1)}%",
        "RMSE (validação)": reais(m["cv_rmse"], 0),
        "Alvo em log": "Sim" if m["log_no_alvo"] else "Não",
    } for m in modelos])
    st.dataframe(tabela, width="stretch", hide_index=True, height=altura_tabela(len(tabela)))

with aba2:
    linhas = []
    for m in modelos:
        params = m["melhores_parametros"]
        texto = ", ".join(f"{k} = {v}" for k, v in params.items()) or "nenhum (modelo base)"
        linhas.append({"Modelo": m["modelo"], "Melhores hiperparâmetros": texto,
                       "Tempo de busca": f"{numero(m['tempo_s'], 1)} s"})
    st.dataframe(pd.DataFrame(linhas), width="stretch", hide_index=True, height=altura_tabela(len(linhas)))
    legenda("Hiperparâmetros escolhidos pelo GridSearchCV. As grades são enxutas para o treino completo "
            "rodar em poucos minutos.")

with aba3:
    interp = res["interpretacao"]
    col1, col2 = st.columns(2)
    with col1:
        coefs = pd.Series(interp["coef_lasso"]).sort_values()
        fig = go.Figure(go.Bar(x=coefs.values, y=[nome_feature(c) for c in coefs.index], orientation="h",
                               marker_color=[COR if v >= 0 else COR_2 for v in coefs.values],
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_layout(title="Coeficientes do Lasso", xaxis_title="Coeficiente (escala log)",
                          yaxis_showgrid=False)
        grafico(fig, 440)
        legenda("Com o alvo em log, um coeficiente de 0,30 equivale a cerca de 35% a mais no aluguel. "
                "Azul aumenta o preço; âmbar reduz.")
    with col2:
        imp = pd.Series(interp["importancia_arvore"]["valores"]).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=[nome_feature(c) for c in imp.index], orientation="h",
                               marker_color=COR, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        fig.update_layout(title=f"Importância das features ({interp['importancia_arvore']['modelo']})",
                          xaxis_title="Importância", xaxis_tickformat=".0%", yaxis_showgrid=False)
        grafico(fig, 440)
        legenda("A área domina. IPTU e condomínio vêm em seguida porque funcionam como pista do padrão e da "
                "localização do imóvel, que a base não informa diretamente.")
