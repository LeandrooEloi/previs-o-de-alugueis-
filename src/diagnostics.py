"""Análise de resíduos da regressão linear (statsmodels/scipy)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from src import config
from src.features import criar_preprocessador


def matriz_ols(X_treino: pd.DataFrame) -> pd.DataFrame:
    """Aplica o pré-processamento e monta a matriz de desenho do OLS.

    Remove a primeira cidade (categoria de referência) e adiciona a constante,
    para evitar colinearidade perfeita entre o one-hot e o intercepto.
    """
    prep = criar_preprocessador().fit(X_treino)
    X = pd.DataFrame(prep.transform(X_treino), columns=prep.get_feature_names_out(), index=X_treino.index)
    colunas_cidade = [c for c in X.columns if c.startswith("city_")]
    X = X.drop(columns=colunas_cidade[0])
    return sm.add_constant(X)


def ajustar_ols(X: pd.DataFrame, y: pd.Series):
    """Ajusta uma regressão linear por mínimos quadrados (statsmodels OLS)."""
    return sm.OLS(y, X).fit()


def testes_residuos(resultado_ols, max_shapiro: int = 5000) -> dict:
    """Testes de normalidade, homocedasticidade e autocorrelação dos resíduos."""
    resid = np.asarray(resultado_ols.resid)
    rng = np.random.default_rng(config.RANDOM_STATE)
    amostra = rng.choice(resid, size=min(max_shapiro, len(resid)), replace=False)
    sw_stat, sw_p = stats.shapiro(amostra)
    jb_stat, jb_p, assimetria, curtose = jarque_bera(resid)
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, resultado_ols.model.exog)
    return {
        "shapiro_wilk": {"estatistica": float(sw_stat), "p_valor": float(sw_p)},
        "jarque_bera": {"estatistica": float(jb_stat), "p_valor": float(jb_p)},
        "breusch_pagan": {"estatistica": float(bp_stat), "p_valor": float(bp_p)},
        "durbin_watson": {"estatistica": float(durbin_watson(resid))},
        "assimetria": float(assimetria),
        "curtose": float(curtose),
        "r2_ols": float(resultado_ols.rsquared),
    }


def diagnosticar(X_treino: pd.DataFrame, y_treino: pd.Series, usar_log: bool) -> tuple[dict, object]:
    """Ajusta o OLS (alvo original ou log1p) e devolve os testes e o resultado."""
    X = matriz_ols(X_treino)
    y = np.log1p(y_treino) if usar_log else y_treino
    resultado = ajustar_ols(X, y)
    return testes_residuos(resultado), resultado


def pontos_para_graficos(resultado_ols, n: int = 3000) -> dict:
    """Amostra de preditos, resíduos e quantis teóricos para os gráficos do app."""
    resid = np.asarray(resultado_ols.resid)
    pred = np.asarray(resultado_ols.fittedvalues)
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(resid), size=min(n, len(resid)), replace=False)
    resid_pad = (resid - resid.mean()) / resid.std()
    teoricos, ordenados = stats.probplot(resid_pad[idx], dist="norm", fit=False)
    return {
        "preditos": pred[idx].round(4).tolist(),
        "residuos": resid[idx].round(4).tolist(),
        "qq_teorico": np.asarray(teoricos).round(4).tolist(),
        "qq_amostral": np.asarray(ordenados).round(4).tolist(),
    }


def tabela_testes(diag_sem_log: dict, diag_com_log: dict) -> pd.DataFrame:
    """Tabela comparativa dos testes antes e depois do log."""
    linhas = []
    for nome, chave in [
        ("Shapiro-Wilk (normalidade)", "shapiro_wilk"),
        ("Jarque-Bera (normalidade)", "jarque_bera"),
        ("Breusch-Pagan (homocedasticidade)", "breusch_pagan"),
        ("Durbin-Watson (autocorrelação)", "durbin_watson"),
    ]:
        for rotulo, d in [("Sem log", diag_sem_log), ("Com log", diag_com_log)]:
            linhas.append({
                "Teste": nome,
                "Modelo": rotulo,
                "Estatística": d[chave]["estatistica"],
                "p-valor": d[chave].get("p_valor"),
            })
    return pd.DataFrame(linhas)
