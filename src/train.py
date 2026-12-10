"""Treina e compara os regressores, salva o melhor pipeline e as métricas.

Uso: python -m src.train
"""
import json
import sys
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split

from src import config, diagnostics
from src.data import carregar_processado
from src.features import criar_pipeline
from src.models import obter_modelos

NOME_BASE = "LinearRegression (sem log)"


def dividir(df: pd.DataFrame):
    """Divide em treino (80%) e teste (20%) com a semente fixa."""
    X, y = df[config.FEATURES], df[config.ALVO]
    return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)


def metricas(y_true, y_pred) -> dict:
    """MAE, RMSE, R² e MAPE, sempre em reais."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def ic_bootstrap_rmse(y_true, y_pred, n_reps: int = 1000, nivel: float = 0.95) -> list:
    """Intervalo de confiança do RMSE por bootstrap no conjunto de teste."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.integers(0, len(y_true), size=(n_reps, len(y_true)))
    rmses = np.sqrt(((y_true[idx] - y_pred[idx]) ** 2).mean(axis=1))
    alfa = (1 - nivel) / 2
    return [float(np.quantile(rmses, alfa)), float(np.quantile(rmses, 1 - alfa))]


def buscar(estimador, grade: dict, usar_log: bool, X, y) -> GridSearchCV:
    """GridSearchCV com KFold de 5 dobras, otimizando o RMSE (em reais)."""
    gs = GridSearchCV(
        criar_pipeline(estimador, usar_log=usar_log),
        param_grid=grade,
        scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE),
        n_jobs=-1,
    )
    return gs.fit(X, y)


def limpar_parametros(params: dict) -> dict:
    """Tira o prefixo 'regressor__modelo__' e converte para tipos JSON."""
    saida = {}
    for k, v in params.items():
        saida[k.split("__")[-1]] = list(v) if isinstance(v, tuple) else v
    return saida


def nomes_features(modelo_ajustado) -> list:
    """Nomes das colunas após o pré-processamento."""
    return list(modelo_ajustado.regressor_.named_steps["prep"].get_feature_names_out())


def coeficientes(modelo_ajustado) -> dict:
    """Coeficientes de um modelo linear (escala log, features padronizadas)."""
    coef = modelo_ajustado.regressor_.named_steps["modelo"].coef_
    serie = pd.Series(coef, index=nomes_features(modelo_ajustado))
    return serie.reindex(serie.abs().sort_values(ascending=False).index).round(5).to_dict()


def importancias(modelo_ajustado) -> dict:
    """Importância das features de um modelo de árvore."""
    imp = modelo_ajustado.regressor_.named_steps["modelo"].feature_importances_
    return pd.Series(imp, index=nomes_features(modelo_ajustado)).sort_values(ascending=False).round(5).to_dict()


def avaliar(nome, gs, usar_log, X_teste, y_teste, segundos) -> tuple[dict, np.ndarray]:
    """Monta o registro de resultados de um modelo no conjunto de teste."""
    pred = gs.best_estimator_.predict(X_teste)
    desvio_dobras = gs.cv_results_["std_test_score"][gs.best_index_]
    registro = {
        "modelo": nome,
        "log_no_alvo": usar_log,
        "melhores_parametros": limpar_parametros(gs.best_params_),
        "cv_rmse": float(-gs.best_score_),
        "cv_erro_padrao": float(desvio_dobras / np.sqrt(config.CV_FOLDS)),
        "teste": metricas(y_teste, pred),
        "ic95_rmse_teste": ic_bootstrap_rmse(y_teste, pred),
        "tempo_s": round(segundos, 1),
    }
    return registro, pred


def escolher_melhor(resultados: list) -> tuple[str, str]:
    """Escolhe o modelo do app pela regra de 1 erro-padrão.

    Parte do menor RMSE na validação cruzada. Se o boosting monotônico estiver a no máximo
    1 erro-padrão desse melhor (empate estatístico), ele é preferido: erra praticamente o mesmo
    e garante que o aluguel previsto suba com área, banheiros, vagas, condomínio e IPTU.
    """
    melhor = min(resultados, key=lambda r: r["cv_rmse"])
    limite = melhor["cv_rmse"] + melhor["cv_erro_padrao"]
    mono = next((r for r in resultados if r["modelo"] == config.MODELO_MONOTONICO), None)
    if mono and mono is not melhor and mono["cv_rmse"] <= limite:
        def br(v):
            return f"{v:,.0f}".replace(",", ".")
        motivo = (f"regra de 1 erro-padrão: RMSE de validação de R$ {br(mono['cv_rmse'])}, empatado com o menor "
                  f"({melhor['modelo']}, R$ {br(melhor['cv_rmse'])} ± {br(melhor['cv_erro_padrao'])}), "
                  "com previsões coerentes (monotônicas)")
        return mono["modelo"], motivo
    return melhor["modelo"], "menor RMSE na validação cruzada (KFold 5)"


def calibrar_faixa(modelo, X_treino, y_treino) -> dict:
    """Faixa relativa do Simulador: percentis da razão real/previsto fora da amostra, só no treino."""
    kf = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pred_oof = cross_val_predict(clone(modelo), X_treino, y_treino, cv=kf, n_jobs=-1)
    razao = np.asarray(y_treino) / pred_oof
    inf, sup = np.quantile(razao, config.PERCENTIS_FAIXA)
    return {"inferior": float(inf), "superior": float(sup),
            "cobertura_nominal": config.PERCENTIS_FAIXA[1] - config.PERCENTIS_FAIXA[0]}


def cobertura_faixa(faixa: dict, y_teste, pred) -> dict:
    """Proporção de imóveis de teste cujo aluguel real cai dentro da faixa, no geral e por preço."""
    y, p = np.asarray(y_teste), np.asarray(pred)
    dentro = (y >= p * faixa["inferior"]) & (y <= p * faixa["superior"])
    saida = {"geral": float(dentro.mean())}
    for rotulo, (lo, hi) in {"ate_2000": (0, 2000), "2000_5000": (2000, 5000),
                             "5000_8000": (5000, 8000), "acima_8000": (8000, np.inf)}.items():
        mascara = (y > lo) & (y <= hi)
        saida[rotulo] = float(dentro[mascara].mean())
    return saida


def rodar_diagnosticos(X_treino, y_treino) -> dict:
    """Testes de resíduos do OLS antes e depois da transformação log."""
    saida = {}
    for rotulo, usar_log in [("sem_log", False), ("com_log", True)]:
        testes, ols = diagnostics.diagnosticar(X_treino, y_treino, usar_log)
        saida[rotulo] = {"testes": testes, "pontos": diagnostics.pontos_para_graficos(ols)}
    return saida


def main():
    """Executa o treino completo e grava os artefatos em models/."""
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    inicio = time.time()

    df = carregar_processado()
    X_treino, X_teste, y_treino, y_teste = dividir(df)
    print(f"Treino: {len(X_treino)} | Teste: {len(X_teste)}")

    print("Diagnóstico de resíduos (OLS sem e com log)...")
    diag = rodar_diagnosticos(X_treino, y_treino)
    for rotulo, d in diag.items():
        t = d["testes"]
        print(f"  {rotulo}: Shapiro p={t['shapiro_wilk']['p_valor']:.2e} | "
              f"JB={t['jarque_bera']['estatistica']:.0f} | BP={t['breusch_pagan']['estatistica']:.0f} | "
              f"DW={t['durbin_watson']['estatistica']:.2f}")

    resultados, ajustados, predicoes = [], {}, {}
    # Modelo base: regressão linear com o alvo original
    candidatos = [(NOME_BASE, LinearRegression(), {}, False)]
    candidatos += [(nome, est, grade, True) for nome, (est, grade) in obter_modelos().items()]

    for nome, est, grade, usar_log in candidatos:
        t0 = time.time()
        gs = buscar(est, grade, usar_log, X_treino, y_treino)
        registro, pred = avaliar(nome, gs, usar_log, X_teste, y_teste, time.time() - t0)
        resultados.append(registro)
        ajustados[nome], predicoes[nome] = gs.best_estimator_, pred
        m = registro["teste"]
        print(f"  {nome:<34} CV RMSE={registro['cv_rmse']:>8.1f} | teste RMSE={m['rmse']:>8.1f} "
              f"MAE={m['mae']:>7.1f} R²={m['r2']:.3f} ({registro['tempo_s']}s)")

    # O vencedor é escolhido pela validação cruzada (regra de 1 erro-padrão); o teste só confirma
    menor_cv = min(resultados, key=lambda r: r["cv_rmse"])["modelo"]
    melhor, criterio = escolher_melhor(resultados)
    resultados.sort(key=lambda r: r["teste"]["rmse"])

    print("Calibrando a faixa do Simulador (validação cruzada no treino)...")
    faixa = calibrar_faixa(ajustados[melhor], X_treino, y_treino)
    faixa["cobertura_teste"] = cobertura_faixa(faixa, y_teste, predicoes[melhor])

    arvores = ["GradientBoostingRegressor", "RandomForestRegressor", "DecisionTreeRegressor"]
    melhor_arvore = min(arvores, key=lambda n: next(r["cv_rmse"] for r in resultados if r["modelo"] == n))

    saida = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "n_total": len(df),
        "n_treino": len(X_treino),
        "n_teste": len(X_teste),
        "criterio_escolha": criterio,
        "menor_rmse_cv": menor_cv,
        "melhor_modelo": melhor,
        "faixa_simulador": faixa,
        "modelos": resultados,
        "interpretacao": {
            "coef_lasso": coeficientes(ajustados["Lasso"]),
            "coef_ridge": coeficientes(ajustados["Ridge"]),
            "importancia_arvore": {"modelo": melhor_arvore, "valores": importancias(ajustados[melhor_arvore])},
        },
    }

    config.PASTA_MODELOS.mkdir(exist_ok=True)
    joblib.dump(ajustados[melhor], config.MODELO_PATH)
    config.RESULTADOS_PATH.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    config.DIAGNOSTICO_PATH.write_text(json.dumps(diag, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame({
        "real": y_teste.values,
        "previsto": predicoes[melhor],
        "previsto_base": predicoes[NOME_BASE],
        "city": X_teste["city"].values,
    }).to_csv(config.PREDICOES_TESTE_PATH, index=False)

    cob = faixa["cobertura_teste"]
    print(f"\nMenor RMSE na validação cruzada: {menor_cv}")
    print(f"Modelo escolhido para o app: {melhor} ({criterio})")
    print(f"Faixa do Simulador: {faixa['inferior']:.2f}x a {faixa['superior']:.2f}x o previsto | cobertura no "
          f"teste: {cob['geral']:.0%} (até 2.000: {cob['ate_2000']:.0%}, 2.000-5.000: {cob['2000_5000']:.0%}, "
          f"5.000-8.000: {cob['5000_8000']:.0%}, acima de 8.000: {cob['acima_8000']:.0%})")
    print(f"Arquivos salvos em {config.PASTA_MODELOS.relative_to(config.RAIZ)}/ "
          f"em {time.time() - inicio:.0f}s")


if __name__ == "__main__":
    main()
