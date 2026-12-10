"""Pré-processamento: escalonamento das numéricas e one-hot da cidade."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def criar_preprocessador() -> ColumnTransformer:
    """ColumnTransformer com escala nas numéricas, one-hot na cidade e binárias sem mudança.

    Área, condomínio e IPTU recebem log1p antes da escala: com o alvo em log, isso
    evita que os modelos lineares extrapolem de forma exponencial em imóveis grandes.
    """
    log_e_escala = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
    demais_numericas = [c for c in config.FEATURES_NUMERICAS if c not in config.FEATURES_LOG]
    return ColumnTransformer(
        transformers=[
            ("log", log_e_escala, config.FEATURES_LOG),
            ("num", StandardScaler(), demais_numericas),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.FEATURES_CATEGORICAS),
            ("bin", "passthrough", config.FEATURES_BINARIAS),
        ],
        verbose_feature_names_out=False,
    )


def nomes_saida() -> list:
    """Nomes das colunas na saída do pré-processamento, na mesma ordem do ColumnTransformer."""
    demais_numericas = [c for c in config.FEATURES_NUMERICAS if c not in config.FEATURES_LOG]
    cidades = [f"city_{c}" for c in sorted(config.CIDADES)]  # o OneHotEncoder ordena as categorias
    return config.FEATURES_LOG + demais_numericas + cidades + config.FEATURES_BINARIAS


def restricoes_monotonicas() -> list:
    """Restrições para o boosting monotônico: +1 = o aluguel só pode subir com a feature, 0 = livre."""
    return [1 if nome in config.FEATURES_MONOTONICAS else 0 for nome in nomes_saida()]


def criar_pipeline(modelo, usar_log: bool = True) -> TransformedTargetRegressor:
    """Pipeline completo (pré-processamento + modelo) com o alvo em log1p, se usar_log.

    O TransformedTargetRegressor treina em log1p(aluguel) e devolve as predições
    já em reais (expm1). Sem log, ele funciona como identidade, o que mantém os
    nomes dos hiperparâmetros iguais em todos os modelos.
    """
    pipe = Pipeline([("prep", criar_preprocessador()), ("modelo", modelo)])
    if usar_log:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return TransformedTargetRegressor(regressor=pipe)
