"""Modelos comparados e suas grades de hiperparâmetros (enxutas, para treino rápido)."""
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELO_MONOTONICO, RANDOM_STATE
from src.features import restricoes_monotonicas

# Prefixo dos hiperparâmetros: TransformedTargetRegressor -> Pipeline -> passo "modelo"
P = "regressor__modelo__"


def obter_modelos() -> dict:
    """Devolve {nome: (estimador, grade)} para o GridSearchCV."""
    return {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(random_state=RANDOM_STATE), {P + "alpha": [0.01, 0.1, 1, 10, 100]}),
        "Lasso": (
            Lasso(max_iter=20000, random_state=RANDOM_STATE),
            {P + "alpha": [0.0001, 0.001, 0.01, 0.1, 1]},
        ),
        "ElasticNet": (
            ElasticNet(max_iter=20000, random_state=RANDOM_STATE),
            {P + "alpha": [0.0001, 0.001, 0.01, 0.1], P + "l1_ratio": [0.2, 0.5, 0.8]},
        ),
        "SGDRegressor": (
            SGDRegressor(max_iter=3000, tol=1e-4, random_state=RANDOM_STATE),
            {
                P + "alpha": [0.0001, 0.001],
                P + "learning_rate": ["invscaling", "adaptive"],
                P + "eta0": [0.001, 0.01],
            },
        ),
        "KNeighborsRegressor": (
            KNeighborsRegressor(),
            {P + "n_neighbors": [3, 5, 10, 15, 25], P + "weights": ["uniform", "distance"]},
        ),
        "DecisionTreeRegressor": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {P + "max_depth": [5, 10, 15, None], P + "min_samples_leaf": [1, 5, 20]},
        ),
        "RandomForestRegressor": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {P + "n_estimators": [100, 300], P + "max_depth": [10, 20, None]},
        ),
        "GradientBoostingRegressor": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                P + "n_estimators": [200, 400],
                P + "learning_rate": [0.05, 0.1],
                P + "max_depth": [3, 5],
            },
        ),
        MODELO_MONOTONICO: (
            HistGradientBoostingRegressor(monotonic_cst=restricoes_monotonicas(), random_state=RANDOM_STATE),
            {
                P + "learning_rate": [0.05, 0.1],
                P + "max_iter": [300, 600],
                P + "max_leaf_nodes": [15, 31],
            },
        ),
        "MLPRegressor": (
            MLPRegressor(max_iter=1000, early_stopping=True, random_state=RANDOM_STATE),
            {P + "hidden_layer_sizes": [(64,), (64, 32)], P + "alpha": [0.0001, 0.01]},
        ),
    }
