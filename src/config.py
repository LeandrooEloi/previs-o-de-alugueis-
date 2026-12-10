"""Configurações centrais do projeto: caminhos, semente e nomes das colunas."""
from pathlib import Path

# Raiz do projeto (pasta acima de src/), para não depender de caminhos absolutos
RAIZ = Path(__file__).resolve().parent.parent

DADOS_BRUTOS = RAIZ / "data" / "raw" / "houses_to_rent_v2.csv"
DADOS_PROCESSADOS = RAIZ / "data" / "processed" / "aluguel_limpo.csv"
PASTA_MODELOS = RAIZ / "models"
MODELO_PATH = PASTA_MODELOS / "melhor_modelo.joblib"
RESULTADOS_PATH = PASTA_MODELOS / "resultados.json"
DIAGNOSTICO_PATH = PASTA_MODELOS / "diagnostico.json"
PREDICOES_TESTE_PATH = PASTA_MODELOS / "predicoes_teste.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Mapeamento dos nomes originais para snake_case sem "(R$)"
RENOMEAR_COLUNAS = {
    "city": "city",
    "area": "area",
    "rooms": "rooms",
    "bathroom": "bathroom",
    "parking spaces": "parking_spaces",
    "floor": "floor",
    "animal": "animal",
    "furniture": "furniture",
    "hoa (R$)": "hoa",
    "rent amount (R$)": "rent_amount",
    "property tax (R$)": "property_tax",
    "fire insurance (R$)": "fire_insurance",
    "total (R$)": "total",
}

# Colunas removidas por vazamento de dados (derivadas do aluguel)
COLUNAS_VAZAMENTO = ["fire_insurance", "total"]

ALVO = "rent_amount"
FEATURES_NUMERICAS = ["area", "rooms", "bathroom", "parking_spaces", "floor", "hoa", "property_tax"]
# Numéricas assimétricas que recebem log1p antes do StandardScaler (modelo log-log)
FEATURES_LOG = ["area", "hoa", "property_tax"]
# No boosting monotônico, o aluguel previsto só pode subir quando estas features aumentam
FEATURES_MONOTONICAS = ["area", "bathroom", "parking_spaces", "hoa", "property_tax"]
MODELO_MONOTONICO = "HistGradientBoosting (monotônico)"

# Faixa do Simulador: percentis da razão real/previsto (validação cruzada no treino)
PERCENTIS_FAIXA = (0.10, 0.90)
FEATURES_BINARIAS = ["animal", "furniture"]
FEATURES_CATEGORICAS = ["city"]
FEATURES = FEATURES_NUMERICAS + FEATURES_BINARIAS + FEATURES_CATEGORICAS

# Regra de outliers: remover valores acima deste percentil nas colunas abaixo
PERCENTIL_OUTLIER = 0.995
COLUNAS_OUTLIER = ["area", "hoa", "property_tax", "rent_amount"]
# Andar máximo plausível (o prédio residencial mais alto do Brasil tem ~50 andares)
ANDAR_MAXIMO = 50

CIDADES = ["Belo Horizonte", "Campinas", "Porto Alegre", "Rio de Janeiro", "São Paulo"]
