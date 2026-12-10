"""Carregamento, limpeza e gravação do dataset de aluguéis.

Uso: python -m src.data
"""
import sys

import pandas as pd

from src import config


def carregar_bruto(caminho=config.DADOS_BRUTOS) -> pd.DataFrame:
    """Lê o CSV original do Kaggle."""
    if not caminho.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em {caminho}. Baixe 'houses_to_rent_v2.csv' do Kaggle "
            "(Brazilian houses to rent) e coloque em data/raw/."
        )
    return pd.read_csv(caminho)


def renomear_colunas(df: pd.DataFrame) -> pd.DataFrame:
    """Renomeia as colunas para snake_case sem '(R$)'."""
    return df.rename(columns=config.RENOMEAR_COLUNAS)


def converter_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """Converte andar para inteiro e animal/mobília para 0/1."""
    df = df.copy()
    df["floor"] = df["floor"].replace("-", "0").astype(int)  # "-" = térreo/casa
    df["animal"] = (df["animal"] == "acept").astype(int)
    df["furniture"] = (df["furniture"] == "furnished").astype(int)
    return df


def remover_vazamento(df: pd.DataFrame) -> pd.DataFrame:
    """Remove colunas calculadas a partir do aluguel (fire_insurance e total)."""
    return df.drop(columns=config.COLUNAS_VAZAMENTO)


def remover_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove linhas acima do percentil 99,5 nas colunas de valor e andares implausíveis.

    Os limites são calculados todos sobre a base já sem duplicatas, antes de remover qualquer outlier,
    para que a ordem das regras não altere os cortes.
    """
    limites = {c: df[c].quantile(config.PERCENTIL_OUTLIER) for c in config.COLUNAS_OUTLIER}
    mascara = pd.Series(True, index=df.index)
    removidos = {}
    for coluna, limite in limites.items():
        fora = df[coluna] > limite
        removidos[f"{coluna} > {limite:,.0f}"] = int((fora & mascara).sum())
        mascara &= ~fora
    fora_andar = df["floor"] > config.ANDAR_MAXIMO
    removidos[f"floor > {config.ANDAR_MAXIMO}"] = int((fora_andar & mascara).sum())
    mascara &= ~fora_andar
    return df[mascara].reset_index(drop=True), removidos


def limpar(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Aplica toda a limpeza e informa quantas linhas saíram em cada etapa."""
    n_inicial = len(df)
    df = remover_vazamento(converter_tipos(renomear_colunas(df)))

    n_antes = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_duplicadas = n_antes - len(df)

    df, removidos_outlier = remover_outliers(df)

    if verbose:
        print(f"Linhas no arquivo original: {n_inicial}")
        print(f"Duplicadas removidas: {n_duplicadas}")
        print(f"Outliers removidos (regra: acima do percentil {config.PERCENTIL_OUTLIER:.1%}):")
        for regra, n in removidos_outlier.items():
            print(f"  - {regra}: {n}")
        total_removido = n_inicial - len(df)
        print(f"Total removido: {total_removido} ({total_removido / n_inicial:.1%})")
        print(f"Linhas finais: {len(df)}")
    return df


def carregar_processado(caminho=config.DADOS_PROCESSADOS) -> pd.DataFrame:
    """Lê o CSV já limpo."""
    return pd.read_csv(caminho)


def main():
    """Gera data/processed/aluguel_limpo.csv a partir do arquivo bruto."""
    sys.stdout.reconfigure(encoding="utf-8")  # acentos corretos no terminal do Windows
    df = limpar(carregar_bruto())
    config.DADOS_PROCESSADOS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DADOS_PROCESSADOS, index=False)
    print(f"Arquivo salvo em {config.DADOS_PROCESSADOS.relative_to(config.RAIZ)}")


if __name__ == "__main__":
    main()
