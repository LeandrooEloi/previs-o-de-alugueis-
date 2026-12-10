"""Funções compartilhadas pelas páginas do app: carregamento em cache, estilo e formatação."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

# Permite importar src/ quando o app roda com `streamlit run app/Home.py`
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import config  # noqa: E402

# Paleta: um azul principal, um destaque âmbar e cinzas neutros
COR = "#2563EB"
COR_CLARA = "#BFD3FB"
COR_2 = "#F59E0B"
CINZA = "#94A3B8"
TEXTO = "#1E293B"
TEXTO_SUAVE = "#64748B"
GRADE = "#EEF1F5"
CORES_CIDADES = {
    "São Paulo": "#2563EB",
    "Rio de Janeiro": "#F59E0B",
    "Belo Horizonte": "#10B981",
    "Porto Alegre": "#8B5CF6",
    "Campinas": "#EF4444",
}

NOMES_FEATURES = {
    "area": "Área",
    "rooms": "Quartos",
    "bathroom": "Banheiros",
    "parking_spaces": "Vagas",
    "floor": "Andar",
    "hoa": "Condomínio",
    "property_tax": "IPTU",
    "animal": "Aceita animal",
    "furniture": "Mobiliado",
    "rent_amount": "Aluguel",
}

# ---------------------------------------------------------------- tema dos gráficos
pio.templates["aluguel"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, sans-serif", size=13, color=TEXTO),
        title=dict(font=dict(size=15, color=TEXTO), x=0, xanchor="left"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=list(CORES_CIDADES.values()),
        separators=",.",  # vírgula decimal e ponto de milhar
        xaxis=dict(gridcolor=GRADE, zerolinecolor=GRADE, linecolor="#CBD5E1", ticks="",
                   title=dict(font=dict(size=12, color=TEXTO_SUAVE))),
        yaxis=dict(gridcolor=GRADE, zerolinecolor=GRADE, linecolor="#CBD5E1", ticks="",
                   title=dict(font=dict(size=12, color=TEXTO_SUAVE))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(bgcolor="white", bordercolor="#CBD5E1", font=dict(color=TEXTO)),
        margin=dict(l=10, r=10, t=40, b=10),
        bargap=0.25,
    )
)
pio.templates.default = "aluguel"

CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}
h1 {letter-spacing: -0.02em;}
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E5E9F0; border-radius: 0.75rem;
    padding: 0.9rem 1.1rem; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"] p {color: #64748B; font-size: 0.85rem; font-weight: 500;}
[data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 600; color: #1E293B;}
.cabecalho-rotulo {
    color: #2563EB; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; margin-bottom: 0.2rem;
}
[data-testid="stMarkdownContainer"] p.cabecalho-titulo {
    font-size: 2.1rem !important; font-weight: 700; color: #1E293B; letter-spacing: -0.025em;
    line-height: 1.2; margin: 0 !important;
}
[data-testid="stMarkdownContainer"] p.cabecalho-texto {
    color: #64748B; font-size: 1.02rem !important; margin: 0.45rem 0 1.2rem 0 !important; max-width: 780px;
}
.nota {
    border-left: 3px solid #BFD3FB; background: #F8FAFC; color: #475569;
    padding: 0.6rem 0.9rem; border-radius: 0 0.5rem 0.5rem 0; font-size: 0.9rem; margin: 0.2rem 0 1rem 0;
}
.secao {font-size: 1.15rem; font-weight: 600; color: #1E293B; margin: 1.6rem 0 0.6rem 0;}
[data-testid="stMarkdownContainer"] p.cartao-titulo {
    font-weight: 600; font-size: 1.02rem !important; color: #1E293B; margin-bottom: 0.2rem !important;
}
[data-testid="stMarkdownContainer"] p.cartao-titulo.destaque {font-size: 1.3rem !important; margin-top: 0.5rem !important;}
[data-testid="stMarkdownContainer"] p.cartao-texto {color: #64748B; font-size: 0.9rem !important; min-height: 2.8rem;}
[data-testid="stMarkdownContainer"] p.resultado-rotulo {
    color: #64748B; font-size: 0.9rem !important; font-weight: 500; margin: 0 !important;
}
[data-testid="stMarkdownContainer"] p.resultado-valor {
    font-size: 2.6rem !important; font-weight: 700; color: #2563EB; letter-spacing: -0.02em;
    line-height: 1.2; margin: 0.2rem 0 !important;
}
[data-testid="stMarkdownContainer"] p.resultado-faixa {color: #475569; font-size: 0.95rem !important;}
.selo {
    display: inline-block; background: #EFF4FF; color: #2563EB; border-radius: 999px;
    padding: 0.15rem 0.65rem; font-size: 0.8rem; font-weight: 600;
}
[data-testid="stSidebarNav"] a span {font-size: 0.95rem;}
.stTabs [data-baseweb="tab-list"] {gap: 0.4rem;}
.stTabs [data-baseweb="tab"] {padding: 0.4rem 0.9rem;}

/* esconde o iframe invisível que marca a página como português */
.element-container:has(iframe[height="0"]), [data-testid="stElementContainer"]:has(iframe[height="0"]) {display: none;}

/* ícones (fonte Material Symbols, já embutida no Streamlit) */
.icone {
    font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; font-size: 1.25rem;
    line-height: 1; letter-spacing: normal; text-transform: none; display: inline-block; white-space: nowrap;
    -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased;
}

/* faixa de destaque da página inicial */
.hero {
    background: linear-gradient(120deg, #1D4ED8 0%, #2563EB 45%, #4F46E5 100%);
    border-radius: 1.1rem; padding: 2.1rem 2.3rem; color: #FFFFFF; margin-bottom: 1.4rem;
    position: relative; overflow: hidden;
}
.hero::after {
    content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
    border-radius: 50%; background: rgba(255, 255, 255, 0.08);
}
.hero-rotulo {font-size: 0.78rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.85;}
.hero-titulo {font-size: 2.2rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.15; margin: 0.35rem 0 0.6rem 0;}
.hero-texto {font-size: 1.05rem; opacity: 0.92; max-width: 640px; line-height: 1.55;}
.hero-chips {margin-top: 1.1rem; display: flex; gap: 0.5rem; flex-wrap: wrap;}
.hero-chip {
    background: rgba(255, 255, 255, 0.16); border: 1px solid rgba(255, 255, 255, 0.25); border-radius: 999px;
    padding: 0.28rem 0.8rem; font-size: 0.82rem; font-weight: 500; display: inline-flex; align-items: center; gap: 0.35rem;
}
.hero-chip .icone {font-size: 1rem;}

/* cartões de indicadores */
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.9rem; margin-bottom: 0.6rem;}
.kpi {
    background: #FFFFFF; border: 1px solid #E5E9F0; border-radius: 0.9rem; padding: 1rem 1.1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04); display: flex; gap: 0.85rem; align-items: flex-start;
}
.kpi-icone {
    width: 2.5rem; height: 2.5rem; border-radius: 0.7rem; display: flex; align-items: center;
    justify-content: center; flex-shrink: 0;
}
.kpi-rotulo {color: #64748B; font-size: 0.82rem; font-weight: 500;}
.kpi-valor {color: #0F172A; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.25;}
.kpi-detalhe {color: #94A3B8; font-size: 0.78rem; margin-top: 0.1rem;}

/* passos numerados ("como funciona") */
.passos {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.9rem;}
.passo {background: #F8FAFC; border: 1px solid #EEF1F5; border-radius: 0.9rem; padding: 1.1rem;}
.passo-numero {
    width: 1.9rem; height: 1.9rem; border-radius: 50%; background: #2563EB; color: #FFFFFF; font-weight: 700;
    font-size: 0.9rem; display: flex; align-items: center; justify-content: center; margin-bottom: 0.7rem;
}
.passo-titulo {font-weight: 600; color: #1E293B; font-size: 1rem; margin-bottom: 0.25rem;}
.passo-texto {color: #64748B; font-size: 0.88rem; line-height: 1.5;}

/* guia de uso no topo das páginas */
.guia {
    display: flex; gap: 0.6rem; flex-wrap: wrap; align-items: center; background: #F5F8FF;
    border: 1px solid #E0E9FF; border-radius: 0.8rem; padding: 0.65rem 0.9rem; margin: -0.4rem 0 1.3rem 0;
}
.guia-titulo {color: #2563EB; font-weight: 600; font-size: 0.85rem; display: inline-flex; align-items: center; gap: 0.3rem; margin-right: 0.3rem;}
.guia-item {color: #334155; font-size: 0.86rem; display: inline-flex; align-items: center; gap: 0.4rem;}
.guia-num {
    width: 1.3rem; height: 1.3rem; border-radius: 50%; background: #FFFFFF; border: 1px solid #C7D7FE;
    color: #2563EB; font-size: 0.72rem; font-weight: 700; display: inline-flex; align-items: center; justify-content: center;
}
.guia-seta {color: #A5B4CF;}

/* cartão de navegação */
.nav-icone {
    width: 2.4rem; height: 2.4rem; border-radius: 0.7rem; background: #EFF4FF; color: #2563EB;
    display: flex; align-items: center; justify-content: center; margin-bottom: 0.7rem;
}
</style>
"""

# Cores de fundo/ícone dos cartões de indicadores
TONS = {
    "azul": ("#EFF4FF", "#2563EB"),
    "verde": ("#ECFDF5", "#059669"),
    "ambar": ("#FFF7E6", "#D97706"),
    "roxo": ("#F3F0FF", "#7C3AED"),
}


def icone(nome: str, cor: str = "inherit", tamanho: str = "1.25rem") -> str:
    """HTML de um ícone Material Symbols (ex.: 'home', 'payments')."""
    return (f'<span class="icone notranslate" translate="no" aria-hidden="true" '
            f'style="color:{cor};font-size:{tamanho}">{nome}</span>')


def hero(rotulo: str, titulo: str, texto: str, chips: list = ()):
    """Faixa de destaque com gradiente azul (usada na página inicial)."""
    html_chips = "".join(f'<span class="hero-chip">{icone(i)}{t}</span>' for i, t in chips)
    st.markdown(sem_cifrao(
        f'<div class="hero"><div class="hero-rotulo">{rotulo}</div><div class="hero-titulo">{titulo}</div>'
        f'<div class="hero-texto">{texto}</div><div class="hero-chips">{html_chips}</div></div>'
    ), unsafe_allow_html=True)


def kpis(itens: list):
    """Linha de cartões de indicadores. Cada item: (ícone, rótulo, valor, detalhe, tom)."""
    cartoes = []
    for nome_icone, rotulo, valor, detalhe, tom in itens:
        fundo, cor = TONS[tom]
        cartoes.append(
            f'<div class="kpi"><div class="kpi-icone" style="background:{fundo}">{icone(nome_icone, cor)}</div>'
            f'<div><div class="kpi-rotulo">{rotulo}</div><div class="kpi-valor">{valor}</div>'
            f'<div class="kpi-detalhe">{detalhe}</div></div></div>'
        )
    st.markdown(sem_cifrao(f'<div class="kpis">{"".join(cartoes)}</div>'), unsafe_allow_html=True)


def passos(itens: list):
    """Passos numerados lado a lado. Cada item: (título, texto)."""
    html = "".join(
        f'<div class="passo"><div class="passo-numero">{i}</div><div class="passo-titulo">{t}</div>'
        f'<div class="passo-texto">{x}</div></div>'
        for i, (t, x) in enumerate(itens, start=1)
    )
    st.markdown(sem_cifrao(f'<div class="passos">{html}</div>'), unsafe_allow_html=True)


def guia(itens: list):
    """Faixa curta de 'como usar esta página' com passos numerados."""
    partes = [f'<span class="guia-titulo">{icone("lightbulb", tamanho="1.05rem")}Como usar</span>']
    for i, texto in enumerate(itens, start=1):
        if i > 1:
            partes.append(f'<span class="guia-seta">{icone("chevron_right", tamanho="1rem")}</span>')
        partes.append(f'<span class="guia-item"><span class="guia-num">{i}</span>{texto}</span>')
    st.markdown(sem_cifrao(f'<div class="guia">{"".join(partes)}</div>'), unsafe_allow_html=True)


MARCAR_PORTUGUES = """
<script>
  // O Streamlit declara a página como inglês (lang="en"), e o Chrome oferece/aplica tradução
  // automática, que quebra os ícones e altera os textos. Aqui declaramos português e pedimos
  // que o navegador não traduza.
  const raiz = window.parent.document.documentElement;
  raiz.setAttribute("lang", "pt-BR");
  raiz.setAttribute("translate", "no");
  raiz.classList.add("notranslate");
  const head = window.parent.document.head;
  if (!head.querySelector('meta[name="google"]')) {
    const meta = window.parent.document.createElement("meta");
    meta.name = "google"; meta.content = "notranslate";
    head.appendChild(meta);
  }
</script>
"""


def aplicar_estilo():
    """Injeta o CSS do app e marca a página como português, sem tradução automática."""
    st.markdown(CSS, unsafe_allow_html=True)
    components.html(MARCAR_PORTUGUES, height=0)


def cabecalho(rotulo: str, titulo: str, texto: str = ""):
    """Cabeçalho padrão das páginas: rótulo pequeno, título e descrição."""
    html = f'<div class="cabecalho-rotulo">{rotulo}</div><p class="cabecalho-titulo">{titulo}</p>'
    if texto:
        html += f'<p class="cabecalho-texto">{texto}</p>'
    st.markdown(html, unsafe_allow_html=True)


def secao(titulo: str):
    """Título de seção dentro de uma página."""
    st.markdown(f'<div class="secao">{titulo}</div>', unsafe_allow_html=True)


def sem_cifrao(texto: str) -> str:
    """Troca '$' pela entidade HTML, para o Markdown não ler 'R$ ... R$' como fórmula LaTeX."""
    return texto.replace("$", "&#36;")


def legenda(texto: str):
    """Frase de interpretação abaixo de um gráfico."""
    st.markdown(f'<div class="nota">{sem_cifrao(texto)}</div>', unsafe_allow_html=True)


def altura_tabela(n_linhas: int) -> int:
    """Altura de um st.dataframe que mostra todas as linhas sem rolagem."""
    return 38 + 35 * n_linhas


def grafico(fig, altura: int = 380):
    """Mostra uma figura Plotly com altura padrão e sem a barra de ferramentas."""
    fig.update_layout(height=altura)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------- formatação
def reais(valor: float, casas: int = 2) -> str:
    """Formata um número como R$ 1.234,56."""
    texto = f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {texto}"


def numero(valor: float, casas: int = 0) -> str:
    """Formata um número no padrão brasileiro (1.234,5)."""
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def nome_feature(coluna: str) -> str:
    """Nome em português de uma coluna (inclusive as do one-hot, como city_São Paulo)."""
    if coluna.startswith("city_"):
        return f"Cidade: {coluna[5:]}"
    return NOMES_FEATURES.get(coluna, coluna)


# ---------------------------------------------------------------- dados e modelo
def arquivos_faltando() -> list:
    """Lista os arquivos que o app precisa e ainda não existem."""
    exigidos = [config.DADOS_PROCESSADOS, config.MODELO_PATH, config.RESULTADOS_PATH,
                config.DIAGNOSTICO_PATH, config.PREDICOES_TESTE_PATH]
    return [str(p.relative_to(RAIZ)) for p in exigidos if not p.exists()]


def checar_arquivos():
    """Para a página com uma instrução clara se faltar algum arquivo gerado pelo treino."""
    faltando = arquivos_faltando()
    if faltando:
        st.error("Arquivos não encontrados: " + ", ".join(faltando))
        st.info("Gere-os com `python -m src.data` e depois `python -m src.train`.")
        st.stop()


@st.cache_data
def carregar_dados() -> pd.DataFrame:
    """CSV processado."""
    return pd.read_csv(config.DADOS_PROCESSADOS)


@st.cache_data
def carregar_resultados() -> dict:
    """Métricas de todos os modelos (models/resultados.json)."""
    return json.loads(config.RESULTADOS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def carregar_diagnostico() -> dict:
    """Testes e pontos dos gráficos de resíduos (models/diagnostico.json)."""
    return json.loads(config.DIAGNOSTICO_PATH.read_text(encoding="utf-8"))


@st.cache_data
def carregar_predicoes_teste() -> pd.DataFrame:
    """Valores reais e previstos no conjunto de teste."""
    return pd.read_csv(config.PREDICOES_TESTE_PATH)


@st.cache_resource
def carregar_modelo():
    """Pipeline completo salvo por src/train.py."""
    return joblib.load(config.MODELO_PATH)


def metricas_do_melhor(resultados: dict) -> dict:
    """Registro do melhor modelo dentro de resultados.json."""
    return next(m for m in resultados["modelos"] if m["modelo"] == resultados["melhor_modelo"])
