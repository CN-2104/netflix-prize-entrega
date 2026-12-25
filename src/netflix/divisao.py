"""Divisão treino / validação / teste.

Decisão (ver docs/decisoes.md):

- **teste** = probe oficial do Netflix Prize (avaliações recentes de cada usuário, já com nota).
  Permite comparar o RMSE com o do Cinematch (0,9474 no probe).
- **validação** = para cada usuário, as ``n_validacao`` avaliações mais recentes entre as que
  não são do probe (empates no mesmo dia desfeitos por sorteio com semente fixa). Só para
  usuários que ainda ficam com pelo menos ``min_treino`` avaliações no treino.
- **treino** = o resto.

Para a avaliação final, os modelos são retreinados em treino + validação e avaliados no teste.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import dados


@dataclass
class Divisao:
    treino: pd.DataFrame
    validacao: pd.DataFrame
    teste: pd.DataFrame
    n_usuarios: int
    n_itens: int

    @property
    def treino_final(self) -> pd.DataFrame:
        """Treino + validação: usado para treinar o modelo que vai para o teste."""
        return pd.concat([self.treino, self.validacao], ignore_index=True)

    def resumo(self) -> pd.DataFrame:
        linhas = []
        for nome, df in [("treino", self.treino), ("validação", self.validacao), ("teste (probe)", self.teste)]:
            linhas.append({"parte": nome, "avaliações": len(df), "usuários": df["u"].nunique(),
                           "filmes": df["i"].nunique(), "nota média": round(float(df["nota"].mean()), 3),
                           "dia mínimo": int(df["dia"].min()), "dia máximo": int(df["dia"].max())})
        return pd.DataFrame(linhas).set_index("parte")


def dividir(conjunto: str = "amostra", n_validacao: int = 3, min_treino: int = 1,
            semente: int = 42, salvar: bool = True) -> Divisao:
    """Divide um conjunto e (opcionalmente) salva em ``data/processed/<conjunto>/divisao/``."""
    av = dados.carregar(conjunto)
    probe = dados.carregar(conjunto, "probe", colunas=["u", "i"])
    n_usuarios, n_itens = dados.dimensoes(conjunto)

    chave = av["u"].to_numpy().astype(np.int64) * n_itens + av["i"].to_numpy()
    chave_probe = probe["u"].to_numpy().astype(np.int64) * n_itens + probe["i"].to_numpy()
    eh_teste = np.isin(chave, chave_probe)
    del chave, chave_probe

    teste = av[eh_teste].reset_index(drop=True)
    resto = av[~eh_teste].reset_index(drop=True)
    del av

    # ordena cada usuário por dia, com sorteio para desempatar avaliações do mesmo dia
    rng = np.random.default_rng(semente)
    u = resto["u"].to_numpy()
    ordem = np.lexsort((rng.random(len(resto)), resto["dia"].to_numpy(), u))
    u_ord = u[ordem]
    inicio = np.r_[0, np.flatnonzero(np.diff(u_ord)) + 1]       # primeira linha de cada usuário
    tamanho = np.diff(np.r_[inicio, len(u_ord)])
    posicao = np.arange(len(u_ord)) - np.repeat(inicio, tamanho)
    a_partir_do_fim = np.repeat(tamanho, tamanho) - 1 - posicao  # 0 = mais recente
    elegivel = np.repeat(tamanho >= n_validacao + min_treino, tamanho)

    eh_validacao = np.zeros(len(resto), dtype=bool)
    eh_validacao[ordem] = (a_partir_do_fim < n_validacao) & elegivel

    divisao = Divisao(
        treino=resto[~eh_validacao].reset_index(drop=True),
        validacao=resto[eh_validacao].reset_index(drop=True),
        teste=teste,
        n_usuarios=n_usuarios,
        n_itens=n_itens,
    )
    if salvar:
        destino = dados.pasta(conjunto) / "divisao"
        destino.mkdir(exist_ok=True)
        for nome in ("treino", "validacao", "teste"):
            getattr(divisao, nome).to_parquet(destino / f"{nome}.parquet", index=False)
    return divisao


def carregar_divisao(conjunto: str = "amostra") -> Divisao:
    """Carrega a divisão salva por ``dividir``."""
    pasta = dados.pasta(conjunto) / "divisao"
    if not (pasta / "treino.parquet").exists():
        raise FileNotFoundError(f"Divisão não encontrada em {pasta}. Rode o notebook 1 (dados_preparacao_e_divisao.ipynb) antes.")
    n_usuarios, n_itens = dados.dimensoes(conjunto)
    return Divisao(*(pd.read_parquet(pasta / f"{nome}.parquet") for nome in ("treino", "validacao", "teste")),
                   n_usuarios=n_usuarios, n_itens=n_itens)
