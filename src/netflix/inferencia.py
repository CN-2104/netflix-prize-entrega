"""Funções de inferência e inspeção qualitativa para modelos já treinados.

Usado pelo notebook 07_inferencia_e_teste.ipynb sem depender de retreinamento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .modelos.base import Modelo
from .modelos.baselines import MediaFilme, Popularidade, Vieses
from .modelos.ease import EASE
from .modelos.fatoracao import PureSVD
from .modelos.knn import ItemKNN


def buscar_filmes(filmes: pd.DataFrame, consulta: str, limite: int = 10) -> pd.DataFrame:
    """Procura filmes cujo título contém ``consulta`` (sem diferenciar maiúsculas)."""
    m = filmes[filmes["titulo"].str.contains(consulta, case=False, na=False, regex=False)]
    return m[["filme", "ano", "titulo"]].head(limite)


def historico_usuario(u: int, treino: pd.DataFrame, filmes: pd.DataFrame,
                      limite: int = 20) -> pd.DataFrame:
    """Últimas avaliações de ``u`` no conjunto de treino, com título e ano."""
    h = treino[treino["u"] == u].sort_values("dia", ascending=False).head(limite)
    return h.merge(filmes[["ano", "titulo"]], left_on="i", right_index=True)[
        ["i", "titulo", "ano", "nota", "dia"]
    ].reset_index(drop=True)


def recomendar_usuario(modelo: Modelo, u: int, vistos: sp.csr_matrix, filmes: pd.DataFrame,
                       k: int = 10, alvo: pd.DataFrame | None = None) -> pd.DataFrame:
    """Top-``k`` recomendações de ``modelo`` para o usuário ``u`` (excluindo vistos no treino)."""
    if not modelo.faz_ranking:
        raise ValueError(f"{modelo.nome} não gera ranking")
    if k < 1:
        raise ValueError("k deve ser positivo")
    pontos = np.asarray(modelo.pontuar(np.array([u], dtype=np.int64))[0], dtype=np.float64).copy()
    vistos_u = np.unique(vistos[u].nonzero()[1])
    pontos[vistos_u] = -np.inf
    k = min(k, len(pontos) - len(vistos_u))
    parte = np.argpartition(-pontos, k - 1)[:k] if k else np.empty(0, dtype=np.int64)
    top = parte[np.argsort(-pontos[parte], kind="stable")]

    df = pd.DataFrame({
        "rank": np.arange(1, len(top) + 1),
        "i": top,
        "titulo": filmes.loc[top, "titulo"].to_numpy(),
        "ano": filmes.loc[top, "ano"].to_numpy(),
        "pontos": pontos[top],
    })
    if alvo is not None:
        alvo_u = alvo[alvo["u"] == u].set_index("i")["nota"]
        df["no_alvo"] = df["i"].isin(alvo_u.index)
        df["nota_real"] = df["i"].map(alvo_u)
    return df


def prever_usuario(modelo: Modelo, u: int, pares: pd.DataFrame,
                   filmes: pd.DataFrame) -> pd.DataFrame:
    """Compara notas previstas por ``modelo`` com as notas reais de ``u`` em ``pares``."""
    if not modelo.faz_nota:
        raise ValueError(f"{modelo.nome} não prevê notas")
    sub = pares[pares["u"] == u].copy()
    if sub.empty:
        return pd.DataFrame(columns=["i", "titulo", "ano", "nota", "prevista", "erro"])
    prev = np.clip(modelo.prever(sub["u"].to_numpy(), sub["i"].to_numpy()), 1.0, 5.0)
    sub["prevista"] = prev
    sub["erro"] = prev - sub["nota"]
    return sub.merge(filmes[["ano", "titulo"]], left_on="i", right_index=True)[
        ["i", "titulo", "ano", "nota", "prevista", "erro"]
    ].reset_index(drop=True)


def recomendar_por_historico(modelo: Modelo, itens: list[int] | np.ndarray,
                             filmes: pd.DataFrame, notas: list[float] | np.ndarray | None = None,
                             k: int = 10) -> pd.DataFrame:
    """Inferência para um perfil novo dado por uma lista de filmes ``itens`` (sem retreinar).

    Suportado pelos modelos que pontuam direto sobre o histórico de itens:
    ``EASE``, ``PureSVD``, ``ItemKNN``, ``MediaFilme``, ``Vieses`` e ``Popularidade``.
    """
    itens_arr = np.asarray(itens, dtype=np.int64)
    n_itens = len(filmes)
    if k < 1:
        raise ValueError("k deve ser positivo")
    if itens_arr.ndim != 1 or not len(itens_arr):
        raise ValueError("Informe ao menos um filme no histórico")
    if np.any((itens_arr < 0) | (itens_arr >= n_itens)):
        raise ValueError("O histórico contém índices de filmes fora do catálogo")
    if isinstance(modelo, EASE):
        B = modelo._B if modelo._B is not None else modelo._B_gpu.cpu().numpy()
        pontos = np.asarray(B[itens_arr].sum(axis=0), dtype=np.float64).copy()
    elif isinstance(modelo, ItemKNN):
        x = sp.csr_matrix((np.ones(len(itens_arr), dtype=np.float32),
                           (np.zeros(len(itens_arr), dtype=np.int64), itens_arr)),
                          shape=(1, n_itens))
        pontos = np.asarray((x @ modelo._W.T).toarray()[0], dtype=np.float64).copy()
    elif isinstance(modelo, PureSVD):
        vals = np.ones(len(itens_arr), dtype=np.float32) if notas is None else np.asarray(notas, dtype=np.float32)
        latente = vals @ modelo._V[itens_arr]
        pontos = np.asarray(modelo._V @ latente, dtype=np.float64).copy()
    elif isinstance(modelo, (Popularidade, MediaFilme, Vieses)):
        pontos = np.asarray(modelo.pontuar(np.array([0], dtype=np.int64))[0], dtype=np.float64).copy()
    else:
        raise NotImplementedError(
            f"{type(modelo).__name__} aprende vetores por usuário fixo; use recomendar_usuario(modelo, u, ...) "
            "ou teste com EASE, PureSVD ou ItemKNN."
        )

    pontos[itens_arr] = -np.inf
    k = min(k, n_itens - len(np.unique(itens_arr)))
    parte = np.argpartition(-pontos, k - 1)[:k] if k else np.empty(0, dtype=np.int64)
    top = parte[np.argsort(-pontos[parte], kind="stable")]
    return pd.DataFrame({
        "rank": np.arange(1, len(top) + 1),
        "i": top,
        "titulo": filmes.loc[top, "titulo"].to_numpy(),
        "ano": filmes.loc[top, "ano"].to_numpy(),
        "pontos": pontos[top],
    })
