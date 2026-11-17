"""Métricas de nota (RMSE, MAE), de ranking (NDCG, Recall, Precision) e intervalos por bootstrap.

Protocolo de ranking (ver docs/decisoes.md):

- ranking sobre **todos** os filmes do conjunto, sem amostrar negativos;
- filmes que o usuário já avaliou no treino saem do ranking;
- um filme do teste é **relevante** se a nota for >= ``limiar`` (padrão 4);
- usuários sem nenhum filme relevante no teste ficam fora da média (e são contados);
- a média é por usuário (cada usuário pesa igual).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import gpu


# ---------------------------------------------------------------------------
# Notas
# ---------------------------------------------------------------------------

def rmse(nota: np.ndarray, prevista: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(nota, float) - prevista) ** 2)))


def mae(nota: np.ndarray, prevista: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(nota, float) - prevista)))


def avaliar_notas(modelo, avaliacoes: pd.DataFrame, limitar: bool = True) -> dict:
    """RMSE e MAE de ``modelo.prever(u, i)`` nas avaliações dadas. Limita as previsões a [1, 5]."""
    prevista = modelo.prever(avaliacoes["u"].to_numpy(), avaliacoes["i"].to_numpy())
    if limitar:
        prevista = np.clip(prevista, 1, 5)
    nota = avaliacoes["nota"].to_numpy()
    return {"RMSE": rmse(nota, prevista), "MAE": mae(nota, prevista)}


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def matriz_usuario_item(av: pd.DataFrame, n_usuarios: int, n_itens: int,
                        valores: str | None = None, dtype=np.float32) -> sp.csr_matrix:
    """Matriz esparsa usuário × filme. ``valores=None`` dá 1 em cada avaliação; ``'nota'`` usa a nota."""
    dados_ = np.ones(len(av), dtype=dtype) if valores is None else av[valores].to_numpy().astype(dtype)
    m = sp.csr_matrix((dados_, (av["u"].to_numpy(), av["i"].to_numpy())), shape=(n_usuarios, n_itens))
    m.sum_duplicates()
    return m


@dataclass
class ResultadoRanking:
    por_usuario: pd.DataFrame      # u, ndcg, recall, precision, n_relevantes
    recomendados: np.ndarray       # (usuários avaliados, k): índices dos filmes recomendados
    k: int
    usuarios_sem_relevante: int

    def medias(self) -> dict:
        m = self.por_usuario[["ndcg", "recall", "precision"]].mean()
        return {f"NDCG@{self.k}": m["ndcg"], f"Recall@{self.k}": m["recall"], f"Precision@{self.k}": m["precision"]}


def _top_k(pontos: np.ndarray, k: int) -> np.ndarray:
    """Índices dos k maiores valores de cada linha, em ordem decrescente."""
    parte = np.argpartition(-pontos, k - 1, axis=1)[:, :k]
    linhas = np.arange(pontos.shape[0])[:, None]
    ordem = np.argsort(-pontos[linhas, parte], axis=1, kind="stable")
    return parte[linhas, ordem]


_CACHE_VISTOS: dict = {}


def _vistos(treino: pd.DataFrame, n_usuarios: int, n_itens: int) -> sp.csr_matrix:
    """Matriz "já visto no treino", guardada para não ser refeita a cada avaliação (97 milhões de linhas)."""
    chave = (id(treino), len(treino), n_usuarios, n_itens)
    guardado = _CACHE_VISTOS.get(chave)
    if guardado is None or guardado[0] is not treino:
        _CACHE_VISTOS.clear()
        _CACHE_VISTOS[chave] = (treino, matriz_usuario_item(treino, n_usuarios, n_itens, dtype=np.bool_))
    return _CACHE_VISTOS[chave][1]


def avaliar_ranking(modelo, treino: pd.DataFrame, teste: pd.DataFrame, n_usuarios: int, n_itens: int,
                    k: int = 10, limiar: int = 4, lote: int = 1024) -> ResultadoRanking:
    """Avalia ``modelo.pontuar(usuarios) -> (len(usuarios), n_itens)`` com ranking completo."""
    if not 1 <= k <= n_itens:
        raise ValueError("k deve estar entre 1 e n_itens")
    if lote < 1:
        raise ValueError("lote deve ser positivo")
    vistos = _vistos(treino, n_usuarios, n_itens)
    relevantes = teste[teste["nota"] >= limiar]
    rel = matriz_usuario_item(relevantes, n_usuarios, n_itens, dtype=np.bool_)
    usuarios = np.unique(relevantes["u"].to_numpy())
    usuarios_teste = teste["u"].nunique()

    if not len(usuarios):
        vazio = pd.DataFrame({"u": pd.Series(dtype="int64"),
                              **{c: pd.Series(dtype="float64") for c in ("ndcg", "recall", "precision")},
                              "n_relevantes": pd.Series(dtype="int64")})
        return ResultadoRanking(vazio, np.empty((0, k), dtype=np.int64), k, usuarios_teste)
    if np.any(n_itens - vistos[usuarios].getnnz(axis=1) < k):
        raise ValueError("Há usuários com menos de k filmes não vistos; reduza k para esta avaliação")

    descontos = 1.0 / np.log2(np.arange(2, k + 2))
    idcg_acumulado = np.cumsum(descontos)
    ndcg, recall, precision, n_rel, recomendados = [], [], [], [], []

    usar_gpu = gpu.ativo()
    if usar_gpu:
        lote = max(lote, 4096)                              # na GPU, lotes maiores rendem mais
    for ini in range(0, len(usuarios), lote):
        lote_u = usuarios[ini:ini + lote]
        if usar_gpu:
            pontos = modelo.pontuar_gpu(lote_u).float().clone()   # cópia: o -inf não altera o modelo
            assert tuple(pontos.shape) == (len(lote_u), n_itens), f"pontuar_gpu devolveu {tuple(pontos.shape)}"
            gpu.mascarar_vistos(pontos, vistos[lote_u])
            top = gpu.top_k(pontos, k)
            del pontos
        else:
            pontos = np.array(modelo.pontuar(lote_u), dtype=np.float32, copy=True)   # cópia: o -inf não altera o modelo
            assert pontos.shape == (len(lote_u), n_itens), f"pontuar devolveu {pontos.shape}"
            v = vistos[lote_u]
            pontos[v.nonzero()] = -np.inf                   # tira o que já foi visto no treino
            top = _top_k(pontos, k)

        r = rel[lote_u].toarray()
        acerto = r[np.arange(len(lote_u))[:, None], top]
        n = r.sum(axis=1)
        dcg = (acerto * descontos).sum(axis=1)
        idcg = idcg_acumulado[np.minimum(n, k) - 1]
        ndcg.append(dcg / idcg)
        recall.append(acerto.sum(axis=1) / n)
        precision.append(acerto.sum(axis=1) / k)
        n_rel.append(n)
        recomendados.append(top)

    por_usuario = pd.DataFrame({"u": usuarios, "ndcg": np.concatenate(ndcg), "recall": np.concatenate(recall),
                                "precision": np.concatenate(precision), "n_relevantes": np.concatenate(n_rel)})
    return ResultadoRanking(por_usuario, np.vstack(recomendados), k, usuarios_teste - len(usuarios))


def cobertura(recomendados: np.ndarray, n_itens: int) -> float:
    """Fração do catálogo que aparece em pelo menos uma lista recomendada."""
    return len(np.unique(recomendados)) / n_itens


def popularidade_media(recomendados: np.ndarray, contagem_treino: np.ndarray) -> float:
    """Média de log(1 + nº de avaliações no treino) dos filmes recomendados."""
    return float(np.log1p(contagem_treino[recomendados]).mean())


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def ic_bootstrap(valores: np.ndarray, n_reamostras: int = 1000, nivel: float = 0.95, semente: int = 0) -> tuple:
    """Média e intervalo de confiança percentil, reamostrando usuários com reposição."""
    valores = np.asarray(valores, dtype=np.float64)
    rng = np.random.default_rng(semente)
    medias = np.empty(n_reamostras)
    for b in range(n_reamostras):
        medias[b] = valores[rng.integers(0, len(valores), len(valores))].mean()
    a = (1 - nivel) / 2
    return float(valores.mean()), float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def ic_diferenca_pareada(a: pd.DataFrame, b: pd.DataFrame, coluna: str = "ndcg", **kwargs) -> tuple:
    """IC da diferença média A − B, pareando pelos mesmos usuários."""
    juntos = a[["u", coluna]].merge(b[["u", coluna]], on="u", suffixes=("_a", "_b"))
    return ic_bootstrap(juntos[f"{coluna}_a"] - juntos[f"{coluna}_b"], **kwargs)
