"""item-KNN: filmes parecidos são os que as mesmas pessoas avaliam.

Guia: docs/guias/04_item_knn.md
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import gpu
from .base import Modelo, gram_do_treino
from .baselines import Vieses


class ItemKNN(Modelo):
    """Vizinhança entre filmes com similaridade do cosseno sobre a matriz binária.

    sim(i, j) = n_ij / sqrt(n_i · n_j) · n_ij / (n_ij + encolhimento)

    onde n_ij = nº de usuários que avaliaram i e j. Cada filme guarda só os ``k`` vizinhos mais
    parecidos.

    - ranking: pontos(u, i) = Σ_{j avaliado por u} sim(i, j)
    - nota:    r̂_ui = b_ui + Σ_j sim(i, j)·(r_uj − b_uj) / Σ_j sim(i, j), com j entre os vizinhos
               de i avaliados por u, e b = modelo de vieses
    """

    nome = "item-KNN"
    faz_nota = True
    faz_ranking = True

    def __init__(self, k: int = 100, encolhimento: float = 10.0, lote: int = 1024):
        self.k = k
        self.encolhimento = encolhimento
        self.lote = lote

    def ajustar(self, treino, n_usuarios, n_itens):
        self._X, G = gram_do_treino(treino, n_usuarios, n_itens)
        self._W_gpu = None
        if gpu.ativo():
            self._ajustar_gpu(G, n_itens)
        else:
            self._ajustar_cpu(G, n_itens)

        # para prever notas: vieses e resíduos de cada avaliação
        self._vieses = Vieses().ajustar(treino, n_usuarios, n_itens)
        res = self._vieses.residuos(treino).astype(np.float32)
        self._R = sp.csr_matrix((res, (treino["u"].to_numpy(), treino["i"].to_numpy())),
                                shape=(n_usuarios, n_itens))
        return self

    def _ajustar_gpu(self, G, n_itens):
        """Mesma conta da versão CPU, com a matriz filme × filme no dispositivo."""
        torch = gpu.torch
        S = G.clone()                                  # contagens n_ij
        n = S.diagonal().sqrt().clamp_min(1)
        for ini in range(0, n_itens, self.lote):
            bloco = S[ini:ini + self.lote]
            if self.encolhimento > 0:
                bloco.mul_(bloco / (bloco + self.encolhimento))
            bloco.div_(n[ini:ini + self.lote, None]).div_(n[None, :])
        S.fill_diagonal_(0)
        k = min(self.k, n_itens - 1)
        valores, viz = torch.topk(S, k, dim=1)
        del S
        valores = valores.clamp_min(0)                 # similaridade 0 = não é vizinho
        self._W_gpu = torch.zeros((n_itens, n_itens), dtype=torch.float32, device=valores.device)
        self._W_gpu.scatter_(1, viz, valores)
        v, c = valores.cpu().numpy().ravel(), viz.cpu().numpy().ravel()
        r = np.repeat(np.arange(n_itens), k)
        manter = v > 0
        self._W = sp.csr_matrix((v[manter], (r[manter], c[manter])), shape=(n_itens, n_itens), dtype=np.float32)

    def _ajustar_cpu(self, G, n_itens):
        S = G.copy()                                   # S começa como contagens n_ij
        n = np.sqrt(np.diag(S)).astype(np.float32)
        n[n == 0] = 1
        for ini in range(0, n_itens, self.lote):       # em blocos de linhas, para não duplicar a matriz
            bloco = S[ini:ini + self.lote]
            fator = bloco / (bloco + self.encolhimento) if self.encolhimento > 0 else 1.0
            bloco *= fator
            bloco /= n[ini:ini + self.lote, None]
            bloco /= n[None, :]
        np.fill_diagonal(S, 0)

        k = min(self.k, n_itens - 1)
        linhas, colunas, valores = [], [], []
        for ini in range(0, n_itens, self.lote):
            bloco = S[ini:ini + self.lote]
            viz = np.argpartition(-bloco, k - 1, axis=1)[:, :k]
            linhas.append(np.repeat(np.arange(ini, ini + len(bloco)), k))
            colunas.append(viz.ravel())
            valores.append(np.take_along_axis(bloco, viz, axis=1).ravel())
        del S
        valores = np.concatenate(valores)
        manter = valores > 0
        self._W = sp.csr_matrix((valores[manter], (np.concatenate(linhas)[manter], np.concatenate(colunas)[manter])),
                                shape=(n_itens, n_itens), dtype=np.float32)

    def vizinhos(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(filmes vizinhos de i, similaridades), em ordem decrescente."""
        linha = self._W[i]
        ordem = np.argsort(-linha.data)
        return linha.indices[ordem], linha.data[ordem]

    def pontuar(self, usuarios):
        return (self._X[usuarios] @ self._W.T).toarray()

    def pontuar_gpu(self, usuarios):
        if self._W_gpu is None:
            return super().pontuar_gpu(usuarios)
        return gpu.esparsa(self._X[usuarios]) @ self._W_gpu.T

    def prever(self, u, i, lote: int = 100_000):
        base = self._vieses.prever(u, i)
        saida = np.empty(len(u))
        for ini in range(0, len(u), lote):
            uu, ii = u[ini:ini + lote], i[ini:ini + lote]
            W = self._W[ii]                                 # vizinhos de cada filme-alvo
            num = np.asarray(W.multiply(self._R[uu]).sum(axis=1)).ravel()
            den = np.asarray(W.multiply(self._X[uu]).sum(axis=1)).ravel()
            ajuste = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            saida[ini:ini + lote] = base[ini:ini + lote] + ajuste
        return saida
