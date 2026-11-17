"""EASE: modelo linear filme × filme com solução fechada (Steck, 2019).

Guia: docs/guias/06_ease.md
"""
from __future__ import annotations

import numpy as np
import scipy.linalg

from .. import gpu
from .base import Modelo, gram_do_treino


class EASE(Modelo):
    """Aprende pesos B (filme × filme) tais que X ≈ X B, com diagonal de B igual a zero.

    min ‖X − X B‖² + λ ‖B‖²  sujeito a diag(B) = 0

    Solução fechada: P = (XᵀX + λI)⁻¹ e B_ij = −P_ij / P_jj (B_jj = 0).
    Pontos do usuário u: x_u B. No pico, a solução por Cholesky mantém G, o fator e a inversa
    (três matrizes 17.770² em float32, ≈ 3,8 GB, além de dados e intermediários).
    Com GPU, a inversão (Cholesky) roda nela.
    """

    nome = "EASE"
    faz_ranking = True

    def __init__(self, reg: float = 500.0):
        self.reg = reg

    def ajustar(self, treino, n_usuarios, n_itens):
        self._X, G = gram_do_treino(treino, n_usuarios, n_itens)
        self._B = self._B_gpu = None
        if gpu.ativo():
            A = G.clone()
            A.diagonal().add_(self.reg)
            L = gpu.torch.linalg.cholesky(A)
            del A
            P = gpu.torch.cholesky_inverse(L)
            del L
            P.div_(-P.diagonal()[None, :])
            P.fill_diagonal_(0)
            self._B_gpu = P
            return self
        # cópia em ordem Fortran: cho_factor/cho_solve reaproveitam a memória e evitam bug de
        # corrupção de heap do scipy.linalg.inv(..., overwrite_a=True, assume_a="pos") no SciPy 1.18 + Accelerate
        G = np.array(G, dtype=np.float32, order="F", copy=True)
        G[np.diag_indices_from(G)] += self.reg
        c, low = scipy.linalg.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        P = np.eye(n_itens, dtype=np.float32, order="F")
        P = scipy.linalg.cho_solve((c, low), P, overwrite_b=True, check_finite=False)
        del G, c
        P /= -np.diag(P)[None, :]
        np.fill_diagonal(P, 0)
        self._B = P
        return self

    def pontuar(self, usuarios):
        if self._B is None:                      # ajustado na GPU: traz B para a CPU uma vez
            self._B = self._B_gpu.cpu().numpy()
        return np.asarray(self._X[usuarios] @ self._B)

    def pontuar_gpu(self, usuarios):
        if self._B_gpu is None:
            return super().pontuar_gpu(usuarios)
        return gpu.esparsa(self._X[usuarios]) @ self._B_gpu
