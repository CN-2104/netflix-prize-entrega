"""Fatoração de matrizes: PureSVD, ALS explícito (notas) e iALS (implícito).

Guia: docs/guias/05_fatoracao.md
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from .. import gpu
from ..progresso import log
from ..metricas import matriz_usuario_item
from .base import Modelo, matriz_binaria
from .baselines import Vieses


def _produto_pares(P: np.ndarray, Q: np.ndarray, u: np.ndarray, i: np.ndarray, lote: int = 200_000) -> np.ndarray:
    """p_u · q_i para muitos pares, em lotes (evita criar matrizes enormes de uma vez)."""
    saida = np.empty(len(u))
    for ini in range(0, len(u), lote):
        saida[ini:ini + lote] = np.einsum("ij,ij->i", P[u[ini:ini + lote]], Q[i[ini:ini + lote]])
    return saida


class PureSVD(Modelo):
    """SVD truncada da matriz de notas, com zero onde não há nota (Cremonesi et al., 2010).

    R ≈ U Σ Vᵀ com ``fatores`` dimensões. Pontos do usuário u: r_u V Vᵀ (projeta o histórico
    no espaço latente e volta). Bom para ranking; não serve para prever notas.
    """

    nome = "PureSVD"
    faz_ranking = True

    def __init__(self, fatores: int = 50, semente: int = 42):
        self.fatores = fatores
        self.semente = semente

    def ajustar(self, treino, n_usuarios, n_itens):
        self._R = matriz_usuario_item(treino, n_usuarios, n_itens, valores="nota")
        self._V_gpu = None
        if gpu.ativo():
            self._V_gpu, S = gpu.svd_aleatorizada(self._R, self.fatores, n_iter=5, semente=self.semente)
            self._V, self.valores_singulares = self._V_gpu.cpu().numpy(), S.cpu().numpy()
            return self
        _, self.valores_singulares, VT = randomized_svd(self._R, self.fatores, n_iter=5, random_state=self.semente)
        self._V = VT.T.astype(np.float32)
        return self

    def pontuar(self, usuarios):
        return (self._R[usuarios] @ self._V) @ self._V.T

    def pontuar_gpu(self, usuarios):
        if self._V_gpu is None:
            return super().pontuar_gpu(usuarios)
        return (gpu.esparsa(self._R[usuarios]) @ self._V_gpu) @ self._V_gpu.T


class ALSExplicito(Modelo):
    """Fatoração das notas por mínimos quadrados alternados (ALS), sobre os resíduos dos vieses.

    r_ui ≈ μ + b_u + b_i + p_u · q_i

    Minimiza Σ (r_ui − μ − b_u − b_i − p_u·q_i)² + λ (n_u ‖p_u‖² + n_i ‖q_i‖²)
    (regularização ponderada pelo nº de notas, como em Zhou et al., 2008).
    Fixando Q, cada p_u tem solução fechada: (Q_uᵀ Q_u + λ n_u I) p_u = Q_uᵀ e_u. E vice-versa.
    """

    nome = "ALS explícito (vieses + fatores)"
    faz_nota = True
    faz_ranking = True

    def __init__(self, fatores: int = 50, reg: float = 0.05, iteracoes: int = 10, semente: int = 42,
                 verbose: bool = False):
        self.fatores = fatores
        self.reg = reg
        self.iteracoes = iteracoes
        self.semente = semente
        self.verbose = verbose

    @staticmethod
    def _resolver(M: sp.csr_matrix, Fixos: np.ndarray, reg: float, saida: np.ndarray) -> None:
        """Para cada linha de M (resíduos), resolve o sistema k×k contra os fatores fixos."""
        k = Fixos.shape[1]
        identidade = np.eye(k)
        indptr, indices, dados_ = M.indptr, M.indices, M.data
        for linha in range(M.shape[0]):
            ini, fim = indptr[linha], indptr[linha + 1]
            if ini == fim:
                saida[linha] = 0
                continue
            F = Fixos[indices[ini:fim]]
            A = F.T @ F + reg * (fim - ini) * identidade
            saida[linha] = np.linalg.solve(A, F.T @ dados_[ini:fim])

    def ajustar(self, treino, n_usuarios, n_itens):
        self._vieses = Vieses().ajustar(treino, n_usuarios, n_itens)
        res = self._vieses.residuos(treino)
        R = sp.csr_matrix((res, (treino["u"].to_numpy(), treino["i"].to_numpy())),
                          shape=(n_usuarios, n_itens), dtype=np.float64)
        del res                                   # R já guarda os resíduos (economiza ~0,8 GB no completo)
        Rt = R.T.tocsr()
        linhas = np.repeat(np.arange(n_usuarios), np.diff(R.indptr)) if self.verbose else None
        rng = np.random.default_rng(self.semente)
        self.P = rng.normal(0, 0.01, (n_usuarios, self.fatores))
        self.Q = rng.normal(0, 0.01, (n_itens, self.fatores))
        self.historico = []
        self._P_gpu = self._Q_gpu = None
        if gpu.ativo():
            return self._ajustar_gpu(R, Rt, linhas)
        for it in range(self.iteracoes):
            t0 = time.time()
            self._resolver(R, self.Q, self.reg, self.P)
            self._resolver(Rt, self.P, self.reg, self.Q)
            if self.verbose:
                pred = _produto_pares(self.P, self.Q, linhas, R.indices)
                erro = float(np.sqrt(np.mean((R.data - pred) ** 2)))
                self.historico.append(erro)
                log(f"  iteração {it + 1}/{self.iteracoes}: RMSE no treino {erro:.4f} ({time.time() - t0:.1f} s)")
            else:
                log(f"  iteração {it + 1}/{self.iteracoes} ({time.time() - t0:.1f} s)")
        return self

    def _ajustar_gpu(self, R, Rt, linhas):
        """Mesmo ALS, resolvendo os sistemas de todos os usuários (e filmes) em lote na GPU."""
        torch = gpu.torch
        d = gpu.dispositivo()
        Rg, Rtg = gpu.EsparsaNoDispositivo.de(R), gpu.EsparsaNoDispositivo.de(Rt)
        P = torch.from_numpy(self.P.astype(np.float32)).to(d)
        Q = torch.from_numpy(self.Q.astype(np.float32)).to(d)
        for it in range(self.iteracoes):
            t0 = time.time()
            P = gpu.resolver_linhas(Rg, Q, reg_por_contagem=self.reg)
            Q = gpu.resolver_linhas(Rtg, P, reg_por_contagem=self.reg)
            if self.verbose:
                pred = gpu.produto_pares(P, Q, linhas, R.indices)
                erro = float(np.sqrt(np.mean((R.data - pred) ** 2)))
                self.historico.append(erro)
                log(f"  iteração {it + 1}/{self.iteracoes}: RMSE no treino {erro:.4f} ({time.time() - t0:.1f} s)")
            else:
                log(f"  iteração {it + 1}/{self.iteracoes} ({time.time() - t0:.1f} s)")
        self._P_gpu, self._Q_gpu = P, Q
        self.P, self.Q = P.cpu().numpy(), Q.cpu().numpy()
        self._b_i_gpu = torch.from_numpy(self._vieses.b_i.astype(np.float32)).to(d)
        return self

    def prever(self, u, i):
        return self._vieses.prever(u, i) + _produto_pares(self.P, self.Q, u, i)

    def pontuar(self, usuarios):
        # μ + b_u é constante para o usuário; o ranking usa b_i + p_u · q_i
        return (self._vieses.b_i[None, :] + self.P[usuarios] @ self.Q.T).astype(np.float32)

    def pontuar_gpu(self, usuarios):
        if self._P_gpu is None:
            return super().pontuar_gpu(usuarios)
        u = gpu.torch.from_numpy(np.asarray(usuarios, dtype=np.int64)).to(self._P_gpu.device)
        return self._b_i_gpu[None, :] + self._P_gpu[u] @ self._Q_gpu.T


class IALS(Modelo):
    """ALS para feedback implícito (Hu, Koren e Volinsky, 2008).

    Usa só "avaliou ou não" (a nota não entra). Cada avaliação vira preferência 1 com confiança
    1 + alpha; o que não foi avaliado vira preferência 0 com confiança 1.

    CPU: biblioteca ``implicit`` (gradiente conjugado). GPU: implementação própria com solução
    exata de cada sistema: (YᵀY + λI + α Σ_{i∈I(u)} y_i y_iᵀ) x_u = (1 + α) Σ_{i∈I(u)} y_i.
    As duas resolvem o mesmo problema; os números podem diferir um pouco.
    """

    nome = "iALS (implícito)"
    faz_ranking = True

    def __init__(self, fatores: int = 64, reg: float = 0.05, alpha: float = 10.0, iteracoes: int = 15,
                 semente: int = 42):
        self.fatores = fatores
        self.reg = reg
        self.alpha = alpha
        self.iteracoes = iteracoes
        self.semente = semente

    def ajustar(self, treino, n_usuarios, n_itens):
        self._X_gpu = self._Y_gpu = None
        self.fatores_usuario = self.fatores_filme = None
        if gpu.ativo():
            return self._ajustar_gpu(treino, n_usuarios, n_itens)
        from implicit.cpu.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        X = matriz_binaria(treino, n_usuarios, n_itens)
        with threadpool_limits(1, "blas"):  # a implicit paraleliza sozinha; BLAS multithread atrapalha
            # implicit multiplica as entradas por alpha; a confiança observada é 1 + alpha.
            self._modelo = AlternatingLeastSquares(factors=self.fatores, regularization=self.reg, alpha=1 + self.alpha,
                                                   iterations=self.iteracoes, random_state=self.semente)
            self._modelo.fit(X, show_progress=False)
        self.fatores_usuario = self._modelo.user_factors
        self.fatores_filme = self._modelo.item_factors
        return self

    def _ajustar_gpu(self, treino, n_usuarios, n_itens):
        torch = gpu.torch
        d = gpu.dispositivo()
        C = matriz_binaria(treino, n_usuarios, n_itens) * (1 + self.alpha)     # confiança das avaliações
        Cg, Ctg = gpu.EsparsaNoDispositivo.de(C), gpu.EsparsaNoDispositivo.de(C.T.tocsr())
        del C
        g = torch.Generator(device="cpu").manual_seed(self.semente)
        X = (torch.randn((n_usuarios, self.fatores), generator=g) * 0.01).to(d)
        Y = (torch.randn((n_itens, self.fatores), generator=g) * 0.01).to(d)
        eye = torch.eye(self.fatores, device=d)
        for it in range(self.iteracoes):
            t0 = time.time()
            X = gpu.resolver_linhas(Cg, Y, base=Y.T @ Y + self.reg * eye, peso=self.alpha)
            Y = gpu.resolver_linhas(Ctg, X, base=X.T @ X + self.reg * eye, peso=self.alpha)
            log(f"  iteração {it + 1}/{self.iteracoes} ({time.time() - t0:.1f} s)")
        self._X_gpu, self._Y_gpu = X, Y
        self.fatores_usuario, self.fatores_filme = X.cpu().numpy(), Y.cpu().numpy()
        return self

    def pontuar(self, usuarios):
        if getattr(self, "fatores_usuario", None) is not None:
            return self.fatores_usuario[usuarios] @ self.fatores_filme.T
        return self._modelo.user_factors[usuarios] @ self._modelo.item_factors.T

    def pontuar_gpu(self, usuarios):
        if self._X_gpu is None:
            return super().pontuar_gpu(usuarios)
        u = gpu.torch.from_numpy(np.asarray(usuarios, dtype=np.int64)).to(self._X_gpu.device)
        return self._X_gpu[u] @ self._Y_gpu.T
