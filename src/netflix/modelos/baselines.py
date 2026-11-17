"""Modelos de referência: média global, média por filme, vieses (Koren) e popularidade.

Guia: docs/guias/03_referencias_e_vieses.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Modelo


class MediaGlobal(Modelo):
    """Prevê a mesma nota (a média do treino) para tudo. Não ordena filmes."""

    nome = "Média global"
    faz_nota = True

    def ajustar(self, treino, n_usuarios, n_itens):
        self.media = float(treino["nota"].mean())
        return self

    def prever(self, u, i):
        return np.full(len(u), self.media)


class MediaFilme(Modelo):
    """Prevê a média do filme, puxada para a média global quando o filme tem poucas notas.

    média_i = (soma das notas de i + encolhimento · μ) / (nº de notas de i + encolhimento)
    """

    nome = "Média do filme"
    faz_nota = True
    faz_ranking = True

    def __init__(self, encolhimento: float = 10.0):
        self.encolhimento = encolhimento

    def ajustar(self, treino, n_usuarios, n_itens):
        i = treino["i"].to_numpy()
        nota = treino["nota"].to_numpy().astype(np.float64)
        self._mu = nota.mean()
        soma = np.bincount(i, weights=nota, minlength=n_itens)
        n = np.bincount(i, minlength=n_itens)
        den = n + self.encolhimento
        # filme sem nenhuma nota no treino (e sem encolhimento): usa a média global
        self._media_filme = np.where(den > 0, (soma + self.encolhimento * self._mu) / np.maximum(den, 1e-12), self._mu)
        return self

    def prever(self, u, i):
        return self._media_filme[i]

    def pontuar(self, usuarios):
        return np.broadcast_to(self._media_filme.astype(np.float32), (len(usuarios), len(self._media_filme))).copy()


class Vieses(Modelo):
    """Nota = μ + b_u + b_i: média global + viés do usuário + viés do filme (Koren, 2009).

    Os vieses são estimados alternadamente, cada um como média regularizada dos resíduos:
        b_i = Σ_u (r_ui − μ − b_u) / (λ_i + n_i)
        b_u = Σ_i (r_ui − μ − b_i) / (λ_u + n_u)
    """

    nome = "Vieses (μ + b_u + b_i)"
    faz_nota = True
    faz_ranking = True

    def __init__(self, reg_filme: float = 25.0, reg_usuario: float = 10.0, iteracoes: int = 3):
        self.reg_filme = reg_filme
        self.reg_usuario = reg_usuario
        self.iteracoes = iteracoes

    def ajustar(self, treino, n_usuarios, n_itens):
        u = treino["u"].to_numpy()
        i = treino["i"].to_numpy()
        nota = treino["nota"].to_numpy().astype(np.float64)
        self.mu = nota.mean()
        n_i = np.bincount(i, minlength=n_itens)
        n_u = np.bincount(u, minlength=n_usuarios)
        self.b_u = np.zeros(n_usuarios)
        self.b_i = np.zeros(n_itens)
        for _ in range(self.iteracoes):
            # np.maximum evita 0/0 se a regularização for 0 e não houver notas (o viés fica 0)
            self.b_i = np.bincount(i, weights=nota - self.mu - self.b_u[u], minlength=n_itens) / np.maximum(self.reg_filme + n_i, 1e-12)
            self.b_u = np.bincount(u, weights=nota - self.mu - self.b_i[i], minlength=n_usuarios) / np.maximum(self.reg_usuario + n_u, 1e-12)
        return self

    def prever(self, u, i):
        return self.mu + self.b_u[u] + self.b_i[i]

    def residuos(self, av: pd.DataFrame) -> np.ndarray:
        """r_ui − (μ + b_u + b_i) para as avaliações dadas."""
        return av["nota"].to_numpy() - self.prever(av["u"].to_numpy(), av["i"].to_numpy())

    def pontuar(self, usuarios):
        # μ + b_u é constante para o usuário: o ranking depende só de b_i
        return np.broadcast_to(self.b_i.astype(np.float32), (len(usuarios), len(self.b_i))).copy()


class Popularidade(Modelo):
    """Recomenda os filmes com mais avaliações no treino (a mesma lista para todo mundo).

    ``nota_minima`` conta só avaliações com nota >= esse valor (ex.: 4 = "mais bem avaliados").
    """

    nome = "Popularidade"
    faz_ranking = True

    def __init__(self, nota_minima: int = 1):
        self.nota_minima = nota_minima

    def ajustar(self, treino, n_usuarios, n_itens):
        t = treino[treino["nota"] >= self.nota_minima]
        self.contagem = np.bincount(t["i"].to_numpy(), minlength=n_itens)
        return self

    def pontuar(self, usuarios):
        return np.broadcast_to(self.contagem.astype(np.float32), (len(usuarios), len(self.contagem))).copy()
