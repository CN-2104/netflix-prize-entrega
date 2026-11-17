"""Interface comum e funções auxiliares dos modelos."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..metricas import matriz_usuario_item


class Modelo:
    """Base dos modelos. Subclasses implementam ``ajustar`` e ``prever`` e/ou ``pontuar``."""

    nome = "modelo"
    faz_nota = False     # tem prever(u, i)?
    faz_ranking = False  # tem pontuar(usuarios)?

    def ajustar(self, treino: pd.DataFrame, n_usuarios: int, n_itens: int) -> "Modelo":
        raise NotImplementedError

    def prever(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{self.nome} não prevê notas")

    def pontuar(self, usuarios: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{self.nome} não faz ranking")

    _fora_do_nome = {"lote", "verbose"}  # argumentos que não mudam o resultado

    def parametros(self) -> dict:
        """Hiperparâmetros (os argumentos do construtor), sem valores aprendidos no ajuste."""
        nomes = inspect.signature(type(self).__init__).parameters
        return {k: getattr(self, k) for k in nomes if k != "self" and k not in self._fora_do_nome and hasattr(self, k)}

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.parametros().items())
        return f"{type(self).__name__}({p})"


def matriz_binaria(treino: pd.DataFrame, n_usuarios: int, n_itens: int) -> sp.csr_matrix:
    """Usuário × filme com 1 onde houve avaliação (float32)."""
    return matriz_usuario_item(treino, n_usuarios, n_itens)

