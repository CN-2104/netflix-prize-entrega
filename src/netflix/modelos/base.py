"""Interface comum e funções auxiliares dos modelos."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import gpu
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

    def pontuar_gpu(self, usuarios: np.ndarray):
        """Como ``pontuar``, mas devolve um tensor no dispositivo. Padrão: converte o de ``pontuar``.

        Modelos pesados (item-KNN, PureSVD, ALS, iALS, EASE) calculam direto na GPU.
        """
        return gpu.torch.from_numpy(np.ascontiguousarray(self.pontuar(usuarios), dtype=np.float32)).to(gpu.dispositivo())

    _fora_do_nome = {"lote", "verbose"}  # argumentos que não mudam o resultado

    def parametros(self) -> dict:
        """Hiperparâmetros (os argumentos do construtor), sem valores aprendidos no ajuste."""
        nomes = inspect.signature(type(self).__init__).parameters
        return {k: getattr(self, k) for k in nomes if k != "self" and k not in self._fora_do_nome and hasattr(self, k)}

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.parametros().items())
        return f"{type(self).__name__}({p})"

    def salvar(self, caminho, **meta):
        """Salva os parâmetros aprendidos do modelo em um arquivo ``.npz``."""
        from .persistencia import salvar_modelo

        return salvar_modelo(self, caminho, **meta)

    @classmethod
    def carregar(cls, caminho, treino=None, usar_gpu: bool = True):
        """Carrega um modelo salvo por ``salvar``."""
        from .persistencia import carregar_modelo

        return carregar_modelo(caminho, treino=treino, usar_gpu=usar_gpu)


def matriz_binaria(treino: pd.DataFrame, n_usuarios: int, n_itens: int) -> sp.csr_matrix:
    """Usuário × filme com 1 onde houve avaliação (float32)."""
    return matriz_usuario_item(treino, n_usuarios, n_itens)


def gram(X: sp.csr_matrix, lote: int = 1024) -> np.ndarray:
    """G = Xᵀ X (filme × filme, denso, float32), calculado em blocos de colunas.

    Para X binária, G[i, j] = número de usuários que avaliaram i e j; G[i, i] = nº de avaliações de i.
    No conjunto completo ocupa 17.770² × 4 bytes ≈ 1,26 GB.
    """
    Xc = X.tocsc().astype(np.float32)
    XT = Xc.T.tocsr()
    n = X.shape[1]
    G = np.empty((n, n), dtype=np.float32)
    for ini in range(0, n, lote):
        G[:, ini:ini + lote] = (XT @ Xc[:, ini:ini + lote]).toarray()
    return G


_CACHE_GRAM: dict = {}


def gram_do_treino(treino: pd.DataFrame, n_usuarios: int, n_itens: int) -> tuple[sp.csr_matrix, np.ndarray]:
    """(X binária, G = XᵀX) do treino, guardados em cache para reusar entre item-KNN e EASE.

    No conjunto completo, G leva vários minutos para ser calculada na CPU; com o cache, ajustar
    vários modelos ou configurações no mesmo treino calcula G uma vez só. Com GPU, G é um tensor
    do PyTorch no dispositivo (calculado em segundos). Quem modifica G deve copiá-la.
    """
    dispositivo = str(gpu.dispositivo()) if gpu.ativo() else "numpy"
    chave = (id(treino), len(treino), n_usuarios, n_itens, dispositivo)
    guardado = _CACHE_GRAM.get(chave)
    if guardado is None or guardado[0] is not treino:   # mesmo id de um DataFrame já apagado não vale
        _CACHE_GRAM.clear()                      # guarda só um treino por vez (G é grande)
        X = matriz_binaria(treino, n_usuarios, n_itens)
        if gpu.ativo():
            G = gpu.gram(X)
        else:
            G = gram(X)
            G.flags.writeable = False
        _CACHE_GRAM[chave] = (treino, X, G)      # guarda o treino: o id dele não é reaproveitado
    return _CACHE_GRAM[chave][1:]


def limpar_cache() -> None:
    """Libera a memória do cache de G."""
    _CACHE_GRAM.clear()
