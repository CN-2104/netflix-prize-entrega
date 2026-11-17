"""Modelos clássicos de recomendação.

Todos seguem a mesma interface (``base.Modelo``):

    modelo.ajustar(treino, n_usuarios, n_itens)   # treino: DataFrame com u, i, nota
    modelo.prever(u, i)      -> notas previstas para pares (u, i)        [modelos de nota]
    modelo.pontuar(usuarios) -> matriz (len(usuarios), n_itens) de pontos  [modelos de ranking]

Guias de cada algoritmo em docs/guias/.
"""
from .base import Modelo
from .baselines import MediaFilme, MediaGlobal, Popularidade, Vieses
from .ease import EASE
from .fatoracao import ALSExplicito, IALS, PureSVD
from .knn import ItemKNN
from .persistencia import (
    caminho_modelo,
    carregar_modelo,
    listar_modelos,
    modelo_de_config,
    pasta_modelos,
    salvar_modelo,
)

__all__ = [
    "Modelo",
    "MediaGlobal",
    "MediaFilme",
    "Vieses",
    "Popularidade",
    "ItemKNN",
    "PureSVD",
    "ALSExplicito",
    "IALS",
    "EASE",
    "salvar_modelo",
    "carregar_modelo",
    "modelo_de_config",
    "pasta_modelos",
    "caminho_modelo",
    "listar_modelos",
]
