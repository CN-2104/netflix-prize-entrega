"""Verifica soluções conhecidas e a convenção de confiança dos modelos."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from netflix import dados, modelos as M
from netflix.experimentos import carregar_resultados
from netflix.modelos.base import limpar_cache, matriz_binaria


def treino_toy():
    return pd.DataFrame({'u': [0, 0, 1, 1, 2, 2, 3, 3], 'i': [0, 1, 1, 2, 2, 3, 0, 3],
                         'nota': [5, 3, 4, 2, 5, 4, 2, 5], 'dia': range(8)})


class ModelosTests(unittest.TestCase):
    def tearDown(self):
        limpar_cache()

    def test_ease_solucao_fechada(self):
        tr = treino_toy()
        X = matriz_binaria(tr, 5, 6).toarray()
        P = np.linalg.inv(X.T @ X + 7 * np.eye(6))
        B = -P / np.diag(P)[None, :]
        np.fill_diagonal(B, 0)
        m = M.EASE(reg=7).ajustar(tr, 5, 6)
        np.testing.assert_allclose(m.pontuar(np.arange(5)), X @ B, atol=1e-6)

    def test_ials_usa_um_mais_alpha(self):
        tr = treino_toy()
        m = M.IALS(fatores=2, alpha=3, iteracoes=2).ajustar(tr, 5, 6)
        ref = AlternatingLeastSquares(factors=2, alpha=4, regularization=.05, iterations=2, random_state=42)
        with threadpool_limits(1, 'blas'):
            ref.fit(matriz_binaria(tr, 5, 6), show_progress=False)
        np.testing.assert_allclose(m.pontuar(np.arange(5)), ref.user_factors @ ref.item_factors.T)

    def test_comparacao_nao_reimporta_csv_agregado(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(dados, 'PROCESSADOS', Path(tmp)):
            p = Path(tmp) / 'amostra' / 'resultados'
            p.mkdir(parents=True)
            linha = pd.DataFrame({'config': ['EASE(reg=7)'], 'NDCG@10': [.1]})
            linha.to_csv(p / '05e_ease.csv', index=False)
            linha.to_csv(p / '05_todas_configuracoes.csv', index=False)
            pd.DataFrame({'EASE(reg=7)': [.1]}, index=[0]).to_parquet(p / '05e_ease_ndcg.parquet')
            tabela, ndcg = carregar_resultados('amostra')
        self.assertEqual(len(tabela), 1)
        self.assertEqual(ndcg.shape, (1, 1))
