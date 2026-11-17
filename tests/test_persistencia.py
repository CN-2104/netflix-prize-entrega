"""Checkpoints devem preservar o comportamento aprendido, sem usar dados externos."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from netflix import inferencia, modelos as M
from netflix.modelos.base import limpar_cache, matriz_binaria
from test_modelos import treino_toy


class PersistenciaTests(unittest.TestCase):
    def tearDown(self):
        limpar_cache()

    def test_roundtrip_de_todos_os_modelos(self):
        tr = treino_toy()
        modelos = [M.MediaGlobal(), M.MediaFilme(), M.Vieses(), M.Popularidade(), M.ItemKNN(k=2),
                   M.PureSVD(fatores=2), M.ALSExplicito(fatores=2, iteracoes=2),
                   M.IALS(fatores=2, iteracoes=2), M.EASE(reg=7)]
        u, i = np.array([0, 1, 4]), np.array([0, 2, 5])
        with tempfile.TemporaryDirectory() as tmp:
            for m in modelos:
                with self.subTest(modelo=type(m).__name__):
                    m.ajustar(tr, 5, 6)
                    p = m.salvar(Path(tmp) / type(m).__name__, n_usuarios=5, n_itens=6)
                    rec = M.carregar_modelo(p, treino=tr, usar_gpu=False)
                    self.assertEqual(repr(rec), repr(m))
                    if m.faz_nota:
                        np.testing.assert_allclose(rec.prever(u, i), m.prever(u, i), atol=1e-6)
                    if m.faz_ranking:
                        np.testing.assert_allclose(rec.pontuar(u), m.pontuar(u), atol=1e-6)

    def test_busca_literal_e_recomendacao_sem_vistos(self):
        tr = treino_toy()
        filmes = pd.DataFrame({'i': range(6), 'filme': range(1, 7), 'titulo': ['A [1]', 'B', 'C', 'D', 'E', 'F'], 'ano': [2000] * 6}).set_index('i')
        self.assertEqual(inferencia.buscar_filmes(filmes, '[').index.tolist(), [0])
        m = M.EASE(reg=7).ajustar(tr, 5, 6)
        vistos = matriz_binaria(tr, 5, 6)
        r = inferencia.recomendar_usuario(m, 0, vistos, filmes, k=6)
        self.assertEqual(len(r), 4)
        self.assertFalse(set(r.i) & {0, 1})
        novo = inferencia.recomendar_por_historico(m, [0, 1], filmes, k=6)
        self.assertFalse(set(novo.i) & {0, 1})

    def test_config_nao_executa_codigo(self):
        with self.assertRaises(ValueError):
            M.modelo_de_config("__import__('os').system('false')")

    def test_dimensoes_sem_metadados_manuais_preservam_usuarios_vazios(self):
        tr = treino_toy()
        with tempfile.TemporaryDirectory() as tmp:
            for m in [M.EASE(reg=7), M.PureSVD(fatores=2), M.ItemKNN(k=2)]:
                with self.subTest(modelo=type(m).__name__):
                    m.ajustar(tr, 7, 8)
                    p = m.salvar(Path(tmp) / type(m).__name__)
                    rec = M.carregar_modelo(p, treino=tr, usar_gpu=False)
                    np.testing.assert_allclose(rec.pontuar(np.array([6])), m.pontuar(np.array([6])))
                    with self.assertRaisesRegex(ValueError, 'n_usuarios'):
                        m.salvar(Path(tmp) / 'invalido', n_usuarios=4)

    def test_inferencia_com_entradas_invalidas_e_catalogo_esgotado(self):
        tr = treino_toy()
        filmes = pd.DataFrame({'filme': range(6), 'titulo': list('ABCDEF'), 'ano': [2000] * 6})
        m = M.EASE(reg=7).ajustar(tr, 5, 6)
        vistos = matriz_binaria(tr, 5, 6)
        for k in [0, -1]:
            with self.assertRaises(ValueError):
                inferencia.recomendar_usuario(m, 0, vistos, filmes, k=k)
            with self.assertRaises(ValueError):
                inferencia.recomendar_por_historico(m, [0], filmes, k=k)
        for itens in [[], [-1], [6]]:
            with self.assertRaises(ValueError):
                inferencia.recomendar_por_historico(m, itens, filmes)
        todos_vistos = sp.csr_matrix(np.ones((5, 6)))
        self.assertTrue(inferencia.recomendar_usuario(m, 0, todos_vistos, filmes).empty)
        self.assertTrue(inferencia.recomendar_por_historico(m, list(range(6)), filmes).empty)
        # CSR com entradas repetidas: só um item visto, portanto cinco candidatos.
        repetidos = sp.csr_matrix((np.ones(8), np.zeros(8, dtype=int), np.array([0, 8, 8, 8, 8, 8])), shape=(5, 6))
        r = inferencia.recomendar_usuario(m, 0, repetidos, filmes)
        self.assertEqual(len(r), 5)
        self.assertNotIn(0, r.i.tolist())
