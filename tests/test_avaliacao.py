"""Contrato de avaliação e separação do probe em dados sintéticos."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from netflix import divisao, metricas
from netflix.modelos import MediaFilme, Popularidade, Vieses


class AvaliacaoTests(unittest.TestCase):
    def test_ndcg_manual_e_exclusao_de_vistos(self):
        class Fixo:
            def pontuar(self, usuarios):
                return np.tile([.9, .8, .7, .6, 1.], (len(usuarios), 1))
        treino = pd.DataFrame({'u': [0], 'i': [4], 'nota': [5]})
        teste = pd.DataFrame({'u': [0, 0], 'i': [1, 3], 'nota': [5, 4]})
        r = metricas.avaliar_ranking(Fixo(), treino, teste, 1, 5, k=3)
        np.testing.assert_array_equal(r.recomendados, [[0, 1, 2]])
        self.assertAlmostEqual(r.medias()['NDCG@3'], (1 / np.log2(3)) / (1 + 1 / np.log2(3)))
        self.assertAlmostEqual(r.medias()['Recall@3'], .5)
        self.assertAlmostEqual(r.medias()['Precision@3'], 1 / 3)

    def test_sem_relevantes_e_candidatos_insuficientes(self):
        tr = pd.DataFrame({'u': [0], 'i': [0], 'nota': [5]})
        te = pd.DataFrame({'u': [0], 'i': [1], 'nota': [1]})
        m = Popularidade().ajustar(tr, 1, 2)
        r = metricas.avaliar_ranking(m, tr, te, 1, 2, k=1)
        self.assertEqual(r.usuarios_sem_relevante, 1)
        self.assertEqual(r.recomendados.shape, (0, 1))
        self.assertTrue(np.isnan(r.medias()['NDCG@1']))
        with self.assertRaisesRegex(ValueError, 'menos de k'):
            metricas.avaliar_ranking(m, tr, te.assign(nota=5), 1, 2, k=2)
        for k in (0, 3):
            with self.assertRaises(ValueError):
                metricas.avaliar_ranking(m, tr, te, 1, 2, k=k)

    def test_divisao_disjunta_temporal_e_reprodutivel(self):
        av = pd.DataFrame({'u': [0] * 7 + [1] * 3, 'i': list(range(7)) + [0, 1, 2],
                           'nota': [4] * 10, 'dia': [1, 2, 3, 4, 5, 5, 6, 1, 2, 3]})
        probe = av.iloc[[6, 9]][['u', 'i']]
        with patch.object(divisao.dados, 'carregar', side_effect=lambda c, tabela='avaliacoes', **kw: av.copy() if tabela == 'avaliacoes' else probe.copy()), patch.object(divisao.dados, 'dimensoes', return_value=(2, 7)):
            a = divisao.dividir(salvar=False)
            b = divisao.dividir(salvar=False)
        pd.testing.assert_frame_equal(a.validacao, b.validacao)
        self.assertEqual(a.validacao['u'].tolist(), [0, 0, 0])
        self.assertEqual(set(a.validacao['i']), {3, 4, 5})
        self.assertEqual(set(zip(a.teste.u, a.teste.i)), set(zip(probe.u, probe.i)))
        partes = [set(zip(t.u, t.i)) for t in [a.treino, a.validacao, a.teste]]
        self.assertFalse(partes[0] & partes[1] or partes[0] & partes[2] or partes[1] & partes[2])
        self.assertEqual(sum(map(len, partes)), len(av))

    def test_baselines_com_usuario_e_filme_sem_treino(self):
        tr = pd.DataFrame({'u': [0, 0], 'i': [0, 1], 'nota': [2, 4]})
        for m in [MediaFilme(encolhimento=0), Vieses(reg_filme=0, reg_usuario=0)]:
            m.ajustar(tr, 2, 3)
            self.assertTrue(np.isfinite(m.prever(np.array([1]), np.array([2]))).all())
            self.assertTrue(np.isfinite(m.pontuar(np.array([1]))).all())
