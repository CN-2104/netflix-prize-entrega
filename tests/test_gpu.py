"""Testes opcionais do caminho PyTorch; executáveis sem CUDA com NETFLIX_TORCH_CPU=1."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from netflix import gpu, modelos as M
from netflix.modelos.base import limpar_cache, matriz_binaria
from test_modelos import treino_toy


@unittest.skipUnless(gpu.ativo(), 'Requer PyTorch ativo (NETFLIX_TORCH_CPU=1 sem CUDA)')
class TorchTests(unittest.TestCase):
    def tearDown(self):
        limpar_cache()

    def test_gram_e_mascara(self):
        X = matriz_binaria(treino_toy(), 5, 6)
        np.testing.assert_allclose(gpu.gram(X).cpu().numpy(), (X.T @ X).toarray())
        points = gpu.torch.tensor([[3., 2., 1.]])
        gpu.mascarar_vistos(points, sp.csr_matrix([[True, False, False]]))
        np.testing.assert_array_equal(gpu.top_k(points, 2), [[1, 2]])

    def test_sistemas_als_e_ials_contra_numpy(self):
        F = np.array([[.2, .5], [.6, .1], [.3, .8]], dtype=np.float32)
        for implicite in [False, True]:
            with self.subTest(implicite=implicite):
                alpha, reg = 3., .2
                values = [1 + alpha, 1 + alpha, 1 + alpha] if implicite else [.7, -.2, .8]
                X = sp.csr_matrix((values, ([0, 0, 1], [0, 1, 2])), shape=(3, 3), dtype=np.float32)
                tF = gpu.torch.from_numpy(F).to(gpu.dispositivo())
                base = F.T @ F + reg * np.eye(2) if implicite else None
                kwargs = {'peso': alpha, 'base': gpu.torch.tensor(base, dtype=tF.dtype, device=tF.device)} if implicite else {'reg_por_contagem': reg}
                actual = gpu.resolver_linhas(gpu.EsparsaNoDispositivo.de(X), tF, **kwargs).cpu().numpy()
                expected = np.zeros_like(actual)
                for u in range(3):
                    row = X[u]; local = F[row.indices]
                    if not row.nnz: continue
                    A = (base + alpha * local.T @ local) if implicite else (local.T @ local + reg * row.nnz * np.eye(2))
                    expected[u] = np.linalg.solve(A + 1e-6 * np.eye(2), local.T @ row.data)
                np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_ease_e_knn_contra_cpu(self):
        tr = treino_toy(); users = np.arange(5)
        for ctor in [lambda: M.EASE(reg=7), lambda: M.ItemKNN(k=5, encolhimento=2)]:
            with self.subTest(model=type(ctor()).__name__):
                with patch.dict(os.environ, {'NETFLIX_GPU': '0'}):
                    cpu = ctor().ajustar(tr, 5, 6)
                    expected = cpu.pontuar(users)
                limpar_cache()
                accelerated = ctor().ajustar(tr, 5, 6)
                np.testing.assert_allclose(accelerated.pontuar_gpu(users).cpu().numpy(), expected, atol=1e-5)
                limpar_cache()

    def test_cache_ao_alternar_backend_no_mesmo_treino(self):
        tr = treino_toy()
        for ctor in [lambda: M.EASE(reg=7), lambda: M.ItemKNN(k=5, encolhimento=2)]:
            with self.subTest(model=type(ctor()).__name__):
                limpar_cache()
                with patch.dict(os.environ, {'NETFLIX_GPU': '0'}):
                    expected = ctor().ajustar(tr, 5, 6).pontuar(np.arange(5))
                # A mesma instância de treino deve funcionar nas duas direções sem limpar o cache.
                accelerated = ctor().ajustar(tr, 5, 6)
                np.testing.assert_allclose(accelerated.pontuar_gpu(np.arange(5)).cpu().numpy(), expected, atol=1e-5)
                with patch.dict(os.environ, {'NETFLIX_GPU': '0'}):
                    actual = ctor().ajustar(tr, 5, 6).pontuar(np.arange(5))
                np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_svd_contra_solucao_densa(self):
        R = matriz_binaria(treino_toy(), 5, 6)
        V, S = gpu.svd_aleatorizada(R, 2, sobra=3, n_iter=5)
        expected = np.linalg.svd(R.toarray(), full_matrices=False)[1][:2]
        np.testing.assert_allclose(S.cpu().numpy(), expected, atol=1e-5)
        np.testing.assert_allclose((V.T @ V).cpu().numpy(), np.eye(2), atol=1e-5)
