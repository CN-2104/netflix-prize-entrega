"""Aceleração opcional por GPU (CUDA) com PyTorch.

Se houver GPU CUDA e PyTorch, os modelos e a avaliação usam estas funções; senão, continuam
com NumPy/SciPy na CPU, sem mudar nada no uso. Variáveis de ambiente:

    NETFLIX_GPU=0          desliga a GPU mesmo se houver
    NETFLIX_TORCH_CPU=1    usa o caminho PyTorch na CPU (só para testar sem GPU)

Guia: docs/guias/07_gpu.md
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

torch = None
if os.environ.get("NETFLIX_GPU", "1") != "0":   # com NETFLIX_GPU=0 nem importa (economiza memória)
    try:
        import torch
    except ImportError:  # PyTorch é opcional na fase 1
        torch = None

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
warnings.filterwarnings("ignore", message="Sparse invariant checks")


def ativo() -> bool:
    """True se os modelos devem usar o caminho PyTorch."""
    if torch is None or os.environ.get("NETFLIX_GPU", "1") == "0":
        return False
    return torch.cuda.is_available() or os.environ.get("NETFLIX_TORCH_CPU") == "1"


def dispositivo():
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if d.type == "cuda" and hasattr(torch.backends.cuda, "preferred_linalg_library"):
        torch.backends.cuda.preferred_linalg_library("cusolver")
    return d


def descricao() -> str:
    """Texto curto sobre onde os modelos vão rodar (para imprimir nos notebooks)."""
    if not ativo():
        return "CPU (NumPy/SciPy)"
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return f"GPU {p.name} ({p.total_memory / 1e9:.0f} GB) via PyTorch {torch.__version__}"
    return f"PyTorch na CPU (teste) {torch.__version__}"


def esparsa(m: sp.csr_matrix, dtype=None):
    """scipy CSR → tensor CSR do PyTorch no dispositivo (índices int32)."""
    m = m.tocsr()
    dtype = dtype or torch.float32
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int32)), torch.from_numpy(m.indices.astype(np.int32)),
        torch.from_numpy(m.data.astype(np.float32)).to(dtype), size=m.shape, device=dispositivo())


def mascarar_vistos(pontos, vistos: sp.csr_matrix) -> None:
    """Põe −inf (in-place) nas posições já vistas; ``vistos`` tem as mesmas linhas que ``pontos``."""
    linhas, colunas = vistos.nonzero()
    if len(linhas):
        d = pontos.device
        pontos[torch.from_numpy(linhas).to(d), torch.from_numpy(colunas).to(d)] = float("-inf")


def top_k(pontos, k: int) -> np.ndarray:
    """Índices dos k maiores de cada linha, em ordem decrescente (de volta para NumPy)."""
    return torch.topk(pontos, k, dim=1, sorted=True).indices.cpu().numpy()


# ---------------------------------------------------------------------------
# Gram: G = Xᵀ X
# ---------------------------------------------------------------------------

def gram(X: sp.csr_matrix, memoria_bloco: float = 1.0e9):
    """G = XᵀX (filme × filme, float32, no dispositivo) por blocos densos de usuários.

    Cada bloco de usuários vira uma matriz densa 0/1 e soma Xᵦᵀ Xᵦ em G. Com entradas 0/1 e
    acumulação em float32, as contagens são exatas (até 2²⁴ ≈ 16,7 milhões).
    """
    d = dispositivo()
    n_u, n_i = X.shape
    lote = max(256, int(memoria_bloco / (4 * n_i)))
    G = torch.zeros((n_i, n_i), dtype=torch.float32, device=d)
    for ini in range(0, n_u, lote):
        bloco = X[ini:ini + lote].tocoo()
        denso = torch.zeros((bloco.shape[0], n_i), dtype=torch.float32, device=d)
        denso[torch.from_numpy(bloco.row).to(d), torch.from_numpy(bloco.col.astype(np.int64)).to(d)] = 1.0
        G.addmm_(denso.T, denso)
        del denso
    return G


# ---------------------------------------------------------------------------
# Mínimos quadrados em lote (ALS explícito e iALS)
# ---------------------------------------------------------------------------

@dataclass
class EsparsaNoDispositivo:
    """Uma matriz CSR com índices e valores já no dispositivo (o indptr fica na CPU)."""
    indptr: np.ndarray
    indices: "torch.Tensor"
    dados: "torch.Tensor"
    n_linhas: int

    @classmethod
    def de(cls, m: sp.csr_matrix) -> "EsparsaNoDispositivo":
        m = m.tocsr()
        d = dispositivo()
        return cls(m.indptr.astype(np.int64), torch.from_numpy(m.indices.astype(np.int32)).to(d),
                   torch.from_numpy(m.data.astype(np.float32)).to(d), m.shape[0])


def resolver_linhas(M: EsparsaNoDispositivo, F, *, reg_por_contagem: float = 0.0, base=None,
                    peso: float = 1.0, memoria_lote: float = 1.0e9):
    """Para cada linha u de M, resolve (base + peso·Σ f_j f_jᵀ + reg·n_u·I) x_u = Σ m_uj f_j.

    j percorre as colunas não nulas da linha u, f_j são as linhas de F (fatores fixos) e m_uj os
    valores de M. É o passo do ALS:
      - explícito: M = resíduos, peso = 1, reg_por_contagem = λ, base = None
      - iALS:      M = 1 + α (confiança), peso = α, base = FᵀF + λI
    Monta os sistemas k×k somando produtos externos em lotes e resolve um bloco de linhas por vez
    por Cholesky (A é simétrica positiva definida; evita o LU em lote do MAGMA, que falha com
    illegal memory access no CUDA 13). O tamanho dos lotes se ajusta a k para cada um ocupar no
    máximo ``memoria_lote`` bytes (com k = 128, 200 mil entradas ocupariam 13 GB).
    """
    d, k = F.device, F.shape[1]
    if d.type == "cuda" and hasattr(torch.backends.cuda, "preferred_linalg_library"):
        torch.backends.cuda.preferred_linalg_library("cusolver")
    bytes_por_sistema = 4 * k * k
    nnz_por_lote = max(2_048, int(memoria_lote / bytes_por_sistema))
    linhas_por_bloco = max(1_024, min(4_096, int(memoria_lote / bytes_por_sistema)))
    saida = torch.zeros((M.n_linhas, k), dtype=F.dtype, device=d)
    eye = torch.eye(k, dtype=F.dtype, device=d)
    for r0 in range(0, M.n_linhas, linhas_por_bloco):
        r1 = min(r0 + linhas_por_bloco, M.n_linhas)
        s0, s1 = int(M.indptr[r0]), int(M.indptr[r1])
        contagem = np.diff(M.indptr[r0:r1 + 1])
        if s0 == s1 and base is None:
            continue
        A = torch.zeros((r1 - r0, k * k), dtype=F.dtype, device=d)
        b = torch.zeros((r1 - r0, k), dtype=F.dtype, device=d)
        linha_rel = torch.from_numpy(np.repeat(np.arange(r1 - r0, dtype=np.int32), contagem)).to(d)
        for a in range(s0, s1, nnz_por_lote):
            e = min(a + nnz_por_lote, s1)
            Fg = F[M.indices[a:e].long()]
            lin = linha_rel[a - s0:e - s0].long()
            A.index_add_(0, lin, (Fg[:, :, None] * Fg[:, None, :]).reshape(-1, k * k))
            b.index_add_(0, lin, Fg * M.dados[a:e, None])
        A = A.view(-1, k, k)
        if peso != 1.0:
            A.mul_(peso)
        n = torch.from_numpy(contagem.astype(np.float32)).to(d, F.dtype)
        A += (reg_por_contagem * n).view(-1, 1, 1) * eye + 1e-6 * eye   # 1e-6: linhas sem nada
        if base is not None:
            A += base
        L = torch.linalg.cholesky(A)
        saida[r0:r1] = torch.cholesky_solve(b.unsqueeze(-1), L).squeeze(-1)
    return saida


def produto_pares(P, Q, linhas: np.ndarray, colunas: np.ndarray, lote: int = 2_000_000) -> np.ndarray:
    """p_u · q_i para muitos pares, em lotes (resultado em NumPy)."""
    d = P.device
    saida = np.empty(len(linhas), dtype=np.float32)
    for ini in range(0, len(linhas), lote):
        u = torch.from_numpy(linhas[ini:ini + lote].astype(np.int64)).to(d)
        i = torch.from_numpy(colunas[ini:ini + lote].astype(np.int64)).to(d)
        saida[ini:ini + lote] = (P[u] * Q[i]).sum(dim=1).cpu().numpy()
    return saida


# ---------------------------------------------------------------------------
# SVD truncada aleatorizada (Halko et al., 2011)
# ---------------------------------------------------------------------------

def svd_aleatorizada(R: sp.csr_matrix, k: int, n_iter: int = 5, sobra: int = 10, semente: int = 42):
    """Fatores V (filmes × k) e valores singulares da SVD truncada de R, no dispositivo."""
    d = dispositivo()
    Rt, Rtt = esparsa(R), esparsa(R.T.tocsr())
    g = torch.Generator(device="cpu").manual_seed(semente)
    Y = Rt @ torch.randn((R.shape[1], k + sobra), generator=g).to(d)
    for _ in range(n_iter):                       # iterações de potência, com QR para estabilidade
        Q, _ = torch.linalg.qr(Y)
        Z, _ = torch.linalg.qr(Rtt @ Q)
        Y = Rt @ Z
    Q, _ = torch.linalg.qr(Y)
    B = (Rtt @ Q).T                               # (k + sobra) × filmes
    _, S, Vh = torch.linalg.svd(B, full_matrices=False)
    return Vh[:k].T.contiguous(), S[:k]
