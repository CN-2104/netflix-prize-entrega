"""Salvamento e carregamento (checkpoints) dos modelos clássicos em ``.npz``.

Guarda parâmetros aprendidos em NumPy + metadados em JSON dentro de um único arquivo ``.npz``
(sem pickle, portátil entre Colab/Kaggle GPU e MacBook CPU). Modelos que pontuam a partir do
histórico de treino (``ItemKNN``, ``PureSVD``, ``EASE``) reconstroem a matriz esparsa a partir
de ``treino`` ou da divisão registrada nos metadados.
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import dados, divisao, gpu
from .base import Modelo, matriz_binaria
from .baselines import MediaFilme, MediaGlobal, Popularidade, Vieses
from .ease import EASE
from .fatoracao import ALSExplicito, IALS, PureSVD
from .knn import ItemKNN
from ..metricas import matriz_usuario_item

CLASSES_MODELOS: dict[str, type[Modelo]] = {
    cls.__name__: cls
    for cls in (MediaGlobal, MediaFilme, Vieses, Popularidade, ItemKNN, PureSVD, ALSExplicito, IALS, EASE)
}

_CACHE_DIVISAO: dict[tuple[str, str], tuple[pd.DataFrame, int, int]] = {}


def modelo_de_config(config: str) -> Modelo:
    """Reconstrói um modelo (não ajustado) a partir de ``repr(modelo)``, ex.: ``'EASE(reg=200)'``."""
    arvore = ast.parse(config.strip(), mode="eval")
    chamada = arvore.body
    if not isinstance(chamada, ast.Call) or not isinstance(chamada.func, ast.Name):
        raise ValueError(f"Configuração inválida: {config!r}")
    nome = chamada.func.id
    if nome not in CLASSES_MODELOS:
        raise ValueError(f"Modelo desconhecido {nome!r} em {config!r}")
    args = [ast.literal_eval(a) for a in chamada.args]
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in chamada.keywords}
    return CLASSES_MODELOS[nome](*args, **kwargs)


def pasta_modelos(conjunto: str = "amostra", base_treino: str = "treino") -> Path:
    """Pasta padrão dos checkpoints em ``data/processed/<conjunto>/modelos/<base_treino>/``."""
    pasta = dados.pasta(conjunto) / "modelos" / base_treino
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def caminho_modelo(nome_ou_classe: str | Modelo, conjunto: str = "amostra",
                   base_treino: str = "treino") -> Path:
    """Caminho padrão do arquivo ``.npz`` de um modelo."""
    nome = type(nome_ou_classe).__name__ if isinstance(nome_ou_classe, Modelo) else nome_ou_classe
    if not nome.endswith(".npz"):
        nome = f"{nome}.npz"
    return pasta_modelos(conjunto, base_treino) / nome


def _resolver_treino(meta: dict, treino: pd.DataFrame | None) -> tuple[pd.DataFrame, int, int]:
    if treino is not None:
        n_u = int(meta.get("n_usuarios") or int(treino["u"].max()) + 1)
        n_i = int(meta.get("n_itens") or int(treino["i"].max()) + 1)
        return treino, n_u, n_i
    conjunto = meta.get("conjunto")
    base = meta.get("base_treino", "treino")
    if not conjunto:
        raise ValueError("Passe `treino` ao carregar este modelo (checkpoint sem `conjunto` nos metadados).")
    chave = (conjunto, base)
    if chave not in _CACHE_DIVISAO:
        d = divisao.carregar_divisao(conjunto)
        df = d.treino if base == "treino" else d.treino_final
        _CACHE_DIVISAO.clear()
        _CACHE_DIVISAO[chave] = (df, d.n_usuarios, d.n_itens)
    return _CACHE_DIVISAO[chave]


def _extrair_arrays(modelo: Modelo) -> dict[str, np.ndarray]:
    if isinstance(modelo, MediaGlobal):
        return {"media": np.array(modelo.media, dtype=np.float64)}
    if isinstance(modelo, MediaFilme):
        return {"mu": np.array(modelo._mu, dtype=np.float64), "media_filme": modelo._media_filme}
    if isinstance(modelo, Vieses):
        return {"mu": np.array(modelo.mu, dtype=np.float64), "b_u": modelo.b_u, "b_i": modelo.b_i}
    if isinstance(modelo, Popularidade):
        return {"contagem": modelo.contagem}
    if isinstance(modelo, ItemKNN):
        return {
            "W_data": modelo._W.data,
            "W_indices": modelo._W.indices,
            "W_indptr": modelo._W.indptr,
            "W_shape": np.array(modelo._W.shape, dtype=np.int64),
            "v_mu": np.array(modelo._vieses.mu, dtype=np.float64),
            "v_b_u": modelo._vieses.b_u,
            "v_b_i": modelo._vieses.b_i,
            "v_params": np.array(json.dumps(modelo._vieses.parametros())),
        }
    if isinstance(modelo, PureSVD):
        return {"V": modelo._V, "valores_singulares": modelo.valores_singulares}
    if isinstance(modelo, ALSExplicito):
        return {
            "P": modelo.P,
            "Q": modelo.Q,
            "historico": np.asarray(modelo.historico, dtype=np.float64),
            "v_mu": np.array(modelo._vieses.mu, dtype=np.float64),
            "v_b_u": modelo._vieses.b_u,
            "v_b_i": modelo._vieses.b_i,
            "v_params": np.array(json.dumps(modelo._vieses.parametros())),
        }
    if isinstance(modelo, IALS):
        fu = modelo.fatores_usuario if getattr(modelo, "fatores_usuario", None) is not None else modelo._modelo.user_factors
        ff = modelo.fatores_filme if getattr(modelo, "fatores_filme", None) is not None else modelo._modelo.item_factors
        return {"fatores_usuario": np.asarray(fu, dtype=np.float32),
                "fatores_filme": np.asarray(ff, dtype=np.float32)}
    if isinstance(modelo, EASE):
        B = modelo._B if modelo._B is not None else modelo._B_gpu.cpu().numpy()
        return {"B": np.asarray(B, dtype=np.float32)}
    raise TypeError(f"Salvamento não implementado para {type(modelo).__name__}")


def salvar_modelo(modelo: Modelo, caminho: str | Path, *, conjunto: str | None = None,
                  base_treino: str = "treino", n_usuarios: int | None = None,
                  n_itens: int | None = None) -> Path:
    """Salva o estado aprendido de ``modelo`` em ``caminho`` (``.npz``, gravação atômica)."""
    caminho = Path(caminho)
    if caminho.suffix != ".npz":
        caminho = caminho.with_suffix(".npz")
    caminho.parent.mkdir(parents=True, exist_ok=True)
    arrays = _extrair_arrays(modelo)
    # A forma aprendida inclui usuários/filmes sem avaliações no treino. Inferir pelo
    # máximo do DataFrame ao recarregar perderia essas linhas vazias no fim da matriz.
    historico = (modelo._R if isinstance(modelo, PureSVD) else modelo._X
                 if isinstance(modelo, (ItemKNN, EASE)) else None)
    if historico is not None:
        n_u, n_i = historico.shape
        if n_usuarios is not None and n_usuarios != n_u:
            raise ValueError("n_usuarios difere da dimensão aprendida pelo modelo")
        if n_itens is not None and n_itens != n_i:
            raise ValueError("n_itens difere da dimensão aprendida pelo modelo")
        n_usuarios, n_itens = n_u, n_i
    meta = {
        "classe": type(modelo).__name__,
        "config": repr(modelo),
        "parametros": modelo.parametros(),
        "conjunto": conjunto,
        "base_treino": base_treino,
        "n_usuarios": n_usuarios,
        "n_itens": n_itens,
        "salvo_em": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    arrays["__meta__"] = np.array(json.dumps(meta, ensure_ascii=False))
    tmp = caminho.with_name(f".{caminho.stem}.{time.time_ns()}.tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(caminho)
    return caminho


def _anexar_treino(modelo: Modelo, meta: dict, treino: pd.DataFrame | None) -> None:
    if isinstance(modelo, ItemKNN):
        df, n_u, n_i = _resolver_treino(meta, treino)
        n_u = len(modelo._vieses.b_u)
        n_i = modelo._W.shape[0]
        modelo._X = matriz_binaria(df, n_u, n_i)
        res = modelo._vieses.residuos(df).astype(np.float32)
        modelo._R = sp.csr_matrix((res, (df["u"].to_numpy(), df["i"].to_numpy())), shape=(n_u, n_i))
    elif isinstance(modelo, PureSVD):
        df, n_u, n_i = _resolver_treino(meta, treino)
        n_i = modelo._V.shape[0]
        modelo._R = matriz_usuario_item(df, n_u, n_i, valores="nota")
    elif isinstance(modelo, EASE):
        df, n_u, n_i = _resolver_treino(meta, treino)
        n_i = modelo._B.shape[0]
        modelo._X = matriz_binaria(df, n_u, n_i)


def _enviar_para_gpu(modelo: Modelo) -> None:
    torch = gpu.torch
    d = gpu.dispositivo()
    if isinstance(modelo, ItemKNN):
        modelo._W_gpu = torch.from_numpy(modelo._W.toarray()).to(d)
    elif isinstance(modelo, PureSVD):
        modelo._V_gpu = torch.from_numpy(np.ascontiguousarray(modelo._V, dtype=np.float32)).to(d)
    elif isinstance(modelo, ALSExplicito):
        modelo._P_gpu = torch.from_numpy(np.ascontiguousarray(modelo.P, dtype=np.float32)).to(d)
        modelo._Q_gpu = torch.from_numpy(np.ascontiguousarray(modelo.Q, dtype=np.float32)).to(d)
        modelo._b_i_gpu = torch.from_numpy(np.ascontiguousarray(modelo._vieses.b_i, dtype=np.float32)).to(d)
    elif isinstance(modelo, IALS):
        modelo._X_gpu = torch.from_numpy(np.ascontiguousarray(modelo.fatores_usuario, dtype=np.float32)).to(d)
        modelo._Y_gpu = torch.from_numpy(np.ascontiguousarray(modelo.fatores_filme, dtype=np.float32)).to(d)
    elif isinstance(modelo, EASE):
        modelo._B_gpu = torch.from_numpy(np.ascontiguousarray(modelo._B, dtype=np.float32)).to(d)


def carregar_modelo(caminho: str | Path, treino: pd.DataFrame | None = None,
                    usar_gpu: bool = True) -> Modelo:
    """Carrega um checkpoint ``.npz`` salvo por ``salvar_modelo``."""
    caminho = Path(caminho)
    with np.load(caminho, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"].item()))
        classe = CLASSES_MODELOS[meta["classe"]]
        modelo = classe(**meta["parametros"])

        if isinstance(modelo, MediaGlobal):
            modelo.media = float(z["media"].item())
        elif isinstance(modelo, MediaFilme):
            modelo._mu = float(z["mu"].item())
            modelo._media_filme = np.array(z["media_filme"])
        elif isinstance(modelo, Vieses):
            modelo.mu = float(z["mu"].item())
            modelo.b_u = np.array(z["b_u"])
            modelo.b_i = np.array(z["b_i"])
        elif isinstance(modelo, Popularidade):
            modelo.contagem = np.array(z["contagem"])
        elif isinstance(modelo, ItemKNN):
            modelo._W = sp.csr_matrix(
                (np.array(z["W_data"]), np.array(z["W_indices"]), np.array(z["W_indptr"])),
                shape=tuple(int(x) for x in z["W_shape"]),
            )
            modelo._W_gpu = None
            v = Vieses(**json.loads(str(z["v_params"].item())))
            v.mu = float(z["v_mu"].item())
            v.b_u = np.array(z["v_b_u"])
            v.b_i = np.array(z["v_b_i"])
            modelo._vieses = v
        elif isinstance(modelo, PureSVD):
            modelo._V = np.array(z["V"])
            modelo.valores_singulares = np.array(z["valores_singulares"])
            modelo._V_gpu = None
        elif isinstance(modelo, ALSExplicito):
            modelo.P = np.array(z["P"])
            modelo.Q = np.array(z["Q"])
            modelo.historico = [float(x) for x in z["historico"]]
            v = Vieses(**json.loads(str(z["v_params"].item())))
            v.mu = float(z["v_mu"].item())
            v.b_u = np.array(z["v_b_u"])
            v.b_i = np.array(z["v_b_i"])
            modelo._vieses = v
            modelo._P_gpu = modelo._Q_gpu = modelo._b_i_gpu = None
        elif isinstance(modelo, IALS):
            modelo.fatores_usuario = np.array(z["fatores_usuario"])
            modelo.fatores_filme = np.array(z["fatores_filme"])
            modelo._X_gpu = modelo._Y_gpu = None
        elif isinstance(modelo, EASE):
            modelo._B = np.array(z["B"])
            modelo._B_gpu = None

    _anexar_treino(modelo, meta, treino)
    if usar_gpu and gpu.ativo():
        _enviar_para_gpu(modelo)
    return modelo


def listar_modelos(conjunto: str = "amostra", base_treino: str = "treino") -> list[dict]:
    """Lista checkpoints salvos em ``data/processed/<conjunto>/modelos/<base_treino>/``."""
    pasta = dados.pasta(conjunto) / "modelos" / base_treino
    if not pasta.exists():
        return []
    saida = []
    for p in sorted(pasta.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["__meta__"].item()))
        saida.append({
            "arquivo": p.name,
            "caminho": p,
            "classe": meta["classe"],
            "config": meta["config"],
            "tamanho_mb": round(p.stat().st_size / 1e6, 2),
            "salvo_em": meta.get("salvo_em", ""),
        })
    return saida
