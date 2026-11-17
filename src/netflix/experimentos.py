"""Ajustar modelos, avaliar na validação e guardar os resultados de cada notebook.

Usado pelos notebooks 04 e 05a–05f. Cada notebook salva em ``data/processed/<conjunto>/resultados/``:

    <nome>.csv           uma linha por configuração (métricas, tempos)
    <nome>_ndcg.parquet  NDCG@10 de cada usuário para cada configuração (para os intervalos de confiança)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import dados, divisao, metricas
from .progresso import log


class Experimento:
    def __init__(self, conjunto: str, nome: str):
        self.conjunto, self.nome = conjunto, nome
        self.d = divisao.carregar_divisao(conjunto)
        self.filmes = dados.carregar(conjunto, "filmes").set_index("i")
        self.contagem_treino = np.bincount(self.d.treino["i"].to_numpy(), minlength=self.d.n_itens)
        self.resultados: list[dict] = []
        self.por_usuario: dict[str, pd.DataFrame] = {}
        self.pasta = dados.pasta(conjunto) / "resultados"
        self.pasta.mkdir(exist_ok=True)

    def avaliar(self, modelo, rotulo: str | None = None):
        """Ajusta no treino, mede na validação, mostra o progresso e guarda a linha."""
        d = self.d
        config = repr(modelo)
        log(f"→ {config}: ajustando…")
        t0 = time.time()
        modelo.ajustar(d.treino, d.n_usuarios, d.n_itens)
        linha = {"modelo": rotulo or modelo.nome, "config": config, "ajuste (s)": time.time() - t0}
        t1 = time.time()
        if modelo.faz_nota:
            linha.update(metricas.avaliar_notas(modelo, d.validacao))
        if modelo.faz_ranking:
            r = metricas.avaliar_ranking(modelo, d.treino, d.validacao, d.n_usuarios, d.n_itens)
            linha.update(r.medias())
            linha["cobertura"] = metricas.cobertura(r.recomendados, d.n_itens)
            linha["popularidade (log)"] = metricas.popularidade_media(r.recomendados, self.contagem_treino)
            self.por_usuario[config] = r.por_usuario
        linha["avaliação (s)"] = time.time() - t1
        self.resultados.append(linha)
        metricas_txt = "  ".join(f"{k} {linha[k]:.4f}" for k in ("RMSE", "NDCG@10") if k in linha)
        log(f"✓ {config}: ajuste {linha['ajuste (s)']:.0f} s, avaliação {linha['avaliação (s)']:.0f} s  {metricas_txt}")
        self.salvar()   # salva a cada configuração: se cair, o que já rodou fica
        return modelo, linha

    def tabela(self) -> pd.DataFrame:
        return pd.DataFrame(self.resultados)

    def melhor(self, prefixo: str, criterio: str = "NDCG@10") -> pd.Series:
        """Melhor configuração cujo nome começa com ``prefixo`` (ex.: "ItemKNN")."""
        t = self.tabela()
        t = t[t["config"].str.startswith(prefixo + "(")]
        return t.loc[t[criterio].idxmin() if criterio == "RMSE" else t[criterio].idxmax()]

    def salvar(self) -> None:
        csv = self.pasta / f"{self.nome}.csv"
        tmp_csv = csv.with_suffix(".csv.tmp")
        self.tabela().to_csv(tmp_csv, index=False)
        tmp_csv.replace(csv)
        if self.por_usuario:
            pq = self.pasta / f"{self.nome}_ndcg.parquet"
            tmp_pq = pq.with_suffix(".parquet.tmp")
            ndcg = pd.DataFrame({c: r.set_index("u")["ndcg"] for c, r in self.por_usuario.items()})
            ndcg.astype(np.float32).to_parquet(tmp_pq)
            tmp_pq.replace(pq)


def carregar_resultados(conjunto: str, prefixo: str = "05") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Junta as tabelas e os NDCG por usuário salvos pelos notebooks ``prefixo*``."""
    pasta = dados.pasta(conjunto) / "resultados"
    tabelas = [pd.read_csv(p) for p in sorted(pasta.glob(f"{prefixo}*.csv"))
               if p.name != f"{prefixo}_todas_configuracoes.csv"]
    ndcgs = [pd.read_parquet(p) for p in sorted(pasta.glob(f"{prefixo}*_ndcg.parquet"))]
    tabela = pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()
    ndcg = pd.concat(ndcgs, axis=1) if ndcgs else pd.DataFrame()
    return tabela, ndcg
