"""Leitura dos dados do Netflix Prize e conversão para Parquet.

Formato final de cada conjunto (``completo`` ou ``amostra``), em ``data/processed/<conjunto>/``:

    avaliacoes.parquet  u (int32), i (int16), nota (int8), dia (int16)
    probe.parquet       u, i, nota, dia     (pares do probe oficial, com a nota do treino)
    usuarios.parquet    u, usuario_original
    filmes.parquet      i, filme, ano, titulo

``u`` e ``i`` são índices contíguos (0..n-1) dentro de cada conjunto. ``dia`` conta dias
desde 1999-11-11, a data da primeira avaliação.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parents[2]
RAW = RAIZ / "data" / "raw"
PROCESSADOS = RAIZ / "data" / "processed"

DIA_ZERO = np.datetime64("1999-11-11", "D")
_DIA_ZERO_EPOCH = int(DIA_ZERO.astype("int64"))  # dias desde 1970-01-01
MAX_USUARIO_ORIGINAL = 2_649_429
N_FILMES = 17_770
N_AVALIACOES = 100_480_507
N_USUARIOS = 480_189


def data_do_dia(dia) -> np.datetime64:
    """Converte o número do dia (dias desde 1999-11-11) em data."""
    return DIA_ZERO + np.asarray(dia).astype("timedelta64[D]")


def pasta(conjunto: str) -> Path:
    """Pasta de um conjunto: ``completo`` ou ``amostra``."""
    if conjunto not in {"completo", "amostra"}:
        raise ValueError("conjunto deve ser 'completo' ou 'amostra'")
    return PROCESSADOS / conjunto


# ---------------------------------------------------------------------------
# Leitura dos arquivos originais
# ---------------------------------------------------------------------------

def _ler_bloco(arquivos: list[Path]) -> pa.Table:
    """Lê vários ``mv_*.txt`` de uma vez e devolve (filme, usuario_original, nota, dia)."""
    corpos, filmes, linhas = [], [], []
    for arq in arquivos:
        cabecalho, _, corpo = arq.read_bytes().partition(b"\n")
        if not corpo.endswith(b"\n"):
            corpo += b"\n"
        filmes.append(int(cabecalho.rstrip(b":\r")))
        linhas.append(corpo.count(b"\n"))
        corpos.append(corpo)

    tabela = pacsv.read_csv(
        io.BytesIO(b"".join(corpos)),
        read_options=pacsv.ReadOptions(column_names=["usuario_original", "nota", "data"]),
        convert_options=pacsv.ConvertOptions(
            column_types={"usuario_original": pa.int32(), "nota": pa.int8(), "data": pa.date32()}
        ),
    )
    dia = tabela["data"].cast(pa.int32()).to_numpy() - _DIA_ZERO_EPOCH
    filme = np.repeat(np.array(filmes, dtype=np.int16), linhas)
    assert len(filme) == tabela.num_rows, "contagem de linhas não bate com o CSV lido"
    return pa.table({
        "filme": filme,
        "usuario_original": tabela["usuario_original"],
        "nota": tabela["nota"],
        "dia": dia.astype(np.int16),
    })


def converter_treino(tamanho_bloco: int = 500, verbose: bool = True) -> dict:
    """Converte ``data/raw/training_set/`` em ``data/processed/completo/avaliacoes.parquet``.

    Lê em blocos para usar pouca memória (cabe em máquinas com 2 GB de RAM). Faz duas
    passagens: a primeira grava com o ID original do usuário e marca quais IDs existem;
    a segunda troca o ID original pelo índice contíguo ``u``.

    Devolve um dicionário com contagens e verificações (duplicatas, notas fora de 1–5, datas).
    """
    arquivos = sorted((RAW / "training_set").glob("mv_*.txt"))
    assert len(arquivos) == N_FILMES, f"esperava {N_FILMES} arquivos, achei {len(arquivos)}"
    destino = pasta("completo")
    destino.mkdir(parents=True, exist_ok=True)
    temporario = destino / "_avaliacoes_ids_originais.parquet"

    existe = np.zeros(MAX_USUARIO_ORIGINAL + 1, dtype=bool)
    resumo = {"avaliacoes": 0, "duplicatas": 0, "notas_invalidas": 0, "dia_min": 10**9, "dia_max": -1}
    escritor = None
    try:
        for inicio in range(0, len(arquivos), tamanho_bloco):
            bloco = _ler_bloco(arquivos[inicio:inicio + tamanho_bloco])
            filme = bloco["filme"].to_numpy()
            usuario = bloco["usuario_original"].to_numpy()
            nota = bloco["nota"].to_numpy()
            dia = bloco["dia"].to_numpy()

            # duplicatas só podem ocorrer dentro do mesmo filme, e cada filme está inteiro no bloco
            chave = filme.astype(np.int64) * (MAX_USUARIO_ORIGINAL + 1) + usuario
            resumo["duplicatas"] += len(chave) - len(np.unique(chave))
            resumo["notas_invalidas"] += int(((nota < 1) | (nota > 5)).sum())
            resumo["dia_min"] = min(resumo["dia_min"], int(dia.min()))
            resumo["dia_max"] = max(resumo["dia_max"], int(dia.max()))
            resumo["avaliacoes"] += bloco.num_rows
            existe[usuario] = True

            if escritor is None:
                escritor = pq.ParquetWriter(temporario, bloco.schema)
            escritor.write_table(bloco)
            if verbose:
                lidos = min(inicio + tamanho_bloco, len(arquivos))
                print(f"  lidos {lidos:>6,} arquivos, {resumo['avaliacoes']:>12,} avaliações", end="\r")
    finally:
        if escritor is not None:
            escritor.close()

    # índice contíguo: u = posição do ID original entre os IDs existentes (ordem crescente)
    mapa = np.full(MAX_USUARIO_ORIGINAL + 1, -1, dtype=np.int32)
    ids = np.flatnonzero(existe).astype(np.int32)
    mapa[ids] = np.arange(len(ids), dtype=np.int32)
    pq.write_table(pa.table({"u": np.arange(len(ids), dtype=np.int32), "usuario_original": ids}),
                   destino / "usuarios.parquet")

    escritor = None
    try:
        with pq.ParquetFile(temporario) as arquivo_tmp:
            for g in range(arquivo_tmp.num_row_groups):
                t = arquivo_tmp.read_row_group(g)
                final = pa.table({
                    "u": mapa[t["usuario_original"].to_numpy()],
                    "i": (t["filme"].to_numpy() - 1).astype(np.int16),
                    "nota": t["nota"],
                    "dia": t["dia"],
                })
                if escritor is None:
                    escritor = pq.ParquetWriter(destino / "avaliacoes.parquet", final.schema)
                escritor.write_table(final)
    finally:
        if escritor is not None:
            escritor.close()
    temporario.unlink()

    resumo["usuarios"] = len(ids)
    resumo["filmes"] = len(arquivos)
    _salvar_resumo(resumo)
    if verbose:
        print()
    return resumo


def _salvar_resumo(novos: dict) -> None:
    """Acrescenta verificações a ``data/processed/completo/resumo_conversao.json``."""
    arq = pasta("completo") / "resumo_conversao.json"
    resumo = json.loads(arq.read_text()) if arq.exists() else {}
    resumo.update(novos)
    arq.write_text(json.dumps(resumo, indent=2, ensure_ascii=False))


def resumo_conversao() -> dict:
    """Verificações gravadas durante a conversão (contagens, duplicatas, probe)."""
    return json.loads((pasta("completo") / "resumo_conversao.json").read_text())


def ler_titulos() -> pd.DataFrame:
    """Lê ``movie_titles.txt``: colunas filme, ano (pode faltar), titulo.

    Alguns títulos têm vírgula, então só as duas primeiras vírgulas separam campos.
    """
    linhas = (RAW / "movie_titles.txt").read_text(encoding="latin-1").splitlines()
    partes = [linha.split(",", 2) for linha in linhas]
    df = pd.DataFrame(partes, columns=["filme", "ano", "titulo"])
    df["filme"] = df["filme"].astype(np.int16)
    df["ano"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int16")  # "NULL" vira <NA>
    return df


def ler_probe() -> pd.DataFrame:
    """Lê ``probe.txt``: colunas filme, usuario_original (sem nota; a nota está no treino)."""
    filmes, usuarios = [], []
    filme = None
    with open(RAW / "probe.txt", "rb") as f:
        for linha in f:
            linha = linha.strip()
            if linha.endswith(b":"):
                filme = int(linha[:-1])
            elif linha:
                filmes.append(filme)
                usuarios.append(int(linha))
    return pd.DataFrame({"filme": np.array(filmes, dtype=np.int16),
                         "usuario_original": np.array(usuarios, dtype=np.int32)})


def preparar_completo(verbose: bool = True) -> dict:
    """Gera ``filmes.parquet`` e ``probe.parquet`` do conjunto completo (depois de ``converter_treino``).

    O probe ganha nota e dia procurando cada par no treino, filme a filme, para caber em pouca memória.
    """
    destino = pasta("completo")
    titulos = ler_titulos()
    titulos.insert(0, "i", (titulos["filme"] - 1).astype(np.int16))
    titulos.to_parquet(destino / "filmes.parquet", index=False)

    usuarios = pd.read_parquet(destino / "usuarios.parquet")
    mapa = np.full(MAX_USUARIO_ORIGINAL + 1, -1, dtype=np.int32)
    mapa[usuarios["usuario_original"].to_numpy()] = usuarios["u"].to_numpy()

    probe = ler_probe()
    probe_u = mapa[probe["usuario_original"].to_numpy()]
    probe_i = (probe["filme"].to_numpy() - 1).astype(np.int16)
    conhecido = probe_u >= 0                      # -1 = usuário fora do treino (não acontece no Netflix)
    chave_probe = probe_i[conhecido].astype(np.int64) * N_USUARIOS + probe_u[conhecido]

    # procura os pares do probe no treino, por grupos de linhas do Parquet
    achados = []
    with pq.ParquetFile(destino / "avaliacoes.parquet") as arquivo:
        for g in range(arquivo.num_row_groups):
            t = arquivo.read_row_group(g)
            i = t["i"].to_numpy()
            u = t["u"].to_numpy()
            chave = i.astype(np.int64) * N_USUARIOS + u
            marca = np.isin(chave, chave_probe)
            if marca.any():
                achados.append(pd.DataFrame({"u": u[marca], "i": i[marca],
                                             "nota": t["nota"].to_numpy()[marca],
                                             "dia": t["dia"].to_numpy()[marca]}))
    probe_final = pd.concat(achados, ignore_index=True)
    probe_final.to_parquet(destino / "probe.parquet", index=False)

    resumo = {
        "probe_pares": len(probe),
        "probe_usuarios_desconhecidos": int((probe_u < 0).sum()),
        "probe_achados_no_treino": len(probe_final),
        "probe_usuarios": int(probe_final["u"].nunique()),
        "filmes_sem_ano": int(titulos["ano"].isna().sum()),
    }
    _salvar_resumo(resumo)
    if verbose:
        print(resumo)
    return resumo


# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------

def carregar(conjunto: str = "amostra", tabela: str = "avaliacoes", colunas: list[str] | None = None) -> pd.DataFrame:
    """Carrega uma tabela de um conjunto (``avaliacoes``, ``probe``, ``usuarios``, ``filmes``)."""
    return pd.read_parquet(pasta(conjunto) / f"{tabela}.parquet", columns=colunas)


def dimensoes(conjunto: str = "amostra") -> tuple[int, int]:
    """(número de usuários, número de filmes) do conjunto."""
    p = pasta(conjunto)
    return (pq.read_metadata(p / "usuarios.parquet").num_rows,
            pq.read_metadata(p / "filmes.parquet").num_rows)


# ---------------------------------------------------------------------------
# Amostra de desenvolvimento
# ---------------------------------------------------------------------------

def criar_amostra(n_usuarios: int = 10_000, n_filmes: int = 4_000, semente: int = 42) -> dict:
    """Cria ``data/processed/amostra/``: usuários sorteados e os filmes mais avaliados entre eles.

    Serve só para escrever e testar código rápido (e caber em máquinas com pouca RAM).
    Nenhum resultado do relatório deve vir da amostra.
    """
    origem, destino = pasta("completo"), pasta("amostra")
    destino.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(semente)
    n_total, _ = dimensoes("completo")
    escolhidos = np.zeros(n_total, dtype=bool)
    escolhidos[rng.choice(n_total, size=n_usuarios, replace=False)] = True

    partes = []
    with pq.ParquetFile(origem / "avaliacoes.parquet") as arquivo:
        for g in range(arquivo.num_row_groups):
            t = arquivo.read_row_group(g).to_pandas()
            partes.append(t[escolhidos[t["u"].to_numpy()]])
    av = pd.concat(partes, ignore_index=True)

    contagem = av["i"].value_counts()
    filmes_mantidos = np.sort(contagem.index[:n_filmes].to_numpy())
    av = av[av["i"].isin(filmes_mantidos)]

    # reindexa u e i para 0..n-1 dentro da amostra
    usuarios_mantidos = np.sort(av["u"].unique())
    novo_u = np.full(n_total, -1, dtype=np.int32)
    novo_u[usuarios_mantidos] = np.arange(len(usuarios_mantidos), dtype=np.int32)
    novo_i = np.full(N_FILMES, -1, dtype=np.int16)
    novo_i[filmes_mantidos] = np.arange(len(filmes_mantidos), dtype=np.int16)

    def reindexar(df: pd.DataFrame) -> pd.DataFrame:
        df = df[(novo_u[df["u"].to_numpy()] >= 0) & (novo_i[df["i"].to_numpy()] >= 0)].copy()
        df["u"] = novo_u[df["u"].to_numpy()]
        df["i"] = novo_i[df["i"].to_numpy()]
        return df.reset_index(drop=True)

    reindexar(av).to_parquet(destino / "avaliacoes.parquet", index=False)
    reindexar(pd.read_parquet(origem / "probe.parquet")).to_parquet(destino / "probe.parquet", index=False)

    usuarios = pd.read_parquet(origem / "usuarios.parquet").iloc[usuarios_mantidos]
    usuarios = usuarios.assign(u=np.arange(len(usuarios), dtype=np.int32))
    usuarios.to_parquet(destino / "usuarios.parquet", index=False)
    filmes = pd.read_parquet(origem / "filmes.parquet").iloc[filmes_mantidos]
    filmes = filmes.assign(i=np.arange(len(filmes), dtype=np.int16))
    filmes.to_parquet(destino / "filmes.parquet", index=False)

    return {"usuarios": len(usuarios), "filmes": len(filmes),
            "avaliacoes": int(pq.read_metadata(destino / "avaliacoes.parquet").num_rows),
            "probe": int(pq.read_metadata(destino / "probe.parquet").num_rows)}
