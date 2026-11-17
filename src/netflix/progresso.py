"""Mensagens de progresso que aparecem ao vivo, mesmo com o notebook rodando em segundo plano.

``log(msg)`` imprime no notebook e, se a variável NETFLIX_PROGRESSO apontar para um arquivo
(o scripts/rodar_notebooks.py faz isso), acrescenta a linha nele; o script mostra esse arquivo
enquanto o notebook roda.
"""
from __future__ import annotations

import os
import time


def log(msg: str) -> None:
    linha = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(linha, flush=True)
    caminho = os.environ.get("NETFLIX_PROGRESSO")
    if caminho:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write(linha + "\n")
