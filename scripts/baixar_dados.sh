#!/usr/bin/env bash
# Baixa o conjunto original do Netflix Prize (2006), confere os MD5 e extrai em data/raw/.
# Uso: bash scripts/baixar_dados.sh        (da raiz do repositório; funciona no Linux, macOS e Colab)
#
# A licença do conjunto proíbe redistribuição, por isso os dados não ficam no git:
# cada integrante baixa a própria cópia. Ver docs/dados.md.
set -euo pipefail

URL="https://archive.org/download/nf_prize_dataset.tar/nf_prize_dataset.tar.gz"
MD5_ARQUIVO="a8f23d2d76461211c6b4c0ca6df2547d"   # informado pelo archive.org

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
DESTINO="$RAIZ/data/raw"
PACOTE="$RAIZ/data/nf_prize_dataset.tar.gz"
mkdir -p "$DESTINO"

md5_de() {  # md5sum no Linux, md5 -q no macOS
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi
}

confere() {  # confere <arquivo> <md5 esperado>
  local obtido; obtido="$(md5_de "$1")"
  if [[ "$obtido" != "$2" ]]; then
    echo "ERRO: MD5 de $1 é $obtido, esperado $2" >&2; exit 1
  fi
  echo "ok  $(basename "$1")"
}

if [[ ! -f "$PACOTE" ]]; then
  echo "Baixando ~700 MB de $URL"
  curl -L --fail --retry 3 -o "$PACOTE.part" "$URL"
  mv "$PACOTE.part" "$PACOTE"
fi
confere "$PACOTE" "$MD5_ARQUIVO"

echo "Extraindo para $DESTINO"
tar -xzf "$PACOTE" -C "$DESTINO" --strip-components=1

# MD5 publicados no README original do conjunto
confere "$DESTINO/movie_titles.txt"  d2b86d3d9ba8b491d62a85c9cf6aea39
confere "$DESTINO/probe.txt"         ed843ae92adbc70db64edbf825024514
confere "$DESTINO/qualifying.txt"    88be8340ad7b3c31dfd7b6f87e7b9022
confere "$DESTINO/training_set.tar"  0098ee8997ffda361a59bc0dd1bdad8b

echo "Extraindo training_set.tar (17.770 arquivos, ~2 GB)"
tar -xf "$DESTINO/training_set.tar" -C "$DESTINO"
rm "$DESTINO/training_set.tar"

n=$(find "$DESTINO/training_set" -name 'mv_*.txt' | wc -l | tr -d ' ')
[[ "$n" == "17770" ]] || { echo "ERRO: esperava 17770 arquivos de filme, achei $n" >&2; exit 1; }
echo "Pronto: $n arquivos em $DESTINO/training_set/"
echo "Pode apagar $PACOTE se quiser liberar espaço."
