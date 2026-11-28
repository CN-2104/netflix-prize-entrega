# Modern Netflix Prize: recomendadores clássicos

Projeto final de **SME0828 — Introdução à Ciência de Dados** (ICMC-USP, Prof. Francisco Rodrigues), 2º semestre de 2026.

**Integrantes:** Christyan Nantes · Giovanna Noventa · Pedro Mantovani

## Pergunta

Vinte anos depois do Netflix Prize, os recomendadores neurais "modernos" recomendam melhor que os métodos clássicos de filtragem colaborativa nos mesmos dados? E, se sim, por quê: pela arquitetura neural ou pela informação extra que usam (a ordem das avaliações)?

Esta entrega é a primeira fase: os **cinco métodos clássicos** (item-KNN, EASE, PureSVD, ALS explícito e iALS), avaliados no conjunto completo com o protocolo que os neurais vão usar depois. Métrica principal: NDCG@10 com ranking sobre os 17.770 filmes.

## Os dois notebooks

| Ordem | Notebook | O que faz |
|---|---|---|
| 1 | [`notebooks/dados_preparacao_e_divisao.ipynb`](notebooks/dados_preparacao_e_divisao.ipynb) | baixa o conjunto do Kaggle, confere, converte para Parquet e divide em treino, validação e teste. Autocontido. ~5 min, ~6 GB de RAM e ~6 GB de disco |
| 2 | [`notebooks/relatorio_final.ipynb`](notebooks/relatorio_final.ipynb) | o relatório: dados, os cinco modelos (o que são, treino, inferência e avaliação) e a comparação. Carrega os modelos já treinados em GPU, sem retreinar |

A licença do Netflix Prize proíbe redistribuir os dados, por isso o notebook 1 precisa ser executado antes: ele deixa em `data/processed/completo/` tudo o que o relatório lê. Os modelos treinados ficam no dataset público do Kaggle [`cn2104/netflix-completo-modelos`](https://www.kaggle.com/datasets/cn2104/netflix-completo-modelos), e o relatório baixa sozinho os que faltarem (detalhes em [`docs/checkpoints.md`](docs/checkpoints.md)).

## Como rodar

```bash
git clone https://github.com/CN-2104/netflix-prize-entrega.git
cd netflix-prize-entrega
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/
```

Use Python 3.11 ou superior. Abra e execute os notebooks na ordem da tabela. O Kaggle pode pedir login para o download: veja a seção A.1 do notebook 1.

Testes do código de `src/`, sem baixar dados (fixtures sintéticas):

```bash
NETFLIX_GPU=0 PYTHONPATH=src python -m unittest discover -s tests -v
```

## Organização

```
notebooks/   os dois notebooks da entrega
src/netflix/ código usado pelo relatório: leitura, divisão, métricas, modelos e checkpoints
docs/        hipóteses, decisões, dados, limitações, checkpoints e referências
docs/figuras/ figuras e animações usadas no relatório
scripts/     download alternativo (Internet Archive) e geração da animação do ALS
tests/       testes do código de src/
data/        fora do git (licença); só data/README.md é versionado
```

## Dados e licença

Usamos o conjunto do Netflix Prize para fins de pesquisa acadêmica, conforme a licença original. Este projeto não tem relação com a Netflix nem é endossado por ela. A licença proíbe redistribuir os dados, por isso eles não estão no repositório.
