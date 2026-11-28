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
| 2 | [`notebooks/relatorio_final.ipynb`](notebooks/relatorio_final.ipynb) | o relatório: dados, os cinco modelos (o que são, treino, inferência e avaliação) e a comparação. Os modelos foram treinados em GPU; o relatório só os carrega e roda a inferência na CPU (não precisa de GPU), sem retreinar. ~3–5 min em CPU, ~6–8 GB de RAM e ~1,6 GB de download |

A licença do Netflix Prize proíbe redistribuir os dados, por isso o notebook 1 precisa ser executado antes: ele deixa em `data/processed/completo/` tudo o que o relatório lê. Os modelos treinados ficam no dataset público do Kaggle [`cn2104/netflix-completo-modelos`](https://www.kaggle.com/datasets/cn2104/netflix-completo-modelos), e o relatório baixa sozinho os que faltarem. Ao fim dos dois notebooks, o uso total de disco fica em torno de **9 GB** (~2,1 GB em `data/raw/`, ~2,8 GB em `data/processed/` com os checkpoints e ~3,8 GB no cache do `kagglehub` em `~/.cache/kagglehub/`, que pode ser apagado depois).

## Como rodar

Linux / macOS:

```bash
git clone https://github.com/CN-2104/netflix-prize-entrega.git
cd netflix-prize-entrega
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Windows (PowerShell):

```powershell
git clone https://github.com/CN-2104/netflix-prize-entrega.git
cd netflix-prize-entrega
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass   # só nesta sessão; libera o Activate.ps1
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab
```

*(Se preferir não ativar o ambiente no Windows, troque `python` por `.\.venv\Scripts\python.exe` nos dois últimos comandos.)*

Use Python 3.11 ou superior. Inicie o Jupyter na raiz do repositório (para que as figuras em `docs/figuras/` apareçam no relatório), abra os notebooks em `notebooks/` e execute-os na ordem da tabela. O Kaggle pode pedir login para o download: veja a seção A.1 do notebook 1.

## Organização

```
notebooks/   os dois notebooks da entrega
src/netflix/ código usado pelo relatório: leitura, divisão, métricas, modelos e checkpoints
docs/figuras/ figuras e animações usadas no relatório
data/        fora do git (licença); só data/README.md é versionado
```

## Dados e licença

Usamos o conjunto do Netflix Prize para fins de pesquisa acadêmica, conforme a licença original. Este projeto não tem relação com a Netflix nem é endossado por ela. A licença proíbe redistribuir os dados, por isso eles não estão no repositório.
