# data/

Fora do git: a licença do Netflix Prize proíbe redistribuir os dados.

Para preencher esta pasta, execute [`notebooks/dados_preparacao_e_divisao.ipynb`](../notebooks/dados_preparacao_e_divisao.ipynb). Ele baixa o conjunto do Kaggle e gera:

- `data/raw/`: `training_set/` (17.770 arquivos), `movie_titles.txt`, `probe.txt`, `qualifying.txt` e o README original;
- `data/processed/completo/`: as avaliações em Parquet e a divisão treino/validação/teste (`divisao/`), lidas pelo relatório;
- `data/processed/amostra/`: amostra de 10 mil usuários, só para desenvolvimento.

Alternativa sem Kaggle: `bash scripts/baixar_dados.sh` baixa o pacote original do Internet Archive para `data/raw/`. Ver [`docs/dados.md`](../docs/dados.md).
