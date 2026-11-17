# data/

Fora do git: a licença do Netflix Prize proíbe redistribuir os dados.

Para preencher esta pasta, rode da raiz do repositório:

```bash
bash scripts/baixar_dados.sh
```

Ou baixe pelo Kaggle rodando `notebooks/00_dados.ipynb` (dá o mesmo resultado).

Resultado: `data/raw/` com `training_set/` (17.770 arquivos), `movie_titles.txt`, `probe.txt`, `qualifying.txt` e o README original. Os Parquet gerados no passo 1 também ficam aqui (`data/processed/`). Ver `docs/dados.md`.
