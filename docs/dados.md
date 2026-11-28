# Dados: Netflix Prize (2006)

## Como obter

```bash
bash scripts/baixar_dados.sh
```

O script baixa `nf_prize_dataset.tar.gz` do [Internet Archive](https://archive.org/details/nf_prize_dataset.tar), confere o MD5 do pacote e o de cada arquivo (valores publicados no README original), e extrai tudo em `data/raw/`. Leva cerca de 1 minuto depois do download. Ocupa ~2,1 GB.

### Alternativa: Kaggle

O mesmo conjunto está no Kaggle em [`netflix-inc/netflix-prize-data`](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data) (~700 MB). O jeito mais simples é rodar a parte A do notebook [`notebooks/dados_preparacao_e_divisao.ipynb`](../notebooks/dados_preparacao_e_divisao.ipynb): ela baixa, confere e deixa `data/raw/` igual ao do script acima.

A diferença está só no empacotamento. As avaliações vêm juntas em `combined_data_1.txt` … `combined_data_4.txt`, e não em 17.770 arquivos. Os títulos vêm como `movie_titles.csv`. `movie_titles`, `probe` e `qualifying` têm o mesmo MD5 dos originais (conferido em 16/11/2026). O notebook corta os `combined_data` em `training_set/mv_*.txt`.

O Kaggle pode pedir login. Para isso, crie um token em *kaggle.com → Settings → API → Create New Token* e use `kagglehub.login()`, as variáveis `KAGGLE_USERNAME`/`KAGGLE_KEY` (no Colab, em *Secrets*) ou o arquivo `~/.kaggle/kaggle.json`.

Formas de baixar (depois, rode o notebook com `ZIP_LOCAL` apontando para o zip):

```python
# kagglehub (pip install kagglehub): devolve a pasta já descompactada
import kagglehub
path = kagglehub.dataset_download("netflix-inc/netflix-prize-data")
print("Path to dataset files:", path)
```

```bash
# Kaggle CLI (pip install kaggle)
kaggle datasets download netflix-inc/netflix-prize-data -p data/

# cURL (a API exige usuário e chave)
curl -L -u "$KAGGLE_USERNAME:$KAGGLE_KEY" -o data/netflix-prize-data.zip \
  https://www.kaggle.com/api/v1/datasets/download/netflix-inc/netflix-prize-data
```

O Kaggle também oferece [Croissant](https://mlcommons.org/croissant/) (`mlcroissant`) e um servidor MCP (`https://www.kaggle.com/mcp`). Nenhum dos dois serve aqui: o Croissant carrega os registros direto num DataFrame, o que não cabe na memória com 100 milhões de linhas, e o MCP só dispara o mesmo download.

## Conteúdo (conferido em 16/11/2026)

| Arquivo | Formato | Tamanho |
|---|---|---|
| `training_set/mv_0000001.txt` … `mv_0017770.txt` | 1ª linha `MovieID:`; depois `CustomerID,Rating,Date` | 17.770 arquivos, **100.480.507** avaliações |
| `movie_titles.txt` | `MovieID,YearOfRelease,Title` | 17.770 filmes |
| `probe.txt` | `MovieID:` seguido de `CustomerID` | 1.408.395 pares (já incluídos no treino) |
| `qualifying.txt` | `MovieID:` seguido de `CustomerID,Date` | 2.817.131 pares, **sem notas** (não serve para avaliar) |
| `README`, `rmse.pl` | documentação original | — |

- **Usuários:** 480.189, com IDs entre 1 e 2.649.429 (com lacunas). É preciso reindexar para 0…n−1.
- **Notas:** inteiras, de 1 a 5.
- **Datas:** só o dia (`AAAA-MM-DD`), de **1999-11-11 a 2005-12-31** nos arquivos de treino. O README original diz "outubro de 1998", mas não há avaliações antes de novembro de 1999.
- **Metadados:** só título e ano (o ano pode ser o do DVD). Não há gêneros.
- Os títulos são ASCII, mas alguns contêm vírgula: separe só nas duas primeiras vírgulas.

## Pontos de atenção

- **Memória.** 100 milhões de linhas com o `int64` padrão do pandas ocupam ~3,2 GB, com pico de 6–8 GB na leitura. Com `int32` (usuário), `int16` (filme), `int8` (nota) e data como dias desde 1999-11-11 (`int16`), cabe em ~1 GB. Ler uma vez e salvar em Parquet.
- **Amostra de desenvolvimento.** Para escrever e testar código, usar uma amostra fixa (semente) de ~10 mil usuários. Os resultados do relatório vêm do conjunto completo.
- **O conjunto `probe`.** São avaliações recentes de cada usuário, escolhidas pela Netflix para imitar o teste oficial. Servem de referência histórica: o RMSE do Cinematch no probe era 0,9474. Opção de divisão a discutir na etapa 3.

## Licença (resumo do README original)

Uso permitido para pesquisa, com estas condições: não dizer nem sugerir endosso da Netflix; citar o uso do conjunto em publicações; **não redistribuir os dados sem permissão**; não usar comercialmente. Por isso os dados não entram no git: cada integrante baixa a própria cópia.
