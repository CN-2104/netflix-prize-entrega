# Checkpoints dos modelos (conjunto completo)

Os modelos treinados no conjunto **completo** ficam num **dataset privado do Kaggle**, e não no Git, por dois motivos:

- a licença do Netflix Prize proíbe redistribuir os dados, e os pesos são derivados direto das avaliações;
- vários arquivos passam do limite de 100 MB do GitHub.

Dataset: [`cn2104/netflix-completo-modelos`](https://www.kaggle.com/datasets/cn2104/netflix-completo-modelos) (privado; peça acesso ao dono da conta).

## Conteúdo

Os arquivos foram gerados pelo mesmo código do [`06_treino_modelos`](../notebooks/06_treino_modelos.ipynb), com as configurações escolhidas em `05_melhores_configs.json` do completo. O treino rodou no Kaggle com 2× T4, uma base de treino em cada GPU.

| Pasta | Base de treino | Uso |
| --- | --- | --- |
| `treino/` | só o treino | inferência e comparação na validação |
| `treino_final/` | treino + validação | avaliação única no teste (`probe`) |

Treino em 20/11/2026, no Kaggle (job de 76 min). O conjunto tem 480.189 usuários × 17.770 filmes. A base `treino` tem 97.652.770 avaliações e a `treino_final` tem 99.072.112.

| Arquivo | Configuração | Tamanho | Treino `treino` / `treino_final` (s) |
| --- | --- | ---: | ---: |
| `Popularidade.npz` | `Popularidade(nota_minima=1)` | 0,1 MB | 0,8 / 1,1 |
| `Vieses.npz` | `Vieses(reg_filme=25.0, reg_usuario=10.0, iteracoes=3)` | 4,0 MB | 11,9 / 11,9 |
| `ItemKNN.npz` | `ItemKNN(k=20, encolhimento=0)` | 6,9 MB | 81,4 / 79,4 |
| `PureSVD.npz` | `PureSVD(fatores=100, semente=42)` | 7,1 MB | 60,1 / 52,6 |
| `EASE.npz` | `EASE(reg=200)` | 1.263 MB | 7,7 / 6,7 |
| `ALSExplicito.npz` | `ALSExplicito(fatores=50, reg=0.05, iteracoes=10, semente=42)` | 103,6 MB | 417,7 / 373,1 |
| `IALS.npz` | `IALS(fatores=128, reg=0.05, alpha=1, iteracoes=15, semente=42)` | 255,0 MB | 3.881 / 3.238 |

O total é de 3,1 GB nas duas pastas. As configurações do completo diferem das da amostra em três modelos: EASE, ALS explícito e iALS.

Cada `.npz` guarda em `__meta__` a classe, a configuração, o conjunto, a base de treino, as dimensões e a data de treino. Para ver esses metadados:

```python
from netflix import modelos as M
M.listar_modelos("completo", "treino")
```

## Como baixar

É preciso ter a CLI ou o `kagglehub` autenticados com uma conta que tenha acesso ao dataset. Para isso, use um token em `~/.kaggle/` ou as variáveis `KAGGLE_USERNAME` e `KAGGLE_KEY`.

```bash
# pela CLI, a partir da raiz do repositório
kaggle datasets download cn2104/netflix-completo-modelos --unzip \
    -p data/processed/completo/modelos/
```

```python
# pelo kagglehub (já está em requirements.txt)
import shutil, kagglehub
origem = kagglehub.dataset_download("cn2104/netflix-completo-modelos")
shutil.copytree(origem, "data/processed/completo/modelos", dirs_exist_ok=True)
```

No fim, os arquivos devem ficar assim:

```
data/processed/completo/modelos/
├── treino/        ItemKNN.npz, EASE.npz, ...
└── treino_final/  ItemKNN.npz, EASE.npz, ...
```

Com os arquivos no lugar, os notebooks de inferência carregam os modelos sem treinar de novo. Isso vale para o `07_inferencia_e_teste` e para a seção de inferência do item-KNN, com `CONJUNTO = "completo"`. Para recriar os arquivos, rode o `06_treino_modelos` com o mesmo `CONJUNTO` e a mesma `BASE_TREINO`.

Os checkpoints da **amostra** são pequenos e não vão para o dataset. Eles são gerados em poucos minutos pelo próprio `06`.
