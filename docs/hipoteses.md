# Hipóteses possíveis

> **Nada aqui está decidido.** O projeto vai em duas fases: primeiro os algoritmos clássicos, depois os novos. A hipótese principal será escolhida desta lista (ou de outra que surgir) **antes de rodar no conjunto de teste**, para não ajustar a hipótese ao resultado.

## Ordem do trabalho

| Fase | Modelos | Hipóteses que já dá para testar |
|---|---|---|
| **1 · Clássicos** | popularidade, médias, item-KNN, SVD/ALS, EASE | A, B, C (e F só com clássicos) |
| **2 · Novos** | NCF, SASRec (LightGCN opcional) | D, E, F completa, G |

## O que cada modelo usa do histórico

Ajuda a ler as hipóteses: cada modelo aproveita uma parte diferente da mesma informação.

| Modelo | O que usa |
|---|---|
| Popularidade | quantas vezes cada filme foi avaliado |
| item-KNN, EASE | quais filmes aparecem juntos nos históricos |
| SVD/ALS | a matriz usuário × filme resumida em vetores; nota = produto escalar |
| NCF | a mesma matriz; troca o produto escalar por uma rede neural (MLP) |
| SASRec | a **ordem** dos últimos filmes avaliados |

---

## Fase 1: só com os clássicos

### A · Prever a nota bem ≠ recomendar bem

**Enunciado.** O melhor modelo em RMSE (o critério do Netflix Prize) não é o melhor em NDCG@10 (recomendação top-10).

- **Por quê:** RMSE mede o erro em filmes que o usuário **já escolheu** avaliar; o top-10 precisa ordenar **todos** os filmes. Cremonesi et al. (2010), usando o próprio Netflix, viram que algoritmos otimizados para RMSE não eram os melhores no top-N, e que um SVD simples (PureSVD) ia melhor nessa tarefa.
- **Teste:** ranking dos modelos por RMSE vs. por NDCG@10, no mesmo split.
- **Trade-offs:** barata (só clássicos) e com boa história ("o prêmio otimizava a métrica errada?"). Risco: alguns modelos (popularidade, EASE) não preveem nota; a comparação de RMSE fica só entre médias, KNN e SVD.

### B · Clássicos simples bem ajustados são difíceis de bater

**Enunciado.** EASE (um modelo linear com fórmula fechada) fica entre os melhores em NDCG@10, perto ou acima do SVD/ALS.

- **Por quê:** Steck (2019) mostrou isso no próprio Netflix; Ferrari Dacrema et al. (2019) acharam o mesmo padrão em vários artigos.
- **Trade-offs:** barata e serve de linha de base forte para a fase 2. Risco: é quase replicação; o interesse está em confirmar com nossa divisão por tempo.

### C · Viés de popularidade

**Enunciado.** Os modelos clássicos recomendam filmes bem mais populares que a média da base, e um re-ranking reduz esse viés perdendo pouco NDCG.

- **Teste:** popularidade média das recomendações vs. da base; cobertura do catálogo; curva NDCG × cobertura com o re-ranking.
- **Trade-offs:** atende à etapa 7 do enunciado (melhoria) e aos desafios de desbalanceamento. Risco: "perder pouco" precisa de um limite definido antes (ex.: até 5% de NDCG).

---

## Fase 2: com os modelos novos

### D · A ordem ajuda (SASRec × clássicos)

**Enunciado.** O SASRec tem NDCG@10 maior que o **melhor** clássico.

- **Por quê:** só ele lê o histórico como sequência. Se o próximo filme depende dos últimos (continuações, fases), só ele aproveita.
- **Teste:** por usuário, d(u) = NDCG(SASRec) − NDCG(melhor clássico); IC de 95% por bootstrap acima de 0.
- **Trade-offs:** ~30–40 min por treino em T4 (estimativa) contra minutos em CPU. Datas só por dia: a ordem dentro do mesmo dia é desconhecida. Em 2005 muitos avaliavam vários filmes de uma vez, então a "ordem" pode ser da sessão de avaliação, não do que foi assistido.

### E · A rede neural sozinha não ajuda (NCF × SVD/ALS)

**Enunciado.** O NCF **não** supera um SVD/ALS bem ajustado.

- **Por quê:** os dois veem a mesma informação; só muda o produto escalar por uma MLP. Rendle et al. (2020) mostraram que a MLP tem dificuldade até para aprender um produto escalar.
- **Teste:** margem prática fixada antes (ex.: ±0,005 de NDCG); IC de NCF − SVD inteiro abaixo de +0,005.
- **Trade-offs:** resultado "negativo", mas bem fundamentado. Exige o mesmo orçamento de ajuste para os dois. NCF precisa de GPU (~20 min por treino em T4, estimativa).

### F · Usuários com pouco histórico (cold start)

**Enunciado.** A vantagem dos modelos mais complexos diminui (ou some) para usuários com poucas avaliações.

- **Teste:** repetir as comparações em três grupos por número de avaliações no treino: até 20, 21–100, mais de 100 (cortes a confirmar na análise exploratória).
- **Trade-offs:** vale para qualquer outra hipótese, quase sem custo extra. Na fase 1 já dá para fazer entre clássicos (ex.: item-KNN × SVD × EASE por grupo).

### G · Mudança no tempo

**Enunciado.** Modelos treinados até uma data pioram em períodos mais distantes do treino, e o efeito é diferente entre modelos.

- **Por quê:** Koren (2009) mostrou mudanças nas notas ao longo do tempo no próprio Netflix (conferir o detalhe antes de citar).
- **Trade-offs:** exige divisão global por data, diferente da divisão por usuário; mais trabalho. Boa como extensão se sobrar tempo.

---

## Regras para qualquer hipótese escolhida

- Mesma divisão treino/validação/teste para todos os modelos.
- Ranking sobre **todos** os 17.770 filmes, sem amostrar negativos (Krichene; Rendle, 2020).
- Ajuste de hiperparâmetros só na validação; teste usado **uma vez**, no fim.
- "Não encontramos diferença" não é "são iguais": se a hipótese for de igualdade, fixar a margem antes.
- Sementes e configurações de cada rodada registradas.
