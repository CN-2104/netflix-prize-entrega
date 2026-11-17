# Hipóteses

> Rascunho para aprovação da equipe. Depois de aprovado, só muda com registro do motivo (não ajustar a hipótese ao resultado).

## Ideia central

Todos os modelos recebem o mesmo histórico de avaliações, mas cada um **usa uma parte diferente** dele. As duas hipóteses separam duas explicações possíveis para um modelo novo ganhar: ele usa **mais informação** (H1) ou tem uma **arquitetura melhor** (H2).

| Modelo | O que usa do histórico |
|---|---|
| Popularidade | quantas vezes cada filme foi avaliado |
| item-KNN, EASE | quais filmes aparecem juntos nos históricos |
| SVD/ALS | a matriz usuário × filme, resumida em vetores; nota = produto escalar |
| NCF | a mesma matriz; troca o produto escalar por uma rede neural (MLP) |
| SASRec | a **ordem** dos últimos filmes avaliados |

## H1 — a ordem ajuda: SASRec supera os clássicos

**Enunciado.** O SASRec tem NDCG@10 maior que o **melhor** modelo clássico (item-KNN, SVD/ALS ou EASE).

**Por que esperamos isso.** Os clássicos tratam o histórico como um conjunto sem ordem. O SASRec lê a sequência e pode aprender que, depois de *O Senhor dos Anéis 2*, vem o 3. Se o próximo filme depende dos últimos, só ele aproveita esse sinal.

**Como decidir.** Para cada usuário de teste, d(u) = NDCG@10(SASRec) − NDCG@10(melhor clássico). Bootstrap sobre usuários dá a média de d com IC de 95%.
- Confirmada: IC inteiro acima de 0.
- Refutada: IC inteiro abaixo de 0.
- Inconclusiva: IC contém 0. Isso **não** prova que são iguais.

**Trade-offs e riscos.**
- Custo: um treino do SASRec leva 30–40 min em GPU T4 (estimativa); os clássicos levam minutos em CPU. Ganhar pouco pode não compensar.
- As datas são só por **dia**: avaliações do mesmo dia não têm ordem conhecida. Desempatamos de forma fixa e registramos isso como limitação.
- Em 2005, muitos usuários avaliavam vários filmes de uma vez (comum também no MovieLens; Fan et al., 2023). A "ordem" pode refletir sessões de avaliação, não o que a pessoa assistiu. Isso pode favorecer ou atrapalhar o SASRec.
- Comparação justa: o melhor clássico precisa ser ajustado com o mesmo cuidado do SASRec. Se não, a vantagem é artefato (Ferrari Dacrema et al., 2019).

## H2 — a rede neural sozinha não ajuda: NCF não supera a fatoração de matrizes

**Enunciado.** O NCF **não** tem NDCG@10 maior que um SVD/ALS bem ajustado.

**Por que esperamos isso.** NCF e fatoração veem exatamente a mesma informação. A única diferença é combinar os vetores com uma MLP em vez do produto escalar. Rendle et al. (2020) mostraram que uma MLP tem dificuldade até para aprender um produto escalar, e que a fatoração bem ajustada venceu o NCF nos próprios dados do artigo original.

**Como decidir.** Antes de rodar, fixamos uma **margem prática** de ±0,005 em NDCG@10 (valor proposto, a confirmar no piloto).
- Confirmada: IC de d(u) = NDCG(NCF) − NDCG(MF) inteiro abaixo de +0,005.
- Refutada: IC inteiro acima de +0,005.

**Trade-offs e riscos.**
- Se H2 for confirmada, o resultado é "negativo" (o modelo novo não ganha), mas é útil e bem fundamentado. A nota é pela análise, não pelo vencedor.
- O NCF tem mais hiperparâmetros (camadas, negativos por positivo, taxa de aprendizado). Precisamos de um **orçamento de ajuste igual** para os dois, por exemplo o mesmo número de configurações testadas.
- Treinar o NCF em CPU leva horas; precisa de GPU (cerca de 20 min por treino em T4, estimativa).

## Análise por tamanho do histórico (cold start)

A média geral pode esconder o resultado. Repetimos as duas comparações em três grupos de usuários, por número de avaliações no treino: **poucas (até 20)**, **médias (21–100)** e **muitas (mais de 100)**. Os cortes são propostos e podem mudar depois da análise exploratória, mas antes de olhar o teste.

Expectativa: com poucas avaliações não há sequência para aprender, então a vantagem do SASRec diminui ou some. Se isso acontecer, nenhum modelo é melhor em todos os casos, e é isso que a média geral esconderia.

## O que fica fixo (para a comparação ser justa)

- Mesma divisão treino/validação/teste para todos os modelos, por tempo dentro de cada usuário.
- Ranking sobre **todos** os filmes, sem amostrar negativos (Krichene; Rendle, 2020).
- Ajuste de hiperparâmetros só na validação. O teste é usado **uma vez**, no fim.
- Sementes fixas e configuração de cada rodada registradas.
