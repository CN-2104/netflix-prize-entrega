# Hipóteses possíveis

> **Nada aqui está decidido.** O projeto vai em duas fases: primeiro os algoritmos clássicos, depois os novos. A hipótese principal sai desta lista (ou de outra que surgir) **antes de rodar no conjunto de teste**, para não ajustar a hipótese ao resultado.
>
> Revisado em 16/11 com duas revisões independentes: uma crítica de A–G e uma busca de hipóteses novas (H–N). As citações marcadas ✔ foram conferidas no texto do artigo; as marcadas ? ainda precisam ser conferidas antes de entrar no relatório.

## Resumo

| | Hipótese | Fase | Custo | Valor × viabilidade |
|---|---|---|---|---|
| **A** | Prever a nota bem ≠ recomendar bem (RMSE × NDCG) | 1 | baixo | ★★★ |
| **H** | Vieses de usuário e filme explicam quase todo o ganho em RMSE | 1 | baixo | ★★★ |
| **C** | Viés de popularidade e re-ranking | 1 | baixo | ★★★ |
| **B** | EASE é difícil de bater | 1 | baixo | ★★ |
| **I** | Efeito "lote" (muitas notas no mesmo dia) | 1 | médio | ★★ |
| **J** | Salto das notas em 2004 e idade do filme | 1 | médio | ★★ |
| **K** | "Quem avaliou o quê" vale tanto quanto a nota | 1 | baixo | ★★ |
| **M** | Número de fatores latentes: RMSE e NDCG pedem tamanhos diferentes | 1 | médio | ★★ |
| **F/L** | Usuários com pouco histórico; limiar mínimo de dados | 1 e 2 | baixo | ★★ (análise transversal) |
| **N** | Vizinhos do item-KNN são interpretáveis (continuações) | 1 | baixo | ★ (apoio à discussão) |
| **D+E** | Modelos novos × clássicos (ordem ajuda? rede neural ajuda?) | 2 | alto | ★★★ se a fase 2 der certo |
| **G** | Degradação com o tempo | 2 | alto | ★ (extensão) |

**História sugerida pelas revisões:** A + H como pergunta central ("o prêmio otimizou RMSE, e quase todo esse ganho vem de vieses, não de recomendação"); C como etapa de melhoria; I e J mostram de onde vem o sinal dos vieses; D+E fecham na fase 2 ("depois de tirar vieses e lotes, sobra sinal de sequência?"); F/L como estratificação em todas.

---

## Decisões comuns (fixar antes de qualquer teste)

Sem isto, nenhum número de NDCG é interpretável. As duas revisões apontaram estes pontos.

1. **Relevância para o NDCG.** Principal: um filme do teste é relevante se a nota for **≥ 4**. Filmes do treino saem do ranking. Filmes do teste com nota ≤ 3 ficam como não relevantes. Checagem de sensibilidade: NDCG com ganho graduado pela nota.
2. **Divisão por tempo e empates.** As datas são só por dia, e Koren (2009 ✔) mostra que as notas de um mesmo dia se concentram num valor. Dividir **por dia inteiro** (sem separar um mesmo dia entre treino e teste) ou desempatar com semente fixa, e registrar a escolha.
3. **Unidade de análise = usuário.** Média por usuário, não por avaliação; usuários com históricos enormes não podem dominar. Bootstrap sobre usuários (semente e número de reamostragens registrados).
4. **"Melhor clássico"** é escolhido na **validação**, nomeado antes do teste e avaliado uma vez.
5. **Comparações múltiplas.** Só as hipóteses principais pré-registradas recebem teste formal (com correção de Holm); o resto é descritivo.
6. **Dados faltantes não aleatórios (MNAR).** As pessoas escolhem o que avaliam, então o teste favorece filmes populares e as métricas recompensam popularidade em parte. Citar isso em A, C e K.
7. **Margens de igualdade** (ex.: ±0,005 de NDCG) fixadas antes. "Não encontramos diferença" não é "são iguais".

---

## Fase 1: só clássicos

### A · Prever a nota bem ≠ recomendar bem

- **Enunciado:** entre as variantes de modelos que preveem nota (configurações de médias, vieses, KNN, SVD), a correlação de Spearman entre RMSE e NDCG@10 (ranking completo, relevante = nota ≥ 4) é fraca: maior que −0,5, com IC de 95% por bootstrap de usuários.
- **Por quê:** RMSE mede o erro só nos filmes que o usuário já escolheu avaliar; o top-10 ordena os 17.770. Cremonesi, Koren e Turrin (RecSys 2010 ?) mostraram que algoritmos otimizados para RMSE não são necessariamente bons no top-N. Atenção: eles usaram ~1000 negativos amostrados, o que nossas regras proíbem; nós reproduzimos a **ideia** com ranking completo. Falta conferir se usaram o Netflix.
- **Teste:** usar **muitas** variantes (com 3–4 modelos a correlação não diz nada).
- **Riscos:** RMSE e NDCG medem coisas diferentes por construção; isso é o ponto, mas precisa ser dito.

### H · Os vieses explicam quase todo o ganho em RMSE

- **Enunciado:** um modelo só de vieses (média global + viés de filme + viés de usuário, regularizado) fecha pelo menos 80% da redução de RMSE entre a média global e o melhor SVD/ALS. Fração = (RMSE_global − RMSE_vieses) / (RMSE_global − RMSE_SVD), com IC por bootstrap.
- **Por quê:** Koren (KDD 2009 ✔) mostra um modelo só de vieses temporais com RMSE 0,9555, perto do Cinematch (0,9514 no mesmo teste do artigo), sem nenhuma interação usuário-filme. Falta confirmar se esse teste é o probe.
- **Extensão:** normalizar cada usuário por média e desvio (escala de notas diferente entre pessoas).
- **Custo:** 6–8 h, minutos de CPU. **Rubrica:** descrição estatística, transformações, outliers.
- **Riscos:** parece óbvia; o valor está em quantificar a fração e ligar com A.

### C · Viés de popularidade e re-ranking

- **Enunciado:** o top-10 de cada clássico tem popularidade média (log da frequência) pelo menos 2× a da base; existe um re-ranking, escolhido na validação, que perde no máximo 5% de NDCG@10 e ganha pelo menos 20% de cobertura do catálogo.
- **Riscos:** por causa do MNAR, filmes populares são de fato mais prováveis no teste, então parte do "viés" é sinal. Limiares fixados antes.
- **Rubrica:** etapa 7 (melhoria), desbalanceamento. Rende muitos gráficos.

### B · EASE é difícil de bater

- **Enunciado:** no NDCG@10 do teste, o EASE (λ escolhido na validação) não fica mais de 0,005 abaixo do melhor entre SVD/ALS e item-KNN (IC de 95% pareado por usuário).
- **Por quê:** Steck (WWW 2019 ✔) avaliou EASE no Netflix e ele ganhou dos concorrentes. **Mas** o protocolo era outro: notas binarizadas, usuários de teste separados (não por tempo), Netflix filtrado (~463 mil usuários). Não esperar a mesma ordem com nossa divisão.
- **Valor:** quase replicação, mas fornece a linha de base forte que as outras precisam.

### I · Efeito "lote" (frequência)

- **Enunciado:** incluir log do número de notas que o usuário deu no mesmo dia como termo de viés reduz o RMSE do modelo de vieses em mais de 0,02, mas o ganho cai abaixo de 0,003 quando o SVD entra no modelo.
- **Por quê:** o relatório do BellKor (2009 ✔) mostra o termo de frequência levando o modelo de vieses de 0,9555 a 0,9278, com o ganho sumindo em boa parte quando entram as interações. Explicação: notas dadas em lote não refletem o dia em que o filme foi visto.
- **Ligação com D:** se a "ordem" for só ordem de lote, o SASRec não ganha de verdade. Serve de controle.
- **Custo:** ~6 h, CPU. **Rubrica:** padrões, dados não independentes, criação de atributos.

### J · O salto de 2004 e a idade do filme

- **Enunciado:** adicionar ao modelo de vieses a idade do filme (dias desde a 1ª avaliação) e um indicador "depois do início de 2004" reduz o RMSE, e o efeito é maior em usuários ativos antes de 2004.
- **Por quê:** Koren (2009 ✔, Fig. 1) mostra a média saltando de ~3,4 para mais de 3,6 no início de 2004 e notas subindo com a idade do filme. A causa não é identificável só com estes dados: descrever e corrigir, sem afirmar causa.
- **Custo:** 5–7 h, CPU. **Rubrica:** padrões, transformações, valores atípicos.

### K · "Quem avaliou o quê" vale tanto quanto a nota

- **Enunciado:** EASE e item-KNN treinados na matriz binária (avaliou / não avaliou) ficam dentro de ±0,005 de NDCG@10 dos treinados com as notas.
- **Por quê:** Koren (KDD 2008 ?) usa a matriz binária como sinal implícito no SVD++; Marlin e Zemel (RecSys 2009 ?) e Steck (KDD 2010 ?) mostram que a ausência de nota carrega informação para o top-N.
- **Custo:** ~5 h, CPU. **Rubrica:** dados faltantes, transformações.

### M · Fatores latentes: RMSE e NDCG pedem tamanhos diferentes

- **Enunciado:** com regularização reajustada para cada dimensão d, o d ótimo em RMSE é menor que o d ótimo em NDCG@10.
- **Teste:** d ∈ {16, 64, 256, 512} (ou 7 valores se der tempo), curvas de treino e validação.
- **Por quê:** Rendle et al. (RecSys 2022, "Revisiting iALS" ?) relatam que dimensões maiores melhoram o ranking com boa regularização.
- **Custo:** ~8 h; dezenas de minutos de CPU por valor de d. **Rubrica:** redução de dimensão, curvas de validação, overfitting.

### F/L · Pouco histórico e limiar mínimo de dados

- **F (fase 1 e 2):** a diferença de NDCG@10 entre o melhor modelo complexo e o melhor clássico é menor no grupo com até 20 avaliações que no grupo com mais de 100 (IC da diferença das diferenças).
- **L (fase 1):** existe um número mínimo de avaliações n* abaixo do qual nenhum modelo personalizado supera a popularidade; faixas logarítmicas (5, 10, 20, 50, 100, 200, 500) e curva por faixa.
- **Riscos:** usuários com poucas avaliações têm testes de 1–2 filmes, então o NDCG é ruidoso; conferir quantos usuários caem em cada faixa. Funciona melhor como análise transversal que como manchete.

### N · Vizinhos interpretáveis

- **Enunciado:** entre os 5 vizinhos mais próximos de filmes com continuação (franquias achadas por regex nos títulos), pelo menos 30% são da mesma franquia.
- **Valor:** qualitativo, bom para a discussão; sem referência. O limiar de 30% é arbitrário: fixar antes.

---

## Fase 2: modelos novos

### D+E · Modelos novos × clássicos

As revisões sugerem juntar as duas numa pergunta só: "complexidade ajuda?".

- **D (a ordem ajuda):** o NDCG@10 médio por usuário do SASRec supera o do melhor clássico (escolhido na validação); IC de 95% do pareado exclui 0.
  - **Controle:** rodar também com a sequência **embaralhada dentro de cada dia**. Se o resultado não mudar, a ordem dentro do dia não importa (esperado pelo efeito de lote, I).
  - **Riscos:** treino estimado em 30–40 min em T4 (não medido); idealmente 3 sementes.
- **E (a rede neural sozinha não ajuda):** com o mesmo orçamento de ajuste, o limite superior do IC de 95% de NDCG(NCF) − NDCG(SVD/ALS) fica abaixo de +0,005 (teste de equivalência unilateral).
  - **Por quê:** Rendle et al. (RecSys 2020 ✔) mostraram que, bem ajustado, o produto escalar supera a MLP do NCF. Atenção: eles usaram os conjuntos do artigo do NCF, não o Netflix. Aqui extrapolamos.

### G · Degradação com o tempo

- **Enunciado:** treinando até 31/12/2003 e avaliando por trimestre de 2004–2005, o NDCG@10 de cada modelo cai com a distância ao treino; comparar as inclinações entre modelos.
- **Riscos:** exige divisão global por data (diferente da principal) e o salto de 2004 (J) confunde a medida. Extensão, ou um parágrafo com a Fig. 1 de Koren.
