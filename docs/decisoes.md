# Decisões

Registro das escolhas de método da fase 1, com o motivo. Mudar alguma delas depois de ver o teste invalida a comparação; se mudar, registrar aqui com data e motivo.

| # | Decisão | Motivo | Alternativa descartada |
|---|---|---|---|
| 1 | **Conjunto completo** para os números do relatório; **amostra** (10 mil usuários × 4 mil filmes, semente 42) só para desenvolver | o relatório precisa refletir os dados reais; a amostra roda em segundos | amostrar usuários para o relatório (desnecessário: os créditos e o tempo bastam, ver `recursos.md`) |
| 2 | **Nenhum filtro k-core** | manter o probe oficial intacto; usuários com pouco histórico são casos que queremos medir (F/L) | remover usuários/filmes com < 5 avaliações (afetaria 1,5% dos usuários) |
| 3 | **Teste = probe oficial** (1.408.395 pares) | feito pela Netflix para imitar o teste secreto; permite comparar com o Cinematch (RMSE 0,9474); já é "recente" por usuário | divisão própria por data global (fica como extensão, hipótese G) |
| 4 | **Validação = 3 avaliações mais recentes** de cada usuário fora do probe; empates no mesmo dia sorteados (semente 42); só para usuários com ao menos 4 avaliações fora do probe | imita o probe (≈ 3 pares por usuário, recentes) | separar por dia inteiro (deixaria muitos usuários sem validação, por causa dos lotes) |
| 5 | **Resultado final:** retreinar em treino + validação, avaliar no teste **uma vez** | usar todos os dados disponíveis sem tocar no teste durante as escolhas | — |
| 6 | **Problema principal: ranking top-10**; regressão (RMSE) como secundária | é o que um recomendador entrega; a hipótese A compara os dois | só RMSE, como no prêmio |
| 7 | **Relevante = nota ≥ 4** | nota 1–3 no teste é um filme visto e não apreciado | todo filme do teste relevante (checagem de sensibilidade, se houver tempo) |
| 8 | **Ranking sobre todos os filmes**, tirando os vistos no treino | amostrar negativos pode inverter a ordem dos modelos (Krichene; Rendle, 2020) | 100 negativos sorteados |
| 9 | **Média por usuário**; usuários sem relevante no teste ficam fora do ranking (contados) | cada pessoa pesa igual; NDCG não é definido sem relevantes | média por avaliação |
| 10 | **IC 95% por bootstrap** sobre usuários (1.000 reamostras no relatório) | mede a incerteza sem supor distribuição | teste t |
| 11 | **Hiperparâmetros** escolhidos pelo NDCG@10 na validação (ALS explícito: pelo RMSE) | o ALS explícito é o modelo de nota | — |
| 12 | **Datas por dia**; empates na ordem sorteados com semente | o arquivo original não tem hora | — |
