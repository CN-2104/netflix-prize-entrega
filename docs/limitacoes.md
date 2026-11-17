# Limitações e falhas possíveis

Lista corrida para a **discussão do relatório** (etapa 9 do enunciado). Cada item diz o que pode falhar, por quê, e se é tratado em algum lugar do projeto. Acrescentar aqui sempre que uma limitação aparecer na análise ou nas conversas.

## Modelos

### Vieses (μ + b_u + b_i)

Detalhes em [`guias/03_referencias_e_vieses.md`](guias/03_referencias_e_vieses.md#falhas-possíveis-do-modelo-de-vieses).

- **Viés do usuário constante entre filmes.** b_u é um número só, mas o viés da pessoa depende do tipo de filme (gosta de drama, não de comédia). O Netflix Prize não tem gêneros (só título e ano), então esse "tipo" só pode ser aprendido dos dados: é o termo p_u · q_i do ALS explícito, e o que o item-KNN faz ao olhar os resíduos em filmes parecidos. Na amostra (validação), tratar isso leva o RMSE de 0,957 (vieses) para 0,919 (ALS). *Levantado em 16/11/2026.*
- **Vieses constantes no tempo.** Não captam mudança de humor, dias de avaliação em lote (55,6% das avaliações foram dadas em dias com mais de 20 avaliações do mesmo usuário) nem o salto da média no início de 2004. Koren (2009) usa vieses que variam com o tempo. Hipóteses I e J; não implementado na fase 1.
- **Escala de notas.** b_u corrige a média da pessoa, não a amplitude (quem só usa 3 e 4 × quem usa de 1 a 5). Normalização por usuário fica como extensão da hipótese H.
- **b_i mede "quanto gosta quem viu".** Como só avalia quem escolheu ver, séries e edições especiais vistas por fãs ficam com média alta. Bom para prever nota, ruim para escolher o que recomendar.
- **Ranking sem personalização.** Para um usuário, μ + b_u é igual em todos os filmes: o ranking depende só de b_i e é o mesmo para todos (NDCG@10 de 0,012 na amostra, contra 0,031 da popularidade).

### Modelos de nota em geral (vieses, ALS explícito, item-KNN para nota)

- **Prever a nota ≠ escolher o que recomendar.** Esses modelos respondem "quanto a pessoa gostaria, se assistisse", mas o top-10 depende de "o que ela vai escolher assistir". O ALS explícito tem o melhor RMSE e NDCG@10 de só 0,011 na amostra. É o centro da hipótese A.

## Dados

- **Dados faltantes não aleatórios.** As pessoas escolhem o que avaliam; filmes populares aparecem mais no teste, e as métricas de ranking recompensam popularidade em parte.
- **Datas só por dia.** A ordem das avaliações dentro do mesmo dia é desconhecida (sorteada com semente fixa).
- **Dados de 1999–2005**, de uma locadora de DVD por correio: o comportamento pode não valer para streaming.
- **Sem metadados de conteúdo** além de título e ano: nenhum modelo híbrido (conteúdo + colaborativo) é possível sem fontes externas.

## Avaliação

- **Relevante = nota ≥ 4** é uma escolha; outra definição pode mudar a ordem dos modelos (checagem de sensibilidade pendente).
- **Usuários sem nenhum relevante no teste** ficam fora das métricas de ranking (~15% dos usuários do probe).
