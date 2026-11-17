# Referências

Lista de trabalho. Conferir cada uma (autores, ano, veículo) antes de citar no relatório.

## Dados
- BENNETT, J.; LANNING, S. The Netflix Prize. In: KDD Cup and Workshop, 2007.
- KOREN, Y.; BELL, R.; VOLINSKY, C. Matrix factorization techniques for recommender systems. *Computer* (IEEE), v. 42, n. 8, 2009.

## Modelos
- SARWAR, B. et al. Item-based collaborative filtering recommendation algorithms. WWW, 2001. *(item-KNN)*
- HU, Y.; KOREN, Y.; VOLINSKY, C. Collaborative filtering for implicit feedback datasets. ICDM, 2008. *(ALS)*
- STECK, H. Embarrassingly shallow autoencoders for sparse data. WWW, 2019. arXiv:1905.03375. *(EASE; avalia no Netflix com notas binarizadas e usuários de teste separados; hipótese B)*
- HE, X. et al. Neural collaborative filtering. WWW, 2017. arXiv:1708.05031. *(NCF)*
- KANG, W.-C.; MCAULEY, J. Self-attentive sequential recommendation. ICDM, 2018. arXiv:1808.09781. *(SASRec)*
- HE, X. et al. LightGCN. SIGIR, 2020. arXiv:2002.02126. *(opcional)*
- PETROV, A.; MACDONALD, C. gSASRec: reducing overconfidence in sequential recommendation trained with negative sampling. RecSys, 2023. arXiv:2308.07192.

## Avaliação e críticas
- CREMONESI, P.; KOREN, Y.; TURRIN, R. Performance of recommender algorithms on top-N recommendation tasks. RecSys, 2010. *(RMSE × top-N; hipótese A. Usa ~1000 negativos amostrados; conferir se usa o Netflix)*
- KOREN, Y. Collaborative filtering with temporal dynamics. KDD, 2009. *(salto da média em 2004, idade do filme, notas do mesmo dia; hipóteses H, I, J, G)*
- RENDLE, S. et al. Neural collaborative filtering vs. matrix factorization revisited. RecSys, 2020. arXiv:2005.09683. *(hipótese E; usa os conjuntos do artigo do NCF, não o Netflix)*
- FERRARI DACREMA, M.; CREMONESI, P.; JANNACH, D. Are we really making much progress? RecSys, 2019. arXiv:1907.06902.
- KRICHENE, W.; RENDLE, S. On sampled metrics for item recommendation. KDD, 2020. *(não amostrar negativos na avaliação; sem arXiv conferido, citar pelos anais do KDD)*
- PETROV, A.; MACDONALD, C. A systematic review and replicability study of BERT4Rec. RecSys, 2022. arXiv:2207.07483.
- FAN, Z. et al. Our model achieves excellent performance on MovieLens: what does it mean? arXiv:2307.09985, 2023. *(a ordem das interações no MovieLens reflete a plataforma; hipótese D. O resumo não fala em avaliação em lote: para isso, citar Koren 2009)*

## Vieses, tempo e sinal implícito (hipóteses H–M)
- KOREN, Y. The BellKor solution to the Netflix Grand Prize. 2009. Disponível em: https://www.asc.ohio-state.edu/statistics/statgen/joul_aut2009/BellKor.pdf *(termo de frequência / lote; hipótese I)*
- KOREN, Y. Factorization meets the neighborhood: a multifaceted collaborative filtering model. KDD, 2008. DOI 10.1145/1401890.1401944. *(SVD++, sinal implícito; hipótese K)*
- MARLIN, B. M.; ZEMEL, R. S. Collaborative prediction and ranking with non-random missing data. RecSys, 2009. DOI 10.1145/1639714.1639717. *(MNAR; hipótese K)*
- STECK, H. Training and testing of recommender systems on data missing not at random. KDD, 2010. DOI 10.1145/1835804.1835895. *(MNAR; hipótese K)*
- RENDLE, S. et al. Revisiting the performance of iALS on item recommendation benchmarks. RecSys, 2022. arXiv:2110.14037. *(dimensão latente; hipótese M)*

## Para a discussão (não implementados)
- ZHAI, J. et al. Actions speak louder than words: trillion-parameter sequential transducers for generative recommendations. ICML, 2024. arXiv:2402.17152. *(HSTU)*
- RAJPUT, S. et al. Recommender systems with generative retrieval. NeurIPS, 2023. arXiv:2305.05065. *(TIGER)*
