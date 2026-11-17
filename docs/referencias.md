# Referências

Lista de trabalho. Conferir cada uma (autores, ano, veículo) antes de citar no relatório.

## Dados
- BENNETT, J.; LANNING, S. The Netflix Prize. In: KDD Cup and Workshop, 2007.
- KOREN, Y.; BELL, R.; VOLINSKY, C. Matrix factorization techniques for recommender systems. *Computer* (IEEE), v. 42, n. 8, 2009.

## Modelos
- SARWAR, B. et al. Item-based collaborative filtering recommendation algorithms. WWW, 2001. *(item-KNN)*
- HU, Y.; KOREN, Y.; VOLINSKY, C. Collaborative filtering for implicit feedback datasets. ICDM, 2008. *(ALS)*
- STECK, H. Embarrassingly shallow autoencoders for sparse data. WWW, 2019. arXiv:1905.03375. *(EASE; avalia no Netflix)*
- HE, X. et al. Neural collaborative filtering. WWW, 2017. arXiv:1708.05031. *(NCF)*
- KANG, W.-C.; MCAULEY, J. Self-attentive sequential recommendation. ICDM, 2018. arXiv:1808.09781. *(SASRec)*
- HE, X. et al. LightGCN. SIGIR, 2020. arXiv:2002.02126. *(opcional)*
- PETROV, A.; MACDONALD, C. gSASRec: reducing overconfidence in sequential recommendation trained with negative sampling. RecSys, 2023. arXiv:2308.07192.

## Avaliação e críticas
- CREMONESI, P.; KOREN, Y.; TURRIN, R. Performance of recommender algorithms on top-N recommendation tasks. RecSys, 2010. *(RMSE × top-N no Netflix; hipótese A)*
- KOREN, Y. Collaborative filtering with temporal dynamics. KDD, 2009. *(mudanças no tempo no Netflix; hipótese G)*
- RENDLE, S. et al. Neural collaborative filtering vs. matrix factorization revisited. RecSys, 2020. arXiv:2005.09683. *(base de H2)*
- FERRARI DACREMA, M.; CREMONESI, P.; JANNACH, D. Are we really making much progress? RecSys, 2019. arXiv:1907.06902.
- KRICHENE, W.; RENDLE, S. On sampled metrics for item recommendation. KDD, 2020. *(não amostrar negativos na avaliação)*
- PETROV, A.; MACDONALD, C. A systematic review and replicability study of BERT4Rec. RecSys, 2022. arXiv:2207.07483.
- FAN, Z. et al. Our model achieves excellent performance on MovieLens: what does it mean? arXiv:2307.09985, 2023. *(usuários avaliam em lote; afeta H1)*

## Para a discussão (não implementados)
- ZHAI, J. et al. Actions speak louder than words: trillion-parameter sequential transducers for generative recommendations. ICML, 2024. arXiv:2402.17152. *(HSTU)*
- RAJPUT, S. et al. Recommender systems with generative retrieval. NeurIPS, 2023. arXiv:2305.05065. *(TIGER)*
