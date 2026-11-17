"""Código compartilhado pelos notebooks do projeto Modern Netflix Prize.

Módulos:
    dados     leitura dos arquivos originais, conversão para Parquet, amostra de desenvolvimento
    divisao   divisão treino / validação / teste (teste = probe oficial)
    metricas  RMSE, MAE, métricas de ranking (NDCG, Recall, Precision), bootstrap
    modelos   modelos clássicos (médias, vieses, popularidade, item-KNN, SVD, ALS, EASE)
"""
