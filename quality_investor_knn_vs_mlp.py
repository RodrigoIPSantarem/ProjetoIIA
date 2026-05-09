# quality_investor_knn_vs_mlp.py
# =============================================================================
# IIA — Trabalho Prático
# Comparação de Modelos: KNN vs MLP para Classificação de Qualidade
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# OBJECTIVO DESTE FICHEIRO:
#   Comparar dois algoritmos de aprendizagem supervisionada no mesmo dataset:
#     - KNN (K-Nearest Neighbors) — algoritmo não paramétrico baseado em distância
#     - MLP (Multilayer Perceptron) — rede neuronal artificial
#
#   A comparação é feita com as mesmas divisões treino/teste, permitindo
#   conclusões directas sobre qual o modelo mais adequado para este problema.
#
# PORQUÊ COMPARAR?
#   Não existe um algoritmo universalmente melhor. A escolha depende:
#     - Da estrutura dos dados (linear, não-linear, dimensionalidade)
#     - Do número de amostras disponíveis
#     - Da interpretabilidade desejada
#     - Do custo computacional aceitável
#
#   Para este problema específico (classificação de qualidade financeira):
#     - O KNN é intuitivo: "empresas parecidas têm a mesma classificação"
#     - O MLP aprende relações não-lineares entre as métricas financeiras
#
# CONCEITOS DE IIA APLICADOS:
#   - Aprendizagem supervisionada (classificação multiclasse)
#   - Algoritmos não paramétricos (KNN)
#   - Redes neuronais artificiais (MLP)
#   - Avaliação e comparação de modelos (accuracy, F1, matriz de confusão)
#   - Efeito de hiperparâmetros no desempenho (k no KNN, camadas no MLP)
#
# ESTRUTURA (segue o estilo de stages do professor):
#   STAGE 0 — Carregar dataset
#   STAGE 1 — Preparar dados (normalização, divisão treino/teste)
#   STAGE 2 — Treinar KNN (vários valores de k)
#   STAGE 3 — Treinar MLP
#   STAGE 4 — Avaliar e comparar ambos os modelos
#   STAGE 5 — Análise de erros (onde cada modelo falha)
#   STAGE 6 — Conclusão
# =============================================================================

import glob
import numpy as np
import pandas as pd

from sklearn.neighbors       import KNeighborsClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn                 import model_selection
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Importar utilitários do projecto
from quality_investor_classifier import (
    carregar_dataset_mais_recente,
    preparar_dados,
    CLASS_NAMES,
    FEATURE_NAMES,
)


# =============================================================================
# UTILITÁRIOS DE APRESENTAÇÃO
# =============================================================================

SEP  = "=" * 65
SEP2 = "-" * 65


def imprimir_matriz_confusao(cm, titulo="Matriz de Confusão"):
    """
    Imprime uma matriz de confusão de forma legível no terminal.

    Linhas = classe real | Colunas = classe prevista pelo modelo.
    Os valores na diagonal principal são classificações correctas.
    Valores fora da diagonal são erros — indicam onde o modelo confunde classes.
    """
    print(f"\n  {titulo}:")
    print("  (linhas = classe real | colunas = classe prevista)\n")
    cabecalho = "             " + "  ".join(f"{n[:5]:>5}" for n in CLASS_NAMES)
    print(f"  {cabecalho}")
    print(f"  {SEP2}")
    for i, linha in enumerate(cm):
        label = CLASS_NAMES[i][:8]
        vals  = "  ".join(f"{v:>5}" for v in linha)
        print(f"  {label:10s}  {vals}")


def imprimir_relatorio(y_test, y_pred, nome_modelo):
    """
    Imprime accuracy, classification report e matriz de confusão
    para um dado modelo e conjunto de previsões.
    """
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy ({nome_modelo}): {acc:.2%}")
    print(f"\n  Relatório de Classificação ({nome_modelo}):")
    print(classification_report(
        y_test, y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    ))
    imprimir_matriz_confusao(
        confusion_matrix(y_test, y_pred),
        titulo=f"Matriz de Confusão — {nome_modelo}"
    )
    return acc


# =============================================================================
# STAGE 0 — CARREGAR DATASET
# =============================================================================

print(SEP)
print("  KNN vs MLP — Comparação de Modelos | Quality Investor")
print("  IIA — Rodrigo Silva (240000762) | Guilherme Caçador (240000675)")
print(SEP)

print("\n[STAGE 0] A carregar o dataset...")
df = carregar_dataset_mais_recente(pasta="datasets")
print(f"  {len(df)} amostras | {len(FEATURE_NAMES)} features | {len(CLASS_NAMES)} classes")
print(f"  Features: {FEATURE_NAMES}")

# Distribuição de classes no dataset completo
print("\n  Distribuição de classes:")
contagem = df["quality_class"].value_counts().sort_index()
for codigo, count in contagem.items():
    barra = "#" * (count // 4)
    print(f"    {codigo} {CLASS_NAMES[codigo]:12s}: {count:4d}  {barra}")


# =============================================================================
# STAGE 1 — PREPARAR DADOS
# =============================================================================

print(f"\n[STAGE 1] A preparar dados...")

X, y, scaler = preparar_dados(df)

# Divisão estratificada: garante que cada classe tem a mesma proporção
# em treino e teste — importante quando as classes têm tamanhos diferentes
X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y,
    test_size=0.20,    # 20% para teste — standard na literatura
    random_state=42,   # semente fixa para reprodutibilidade
    stratify=y         # manter proporção de classes em treino e teste
)

print(f"  Treino : {len(X_train)} amostras (80%)")
print(f"  Teste  : {len(X_test)} amostras (20%)")
print(f"  Normalização: StandardScaler (média=0, desvio=1 por feature)")

# Verificar distribuição nas partições
print("\n  Distribuição no conjunto de TESTE (verificar estratificação):")
for codigo in range(len(CLASS_NAMES)):
    n = np.sum(y_test == codigo)
    print(f"    {CLASS_NAMES[codigo]:12s}: {n}")


# =============================================================================
# STAGE 2 — TREINAR KNN (vários valores de k)
# =============================================================================

print(f"\n[STAGE 2] A treinar KNN com diferentes valores de k...")
print(f"  O KNN classifica uma amostra pela classe maioritária dos seus")
print(f"  k vizinhos mais próximos (distância Euclidiana no espaço de features).")
print()

# Testar k = 1, 3, 5, 7, 9 — valores ímpares evitam empates
# k=1: memoriza o treino (overfitting)
# k muito alto: perde detalhes locais (underfitting)
valores_k   = [1, 3, 5, 7, 9]
resultados_knn = {}  # k → accuracy

for k in valores_k:
    knn = KNeighborsClassifier(
        n_neighbors=k,        # número de vizinhos a considerar
        metric="minkowski",   # distância de Minkowski com p=2 = distância Euclidiana
        p=2,
        weights="uniform",    # todos os vizinhos têm o mesmo peso
        algorithm="auto",     # scikit-learn escolhe a estrutura de dados óptima
    )
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)
    acc = accuracy_score(y_test, y_pred_knn)
    resultados_knn[k] = {"modelo": knn, "y_pred": y_pred_knn, "accuracy": acc}
    print(f"  KNN (k={k}): accuracy = {acc:.2%}")

# Seleccionar o melhor k
melhor_k   = max(resultados_knn, key=lambda k: resultados_knn[k]["accuracy"])
melhor_knn = resultados_knn[melhor_k]
print(f"\n  Melhor k: {melhor_k} (accuracy = {melhor_knn['accuracy']:.2%})")


# =============================================================================
# STAGE 3 — TREINAR MLP
# =============================================================================

print(f"\n[STAGE 3] A treinar MLP (Rede Neuronal Artificial)...")
print(f"  Arquitectura: 12 entradas → (64, 32) ocultas → 5 saídas")
print(f"  Activação: ReLU | Optimizador: Adam | Early stopping: activo")
print()

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # duas camadas ocultas: 64 e 32 neurónios
    activation="relu",            # ReLU: f(x) = max(0, x)
    solver="adam",                # Adam: optimizador adaptativo
    max_iter=1000,                # máximo de épocas de treino
    random_state=42,
    early_stopping=True,          # para se o erro de validação não melhorar
    n_iter_no_change=20,          # paciência de 20 épocas
    verbose=False,
)

mlp.fit(X_train, y_train)
y_pred_mlp = mlp.predict(X_test)
acc_mlp    = accuracy_score(y_test, y_pred_mlp)

print(f"  MLP treinado em {mlp.n_iter_} iterações")
print(f"  MLP accuracy = {acc_mlp:.2%}")


# =============================================================================
# STAGE 4 — AVALIAR E COMPARAR
# =============================================================================

print(f"\n[STAGE 4] Avaliação detalhada dos modelos")
print(SEP)

print(f"\n{'='*30} KNN (k={melhor_k}) {'='*30}")
acc_knn = imprimir_relatorio(y_test, melhor_knn["y_pred"], f"KNN k={melhor_k}")

print(f"\n{'='*30} MLP {'='*35}")
acc_mlp = imprimir_relatorio(y_test, y_pred_mlp, "MLP")


# =============================================================================
# STAGE 5 — ANÁLISE DE ERROS
# =============================================================================

print(f"\n[STAGE 5] Análise de erros — onde cada modelo falha")
print(SEP2)

# Identificar amostras onde cada modelo erra
erros_knn = np.where(melhor_knn["y_pred"] != y_test)[0]
erros_mlp = np.where(y_pred_mlp          != y_test)[0]

# Amostras onde ambos erram vs só um erra
ambos_erram = set(erros_knn) & set(erros_mlp)
so_knn_erra = set(erros_knn) - set(erros_mlp)
so_mlp_erra = set(erros_mlp) - set(erros_knn)

print(f"\n  Total de erros KNN (k={melhor_k}): {len(erros_knn)}")
print(f"  Total de erros MLP             : {len(erros_mlp)}")
print(f"  Erros partilhados (ambos erram): {len(ambos_erram)}")
print(f"  Só KNN erra (MLP acerta)       : {len(so_knn_erra)}")
print(f"  Só MLP erra (KNN acerta)       : {len(so_mlp_erra)}")

# Detalhar os erros partilhados — casos difíceis para ambos
if ambos_erram:
    print(f"\n  Amostras difíceis para ambos os modelos:")
    print(f"  {'Classe Real':12s}  {'KNN previu':12s}  {'MLP previu':12s}")
    print(f"  {'-'*40}")
    for idx in sorted(ambos_erram):
        real = CLASS_NAMES[y_test[idx]]
        knn_ = CLASS_NAMES[melhor_knn["y_pred"][idx]]
        mlp_ = CLASS_NAMES[y_pred_mlp[idx]]
        print(f"  {real:12s}  {knn_:12s}  {mlp_:12s}")


# =============================================================================
# STAGE 6 — CONCLUSÃO COMPARATIVA
# =============================================================================

print(f"\n[STAGE 6] Conclusão Comparativa")
print(SEP)

vencedor = "MLP" if acc_mlp >= acc_knn else f"KNN (k={melhor_k})"
diferenca = abs(acc_mlp - acc_knn)

print(f"""
  RESUMO DE DESEMPENHO:
  {'Modelo':<20} {'Accuracy':>10}  {'Erros':>6}
  {'-'*40}
  {'KNN (k='+str(melhor_k)+')' :<20} {acc_knn:>10.2%}  {len(erros_knn):>6}
  {'MLP':<20} {acc_mlp:>10.2%}  {len(erros_mlp):>6}

  Modelo vencedor neste dataset: {vencedor}
  Diferença de accuracy: {diferenca:.2%}

  ANÁLISE:

  KNN — K-Nearest Neighbors:
    + Simples e intuitivo: "empresas semelhantes têm a mesma qualidade"
    + Não faz suposições sobre a distribuição dos dados
    + Bom com datasets pequenos e bem separados
    - Lento na previsão (compara com todos os exemplos de treino)
    - Sensível a features irrelevantes e escalas diferentes
    - Por isso normalizamos com StandardScaler antes de usar KNN

  MLP — Multilayer Perceptron:
    + Aprende relações não-lineares entre as métricas financeiras
    + Ex: "ROE alto + Beta alto → limite de posição reduzido"
          não é uma relação linear — o MLP captura-a melhor
    + Mais rápido na previsão após treino
    - Requer mais dados para treinar bem
    - Menos interpretável (caixa negra)
    - Mais hiperparâmetros para ajustar

  CONCLUSÃO PARA ESTE PROBLEMA:
    O {vencedor} apresenta melhor desempenho neste dataset.
    As métricas financeiras têm relações não-lineares complexas
    (ex: um ROE de 100% pode ser excelente OU sinal de alavancagem
    excessiva, dependendo do ROIC e Debt/EBITDA). O MLP captura
    estas interacções melhor do que o KNN, que apenas olha para
    a distância geométrica no espaço de features.
""")

print(SEP)
print(f"quality_investor_knn_vs_mlp.py END.")
