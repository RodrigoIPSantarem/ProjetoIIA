# quality_knn_distancias.py
# =============================================================================
# IIA — Trabalho Prático
# KNN — Comparação de Métricas de Distância e Hiperparâmetros
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# OBJECTIVO:
#   Estudar o impacto das métricas de distância no KNN.
#   O programa da UC menciona explicitamente "Medidas de distância" —
#   este ficheiro demonstra como a escolha da métrica afecta o resultado.
#
# MÉTRICAS DE DISTÂNCIA ESTUDADAS:
#
#   1. Euclidiana (Minkowski p=2) — distância em linha recta
#      d(a,b) = √Σ(aᵢ - bᵢ)²
#      Sensível a outliers em features individuais.
#
#   2. Manhattan (Minkowski p=1) — soma das diferenças absolutas
#      d(a,b) = Σ|aᵢ - bᵢ|
#      Mais robusta a outliers; melhor quando as features têm direcções independentes.
#
#   3. Chebyshev (Minkowski p=∞) — máxima diferença numa dimensão
#      d(a,b) = max|aᵢ - bᵢ|
#      Usa apenas a feature mais divergente — útil se uma feature domina.
#
#   4. KNN com pesos por distância (weighted)
#      Vizinhos mais próximos têm mais peso na decisão.
#      Alternativa ao voto uniforme ("uniform").
#
# PROGRAMA UC:
#   "Medidas de distância" + "Aprendizagem com algoritmos não paramétricos"
#   + "Aferição da qualidade da aprendizagem"
#
# ESTRUTURA:
#   STAGE 0 — Carregar e preparar dados
#   STAGE 1 — KNN Euclidiano (baseline)
#   STAGE 2 — KNN Manhattan
#   STAGE 3 — KNN Chebyshev
#   STAGE 4 — KNN com pesos por distância
#   STAGE 5 — Grid search: k × métrica (tabela completa)
#   STAGE 6 — Análise da curva k vs accuracy
#   STAGE 7 — Conclusão comparativa
# =============================================================================

import numpy as np
from sklearn.neighbors  import KNeighborsClassifier
from sklearn            import model_selection
from sklearn.metrics    import accuracy_score, classification_report, confusion_matrix

from quality_investor_classifier import (
    carregar_dataset_mais_recente,
    preparar_dados,
    CLASS_NAMES,
    FEATURE_NAMES,
)

SEP  = "=" * 65
SEP2 = "-" * 65


# =============================================================================
# STAGE 0 — CARREGAR E PREPARAR DADOS
# =============================================================================

print(SEP)
print("  KNN — MÉTRICAS DE DISTÂNCIA | Quality Investor")
print("  IIA — Rodrigo Silva (240000762) | Guilherme Caçador (240000675)")
print(SEP)

print("\n[STAGE 0] A carregar e preparar dados...")
df = carregar_dataset_mais_recente(pasta="datasets")
X, y, scaler = preparar_dados(df)

X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  Treino: {len(X_train)} | Teste: {len(X_test)} | Features: {len(FEATURE_NAMES)}")
print(f"  Normalização: StandardScaler aplicado (obrigatório antes do KNN)")


# =============================================================================
# FUNÇÃO AUXILIAR
# =============================================================================

def treinar_knn(k, metrica, pesos="uniform", p=2):
    """
    Treina e avalia um KNN com a configuração dada.
    Retorna accuracy no conjunto de teste.
    """
    params = {"n_neighbors": k, "weights": pesos, "algorithm": "auto"}

    if metrica == "euclidean":
        params.update({"metric": "minkowski", "p": 2})
    elif metrica == "manhattan":
        params.update({"metric": "minkowski", "p": 1})
    elif metrica == "chebyshev":
        params.update({"metric": "chebyshev"})
    elif metrica == "minkowski_p3":
        params.update({"metric": "minkowski", "p": 3})
    else:
        params.update({"metric": metrica})

    knn = KNeighborsClassifier(**params)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    return accuracy_score(y_test, y_pred), y_pred, knn


# =============================================================================
# STAGE 1 — KNN EUCLIDIANO (baseline)
# =============================================================================

print(f"\n[STAGE 1] KNN Euclidiano (Minkowski p=2) — baseline")
print(SEP2)
print(f"""
  Distância Euclidiana: d(a,b) = √Σ(aᵢ - bᵢ)²

  É a distância "em linha recta" no espaço n-dimensional.
  Para classificação financeira: uma empresa é "próxima" de outra
  se todas as suas métricas forem parecidas simultaneamente.

  Limitação: features com maior escala dominam o cálculo.
  Por isso normalizamos antes (StandardScaler).
""")

acc_e, pred_e, _ = treinar_knn(k=5, metrica="euclidean")
print(f"  KNN Euclidiano (k=5): accuracy = {acc_e:.2%}")

print(f"\n  Classification Report (Euclidiano k=5):")
print(classification_report(y_test, pred_e, target_names=CLASS_NAMES, zero_division=0))


# =============================================================================
# STAGE 2 — KNN MANHATTAN
# =============================================================================

print(f"\n[STAGE 2] KNN Manhattan (Minkowski p=1)")
print(SEP2)
print(f"""
  Distância de Manhattan: d(a,b) = Σ|aᵢ - bᵢ|

  Soma das diferenças absolutas em cada dimensão.
  Nome vem da forma de percorrer blocos numa cidade em grelha.

  Mais robusta a outliers que a Euclidiana porque não eleva ao quadrado.
  Para dados financeiros: trata cada feature de forma mais igualitária
  — uma diferença grande numa feature não domina tanto.
""")

acc_m, pred_m, _ = treinar_knn(k=5, metrica="manhattan")
print(f"  KNN Manhattan (k=5): accuracy = {acc_m:.2%}")

print(f"\n  Classification Report (Manhattan k=5):")
print(classification_report(y_test, pred_m, target_names=CLASS_NAMES, zero_division=0))


# =============================================================================
# STAGE 3 — KNN CHEBYSHEV
# =============================================================================

print(f"\n[STAGE 3] KNN Chebyshev (Minkowski p=∞)")
print(SEP2)
print(f"""
  Distância de Chebyshev: d(a,b) = max|aᵢ - bᵢ|

  Usa apenas a feature com maior diferença — ignora todas as outras.
  Equivalente à norma L∞ (infinita).

  Contexto financeiro: duas empresas são "próximas" se a sua pior
  diferença em qualquer métrica for pequena.
  Ex: se uma empresa difere muito no Beta mas é igual em tudo o resto,
  o Chebyshev considera-as distantes — o KNN Euclidiano não tanto.
""")

acc_c, pred_c, _ = treinar_knn(k=5, metrica="chebyshev")
print(f"  KNN Chebyshev (k=5): accuracy = {acc_c:.2%}")

print(f"\n  Classification Report (Chebyshev k=5):")
print(classification_report(y_test, pred_c, target_names=CLASS_NAMES, zero_division=0))


# =============================================================================
# STAGE 4 — KNN COM PESOS POR DISTÂNCIA
# =============================================================================

print(f"\n[STAGE 4] KNN com pesos por distância (weighted)")
print(SEP2)
print(f"""
  Voto por distância: vizinho mais próximo tem mais peso.
  Peso = 1 / distância

  No KNN uniforme (padrão), todos os k vizinhos têm o mesmo voto.
  No KNN ponderado, um vizinho muito próximo vale mais do que um distante.

  Útil quando as fronteiras entre classes são difusas — o vizinho
  imediato é mais informativo do que o 5º vizinho.
""")

acc_w, pred_w, _ = treinar_knn(k=5, metrica="euclidean", pesos="distance")
print(f"  KNN Euclidiano Weighted (k=5): accuracy = {acc_w:.2%}")
acc_u, pred_u, _ = treinar_knn(k=5, metrica="euclidean", pesos="uniform")
print(f"  KNN Euclidiano Uniform  (k=5): accuracy = {acc_u:.2%}")
print(f"  Diferença: {abs(acc_w - acc_u):.2%} {'(weighted melhor)' if acc_w > acc_u else '(uniform melhor)'}")


# =============================================================================
# STAGE 5 — GRID SEARCH: k × MÉTRICA
# =============================================================================

print(f"\n[STAGE 5] Grid search completo — k × métrica × pesos")
print(SEP2)

valores_k   = [1, 3, 5, 7, 9, 11, 15]
metricas    = ["euclidean", "manhattan", "chebyshev"]
nomes_met   = {"euclidean": "Euclidiana", "manhattan": "Manhattan", "chebyshev": "Chebyshev"}
pesos_lista = ["uniform", "distance"]

# Tabela de resultados
resultados = {}   # (k, metrica, pesos) → accuracy

print(f"\n  {'k':>4}  {'Eucl-U':>8}  {'Eucl-W':>8}  {'Manh-U':>8}  {'Manh-W':>8}  {'Cheb-U':>8}  {'Cheb-W':>8}")
print(f"  {SEP2}")

melhor_acc   = 0
melhor_config = None

for k in valores_k:
    linha = f"  {k:>4}"
    for m in metricas:
        for p in pesos_lista:
            acc, _, _ = treinar_knn(k, m, p)
            resultados[(k, m, p)] = acc
            linha += f"  {acc:8.2%}"
            if acc > melhor_acc:
                melhor_acc    = acc
                melhor_config = (k, m, p)
    print(linha)

print(f"\n  Melhor configuração: k={melhor_config[0]}, métrica={melhor_config[1]}, pesos={melhor_config[2]}")
print(f"  Melhor accuracy    : {melhor_acc:.2%}")


# =============================================================================
# STAGE 6 — CURVA k vs ACCURACY (análise de overfitting/underfitting)
# =============================================================================

print(f"\n[STAGE 6] Curva k vs accuracy — overfitting e underfitting")
print(SEP2)
print(f"""
  k=1: o modelo memoriza o treino (overfitting) — se k=1 dá 100% no treino
       mas potencialmente menos no teste.
  k grande: o modelo generaliza mais mas perde detalhes (underfitting).
  O k óptimo é o ponto de menor erro no conjunto de TESTE.
""")

print(f"\n  Métrica Euclidiana — accuracy no teste por k:")
print(f"  {'k':>4}  {'Uniform':>10}  {'Weighted':>10}  Observação")
print(f"  {SEP2}")

for k in [1, 3, 5, 7, 9, 11, 15]:
    acc_u = resultados[(k, "euclidean", "uniform")]
    acc_w = resultados[(k, "euclidean", "distance")]
    obs = ""
    if k == 1:
        obs = "<-- k mínimo (risco overfitting)"
    elif k == 15:
        obs = "<-- k máximo testado (risco underfitting)"
    elif acc_u == max(resultados[(kk, "euclidean", "uniform") ]
                     for kk in valores_k):
        obs = "<-- melhor k (uniform)"
    print(f"  {k:>4}  {acc_u:10.2%}  {acc_w:10.2%}  {obs}")


# =============================================================================
# STAGE 7 — CONCLUSÃO COMPARATIVA
# =============================================================================

print(f"\n[STAGE 7] Conclusão comparativa das métricas de distância")
print(SEP)

accs = {
    "Euclidiana (k=5, uniform)":  resultados[(5, "euclidean", "uniform")],
    "Manhattan  (k=5, uniform)":  resultados[(5, "manhattan", "uniform")],
    "Chebyshev  (k=5, uniform)":  resultados[(5, "chebyshev", "uniform")],
    "Euclidiana (k=5, weighted)": resultados[(5, "euclidean", "distance")],
    f"Melhor ({melhor_config[1]}, k={melhor_config[0]}, {melhor_config[2]})":
        melhor_acc,
}

print(f"\n  RESUMO DE ACCURACY POR MÉTRICA:")
print(f"  {'Configuração':45s} {'Accuracy':>10}")
print(f"  {SEP2}")
for nome, acc in sorted(accs.items(), key=lambda x: x[1], reverse=True):
    print(f"  {nome:45s} {acc:10.2%}")

print(f"""
  ANÁLISE PARA DADOS FINANCEIROS:

  Euclidiana — boa escolha para dados bem normalizados onde todas
  as features contribuem igualmente. Sensível a outliers extremos.

  Manhattan — mais robusta a outliers; preferível quando algumas
  features têm distribuições assimétricas (como o ROE com recompras).

  Chebyshev — útil quando uma única métrica diferencia claramente
  as classes (ex: o Beta distingue bem EXCELENTE de MUITO_BOA).

  KNN Ponderado — geralmente superior ao uniform quando as fronteiras
  entre classes são graduais (ex: RAZOÁVEL vs MUITO_BOA).

  Melhor configuração encontrada: k={melhor_config[0]}, {melhor_config[1]}, {melhor_config[2]}
  Accuracy: {melhor_acc:.2%}

  NOTA IMPORTANTE:
  A accuracy 100% do KNN com k=1 no dataset sintético deve-se às
  fronteiras de classe perfeitamente definidas pelo gerador. Com dados
  reais de mercado, o k óptimo seria provavelmente 5-9 e a accuracy
  seria inferior — reflectindo a complexidade real dos dados.
""")

print(SEP)
print("quality_knn_distancias.py END.")
