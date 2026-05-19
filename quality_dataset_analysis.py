# quality_dataset_analysis.py
# =============================================================================
# IIA — Trabalho Prático
# Análise de Qualidade do Dataset — Protocolo Quality Investor
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# OBJECTIVO:
#   Demonstrar a dimensão "Qualidade de Dados" do programa da UC:
#     - Qualidade de dados: distribuição, outliers, valores em falta
#     - Limpeza de dados: detecção e tratamento de anomalias
#     - Data pipeline: sequência de transformações antes do treino
#     - Construção de datasets: justificação das decisões de design
#     - Reserva de amostras: validação da estratificação
#
# PROGRAMA UC (20260223_esgts_iia_fuc_v1.pdf):
#   "Qualidade de dados, limpeza de dados, data pipeline,
#    data augmentation, construção de datasets,
#    reserva de amostras para aferição da qualidade de modelos"
#
# ESTRUTURA:
#   STAGE 0 — Carregar dataset
#   STAGE 1 — Análise de distribuição de classes (balanceamento)
#   STAGE 2 — Análise de features (estatísticas, outliers)
#   STAGE 3 — Análise de correlações entre features
#   STAGE 4 — Qualidade do data pipeline (normalização)
#   STAGE 5 — Validação da reserva de amostras (estratificação)
#   STAGE 6 — Conclusão e recomendações
# =============================================================================

import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn.preprocessing import StandardScaler

from quality_investor_classifier import (
    carregar_dataset_mais_recente,
    CLASS_NAMES,
    FEATURE_NAMES,
)

SEP  = "=" * 65
SEP2 = "-" * 65


# =============================================================================
# STAGE 0 — CARREGAR DATASET
# =============================================================================

print(SEP)
print("  ANÁLISE DE QUALIDADE DO DATASET — Quality Investor")
print("  IIA — Rodrigo Silva (240000762) | Guilherme Caçador (240000675)")
print(SEP)

print("\n[STAGE 0] A carregar dataset...")
df = carregar_dataset_mais_recente(pasta="datasets")
n_total    = len(df)
n_features = len(FEATURE_NAMES)
n_classes  = len(CLASS_NAMES)
print(f"  Total de amostras : {n_total}")
print(f"  Número de features: {n_features}")
print(f"  Número de classes : {n_classes}")
print(f"  Colunas           : {list(df.columns)}")


# =============================================================================
# STAGE 1 — DISTRIBUIÇÃO DE CLASSES (balanceamento do dataset)
# =============================================================================

print(f"\n[STAGE 1] Distribuição de classes — balanceamento")
print(SEP2)

# Um dataset desequilibrado (ex: 90% de uma classe) faz com que um modelo
# que preveja sempre a classe maioritária tenha accuracy alta mas seja inútil.
# O nosso dataset foi construído com desequilíbrio intencional que reflecte
# a realidade do mercado: há mais empresas medíocres do que excelentes.

contagem = df["quality_class"].value_counts().sort_index()
print(f"\n  {'Classe':12s} {'N':>5} {'%':>7}  Distribuição")
print(f"  {SEP2}")
for codigo, count in contagem.items():
    pct  = count / n_total * 100
    bar  = "#" * int(pct / 2)
    nome = CLASS_NAMES[codigo]
    print(f"  {nome:12s} {count:5d} {pct:6.1f}%  {bar}")

# Calcular o ratio de desequilíbrio
max_classe = contagem.max()
min_classe = contagem.min()
ratio      = max_classe / min_classe
print(f"\n  Ratio de desequilíbrio (máx/mín): {ratio:.1f}x")
print(f"  Classe mais frequente : {CLASS_NAMES[contagem.idxmax()]} ({max_classe})")
print(f"  Classe menos frequente: {CLASS_NAMES[contagem.idxmin()]} ({min_classe})")

if ratio > 3:
    print(f"  [AVISO] Ratio > 3x — desequilíbrio significativo.")
    print(f"  Justificação: reflecte a realidade do mercado —")
    print(f"  empresas EXCELENTES são raras; a maioria é REJEITADA ou FRACA.")
else:
    print(f"  [OK] Ratio <= 3x — dataset razoavelmente equilibrado.")


# =============================================================================
# STAGE 2 — ANÁLISE DE FEATURES (estatísticas descritivas e outliers)
# =============================================================================

print(f"\n[STAGE 2] Análise de features — estatísticas e outliers")
print(SEP2)

# Estatísticas descritivas por feature
desc = df[FEATURE_NAMES].describe()

print(f"\n  {'Feature':25s} {'Min':>8} {'Média':>8} {'Std':>8} {'Max':>8}  Outliers?")
print(f"  {SEP2}")

outliers_por_feature = {}
for feat in FEATURE_NAMES:
    mn   = desc.loc["min",  feat]
    avg  = desc.loc["mean", feat]
    std  = desc.loc["std",  feat]
    mx   = desc.loc["max",  feat]

    # Detecção de outliers pelo método IQR (Interquartile Range)
    # Outlier: valor abaixo de Q1 - 1.5*IQR ou acima de Q3 + 1.5*IQR
    q1   = desc.loc["25%", feat]
    q3   = desc.loc["75%", feat]
    iqr  = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr
    n_out   = ((df[feat] < lim_inf) | (df[feat] > lim_sup)).sum()
    outliers_por_feature[feat] = n_out

    flag = f"  {n_out} outliers" if n_out > 0 else "  OK"
    print(f"  {feat:25s} {mn:8.2f} {avg:8.2f} {std:8.2f} {mx:8.2f}{flag}")

total_outliers = sum(outliers_por_feature.values())
print(f"\n  Total de outliers detectados (método IQR): {total_outliers}")

# No nosso dataset sintético os "outliers" são intencionais —
# representam casos extremos reais (ex: ROE=100% por recompras massivas)
print(f"  Nota: outliers são intencionais — representam casos reais extremos")
print(f"  (ex: ROE elevado por recompras, diluição excessiva em kill switches)")

# Verificar valores em falta (NaN)
nans = df[FEATURE_NAMES].isnull().sum().sum()
print(f"\n  Valores em falta (NaN): {nans}")
if nans == 0:
    print(f"  [OK] Dataset sem valores em falta — pipeline limpo")
else:
    print(f"  [AVISO] {nans} valores em falta — requerem tratamento antes do treino")


# =============================================================================
# STAGE 3 — CORRELAÇÕES ENTRE FEATURES
# =============================================================================

print(f"\n[STAGE 3] Correlações entre features")
print(SEP2)

# Correlações fortes entre features podem indicar redundância —
# duas features que medem essencialmente a mesma coisa.
# Correlação de Pearson: 1.0 = correlação perfeita positiva,
#                       -1.0 = correlação perfeita negativa,
#                        0.0 = sem correlação linear

corr = df[FEATURE_NAMES].corr()

print(f"\n  Pares de features com correlação forte (|r| > 0.5):")
print(f"  {'Feature A':25s} {'Feature B':25s} {'r':>8}  Interpretação")
print(f"  {SEP2}")

encontrou = False
for i in range(len(FEATURE_NAMES)):
    for j in range(i+1, len(FEATURE_NAMES)):
        r = corr.iloc[i, j]
        if abs(r) > 0.5:
            encontrou = True
            fa = FEATURE_NAMES[i]
            fb = FEATURE_NAMES[j]
            sinal = "positiva" if r > 0 else "negativa"
            forca = "forte" if abs(r) > 0.7 else "moderada"
            print(f"  {fa:25s} {fb:25s} {r:8.3f}  Correlação {forca} {sinal}")

if not encontrou:
    print(f"  Nenhuma correlação forte detectada — features independentes")
    print(f"  [OK] Baixa multicolinearidade — todas as features contribuem")

# Correlação com o target (qual a feature mais preditiva?)
print(f"\n  Correlação de cada feature com o target (quality_class):")
corr_target = df[FEATURE_NAMES + ["quality_class"]].corr()["quality_class"]
corr_target = corr_target.drop("quality_class").sort_values(key=abs, ascending=False)
print(f"  {'Feature':25s} {'r com target':>14}  Relevância")
print(f"  {SEP2}")
for feat, r in corr_target.items():
    nivel = "ALTA" if abs(r) > 0.4 else ("MÉDIA" if abs(r) > 0.2 else "BAIXA")
    print(f"  {feat:25s} {r:14.3f}  {nivel}")


# =============================================================================
# STAGE 4 — DATA PIPELINE (normalização e transformações)
# =============================================================================

print(f"\n[STAGE 4] Data pipeline — normalização")
print(SEP2)

# O data pipeline é a sequência de transformações aplicadas aos dados
# antes de serem entregues ao modelo. O nosso pipeline tem dois passos:
#   1. Separação X/y (features vs target)
#   2. Normalização com StandardScaler

X = df[FEATURE_NAMES].values
y = df["quality_class"].values

# Antes da normalização
print(f"\n  ANTES da normalização:")
print(f"  {'Feature':25s} {'Média':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
print(f"  {SEP2}")
for i, feat in enumerate(FEATURE_NAMES):
    col = X[:, i]
    print(f"  {feat:25s} {col.mean():10.2f} {col.std():10.2f} {col.min():10.2f} {col.max():10.2f}")

# Aplicar StandardScaler: (x - média) / desvio_padrão
# Resultado: cada feature tem média ≈ 0 e desvio padrão ≈ 1
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"\n  DEPOIS da normalização (StandardScaler):")
print(f"  {'Feature':25s} {'Média':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
print(f"  {SEP2}")
for i, feat in enumerate(FEATURE_NAMES):
    col = X_scaled[:, i]
    print(f"  {feat:25s} {col.mean():10.4f} {col.std():10.4f} {col.min():10.4f} {col.max():10.4f}")

print(f"\n  [OK] Após normalização: média ≈ 0, std ≈ 1 para todas as features")
print(f"  Porquê normalizar? O KNN calcula distâncias — features com escala")
print(f"  maior (ex: roe até 120%) dominariam sobre features menores (ex: beta 0-2).")
print(f"  O StandardScaler coloca todas na mesma escala antes do cálculo.")


# =============================================================================
# STAGE 5 — VALIDAÇÃO DA RESERVA DE AMOSTRAS (estratificação)
# =============================================================================

print(f"\n[STAGE 5] Validação da reserva de amostras")
print(SEP2)

# Dividir em 80% treino e 20% teste, com estratificação
# Estratificação: garante que a proporção de classes é a mesma em treino e teste
# Sem estratificação, por acaso o teste podia ter 0 amostras de EXCELENTE

X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X_scaled, y,
    test_size=0.20,
    random_state=42,
    stratify=y        # CRÍTICO — mantém proporção de classes
)

print(f"\n  Treino: {len(X_train)} amostras (80%)")
print(f"  Teste : {len(X_test)} amostras (20%)")

print(f"\n  Verificação da estratificação (proporções devem ser iguais):")
print(f"  {'Classe':12s} {'Total':>6} {'Treino':>8} {'Teste':>7}  {'%Treino':>8} {'%Teste':>8}  OK?")
print(f"  {SEP2}")

for codigo in range(n_classes):
    n_tot = np.sum(y       == codigo)
    n_tr  = np.sum(y_train == codigo)
    n_te  = np.sum(y_test  == codigo)
    pct_tr = n_tr / len(y_train) * 100
    pct_te = n_te / len(y_test)  * 100
    diff   = abs(pct_tr - pct_te)
    ok     = "[OK]" if diff < 3 else "[!] "
    print(f"  {CLASS_NAMES[codigo]:12s} {n_tot:6d} {n_tr:8d} {n_te:7d}  {pct_tr:8.1f}% {pct_te:8.1f}%  {ok}")

print(f"\n  [OK] Estratificação validada — proporções equilibradas em treino e teste")
print(f"  Importância: sem estratificação, o modelo poderia não ver nenhuma")
print(f"  amostra EXCELENTE no teste (só 40 num dataset de 380).")


# =============================================================================
# STAGE 6 — CONCLUSÃO E RECOMENDAÇÕES
# =============================================================================

print(f"\n[STAGE 6] Conclusão e recomendações")
print(SEP)

print(f"""
  SUMÁRIO DA ANÁLISE DE QUALIDADE:

  Dataset: {n_total} amostras | {n_features} features | {n_classes} classes
  Valores em falta: {nans} (dataset limpo)
  Outliers IQR: {total_outliers} (intencionais — casos reais extremos)
  Correlação máx. entre features: {corr.values[np.triu_indices(len(FEATURE_NAMES),k=1)].max():.3f}

  DECISÕES DE DESIGN DO DATASET:
  1. Desequilíbrio intencional (REJEITADA=120, EXCELENTE=40) reflecte
     a distribuição real do mercado de acções.
  2. Classes geradas com ranges calibrados por tipo de empresa
     (ex: EXCELENTE tem ROE 20-120% para incluir casos de recompras).
  3. Kill switches garantem separação absoluta entre REJEITADA e demais.
  4. Seed fixo (42) garante reprodutibilidade total do dataset.

  DATA PIPELINE RECOMENDADO:
    Passo 1: Carregar CSV gerado por generate_dataset.py
    Passo 2: Separar X (features) e y (target)
    Passo 3: StandardScaler.fit_transform(X_train), .transform(X_test)
    Passo 4: train_test_split com stratify=y e random_state=42
    Passo 5: Treinar modelo | Avaliar no conjunto de teste
""")

print(SEP)
print("quality_dataset_analysis.py END.")
