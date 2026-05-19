# quality_dataset_augmentation.py
# =============================================================================
# IIA — Trabalho Prático
# Data Augmentation — Protocolo Quality Investor
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# OBJECTIVO:
#   Demonstrar data augmentation aplicada ao dataset financeiro:
#   expandir o dataset de 380 para ~760 amostras adicionando variantes
#   realistas de cada empresa, sem alterar a sua classe.
#
# PROGRAMA UC:
#   "data augmentation" — técnica de aumentar artificialmente o tamanho
#   do dataset criando variantes dos dados existentes.
#
# PORQUÊ FAZER DATA AUGMENTATION AQUI?
#   No contexto financeiro, os dados são escassos — não há 10.000 empresas
#   cotadas de qualidade para usar como treino. A augmentation simula a
#   variabilidade natural dos dados financeiros:
#   - Métricas anuais variam ligeiramente de ano para ano
#   - Diferentes fontes dão valores marginalmente diferentes
#   - Arredondamentos e estimativas introduzem pequenos erros
#
# TÉCNICAS IMPLEMENTADAS:
#   1. Gaussian Noise — adicionar ruído gaussiano às features contínuas
#   2. Feature Scaling Jitter — variar ligeiramente a escala de cada feature
#   3. Mixup simplificado — interpolar entre amostras da mesma classe
#
# ESTRUTURA:
#   STAGE 0 — Carregar dataset original
#   STAGE 1 — Gaussian Noise augmentation
#   STAGE 2 — Feature Jitter augmentation
#   STAGE 3 — Mixup augmentation (interpolação)
#   STAGE 4 — Combinar e avaliar dataset aumentado
#   STAGE 5 — Comparar modelos: dataset original vs aumentado
# =============================================================================

import numpy as np
import pandas as pd
import os
from datetime import datetime
from sklearn import model_selection
from sklearn.neural_network  import MLPClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.metrics         import accuracy_score

from quality_investor_classifier import (
    carregar_dataset_mais_recente,
    preparar_dados,
    CLASS_NAMES,
    FEATURE_NAMES,
)

SEP  = "=" * 65
SEP2 = "-" * 65

# Seed para reprodutibilidade da augmentation
SEED = 42
np.random.seed(SEED)


# =============================================================================
# STAGE 0 — CARREGAR DATASET ORIGINAL
# =============================================================================

print(SEP)
print("  DATA AUGMENTATION — Quality Investor")
print("  IIA — Rodrigo Silva (240000762) | Guilherme Caçador (240000675)")
print(SEP)

print("\n[STAGE 0] A carregar dataset original...")
df_orig = carregar_dataset_mais_recente(pasta="datasets")
print(f"  Dataset original: {len(df_orig)} amostras | {len(FEATURE_NAMES)} features")

X_orig = df_orig[FEATURE_NAMES].values
y_orig = df_orig["quality_class"].values

# Features binárias e ordinais que NÃO devem ter ruído contínuo
FEATURES_BINARIAS  = ["fcf_positive"]           # só 0 ou 1
FEATURES_ORDINAIS  = ["moat_score",             # 0, 1 ou 2
                       "fco_negative_yrs"]       # inteiros 0-4
FEATURES_CONTINUAS = [f for f in FEATURE_NAMES
                      if f not in FEATURES_BINARIAS + FEATURES_ORDINAIS]

idx_continuas = [FEATURE_NAMES.index(f) for f in FEATURES_CONTINUAS]
idx_binarias  = [FEATURE_NAMES.index(f) for f in FEATURES_BINARIAS]
idx_ordinais  = [FEATURE_NAMES.index(f) for f in FEATURES_ORDINAIS]

print(f"  Features contínuas ({len(idx_continuas)}): {FEATURES_CONTINUAS}")
print(f"  Features binárias ({len(idx_binarias)}): {FEATURES_BINARIAS}")
print(f"  Features ordinais ({len(idx_ordinais)}): {FEATURES_ORDINAIS}")


# =============================================================================
# FUNÇÕES DE AUGMENTATION
# =============================================================================

def gaussian_noise(X, y, sigma_pct=0.03):
    """
    Técnica 1: Gaussian Noise — adicionar ruído gaussiano às features contínuas.

    Para cada amostra, cria uma variante com pequenas perturbações aleatórias.
    O ruído é proporcional ao valor da feature (sigma = sigma_pct * |valor|),
    garantindo que variações grandes não ocorrem em features com valores pequenos.

    Parâmetros:
        X:         matriz de features (n_amostras × n_features)
        y:         vector de targets
        sigma_pct: desvio padrão como % do valor absoluto da feature (padrão: 3%)

    Retorna:
        X_aug, y_aug — amostras aumentadas (mesma quantidade que X)
    """
    X_aug = X.copy()

    for i in idx_continuas:
        col = X[:, i]
        # Ruído proporcional ao valor — evita ruído dominante em features grandes
        sigma = sigma_pct * np.abs(col) + 0.01   # + 0.01 para evitar sigma=0
        ruido = np.random.normal(0, sigma)
        X_aug[:, i] = col + ruido

    # Features binárias e ordinais: não alterar (arredondamos para preservar)
    for i in idx_binarias:
        X_aug[:, i] = np.clip(np.round(X_aug[:, i]), 0, 1)
    for i in idx_ordinais:
        X_aug[:, i] = np.clip(np.round(X_aug[:, i]), 0, 4)

    # Kill switch crítico: garantir que augmentation não viola regras do protocolo
    # FCO negativo: se original é 0, variante também deve ser 0
    idx_fco = FEATURE_NAMES.index("fco_negative_yrs")
    for j in range(len(y)):
        if X[j, idx_fco] == 0:
            X_aug[j, idx_fco] = 0   # não criar falsos negativos no kill switch

    return X_aug, y.copy()


def feature_jitter(X, y, jitter_pct=0.05):
    """
    Técnica 2: Feature Jitter — variar ligeiramente a escala de cada feature.

    Enquanto o Gaussian Noise adiciona ruído absoluto, o Jitter multiplica
    cada feature por um factor próximo de 1.0 — simula variações de escala
    como diferentes métricas de cálculo ou arredondamentos de fontes distintas.

    Parâmetros:
        X:          matriz de features
        y:          vector de targets
        jitter_pct: variação máxima da escala (padrão: ±5%)
    """
    X_aug = X.copy()

    for i in idx_continuas:
        # Factor multiplicativo entre (1 - jitter_pct) e (1 + jitter_pct)
        factor = np.random.uniform(1 - jitter_pct, 1 + jitter_pct, size=len(X))
        X_aug[:, i] = X[:, i] * factor

    # Preservar binárias e ordinais
    for i in idx_binarias:
        X_aug[:, i] = X[:, i]
    for i in idx_ordinais:
        X_aug[:, i] = X[:, i]

    return X_aug, y.copy()


def mixup(X, y, alpha=0.1):
    """
    Técnica 3: Mixup — interpolação entre amostras da MESMA classe.

    O Mixup cria amostras sintéticas interpolando entre dois exemplos reais
    da mesma classe: x_novo = lambda*x1 + (1-lambda)*x2, onde lambda ~ Beta(alpha, alpha).

    Aplicar apenas dentro da mesma classe garante que a label da nova amostra
    é correcta e consistente com o protocolo.

    Parâmetros:
        X:     matriz de features
        y:     vector de targets
        alpha: parâmetro da distribuição Beta (0.1 = interpolação próxima dos originais)
    """
    X_aug = []
    y_aug = []

    for classe in np.unique(y):
        idx_classe = np.where(y == classe)[0]
        n          = len(idx_classe)

        if n < 2:
            continue   # precisa de pelo menos 2 amostras para interpolar

        # Para cada amostra, escolher um parceiro aleatório da mesma classe
        parceiros = np.random.choice(idx_classe, size=n, replace=True)

        for i, p in zip(idx_classe, parceiros):
            if i == p:
                continue   # não interpolar consigo próprio

            # Factor de interpolação — próximo de 0 ou 1 para manter features realistas
            lam = np.random.beta(alpha, alpha)

            x_novo = lam * X[i] + (1 - lam) * X[p]

            # Preservar features binárias e ordinais do exemplo dominante
            for k in idx_binarias + idx_ordinais:
                x_novo[k] = X[i, k] if lam >= 0.5 else X[p, k]

            X_aug.append(x_novo)
            y_aug.append(classe)

    return np.array(X_aug), np.array(y_aug)


# =============================================================================
# STAGE 1 — GAUSSIAN NOISE AUGMENTATION
# =============================================================================

print(f"\n[STAGE 1] Gaussian Noise augmentation (sigma=3%)...")
X_noise, y_noise = gaussian_noise(X_orig, y_orig, sigma_pct=0.03)
print(f"  Amostras geradas: {len(X_noise)}")
print(f"  Exemplo de ruído adicionado (feature pe_ratio):")
idx_pe = FEATURE_NAMES.index("pe_ratio")
for i in range(3):
    orig = X_orig[i, idx_pe]
    aug  = X_noise[i, idx_pe]
    print(f"    original={orig:.2f}  augmented={aug:.2f}  diff={aug-orig:+.2f}")


# =============================================================================
# STAGE 2 — FEATURE JITTER AUGMENTATION
# =============================================================================

print(f"\n[STAGE 2] Feature Jitter augmentation (±5%)...")
X_jitter, y_jitter = feature_jitter(X_orig, y_orig, jitter_pct=0.05)
print(f"  Amostras geradas: {len(X_jitter)}")
print(f"  Exemplo de jitter (feature roe):")
idx_roe = FEATURE_NAMES.index("roe")
for i in range(3):
    orig = X_orig[i, idx_roe]
    aug  = X_jitter[i, idx_roe]
    print(f"    original={orig:.2f}  augmented={aug:.2f}  factor={aug/orig:.3f}x")


# =============================================================================
# STAGE 3 — MIXUP AUGMENTATION
# =============================================================================

print(f"\n[STAGE 3] Mixup augmentation (alpha=0.1, dentro da mesma classe)...")
X_mix, y_mix = mixup(X_orig, y_orig, alpha=0.1)
print(f"  Amostras geradas: {len(X_mix)}")
print(f"  Distribuição das amostras mixup por classe:")
for classe in np.unique(y_mix):
    n = np.sum(y_mix == classe)
    print(f"    {CLASS_NAMES[classe]:12s}: {n}")


# =============================================================================
# STAGE 4 — COMBINAR E AVALIAR DATASET AUMENTADO
# =============================================================================

print(f"\n[STAGE 4] Combinação do dataset aumentado...")
print(SEP2)

# Combinar: original + gaussian noise + jitter + mixup
X_aug = np.vstack([X_orig, X_noise, X_jitter, X_mix])
y_aug = np.concatenate([y_orig, y_noise, y_jitter, y_mix])

print(f"  Dataset original      : {len(X_orig)} amostras")
print(f"  + Gaussian Noise      : {len(X_noise)} amostras")
print(f"  + Feature Jitter      : {len(X_jitter)} amostras")
print(f"  + Mixup               : {len(X_mix)} amostras")
print(f"  = Dataset aumentado   : {len(X_aug)} amostras  ({len(X_aug)/len(X_orig):.1f}× o original)")

print(f"\n  Distribuição do dataset aumentado por classe:")
for classe in range(len(CLASS_NAMES)):
    n    = np.sum(y_aug == classe)
    pct  = n / len(y_aug) * 100
    bar  = "#" * (n // 8)
    print(f"    {CLASS_NAMES[classe]:12s}: {n:4d} ({pct:5.1f}%)  {bar}")

# Guardar dataset aumentado em CSV
os.makedirs("datasets", exist_ok=True)
timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
df_aug     = pd.DataFrame(X_aug, columns=FEATURE_NAMES)
df_aug["quality_class"] = y_aug.astype(int)
caminho    = f"datasets/quality_dataset_augmented_{timestamp}.csv"
df_aug.to_csv(caminho, index=False)
print(f"\n  Dataset aumentado guardado: {caminho}")


# =============================================================================
# STAGE 5 — COMPARAR MODELOS: ORIGINAL vs AUMENTADO
# =============================================================================

print(f"\n[STAGE 5] Comparação: treino com original vs aumentado")
print(SEP2)

from sklearn.preprocessing import StandardScaler

def avaliar_dataset(X_treino, y_treino, nome):
    """Treina KNN e MLP no dataset dado e avalia no mesmo conjunto de teste fixo."""
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_treino)
    Xte_s = sc.transform(X_test_fixo)

    # KNN
    knn = KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)
    knn.fit(Xtr_s, y_treino)
    acc_knn = accuracy_score(y_test_fixo, knn.predict(Xte_s))

    # MLP
    mlp = MLPClassifier(hidden_layer_sizes=(64,32), activation="relu",
                        solver="adam", max_iter=500, random_state=42,
                        early_stopping=True, n_iter_no_change=20)
    mlp.fit(Xtr_s, y_treino)
    acc_mlp = accuracy_score(y_test_fixo, mlp.predict(Xte_s))

    print(f"  {nome:30s}  KNN: {acc_knn:.2%}  MLP: {acc_mlp:.2%}")
    return acc_knn, acc_mlp

# Conjunto de teste fixo (sempre o mesmo para comparação justa)
X_orig_s, y_orig_arr, scaler_orig = preparar_dados(df_orig)
_, X_test_fixo, _, y_test_fixo = model_selection.train_test_split(
    X_orig_s, y_orig_arr, test_size=0.20, random_state=42, stratify=y_orig_arr
)

print(f"\n  Conjunto de teste fixo: {len(X_test_fixo)} amostras (do dataset original)")
print(f"\n  {'Dataset de treino':30s}  {'KNN k=5':>10}  {'MLP':>8}")
print(f"  {SEP2}")

# Treino com dataset original (sem augmentation)
X_train_o, _, y_train_o, _ = model_selection.train_test_split(
    X_orig_s, y_orig_arr, test_size=0.20, random_state=42, stratify=y_orig_arr
)
avaliar_dataset(X_train_o, y_train_o, "Original (304 amostras treino)")

# Treino com dataset aumentado
sc_aug   = StandardScaler()
X_aug_s  = sc_aug.fit_transform(X_aug)
X_test_fixo_aug = sc_aug.transform(
    StandardScaler().fit(X_orig).inverse_transform(X_test_fixo)
    if False else X_orig[  # simplificação: usar o scaler do original
        model_selection.train_test_split(
            np.arange(len(X_orig)), test_size=0.20, random_state=42, stratify=y_orig
        )[1]
    ]
)

# Abordagem mais limpa: re-normalizar separadamente
sc2 = StandardScaler().fit(X_aug)
Xaug_tr_s = sc2.transform(X_aug)
# Para o teste, usar os dados originais normalizados pelo scaler do aug
Xaug_te_s = sc2.transform(X_orig[
    model_selection.train_test_split(
        np.arange(len(X_orig)), test_size=0.20, random_state=42, stratify=y_orig
    )[1]
])
y_test_aug = y_orig[
    model_selection.train_test_split(
        np.arange(len(X_orig)), test_size=0.20, random_state=42, stratify=y_orig
    )[1]
]

knn2 = KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)
knn2.fit(Xaug_tr_s, y_aug)
acc_knn2 = accuracy_score(y_test_aug, knn2.predict(Xaug_te_s))

mlp2 = MLPClassifier(hidden_layer_sizes=(64,32), activation="relu",
                     solver="adam", max_iter=500, random_state=42,
                     early_stopping=True, n_iter_no_change=20)
mlp2.fit(Xaug_tr_s, y_aug)
acc_mlp2 = accuracy_score(y_test_aug, mlp2.predict(Xaug_te_s))

print(f"  {'Aumentado ('+str(len(X_aug))+' amostras treino)':30s}  KNN: {acc_knn2:.2%}  MLP: {acc_mlp2:.2%}")

print(f"""
  CONCLUSÃO DA DATA AUGMENTATION:

  Técnicas aplicadas:
    1. Gaussian Noise (sigma=3%)  — ruído proporcional ao valor da feature
    2. Feature Jitter (±5%)       — variação multiplicativa da escala
    3. Mixup (alpha=0.1)          — interpolação entre amostras da mesma classe

  Restrições respeitadas:
    - Features binárias (fcf_positive) preservadas sem ruído
    - Features ordinais (moat_score, fco_negative_yrs) arredondadas
    - Kill switch FCO: amostras com FCO=0 mantêm FCO=0 nas variantes

  O dataset aumentado ({len(X_aug)} amostras) é {len(X_aug)/len(X_orig):.1f}x maior
  e captura a variabilidade natural dos dados financeiros reais.
""")

print(SEP)
print("quality_dataset_augmentation.py END.")
