# test_leakage.py
import pandas as pd
import numpy as np
from quality_investor_classifier import preparar_dados, FEATURE_NAMES

# Criar DataFrame dummy com as colunas corretas
np.random.seed(42)
n_amostras = 100
dados = np.random.randn(n_amostras, len(FEATURE_NAMES)) * 10  # valores com desvio 10

# Garantir valores positivos para algumas features que o modelo espera
for i, col in enumerate(FEATURE_NAMES):
    if col in ["beta", "pe_ratio", "debt_ebitda", "goodwill_ratio"]:
        dados[:, i] = np.abs(dados[:, i]) + 1  # garantir positivos

df = pd.DataFrame(dados, columns=FEATURE_NAMES)
df["quality_class"] = np.random.randint(0, 5, n_amostras)

print("=" * 60)
print("TESTE PARA VERIFICAR DATA LEAKAGE")
print("=" * 60)

# Chamar preparar_dados
X, y, _ = preparar_dados(df)

print(f"\nShape de X: {X.shape}")
print(f"Tipo de X: {type(X)}")
print(f"\nEstatísticas de X (deve parecer dados BRUTOS, não normalizados):")
print(f"  Média: {X.mean():.4f}")
print(f"  Desvio padrão: {X.std():.4f}")
print(f"  Mínimo: {X.min():.2f}")
print(f"  Máximo: {X.max():.2f}")

print("\n" + "-" * 60)
print("ANÁLISE:")

if -3 < X.mean() < 3 and 0.8 < X.std() < 1.2:
    print("⚠️  ERRO: Os dados PARECEM normalizados (média≈0, std≈1)")
    print("    Isto indica que preparar_dados ainda está a normalizar!")
    print("    → DATA LEAKAGE CONFIRMADO")
else:
    print("✅ CORRETO: Os dados NÃO estão normalizados (valores brutos)")
    print("    preparar_dados apenas extrai X e y, sem normalizar.")
    print("    → Não há data leakage aqui")

print("\n" + "=" * 60)
print("Teste concluído")