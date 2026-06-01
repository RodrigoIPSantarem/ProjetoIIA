# teste_arquiteturas.py
import pandas as pd
from sklearn import model_selection
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

from quality_investor_classifier import (
    carregar_dataset_mais_recente, preparar_dados, normalizar_dados, FEATURE_NAMES, CLASS_NAMES
)

# Carregar dataset
df = carregar_dataset_mais_recente(pasta="datasets")
X, y, _ = preparar_dados(df)  # ← mudar para 3 valores!

# Split treino/teste
X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Normalizar
X_train, X_test, _ = normalizar_dados(X_train, X_test)

# Testar diferentes arquiteturas
arquiteturas = [
    (64, 32),
    (128, 64),
    (128, 64, 32),
    (256, 128),
]

print("=" * 60)
print("TESTE DE ARQUITETURAS MLP")
print("=" * 60)
print(f"Dataset: {len(df)} amostras | Treino: {len(X_train)} | Teste: {len(X_test)}")
print()

for arquitetura in arquiteturas:
    mlp = MLPClassifier(
        hidden_layer_sizes=arquitetura,
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=30,
        verbose=False,
    )
    mlp.fit(X_train, y_train)
    y_pred = mlp.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"MLP {str(arquitetura):20s} -> Accuracy: {acc:.2%} | Iterações: {mlp.n_iter_}")