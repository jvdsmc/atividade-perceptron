# ruido.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from perceptron import Perceptron
from util import plot_decision_regions

# --- INÍCIO DO EXERCÍCIO 4: DATASET COM RUÍDO ---

print("=" * 50)
print("EXERCÍCIO 4: DATASET DE CLASSIFICAÇÃO COM RUÍDO")
print("=" * 50)

# PASSO 1: Gerar o Dataset
# Conforme instruído, com sobreposição e ruído nos rótulos
X, y = datasets.make_classification(
    n_samples=300,        # Aumentei para ter mais dados para validação
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    class_sep=1.5,        # Controla separação (menor = mais sobreposição)
    flip_y=0.05,          # 5% de ruído nos rótulos (rótulos errados de propósito)
    random_state=42
)

print(f"Dataset gerado:")
print(f"- Amostras: {X.shape[0]}")
print(f"- Features: {X.shape[1]}")
print(f"- Classes: {np.unique(y)}")

# PASSO 2: Dividir em Treino, Validação e Teste
# Primeiro, separamos o conjunto de teste (20%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Depois, separamos o restante em treino (75%) e validação (25%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)

print(f"\nDivisão dos dados:")
print(f"- Treino: {len(X_train)} amostras")
print(f"- Validação: {len(X_val)} amostras")
print(f"- Teste: {len(X_test)} amostras")

# PASSO 3: Normalização
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_val_std = scaler.transform(X_val) # Usa a escala do treino
X_test_std = scaler.transform(X_test) # Usa a escala do treino

# PASSO 4: Treinar o Perceptron com Early Stopping
# Aumentamos as épocas e definimos a paciência para o early stopping
ppn = Perceptron(learning_rate=0.01, n_epochs=500, patience=15)
ppn.fit(X_train_std, y_train, X_val=X_val_std, y_val=y_val)

# PASSO 5: Avaliar o Modelo no Conjunto de Teste
y_pred = ppn.predict(X_test_std)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nResultados no Conjunto de Teste:")
print(f"- Acurácia final: {accuracy:.2%}")

print("\nRelatório de Classificação (Teste):")
print(classification_report(y_test, y_pred))

# PASSO 6: Visualizar Resultados
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Subplot 1: Regiões de Decisão
axes[0].set_title('Regiões de Decisão - Dataset com Ruído')
plot_decision_regions(X_train_std, y_train, classifier=ppn)
axes[0].set_xlabel('Feature 1 (normalizada)')
axes[0].set_ylabel('Feature 2 (normalizada)')
axes[0].legend(loc='upper left')

# Subplot 2: Curva de Acurácia de Validação
axes[1].plot(range(1, len(ppn.val_accuracy_history) + 1), ppn.val_accuracy_history, marker='o')
axes[1].set_xlabel('Épocas')
axes[1].set_ylabel('Acurácia de Validação')
axes[1].set_title('Evolução da Acurácia de Validação')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()