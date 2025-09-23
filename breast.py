# breast.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import time

from perceptron import Perceptron
from util import plot_decision_regions

# --- INÍCIO DO EXERCÍCIO 3: BREAST CANCER DATASET ---

# PASSO 1: Carregar o Dataset (fazemos isso uma vez no início)
cancer = datasets.load_breast_cancer()
X_full = cancer.data
y = cancer.target

print("=" * 50)
print("EXERCÍCIO 3: BREAST CANCER WISCONSIN")
print("=" * 50)
print(f"Dataset Carregado:")
print(f"- Amostras: {X_full.shape[0]}")
print(f"- Features: {X_full.shape[1]}")
print(f"- Classes: {list(cancer.target_names)}") # ['malignant' 'benign']

# --- VERSÃO A: Usando apenas 2 features para visualização ---

print("\n" + "=" * 20 + " VERSÃO A: 2 FEATURES " + "=" * 20)
# Usando as duas primeiras features como exemplo: 'mean radius' e 'mean texture'
X_a = X_full[:, [0, 1]]
features_a = cancer.feature_names[[0, 1]]
print(f"Usando as features: {list(features_a)}")

# Dividir em Treino e Teste
X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
    X_a, y, test_size=0.3, random_state=42, stratify=y)

# Normalização
scaler_a = StandardScaler()
X_train_std_a = scaler_a.fit_transform(X_train_a)
X_test_std_a = scaler_a.transform(X_test_a)

# Treinamento
ppn_a = Perceptron(learning_rate=0.01, n_epochs=100)
ppn_a.fit(X_train_std_a, y_train_a)

# Avaliação
y_pred_a = ppn_a.predict(X_test_std_a)
accuracy_a = accuracy_score(y_test_a, y_pred_a)
print(f"\nResultados (Versão A - 2 Features):")
print(f"- Acurácia no teste: {accuracy_a:.2%}")
if 0 not in ppn_a.errors_history:
    print(f"- Não convergiu em {ppn_a.n_epochs} épocas.")

# Métricas Adicionais
print("\nMatriz de Confusão (Versão A):")
print(confusion_matrix(y_test_a, y_pred_a))
print("\nRelatório de Classificação (Versão A):")
print(classification_report(y_test_a, y_pred_a, target_names=cancer.target_names))

# Visualização (Versão A)
fig_a, axes_a = plt.subplots(1, 2, figsize=(12, 5))
fig_a.suptitle('Versão A - 2 Features')
axes_a[0].set_title('Regiões de Decisão')
plot_decision_regions(X_train_std_a, y_train_a, classifier=ppn_a)
axes_a[0].set_xlabel(f'{features_a[0]} (normalizado)')
axes_a[0].set_ylabel(f'{features_a[1]} (normalizado)')
axes_a[0].legend(loc='upper left')

axes_a[1].set_title('Convergência do Treinamento')
axes_a[1].plot(range(1, len(ppn_a.errors_history) + 1), ppn_a.errors_history, marker='o')
axes_a[1].set_xlabel('Épocas')
axes_a[1].set_ylabel('Número de erros')
axes_a[1].grid(True, alpha=0.3)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])


# --- VERSÃO B: Usando todas as 30 features ---

print("\n" + "=" * 20 + " VERSÃO B: 30 FEATURES " + "=" * 20)
# Dividir em Treino e Teste
X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_full, y, test_size=0.3, random_state=42, stratify=y)

# Normalização
scaler_b = StandardScaler()
X_train_std_b = scaler_b.fit_transform(X_train_b)
X_test_std_b = scaler_b.transform(X_test_b)

# Treinamento
ppn_b = Perceptron(learning_rate=0.01, n_epochs=100)
ppn_b.fit(X_train_std_b, y_train_b)

# Avaliação
y_pred_b = ppn_b.predict(X_test_std_b)
accuracy_b = accuracy_score(y_test_b, y_pred_b)
print(f"\nResultados (Versão B - 30 Features):")
print(f"- Acurácia no teste: {accuracy_b:.2%}")
if 0 not in ppn_b.errors_history:
    print(f"- Não convergiu em {ppn_b.n_epochs} épocas.")

# Métricas Adicionais
print("\nMatriz de Confusão (Versão B):")
print(confusion_matrix(y_test_b, y_pred_b))
print("\nRelatório de Classificação (Versão B):")
print(classification_report(y_test_b, y_pred_b, target_names=cancer.target_names))

# Visualização (Apenas Curva de Convergência para a Versão B)
fig_b, ax_b = plt.subplots(figsize=(6, 5))
fig_b.suptitle('Versão B - 30 Features')
ax_b.set_title('Convergência do Treinamento')
ax_b.plot(range(1, len(ppn_b.errors_history) + 1), ppn_b.errors_history, marker='o')
ax_b.set_xlabel('Épocas')
ax_b.set_ylabel('Número de erros')
ax_b.grid(True, alpha=0.3)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# Mostra todos os gráficos no final
plt.show()