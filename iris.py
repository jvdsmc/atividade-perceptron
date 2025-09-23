# iris.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import time

from perceptron import Perceptron
from util import plot_decision_regions

# --- INÍCIO DO EXERCÍCIO 1: IRIS DATASET ---

print("=" * 50)
print("EXERCÍCIO 1: IRIS DATASET (Setosa vs. Versicolor)")
print("=" * 50)

# PASSO 1: Carregar e Preparar o Dataset
# Conforme instruído no PDF
iris = datasets.load_iris()

# Filtrar para usar apenas as classes 0 (Setosa) e 1 (Versicolor)
mask = iris.target != 2
X = iris.data[mask]
y = iris.target[mask]

# Usar apenas as duas features sugeridas para visualização:
# comprimento da sépala (índice 0) e comprimento da pétala (índice 2)
X = X[:, [0, 2]]

print(f"Dataset carregado e filtrado:")
print(f"- Amostras: {X.shape[0]}")
print(f"- Features selecionadas: {X.shape[1]} (Comprimento da Sépala, Comprimento da Pétala)")
print(f"- Classes: {np.unique(y)} ({iris.target_names[0]} vs {iris.target_names[1]})")

# PASSO 2: Dividir em Treino e Teste (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3, # 30% para teste
    random_state=42,
    stratify=y # Mantém a proporção das classes
)

print(f"\nDivisão treino/teste:")
print(f"- Treino: {len(X_train)} amostras")
print(f"- Teste: {len(X_test)} amostras")

# PASSO 3: Normalização dos Dados
# Essencial para a convergência do Perceptron
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

# PASSO 4: Treinar o Perceptron
ppn = Perceptron(learning_rate=0.01, n_epochs=50)

start_time = time.time()
ppn.fit(X_train_std, y_train)
end_time = time.time()
training_time = end_time - start_time

# PASSO 5: Avaliar o Modelo e Reportar Resultados
y_pred_train = ppn.predict(X_train_std)
train_accuracy = accuracy_score(y_train, y_pred_train)

y_pred_test = ppn.predict(X_test_std)
test_accuracy = accuracy_score(y_test, y_pred_test)

conf_matrix = confusion_matrix(y_test, y_pred_test)

print(f"\nResultados:")
print(f"- Acurácia no treino: {train_accuracy:.2%}")
print(f"- Acurácia no teste: {test_accuracy:.2%}")
print(f"- Tempo de treinamento: {training_time:.4f} segundos")

# Verificar em qual época o modelo convergiu
if 0 in ppn.errors_history:
    conv_epoch = ppn.errors_history.index(0) + 1
    print(f"- Convergiu na época: {conv_epoch}")
else:
    print("- Não convergiu completamente dentro de {ppn.n_epochs} épocas.")

print("\nMatriz de Confusão (Teste):")
print(conf_matrix)

# PASSO 6: Visualizar Resultados
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Subplot 1: Regiões de Decisão
axes[0].set_title('Regiões de Decisão - Iris (Setosa vs Versicolor)')
plot_decision_regions(X_train_std, y_train, classifier=ppn)
axes[0].set_xlabel('Comprimento da Sépala (normalizado)')
axes[0].set_ylabel('Comprimento da Pétala (normalizado)')
axes[0].legend(loc='upper left')

# Subplot 2: Curva de Convergência
axes[1].plot(range(1, len(ppn.errors_history) + 1), ppn.errors_history, marker='o')
axes[1].set_xlabel('Épocas')
axes[1].set_ylabel('Número de erros de classificação')
axes[1].set_title('Convergência do Treinamento')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()