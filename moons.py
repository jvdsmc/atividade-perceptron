# moons.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import time

from perceptron import Perceptron
from util import plot_decision_regions

# --- INÍCIO DO EXERCÍCIO 2: MOONS DATASET ---

print("=" * 50)
print("EXERCÍCIO 2: MOONS DATASET (Dados não-linearmente separáveis)")
print("=" * 50)

# PASSO 1: Gerar o Dataset
# Conforme instruído no PDF, usamos make_moons
X, y = datasets.make_moons(
    n_samples=200,
    noise=0.15,      # Adiciona ruído para tornar o problema mais realista
    random_state=42
)

print(f"Dataset 'Moons' gerado:")
print(f"- Amostras: {X.shape[0]}")
print(f"- Features: {X.shape[1]}")
print(f"- Classes: {np.unique(y)}")

# PASSO 2: Dividir em Treino e Teste (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print(f"\nDivisão treino/teste:")
print(f"- Treino: {len(X_train)} amostras")
print(f"- Teste: {len(X_test)} amostras")

# PASSO 3: Normalização dos Dados
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

# PASSO 4: Treinar o Perceptron
# Usaremos mais épocas para dar ao Perceptron a chance de tentar convergir
ppn = Perceptron(learning_rate=0.01, n_epochs=100)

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
print(f"- Acurácia no teste: {test_accuracy:.2%} (Como esperado, a acurácia é baixa)")
print(f"- Tempo de treinamento: {training_time:.4f} segundos")

# Verificar em qual época o modelo convergiu (SPOILER: não vai)
if 0 in ppn.errors_history:
    conv_epoch = ppn.errors_history.index(0) + 1
    print(f"- Convergiu na época: {conv_epoch}")
else:
    print(f"- Não convergiu completamente em {ppn.n_epochs} épocas.")
    print(f"- Erros na última época: {ppn.errors_history[-1]}")

print("\nMatriz de Confusão (Teste):")
print(conf_matrix)

# PASSO 6: Visualizar Resultados
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Subplot 1: Regiões de Decisão
axes[0].set_title('Regiões de Decisão - Moons Dataset')
plot_decision_regions(X_train_std, y_train, classifier=ppn)
axes[0].set_xlabel('Feature 1 (normalizada)')
axes[0].set_ylabel('Feature 2 (normalizada)')
axes[0].legend(loc='upper left')

# Subplot 2: Curva de Convergência
axes[1].plot(range(1, len(ppn.errors_history) + 1), ppn.errors_history, marker='o')
axes[1].set_xlabel('Épocas')
axes[1].set_ylabel('Número de erros de classificação')
axes[1].set_title('Convergência do Treinamento')
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(bottom=0) # Garante que o eixo Y comece em 0

plt.tight_layout()
plt.show()