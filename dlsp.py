# dlsp.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Importa as classes e funções que você já criou
# Usaremos a versão original do Perceptron, sem Early Stopping,
# pois este dataset é perfeitamente separável e vai convergir.
from perceptron import Perceptron
from util import plot_decision_regions

# --- INÍCIO DO EXERCÍCIO 5: DATASET PERSONALIZADO ---

print("=" * 50)
print("EXERCÍCIO 5: DATASET LINEARMENTE SEPARÁVEL PERSONALIZADO")
print("=" * 50)

# PASSO 1: Criar o Dataset Customizado
# Conforme instruído no PDF
np.random.seed(42)
# Classe 0: 50 pontos centrados em (-2, -2)
class_0 = np.random.randn(50, 2) + np.array([-2, -2])
# Classe 1: 50 pontos centrados em (2, 2)
class_1 = np.random.randn(50, 2) + np.array([2, 2])

# Juntar os dados
X = np.vstack([class_0, class_1])
y = np.hstack([np.zeros(50), np.ones(50)])

print(f"Dataset customizado gerado:")
print(f"- Amostras: {X.shape[0]}")
print(f"- Features: {X.shape[1]}")
print(f"- Centros das classes: (-2, -2) e (2, 2)")

# PASSO 2: Dividir em Treino e Teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# OBS: Normalização (StandardScaler) não é estritamente necessária aqui,
# pois os dados já estão em uma escala razoável e o objetivo é a análise
# geométrica com as coordenadas originais.

# PASSO 3: Treinar o Perceptron
ppn = Perceptron(learning_rate=0.01, n_epochs=50)
ppn.fit(X_train, y_train)

# PASSO 4: Avaliar o Modelo
y_pred = ppn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nResultados:")
print(f"- Acurácia no teste: {accuracy:.2%}")

if 0 in ppn.errors_history:
    conv_epoch = ppn.errors_history.index(0) + 1
    print(f"- Convergiu na época: {conv_epoch}")
else:
    print("- Não convergiu.")

# PASSO 5: Análise Geométrica da Reta de Decisão
w = ppn.weights
b = ppn.bias
print("\nPesos aprendidos:")
print(f"- w1 (peso da feature 1): {w[0]:.4f}")
print(f"- w2 (peso da feature 2): {w[1]:.4f}")
print(f"- bias: {b:.4f}")

# A equação da fronteira de decisão é: w1*x1 + w2*x2 + bias = 0
# Isolando x2 (y no gráfico), temos: x2 = -(w1/w2)*x1 - (bias/w2)
slope = -w[0] / w[1]      # Inclinação da reta (m)
intercept = -b / w[1]   # Ponto onde a reta cruza o eixo y (c)
print("\nEquação da Reta de Decisão:")
print(f"x2 = {slope:.2f} * x1 + ({intercept:.2f})")

# PASSO 6: Visualizar Resultados
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Subplot 1: Regiões de Decisão e Reta Explícita
axes[0].set_title('Regiões de Decisão e Reta Aprendida')
plot_decision_regions(X, y, classifier=ppn)
# Para plotar a reta, criamos dois pontos x e calculamos os y correspondentes
x_values = np.array([X[:, 0].min() - 1, X[:, 0].max() + 1])
y_values = slope * x_values + intercept
# Plotamos a linha preta sobre a região de decisão
axes[0].plot(x_values, y_values, "k-", linewidth=3, label=f'Reta: x2 = {slope:.2f}x1 + {intercept:.2f}')
axes[0].set_xlabel('Feature 1')
axes[0].set_ylabel('Feature 2')
axes[0].legend(loc='upper left')
axes[0].set_ylim(X[:, 1].min() - 1, X[:, 1].max() + 1) # Ajuste de limites

# Subplot 2: Curva de Convergência
axes[1].plot(range(1, len(ppn.errors_history) + 1), ppn.errors_history, marker='o')
axes[1].set_xlabel('Épocas')
axes[1].set_ylabel('Número de erros')
axes[1].set_title('Convergência do Treinamento')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()