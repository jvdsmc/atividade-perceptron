# perceptron.py
import numpy as np
# Adicionado para calcular a acurácia de validação
from sklearn.metrics import accuracy_score

class Perceptron:
    # Adicionamos o parâmetro 'patience' para o Early Stopping
    def __init__(self, learning_rate=0.01, n_epochs=100, patience=10):
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        # Novo: Paciência é o número de épocas a esperar sem melhora
        self.patience = patience
        self.weights = None
        self.bias = None
        self.errors_history = []
        # Novo: Guarda o histórico da acurácia de validação para gráficos
        self.val_accuracy_history = []

    def activation(self, x):
        return np.where(x >= 0, 1, 0)

    # O método 'fit' agora aceita dados de validação opcionais
    def fit(self, X, y, X_val=None, y_val=None):
        n_samples, n_features = X.shape
        # PASSO 1: Inicialização dos pesos
        # Começamos com pesos zero (também comum: pequenos valores aleatórios)
        self.weights = np.zeros(n_features)
        self.bias = 0

        # --- Início da Lógica de Early Stopping ---
        best_val_accuracy = 0
        epochs_no_improve = 0
        # Guarda os melhores pesos e bias encontrados durante o treino
        best_weights = self.weights
        best_bias = self.bias
        # --- Fim da Lógica de Early Stopping ---

        # PASSO 2: Loop de treinamento
        for epoch in range(self.n_epochs):
            errors = 0
            # PASSO 3: Para cada exemplo de treinamento
            for idx, x_i in enumerate(X):
                # 3.1: Calcula a saída líquida (net input)
                # net = w1*x1 + w2*x2 + ... + wn*xn + b
                linear_output = np.dot(x_i, self.weights) + self.bias
                # 3.2: Aplica função de ativação
                y_predicted = self.activation(linear_output)
                # 3.3: Calcula o erro
                error = y[idx] - y_predicted
                # 3.4: Atualiza pesos e bias (Regra Delta)
                # Se error = 0: não há atualização
                # Se error = 1: move fronteira para incluir ponto
                # Se error = -1: move fronteira para excluir ponto
                update = self.learning_rate * error
                self.weights += update * x_i
                self.bias += update
                # Conta erros para monitoramento
                errors += int(update != 0.0)
            self.errors_history.append(errors)

            # PASSO 4: Verificação de Validação (se os dados foram passados)
            if X_val is not None and y_val is not None:
                # 4.1: Calcula a acurácia no conjunto de validação
                val_predictions = self.predict(X_val)
                current_val_accuracy = accuracy_score(y_val, val_predictions)
                self.val_accuracy_history.append(current_val_accuracy)

                # 4.2: Verifica se houve melhora
                if current_val_accuracy > best_val_accuracy:
                    best_val_accuracy = current_val_accuracy
                    epochs_no_improve = 0
                    # Salva o estado do modelo (pesos e bias) como o melhor até agora
                    best_weights = np.copy(self.weights)
                    best_bias = self.bias
                else:
                    # Se não melhorou, incrementa o contador de paciência
                    epochs_no_improve += 1

                # 4.3: Se a paciência esgotou, para o treinamento
                if epochs_no_improve >= self.patience:
                    print(f"Parada antecipada na época {epoch + 1}. Melhor acurácia de validação: {best_val_accuracy:.2%}")
                    # Restaura os melhores pesos encontrados
                    self.weights = best_weights
                    self.bias = best_bias
                    # Interrompe o loop principal
                    break
            
            # Parada antecipada por convergência (se não estiver usando validação)
            # Mantém a lógica original para os casos sem early stopping
            if errors == 0 and X_val is None:
                print(f"Convergiu na época {epoch + 1}")
                break

    def net_input(self, X):
        return np.dot(X, self.weights) + self.bias

    def predict(self, X):
        return self.activation(self.net_input(X))