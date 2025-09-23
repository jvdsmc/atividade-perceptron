# Atividade Prática de Inteligência Artificial

## Aluno

- João Victor de Salles Mapeli Couzzi

## 1. Iris

### 1. Descrição do Dataset
* **Número de amostras e features:** O dataset utilizado contém um total de 100 amostras. Foram selecionadas 2 features para a classificação: "Comprimento da Sépala" e "Comprimento da Pétala".
* **Distribuição das classes:** O dataset é balanceado, contendo duas classes: `0` (setosa) e `1` (versicolor). A divisão para o experimento foi de 70 amostras para treinamento e 30 para teste.
* **É linearmente separável?** Sim. O problema, como definido no tutorial (utilizando apenas as classes Setosa e Versicolor), é linearmente separável. A prova disso é que o algoritmo Perceptron, que é um classificador linear, conseguiu atingir 100% de acurácia e convergir.

### 2. Resultados
* **Acurácia no treino e teste:** A acurácia foi de **100.00%** tanto no conjunto de treino quanto no de teste.
* **Número de épocas até convergência:** O algoritmo convergiu muito rapidamente, precisando de apenas **2 épocas** para encontrar uma solução perfeita.
* **Tempo de treinamento:** O treinamento foi extremamente rápido, levando aproximadamente **0.0010 segundos**.

### 3. Visualizações
* **Gráfico de convergência:** O gráfico de convergência gerado mostra o número de erros de classificação caindo para zero na segunda época, confirmando a rápida convergência.
* **Regiões de decisão:** O gráfico das regiões de decisão exibe visualmente os dois grupos de pontos (Setosa e Versicolor) e a linha reta (hiperplano) que o Perceptron aprendeu para separá-los perfeitamente.
* **Matriz de confusão:** A matriz de confusão para o conjunto de teste foi `[[15, 0], [0, 15]]`, indicando um desempenho perfeito, sem nenhum erro de classificação.

### 4. Análise
* **O perceptron foi adequado para este problema?** Sim, foi perfeitamente adequado. O Perceptron é ideal para problemas de classificação binária que são linearmente separáveis, e os resultados de 100% de acurácia demonstram isso.
* **Que melhorias você sugeriria?** Para este problema específico, nenhuma melhoria no modelo é necessária, pois a performance máxima já foi atingida. O modelo é simples, rápido e eficaz.
* **Comparação com suas expectativas:** Os resultados atenderam exatamente às expectativas definidas no documento da atividade, que previa uma acurácia próxima de 100% e uma convergência rápida para este dataset.

## 2. Moons Dataset

### 1. Descrição do Dataset
* **Número de amostras e features:** O dataset é composto por 200 amostras, cada uma com 2 features. Foi dividido em 140 amostras para treino e 60 para teste.
* **Distribuição das classes:** Contém duas classes, `0` e `1`, balanceadas e dispostas em um formato de duas "luas" entrelaçadas.
* **É linearmente separável?** Não. Este é o ponto central do exercício. Os dados são projetados para não serem separáveis por uma única linha reta, representando um desafio para classificadores lineares.

### 2. Resultados
* **Acurácia no treino e teste:** A acurácia no conjunto de treino foi de **80.71%** e no de teste foi de **90.00%**. Embora a acurácia de teste pareça alta, ela é enganosa e reflete apenas a melhor linha que o Perceptron conseguiu traçar, não uma separação correta do padrão dos dados.
* **Número de épocas até convergência:** O algoritmo **não convergiu**. Ele rodou por todas as 100 épocas e terminou a última ainda com 32 erros de classificação no conjunto de treino.
* **Tempo de treinamento:** O treinamento levou aproximadamente **0.1071 segundos**.

### 3. Visualizações
* **Gráfico de convergência:** O gráfico de erros por época mostra que o número de classificações incorretas nunca chega a zero. A linha de erro flutua, mas permanece alta, evidenciando a incapacidade do modelo de encontrar uma solução perfeita.
* **Regiões de decisão:** A visualização mostra claramente a limitação: uma única linha reta tenta separar as duas "luas". A linha corta através de ambos os clusters, resultando em vários pontos classificados incorretamente.
* **Matriz de confusão:** A matriz para o conjunto de teste foi `[[27, 3], [3, 27]]`. Isso mostra que 6 amostras de teste (3 de cada classe) foram classificadas incorretamente, confirmando que o modelo não é confiável para este tipo de dado.

### 4. Análise
* **O perceptron foi adequado para este problema?** Não, foi completamente inadequado. O resultado confirma que o Perceptron, por ser um classificador estritamente linear, falha em problemas onde a fronteira de decisão entre as classes não é uma linha reta.
* **Que melhorias você sugeriria?** Para resolver este problema, seria necessário usar um algoritmo capaz de aprender fronteiras de decisão não-lineares. Algumas sugestões seriam:
    * **Redes Neurais com Camadas Ocultas (Multi-Layer Perceptron - MLP):** Adicionar uma ou mais camadas ocultas com funções de ativação não-lineares (como ReLU ou Sigmoid) permitiria ao modelo aprender fronteiras complexas e curvas.
    * **Máquinas de Vetores de Suporte (SVM) com Kernel:** Utilizar um kernel não-linear, como o RBF (Radial Basis Function), que mapeia os dados para uma dimensão superior onde eles se tornam linearmente separáveis.
    * **Modelos baseados em Árvores:** Algoritmos como Decision Trees, Random Forest ou Gradient Boosting são naturalmente não-lineares e se sairiam muito bem neste cenário.
* **Comparação com suas expectativas:** O resultado está de acordo com o esperado no tutorial. A acurácia não foi perfeita, o modelo não convergiu e a visualização demonstrou a falha do classificador linear, cumprindo o objetivo do exercício.

## 3. Breast Cancer Wisconsin

### 1. Descrição do Dataset
* **Número de amostras e features:** O dataset completo possui 569 amostras e 30 features. O experimento foi conduzido em duas versões: uma com 2 features selecionadas ('mean radius', 'mean texture') e outra com todas as 30.
* **Distribuição das classes:** As classes são `malignant` (maligno) e `benign` (benigno).
* **É linearmente separável?** O dataset não é perfeitamente linearmente separável, o que é evidenciado pelo fato de o Perceptron não ter convergido em nenhuma das duas versões. No entanto, ele se aproxima de uma separação linear, permitindo que o modelo atinja uma alta acurácia.

### 2. Resultados Comparativos

#### Versão A (2 Features)
* **Acurácia no teste:** **87.72%**.
* **Convergência:** O modelo **não convergiu** em 100 épocas.
* **Matriz de Confusão (Teste):** `[[59, 5], [16, 91]]`
* **Relatório de Classificação:** O modelo teve uma performance razoável, mas com um número significativo de erros, especialmente classificando tumores benignos como malignos.

#### Versão B (30 Features)
* **Acurácia no teste:** **96.49%**.
* **Convergência:** O modelo **não convergiu** em 100 épocas, mas alcançou um desempenho muito superior.
* **Matriz de Confusão (Teste):** `[[59, 5], [1, 106]]`
* **Relatório de Classificação:** A performance foi excelente, com `precision` e `recall` muito altos para ambas as classes.

### 3. Visualizações
* **Gráfico de convergência:** Em ambas as versões, os gráficos mostram que o número de erros diminui drasticamente nas primeiras épocas, mas depois se estabiliza em um valor acima de zero, confirmando a não convergência.
* **Regiões de decisão (Versão A):** O gráfico com 2 features mostra uma linha de separação que faz um bom trabalho, mas inevitavelmente deixa pontos de ambas as classes do lado errado da fronteira.

### 4. Análise
* **O perceptron foi adequado para este problema?** Sim e não. Foi **adequado** para demonstrar que mesmo um modelo linear simples pode atingir uma alta acurácia (96.49%) quando tem acesso a todas as informações (features). No entanto, foi **inadequado** no sentido de que não conseguiu separar perfeitamente os dados, o que significa que um modelo não-linear provavelmente teria um desempenho ainda melhor.
* **Compare a acurácia com 2 features vs 30 features:** A diferença é gritante. A acurácia saltou de **87.72% para 96.49%**. Isso prova que, para este problema, a informação contida nas features adicionais foi crucial para permitir que o Perceptron encontrasse um hiperplano de separação muito mais eficaz.
* **Análise da matriz de confusão (Falsos Positivos vs. Falsos Negativos):**
    * **Contexto Médico:** Em um diagnóstico de câncer, um **Falso Negativo** (prever 'benigno' quando na verdade é 'maligno') é o erro mais perigoso, pois um paciente doente seria liberado sem tratamento.
    * **Versão A (2 features):** Teve 5 Falsos Negativos.
    * **Versão B (30 features):** Teve apenas **1 Falso Negativo**.
    * **Conclusão:** A versão com 30 features não é apenas mais precisa no geral, mas é **drasticamente mais segura** do ponto de vista clínico, pois reduziu o tipo de erro mais crítico em 80%.
* **Comparação com suas expectativas:** Os resultados confirmam a teoria de que mais dados (features) geralmente levam a melhores modelos. Foi surpreendente ver o quão bem um modelo linear simples como o Perceptron se saiu em um dataset médico real, alcançando mais de 96% de acurácia.

## 4. Dataset de Classificação com Ruído

### 1. Descrição do Dataset
* **Número de amostras e features:** O dataset foi gerado com 300 amostras e 2 features, dividido em conjuntos de treino (180), validação (60) e teste (60).
* **Distribuição das classes:** Os dados foram criados com o `make_classification`, configurado para ter sobreposição entre as classes (`class_sep=1.5`) e ruído nos rótulos (`flip_y=0.05`), simulando um cenário de dados do mundo real, que raramente são perfeitamente separáveis.
* **É linearmente separável?** Não. Devido à sobreposição e ao ruído deliberados, não existe uma linha reta capaz de separar todas as amostras corretamente.

### 2. Resultados
* **Acurácia no teste:** A acurácia final no conjunto de teste foi de **91.67%**.
* **Convergência e Early Stopping:** O ponto mais importante deste exercício foi a implementação da parada antecipada. O modelo parou de treinar na **época 30**, pois a acurácia no conjunto de validação não melhorou por 15 épocas consecutivas. A melhor acurácia de validação atingida foi de **93.33%**. Isso evitou que o modelo continuasse treinando desnecessariamente por todas as 500 épocas.
* **Relatório de Classificação:** O relatório mostra um desempenho muito bom e equilibrado, com `precision` e `recall` em torno de 0.92 para ambas as classes, indicando que o modelo encontrou uma fronteira de decisão robusta apesar do ruído.

### 3. Visualizações
* **Gráfico de convergência (Acurácia de Validação):** O gráfico da acurácia de validação mostra o desempenho do modelo subindo rapidamente e depois se estabilizando em um platô. É possível ver o ponto em que o treinamento foi interrompido, demonstrando a eficácia do Early Stopping.
* **Regiões de decisão:** A visualização mostra a linha de decisão que o Perceptron encontrou. Como esperado, a linha separa bem a maioria dos pontos, mas existem alguns pontos de cada classe do lado errado da fronteira, devido à sobreposição inerente aos dados.

### 4. Análise
* **O perceptron foi adequado para este problema?** Sim, o Perceptron foi adequado para encontrar a *melhor fronteira de decisão linear possível* para estes dados ruidosos. Embora não tenha alcançado 100% de acurácia (o que era impossível), ele encontrou uma solução muito boa e generalizável.
* **Impacto dos parâmetros `class_sep` e `flip_y`:**
    * Se diminuíssemos o `class_sep` (mais sobreposição) ou aumentássemos o `flip_y` (mais ruído), a acurácia final do Perceptron certamente diminuiria, pois o problema se tornaria ainda menos linearmente separável.
* **Importância do Early Stopping:** A implementação foi crucial. Em problemas onde a convergência para zero erros não é possível, o Early Stopping permite que o modelo pare no ponto de "melhor esforço", economizando tempo computacional e ajudando a evitar o superajuste (overfitting) ao conjunto de treino, ao focar na performance de um conjunto de dados não visto (validação).
* **Comparação com suas expectativas:** Os resultados cumprem o objetivo do exercício. Foi demonstrado que, mesmo com dados imperfeitos, o Perceptron pode encontrar uma boa solução linear e que técnicas como o Early Stopping são fundamentais para treinar modelos de forma eficiente em cenários realistas.

## 5. Dataset Linearmente Separável Personalizado

### 1. Descrição do Dataset
* **Número de amostras e features:** O dataset foi criado manualmente com 100 amostras e 2 features.
* **Distribuição das classes:** Foram gerados dois clusters de pontos bem definidos: 50 pontos centrados em `(-2, -2)` para a classe 0 e 50 pontos centrados em `(2, 2)` para a classe 1.
* **É linearmente separável?** Sim. O dataset foi projetado especificamente para ser fácil e perfeitamente separável por uma linha reta.

### 2. Resultados
* **Acurácia no treino e teste:** O modelo alcançou **100.00%** de acurácia no conjunto de teste, classificando todas as amostras corretamente.
* **Número de épocas até convergência:** A convergência foi extremamente rápida, ocorrendo em apenas **2 épocas**.
* **Tempo de treinamento:** O treinamento foi praticamente instantâneo, refletindo a simplicidade do problema para o algoritmo.

### 3. Visualizações e Análise Geométrica
* **Gráfico de convergência:** O gráfico de erros mostra que o número de classificações incorretas caiu para zero já na segunda época.
* **Regiões de decisão:** A visualização exibe uma linha de decisão clara que separa perfeitamente os dois clusters de dados. Não há nenhum ponto do lado errado da fronteira.
* **Equação da Reta de Decisão:** O Perceptron aprendeu os seguintes parâmetros:
    * **Pesos:** `w1 = 0.0270`, `w2 = 0.0233`
    * **Bias:** `b = -0.0100`
    * Isso resultou na equação da fronteira de decisão: **`x2 = -1.16 * x1 + 0.43`**. Essa é a equação da linha preta plotada no gráfico, que representa a solução geométrica encontrada pelo algoritmo.

### 4. Análise
* **O perceptron foi adequado para este problema?** Sim, foi a ferramenta perfeita. Este exercício serviu como a prova final de que, quando os dados são linearmente separáveis, o Teorema da Convergência do Perceptron se aplica e o algoritmo encontra uma solução ótima de forma rápida e eficiente.
* **Análise geométrica:** Ao calcular e plotar a equação da reta, foi possível visualizar exatamente a fronteira que o modelo aprendeu. A análise confirma que todos os pontos de treinamento e teste estão do lado correto da linha, validando visualmente a acurácia de 100%. Se os centros dos clusters fossem movidos para mais perto um do outro (por exemplo, `(-0.5, -0.5)` e `(0.5, 0.5)`), a separação se tornaria mais difícil e, eventualmente, o Perceptron falharia, como visto no exercício do Moons Dataset.
* **Comparação com suas expectativas:** O resultado correspondeu perfeitamente ao esperado, demonstrando o comportamento ideal do Perceptron em seu cenário de uso mais favorável.

