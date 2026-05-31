# Previsão de Churn em Telecom

## Sobre o Projeto
Este projeto implementa um pipeline prático de aprendizado de máquina com o objetivo de prever a rotatividade de clientes (churn) em uma empresa de telecomunicações. Através do algoritmo Random Forest, o modelo avalia o comportamento e os dados da conta do usuário para classificar a probabilidade de cancelamento do serviço.
---

## Tecnologias Utilizadas
* Python
* Pandas e NumPy
* Scikit-Learn
* Matplotlib e Seaborn
---

## Etapas do Processo
1. **Coleta de Dados:** Carregamento do arquivo de dados bruto referente aos clientes.
2. **Seleção de Variáveis (Features):** Isolamento das variáveis preditoras relevantes.
3. **Análise de Correlação:** Criação de uma matriz de correlação para identificar relações entre as variáveis.
4. **Particionamento de Dados:** Divisão da base em dados de treino (67%) e teste (33%) com estratificação.
5. **Treinamento do Modelo:** Ajuste do classificador Random Forest com 100 árvores de decisão.
6. **Predição e Avaliação:** Aplicação do modelo treinado nos dados de teste para obter previsões de classe e probabilidades.
---

## Métricas de Desempenho
Para garantir a eficácia do modelo, as seguintes métricas são avaliadas:
* Acurácia geral do modelo.
* Matriz de Confusão (verdadeiros/falsos positivos e negativos).
* Relatório de Classificação completo (Precision, Recall e F1-Score).
* Pontuação ROC-AUC.
---

## Visualizações Geradas
O script exporta automaticamente os seguintes gráficos em alta resolução (300 dpi) para o diretório configurado:
---

### Matriz de Correlação
Detalha a intensidade da relação linear entre os atributos selecionados para o modelo.
![Matriz de Correlação](telecom_corrmatrix.png)
---

### Matriz de Confusão
Ilustra o desempenho prático de classificação do modelo, detalhando visualmente os erros e acertos.
![Matriz de Confusão](telecom_confmatrix.png)
---

### Curva ROC
Demonstra a capacidade de discriminação do classificador entre as categorias de churn através do trade-off entre verdadeiros e falsos positivos.
![Curva ROC](telecom_roccurve.png)

---