# Glossário de Termos Técnicos do Fujin

| Termo | Explicação curta |
|---|---|
| **Backend** | Módulo que executa operações em um dispositivo específico (CPU, GPU). Implementa `supports()` e `execute()`. |
| **Backend CPU** (`CPUBackend`) | Implementação de referência que executa operações no processador usando aritmética escalar FP32. |
| **DAG (Directed Acyclic Graph)** | Grafo Acíclico Dirigido — a estrutura do modelo: nós são operações, arestas são tensores. Não pode ter ciclos. |
| **Executor** | Orquestrador que coordena a execução sequencial do grafo: valida, ordena topologicamente, despacha para o backend. |
| **Fujin** | Engine open-source para pesquisa e execução eficiente de pipelines de Visão Computacional. |
| **Graph** (`Graph`) | Container central que possui todos os nós e tensores do grafo computacional. |
| **Inferência** | Processo de executar um modelo treinado para produzir uma saída a partir de uma entrada. |
| **Initializer** | Tensor constante em um modelo ONNX (pesos, biases, shapes fixos). |
| **IR (Intermediate Representation)** | Representação Intermediária — a linguagem interna do Fujin para descrever grafos computacionais. Composta por `Graph`, `Node` e `Tensor`. |
| **Kahn (algoritmo de)** | Algoritmo para ordenação topológica: remove nós com in-degree 0 iterativamente. |
| **Logits** | Valores de saída brutos de um classificador (antes da softmax). Quanto maior o valor, maior a probabilidade da classe. |
| **NCHW** | Layout de memória de tensores 4D: **N** (batch), **C** (channel), **H** (height), **W** (width). Canal primeiro. |
| **Node** (`Node`) | Representa uma única operação matemática no grafo (Conv2D, ReLU, MatMul, etc.). |
| **ONNX (Open Neural Network Exchange)** | Formato padrão aberto para representar modelos de aprendizado de máquina. |
| **ONNX Runtime** | Engine de inferência multiplataforma da Microsoft, usada como referência numérica nos testes do Fujin. |
| **OpType** (`OpType`) | Enumeração de todos os tipos de operação suportados pelo Fujin (Relu, Add, Conv2D, etc.). |
| **PePR (Performance per Resource)** | Métrica que avalia eficiência: `Acurácia / (Latência × Memória × Energia)`. |
| **Protobuf (Protocol Buffers)** | Mecanismo de serialização do Google, usado pelo formato ONNX. |
| **Reference ops** | Implementações simples e corretas (não otimizadas) de cada operação, em FP32 puro. Servem como linha de base. |
| **Shape inference** | Processo de determinar o shape do tensor de saída de uma operação a partir dos shapes de entrada. |
| **Tensor** (`Tensor`) | Container N-dimensional de dados com suporte a FP32, FP16, INT8, UINT8. Memória alinhada a 32 bytes. |
| **Topological sort** | Ordenação linear de nós em um DAG onde cada nó aparece depois de todos os seus predecessores. |
| **Validação de grafo** | Verificação de que o grafo não contém ciclos e que todos os tensores referenciados existem. |
