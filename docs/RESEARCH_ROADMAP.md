# Fujin Research Roadmap & Frentes de Pesquisa

Este documento estabelece as diretrizes científicas e frentes de pesquisa do **Projeto Fujin**.

---

## Hardware Baseline e Limites Mínimos

Todas as hipóteses e artigos pesquisados devem ser validados no hardware de referência do projeto:

- **CPU:** AMD Ryzen 5 5500 (6 cores / 12 threads) — *Sem suporte a AVX-512*
- **GPU:** NVIDIA RTX 2060 Super (8 GB VRAM) — *Tensor Cores Turing (1ª Geração)*
- **RAM:** 16 GB DDR4

### Restrições Práticas Forçadas pelo Hardware:
1. **Limite de VRAM (8GB):** Força o desenvolvimento de atenção eficiente (FlashAttention/Swin) e técnicas de *top-k patch sampling* para grandes resoluções/volumes.
2. **Limite de RAM (16GB):** Exige técnicas de compactação de tensores 3D e amostragem por sub-volumes para evitar uso de memória SWAP.
3. **Ausência de AVX-512:** Valida se otimizações de CPU (Winograd, quantização INT8) de fato trazem ganho em processadores de consumo geral.

---

## Métrica Central: PePR (Performance per Resource)

O Fujin não avalia modelos apenas por acurácia (*Top-1*, *mIoU*, *Dice*). Todas as pesquisas devem mensurar a métrica **PePR**:

$$\text{PePR} = \frac{\text{Acurácia do Modelo}}{\text{Latência (ms)} \times \text{Uso de Memória (MB)} \times \text{Consumo Energético (W)}}$$

---

## Frentes de Pesquisa Consolidadas

### Frente A — Quantização e Precisão Mista em Hardware de Consumo
- **Foco:** Avaliar o ganho real de quantização INT8/FP16 em CPUs sem AVX-512 e GPUs de entrada.
- **Técnicas:** Quantização Dinâmica vs. Estática (PTQ), Quantization-Aware Training (QAT).
- **Referência:** Jacob et al. (2018), DoReFa-Net.

### Frente B — Convoluções Eficientes e Fatoração Algorítmica
- **Foco:** Reduzir a complexidade $O(K^3)$ de convoluções 3D e $O(K^2)$ de convoluções 2D.
- **Técnicas:** Algoritmo de Winograd (kernels 3x3), Convoluções $R(2+1)D$, *Depthwise Separable 3D Convolutions*.
- **Referência:** Lavin & Gray (2016), Tran et al. (2018).

### Frente C — Representação Esparsa e Compressão Volumétrica
- **Foco:** Processamento eficiente de dados visuais com regiões nulas/fundo (ex: exames médicos 3D, nuvens de pontos).
- **Técnicas:** *Submanifold Sparse Convolutions*, Octrees, compressão por Wavelets e vetores esparsos.

### Frente D — Poda Estrutural Transversal (Pruning)
- **Foco:** Identificar critérios de remoção de filtros/canais reutilizáveis entre CNNs, U-Nets e Vision Transformers.
- **Técnicas:** Poda por magnitude de pesos, importância por gradiente, *LeanConvNets*.
- **Referência:** Han et al. (2015), Lottery Ticket Hypothesis.

### Frente E — Destilação de Conhecimento e Arquiteturas Ultra-Leves
- **Foco:** Compressão de modelos grandes ("professores") para modelos extremamente compactos ("alunos") capazes de rodar em CPU-only.
- **Técnicas:** Knowledge Distillation (Hinton), arquiteturas inspiradas em *SqueezeNet*, *MCUNet*, *GastricNet*.

### Frente F — Atenção Eficiente e Arquiteturas Híbridas
- **Foco:** Viabilizar modelos baseados em Transformers e State Space Models (Mamba) em 8GB de VRAM.
- **Técnicas:** *Window Attention* (Swin), FlashAttention, redes híbridas CNN + Mamba / CNN + ViT (ex: PUNet, nnMobileNet++).

### Frente G — Otimização da Movimentação de Memória & Scheduler
- **Foco:** Minimizar *cache misses* e overheads de transferência entre Host (CPU) e Device (GPU).
- **Técnicas:** *Pinned Memory*, *Zero-Copy*, *Memory Pools*, fusão de kernels CUDA, escalonamento por SIMD/OpenMP.

---

## Critérios para Aceitação de Novas Pesquisas

Toda nova proposta de pesquisa no Fujin deve responder às perguntas:
1. Qual problema computacional/financeiro ela resolve?
2. Qual a hipótese matemática e computacional?
3. Há benchmark reprodutivo no hardware baseline?
4. A implementação inclui documentação e estudo de ablação completo?
