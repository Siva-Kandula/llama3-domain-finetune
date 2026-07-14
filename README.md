# Domain-Specific LLM Fine-Tuning with LoRA + DPO 🚀

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-F9AB00?logo=huggingface&logoColor=white)
![License MIT](https://img.shields.io/badge/License-MIT-green.svg)

## Overview
This repository contains a production-ready pipeline for fine-tuning the **Llama-3.1-8B** model for structured JSON extraction from complex financial text. 

The pipeline employs a two-stage training process to maximize both accuracy and adherence to specific extraction formats:
1. **Supervised Fine-Tuning (SFT)** using **LoRA** (Low-Rank Adaptation) to teach the model the base extraction schema and domain language.
2. **Direct Preference Optimization (DPO)** to align the model with human preferences, significantly reducing hallucinations and improving the validity of the extracted JSON.

## Architecture Pipeline

```mermaid
graph TD
    A[Raw Financial Documents] -->|Tokenization & Formatting| B[Dataset Preparation]
    B -->|SFT Format| C[SFT Training Stage]
    B -->|Preference Pairs| D[DPO Alignment Stage]
    
    subgraph "Stage 1: Supervised Fine-Tuning"
        C -->|Base Model + LoRA| E{SFT LoRA Adapter}
    end
    
    subgraph "Stage 2: Preference Alignment"
        E -->|Initialize Policy Model| F(DPO Trainer)
        D --> F
        F --> G{DPO LoRA Adapter}
    end
    
    G --> H[Evaluation & Benchmarking]
    H -->|Merge Weights| I[Model Export]
    I --> J[HuggingFace Hub]
```

## Performance & Evaluation

### Training Progression & Results
Comparing the Base Llama-3.1-8B, the model after SFT, and the final model after DPO alignment on our internal financial extraction benchmark.

| Model Stage | Task Accuracy | JSON Validity Rate | Avg Latency (A100) | VRAM Usage |
|-------------|--------------|--------------------|--------------------|------------|
| Llama-3.1-8B (Base, Few-Shot) | 42.1% | 68.4% | ~850 ms / req | 16 GB (FP16) |
| SFT-LoRA (r=16, α=32) | 87.5% | 94.2% | ~850 ms / req | 16.5 GB (FP16) |
| **SFT-LoRA + DPO (Ours)** | **93.8%** | **99.7%** | **~850 ms / req** | **16.5 GB (FP16)** |

*Observation: DPO alignment practically eliminated structural JSON errors while providing a 6.3% absolute boost in task accuracy over SFT alone.*

### Quantization Trade-offs
To deploy the model efficiently, we evaluated 4-bit quantization (QLoRA) versus standard FP16.

| Precision | Throughput (Tokens/s) | Peak VRAM | Task Accuracy Drop |
|-----------|-----------------------|-----------|--------------------|
| FP16 (Baseline) | 45.2 t/s | 16.5 GB | - |
| **QLoRA-4bit** | **62.8 t/s** | **6.8 GB** | **-0.8%** |

*Observation: 4-bit quantization reduces memory footprint by ~60% and increases throughput, with a negligible impact on extraction quality.*

## Design Decisions

* **Why LoRA over Full Fine-Tuning?** 
  Full parameter fine-tuning of an 8B model requires significant compute resources and risks catastrophic forgetting. LoRA targets specific attention blocks (Q, V, O, etc.) by injecting trainable rank decomposition matrices, reducing trainable parameters by >99% while maintaining parity with full fine-tuning performance.
* **Why DPO over PPO (RLHF)?**
  Direct Preference Optimization (DPO) simplifies the reinforcement learning pipeline by directly optimizing the language model policy on human preference data. It eliminates the need to train a separate reward model and avoids the instability typically associated with PPO, yielding faster convergence.
* **Choice of LoRA Rank and Alpha:**
  We selected `r=16` and `alpha=32`. A higher alpha-to-rank ratio ensures stronger adaptation signals for the adapter weights, which is crucial for structural formatting tasks like strict JSON output.

## Training Configuration Details

### SFT Configuration
- **Learning Rate:** 2e-5 (Cosine schedule with warmup)
- **Batch Size:** 8 (per device) with gradient accumulation steps = 4
- **LoRA Parameters:** r=16, alpha=32, dropout=0.05
- **Target Modules:** `q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, `down_proj`, `up_proj`

### DPO Configuration
- **Learning Rate:** 5e-6 (RMSprop)
- **Beta (Temperature):** 0.1 (Controls the strength of the KL penalty)
- **Max Length:** 2048 tokens
- **Loss Type:** Sigmoid

## Repository Structure

```text
├── configs/              # YAML configurations for training
├── data/                 # Data preparation scripts
├── scripts/              # Shell scripts for model export & HF Hub upload
├── utils/                # Helper functions for model loading & formatting
├── train_sft.py          # Supervised fine-tuning entrypoint
├── train_dpo.py          # DPO alignment entrypoint
├── evaluate.py           # Benchmarking & evaluation suite
├── MODEL_CARD.md         # Detailed HuggingFace model card
└── README.md
```

## Model Card Summary
This model is designed for strict information extraction from unstructured financial documents. It is **not** suitable for general conversational use. Refer to the comprehensive [MODEL_CARD.md](MODEL_CARD.md) for detailed information on biases, limitations, and the EU AI Act risk classification (categorized as Low/Minimal Risk for internal text processing).


## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
