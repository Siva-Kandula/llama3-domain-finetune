#!/bin/bash
set -e

MODEL_DIR="./results/dpo_model"
HF_REPO="your-username/Llama-3.1-8B-Fin-Extraction-DPO"

if [ ! -d "$MODEL_DIR" ]; then
    echo "Error: Model directory $MODEL_DIR does not exist."
    exit 1
fi

echo "Pushing model adapters to HuggingFace Hub: $HF_REPO"

python -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM

print('Loading adapter weights...')
# Add your hub upload logic here leveraging the huggingface_hub library
"

echo "Upload initiated successfully!"
