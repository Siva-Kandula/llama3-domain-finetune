import os
import argparse
import logging
from dataclasses import dataclass
from typing import Optional

import torch
import wandb
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from utils.model_utils import load_config, setup_logging, format_prompt

logger = logging.getLogger(__name__)

@dataclass
class SFTArgs:
    config_path: str
    output_dir: str
    push_to_hub: bool = False

def train_sft(args: SFTArgs):
    config = load_config(args.config_path)
    setup_logging()
    
    logger.info(f"Starting SFT Training with model: {config['model_name']}")
    wandb.init(project="domain-llm-finetuning", name="sft-lora-stage")

    # Quantization Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.get("load_in_4bit", True),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load Model
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA Config
    peft_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config["target_modules"]
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Load Dataset
    dataset = load_dataset(config["dataset_path"])
    
    # Training Arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=float(config["learning_rate"]),
        logging_steps=10,
        max_steps=config["max_steps"],
        optim="paged_adamw_32bit",
        save_strategy="steps",
        save_steps=50,
        fp16=True,
        report_to="wandb"
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=config["max_seq_length"],
        tokenizer=tokenizer,
        args=training_args,
    )

    logger.info("Training started...")
    trainer.train()
    
    trainer.save_model(args.output_dir)
    logger.info(f"Model saved to {args.output_dir}")

    if args.push_to_hub:
        trainer.push_to_hub()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Supervised Fine-Tuning with LoRA")
    parser.add_argument("--config_path", type=str, default="configs/sft_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./results/sft_model")
    parser.add_argument("--push_to_hub", action="store_true")
    
    parsed_args = parser.parse_args()
    train_sft(SFTArgs(**vars(parsed_args)))
