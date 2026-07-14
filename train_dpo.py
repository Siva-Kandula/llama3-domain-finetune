import argparse
import logging
from dataclasses import dataclass

import torch
import wandb
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DPOTrainer

from utils.model_utils import load_config, setup_logging

logger = logging.getLogger(__name__)

@dataclass
class DPOArgs:
    config_path: str
    sft_model_path: str
    output_dir: str

def train_dpo(args: DPOArgs):
    config = load_config(args.config_path)
    setup_logging()
    
    logger.info("Initializing DPO Training Pipeline...")
    wandb.init(project="domain-llm-finetuning", name="dpo-alignment-stage")

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model_path)
    tokenizer.pad_token = tokenizer.eos_token

    # Load SFT model as both policy (trainable) and reference model (frozen)
    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        device_map="auto",
        torch_dtype=torch.float16,
    )
    # Apply SFT LoRA adapters
    model = PeftModel.from_pretrained(model, args.sft_model_path, is_trainable=True)

    ref_model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        device_map="auto",
        torch_dtype=torch.float16,
    )
    ref_model = PeftModel.from_pretrained(ref_model, args.sft_model_path)

    # Load Preference Dataset
    dataset = load_dataset(config["preference_dataset"])

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=float(config["learning_rate"]),
        logging_steps=5,
        max_steps=config["max_steps"],
        optim="rmsprop",
        remove_unused_columns=False,
        report_to="wandb"
    )

    dpo_trainer = DPOTrainer(
        model,
        ref_model,
        args=training_args,
        beta=config["beta"],
        train_dataset=dataset["train"],
        tokenizer=tokenizer,
        max_prompt_length=config["max_prompt_length"],
        max_length=config["max_length"],
    )

    logger.info("Starting DPO optimization...")
    dpo_trainer.train()
    
    dpo_trainer.save_model(args.output_dir)
    logger.info(f"DPO-aligned model saved to {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="configs/dpo_config.yaml")
    parser.add_argument("--sft_model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./results/dpo_model")
    
    parsed_args = parser.parse_args()
    train_dpo(DPOArgs(**vars(parsed_args)))
