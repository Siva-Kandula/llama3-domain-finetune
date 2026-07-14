import argparse
import json
import logging
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from utils.model_utils import load_config, setup_logging

logger = logging.getLogger(__name__)

def evaluate_model(model_path, dataset_path, num_samples=100):
    setup_logging()
    logger.info(f"Evaluating model: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()

    dataset = load_dataset(dataset_path, split="test").select(range(min(num_samples, 100)))
    
    valid_json_count = 0
    latencies = []
    
    for item in tqdm(dataset, desc="Evaluating"):
        prompt = item["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
            )
        latencies.append(time.time() - start_time)
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        # Check JSON validity
        try:
            json.loads(response)
            valid_json_count += 1
        except json.JSONDecodeError:
            pass

    avg_latency = sum(latencies) / len(latencies)
    validity_rate = (valid_json_count / len(dataset)) * 100

    logger.info("Evaluation Complete.")
    logger.info(f"JSON Validity Rate: {validity_rate:.2f}%")
    logger.info(f"Average Latency: {avg_latency:.4f} seconds/req")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="data/eval_dataset.json")
    
    args = parser.parse_args()
    evaluate_model(args.model_path, args.dataset_path)
