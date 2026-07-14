import json
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

def generate_sft_dataset(raw_data: List[Dict], output_path: str):
    """Formats raw financial text into Instruction-Response pairs for SFT."""
    with open(output_path, "w") as f:
        for item in raw_data:
            formatted = {
                "text": f"### Instruction:\nExtract financial entities into JSON from the following text.\n\n### Input:\n{item['source_text']}\n\n### Response:\n{json.dumps(item['target_json'])}"
            }
            f.write(json.dumps(formatted) + "\n")
    logger.info(f"SFT dataset saved to {output_path}")

def generate_dpo_dataset(preference_data: List[Dict], output_path: str):
    """Formats data into prompt, chosen, and rejected formats for DPO."""
    with open(output_path, "w") as f:
        for item in preference_data:
            formatted = {
                "prompt": f"### Instruction:\nExtract financial entities into JSON.\n\n### Input:\n{item['source_text']}\n\n### Response:\n",
                "chosen": item["good_json"],
                "rejected": item["bad_hallucinated_json"]
            }
            f.write(json.dumps(formatted) + "\n")
    logger.info(f"DPO dataset saved to {output_path}")

if __name__ == "__main__":
    # Mock data generation for portfolio purposes
    print("Run module to generate dataset JSONL files.")
