import yaml
import logging

def load_config(config_path: str) -> dict:
    """Loads a YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def setup_logging():
    """Configures global logging settings."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()]
    )

def format_prompt(instruction: str, input_text: str) -> str:
    """Formats the prompt using the standard instruction template."""
    return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
