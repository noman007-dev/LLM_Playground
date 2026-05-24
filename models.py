"""
models.py — Model registry and loading
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_CONFIGS = {
    "gpt2":     "gpt2",
    "opt-125m": "facebook/opt-125m",
}

tokenizers: dict = {}
models: dict     = {}


def load_models() -> None:
    """Download / load all models defined in MODEL_CONFIGS."""
    for key, model_id in MODEL_CONFIGS.items():
        print(f"Loading {model_id} …")
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="auto",
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tokenizers[key] = tok
        models[key]     = mdl
    print("✅  All models loaded!")
