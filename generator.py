"""
generator.py — Text generation with multiple decoding strategies
"""

import torch
from models import tokenizers, models


def generate(
    model_key: str,
    prompt: str,
    strategy: str      = "greedy",
    temperature: float = 1.0,
    max_new_tokens: int = 100,
) -> str:
    """
    Run inference and return only the newly generated text.

    Parameters
    ----------
    model_key      : key into the models / tokenizers dicts ("gpt2", "opt-125m")
    prompt         : input text
    strategy       : "greedy" | "top_k" | "top_p"
    temperature    : sampling temperature (ignored for greedy)
    max_new_tokens : maximum number of tokens to generate
    """
    if model_key not in models:
        raise KeyError(
            f"Model '{model_key}' not loaded. "
            f"Available: {list(models.keys())}"
        )

    tok = tokenizers[model_key]
    mdl = models[model_key]

    enc = tok(prompt, return_tensors="pt").to(mdl.device)

    gen_args: dict = {
        **enc,
        "max_new_tokens": max_new_tokens,
        "pad_token_id":   tok.pad_token_id,
    }

    if strategy == "greedy":
        gen_args["do_sample"] = False

    elif strategy == "top_k":
        gen_args.update(do_sample=True, top_k=50, temperature=temperature)

    elif strategy == "top_p":
        gen_args.update(do_sample=True, top_p=0.9, temperature=temperature)

    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            "Choose from: 'greedy', 'top_k', 'top_p'."
        )

    with torch.no_grad():
        output_ids = mdl.generate(**gen_args)

    input_length = enc["input_ids"].shape[1]
    return tok.decode(output_ids[0][input_length:], skip_special_tokens=True)
