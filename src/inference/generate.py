"""Inference utilities: generate reports from trained Causal-CFG model."""

import torch
from typing import List, Optional
from transformers import AutoTokenizer


@torch.no_grad()
def generate_reports(
    model,
    images: torch.Tensor,
    tokenizer: AutoTokenizer,
    max_length: int = 256,
    min_length: int = 30,
    temperature: float = 1.0,
    do_sample: bool = False,
    device: str = "cuda",
    return_retrieval_idx: bool = False,
):
    """
    Generate medical reports from chest X-ray images.

    Args:
        model: CausalCFG model.
        images: [B, N_views, 3, H, W] input images.
        tokenizer: HuggingFace tokenizer for decoding IDs to text.
        max_length: Maximum generation length.
        min_length: Minimum generation length.
        temperature: Sampling temperature (1.0 = no change).
        do_sample: Whether to sample (True) or use greedy (False).
        device: Computation device.
        return_retrieval_idx: If True, also return KB retrieval indices.

    Returns:
        If return_retrieval_idx=False: List of generated report strings.
        If return_retrieval_idx=True: (reports, retrieved_idx tensor).
    """
    model.eval()
    images = images.to(device)

    gen_outputs = model.generate(
        images=images,
        max_length=max_length,
        min_length=min_length,
        temperature=temperature,
        do_sample=do_sample,
    )

    generated_ids = gen_outputs["generated_ids"]  # [B, L]

    # Decode token IDs to text
    reports = []
    for i in range(generated_ids.shape[0]):
        ids = generated_ids[i].tolist()
        # Remove special tokens
        filtered_ids = [
            tid for tid in ids
            if tid not in (tokenizer.pad_token_id, tokenizer.cls_token_id,
                           tokenizer.sep_token_id, 0, 101, 102)
        ]
        if not filtered_ids:
            reports.append("")
        else:
            text = tokenizer.decode(filtered_ids, skip_special_tokens=True)
            reports.append(text.strip())

    if return_retrieval_idx:
        return reports, gen_outputs.get("retrieved_idx", None)
    return reports
