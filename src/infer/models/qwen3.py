"""Qwen3 checkpoint adapter."""

from pathlib import Path

from safetensors import safe_open
import torch


def load_token_embedding(
    model_dir: Path, *, device: torch.device | str = "cpu", dtype: torch.dtype | None = None
) -> torch.nn.Embedding:
    """Load the input embedding from a single-file Qwen3 checkpoint."""
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        weight = checkpoint.get_tensor("model.embed_tokens.weight")
    return torch.nn.Embedding.from_pretrained(weight.to(device=device, dtype=dtype))
