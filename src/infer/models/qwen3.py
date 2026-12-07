"""Qwen3 checkpoint adapter."""

from dataclasses import dataclass
import json
from pathlib import Path

from safetensors import safe_open
import torch


@dataclass(frozen=True)
class Qwen3Config:
    hidden_size: int
    num_hidden_layers: int
    rms_norm_eps: float

    @classmethod
    def from_directory(cls, model_dir: Path) -> "Qwen3Config":
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if config["model_type"] != "qwen3":
            raise ValueError(f"Expected a Qwen3 Dense checkpoint, got {config['model_type']!r}.")
        return cls(config["hidden_size"], config["num_hidden_layers"], config["rms_norm_eps"])


class RMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float()
        mean_square = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(mean_square + self.eps)
        return self.weight * normalized.to(hidden_states.dtype)


def _load_weight(model_dir: Path, key: str) -> torch.Tensor:
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        return checkpoint.get_tensor(key)


def load_token_embedding(
    model_dir: Path, *, device: torch.device | str = "cpu", dtype: torch.dtype | None = None
) -> torch.nn.Embedding:
    """Load the input embedding from a single-file Qwen3 checkpoint."""
    weight = _load_weight(model_dir, "model.embed_tokens.weight")
    return torch.nn.Embedding.from_pretrained(weight.to(device=device, dtype=dtype))


def load_input_rmsnorm(
    model_dir: Path,
    layer_idx: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> RMSNorm:
    """Load the input RMSNorm for one Qwen3 decoder layer."""
    config = Qwen3Config.from_directory(model_dir)
    if not 0 <= layer_idx < config.num_hidden_layers:
        raise IndexError(f"Layer {layer_idx} is outside the {config.num_hidden_layers}-layer model.")
    key = f"model.layers.{layer_idx}.input_layernorm.weight"
    weight = _load_weight(model_dir, key)
    if weight.shape != (config.hidden_size,):
        raise ValueError(f"{key} has shape {tuple(weight.shape)}, expected ({config.hidden_size},).")
    return RMSNorm(weight.to(device=device, dtype=dtype), config.rms_norm_eps)
