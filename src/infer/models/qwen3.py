"""Qwen3 checkpoint adapter."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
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


class Qwen3Checkpoint:
    """A shared reader for building Qwen3 modules in one loading session."""

    def __init__(
        self,
        model_dir: Path,
        weights: safe_open,
        *,
        device: torch.device | str,
        dtype: torch.dtype | None,
    ) -> None:
        self._model_dir = model_dir
        self._weights = weights
        self._device = device
        self._dtype = dtype

    @cached_property
    def config(self) -> Qwen3Config:
        return Qwen3Config.from_directory(self._model_dir)

    def load_token_embedding(self) -> torch.nn.Embedding:
        weight = self._weights.get_tensor("model.embed_tokens.weight")
        return torch.nn.Embedding.from_pretrained(weight.to(device=self._device, dtype=self._dtype))

    def load_input_rmsnorm(self, layer_idx: int) -> RMSNorm:
        config = self.config
        if not 0 <= layer_idx < config.num_hidden_layers:
            raise IndexError(f"Layer {layer_idx} is outside the {config.num_hidden_layers}-layer model.")
        key = f"model.layers.{layer_idx}.input_layernorm.weight"
        weight = self._weights.get_tensor(key)
        if weight.shape != (config.hidden_size,):
            raise ValueError(f"{key} has shape {tuple(weight.shape)}, expected ({config.hidden_size},).")
        return RMSNorm(weight.to(device=self._device, dtype=self._dtype), config.rms_norm_eps)


@contextmanager
def open_qwen3_checkpoint(
    model_dir: Path, *, device: torch.device | str = "cpu", dtype: torch.dtype | None = None
) -> Generator[Qwen3Checkpoint, None, None]:
    """Open the checkpoint once while constructing one or more model modules."""
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as weights:
        yield Qwen3Checkpoint(model_dir, weights, device=device, dtype=dtype)


def load_token_embedding(
    model_dir: Path, *, device: torch.device | str = "cpu", dtype: torch.dtype | None = None
) -> torch.nn.Embedding:
    """Load a standalone Qwen3 input embedding."""
    with open_qwen3_checkpoint(model_dir, device=device, dtype=dtype) as checkpoint:
        return checkpoint.load_token_embedding()


def load_input_rmsnorm(
    model_dir: Path,
    layer_idx: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> RMSNorm:
    """Load a standalone input RMSNorm for one Qwen3 decoder layer."""
    with open_qwen3_checkpoint(model_dir, device=device, dtype=dtype) as checkpoint:
        return checkpoint.load_input_rmsnorm(layer_idx)
