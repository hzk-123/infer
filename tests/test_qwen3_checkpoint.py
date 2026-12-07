import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from infer.models import qwen3


class Qwen3CheckpointTests(unittest.TestCase):
    def test_shares_weights_and_config_across_modules(self) -> None:
        config = {
            "model_type": "qwen3",
            "hidden_size": 2,
            "num_hidden_layers": 2,
            "rms_norm_eps": 0.5,
        }
        embedding_weight = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        first_weight = torch.tensor([1.0, 2.0])
        last_weight = torch.tensor([3.0, 4.0])
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
            save_file({
                "model.embed_tokens.weight": embedding_weight,
                "model.layers.0.input_layernorm.weight": first_weight,
                "model.layers.1.input_layernorm.weight": last_weight,
            }, model_dir / "model.safetensors")

            with (
                patch.object(qwen3, "safe_open", wraps=qwen3.safe_open) as open_weights,
                patch.object(qwen3.Qwen3Config, "from_directory", wraps=qwen3.Qwen3Config.from_directory) as read_config,
            ):
                with qwen3.open_qwen3_checkpoint(model_dir) as checkpoint:
                    embedding = checkpoint.load_token_embedding()
                    first_norm = checkpoint.load_input_rmsnorm(0)
                    last_norm = checkpoint.load_input_rmsnorm(1)

            open_weights.assert_called_once()
            read_config.assert_called_once()
            torch.testing.assert_close(embedding(torch.tensor([2])), embedding_weight[2:3])
            torch.testing.assert_close(first_norm.weight, first_weight)
            torch.testing.assert_close(last_norm.weight, last_weight)
