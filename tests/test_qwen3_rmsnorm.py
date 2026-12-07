import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from infer.models.qwen3 import open_qwen3_checkpoint


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "checkpoints/Qwen3-0.6B"
REFERENCE = ROOT / ".cache/reference/qwen3-0.6b.safetensors"


class Qwen3RMSNormTests(unittest.TestCase):
    def test_loads_config_and_selects_layer_weights(self) -> None:
        config = {
            "model_type": "qwen3",
            "hidden_size": 2,
            "num_hidden_layers": 3,
            "rms_norm_eps": 0.5,
        }
        layer_weights = {0: torch.tensor([1.0, 2.0]), 2: torch.tensor([0.5, 3.0])}
        inputs = torch.tensor([[3.0, 4.0]])
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
            save_file(
                {f"model.layers.{index}.input_layernorm.weight": weight for index, weight in layer_weights.items()},
                model_dir / "model.safetensors",
            )
            with open_qwen3_checkpoint(model_dir) as checkpoint:
                for index, weight in layer_weights.items():
                    with self.subTest(layer=index):
                        norm = checkpoint.load_input_rmsnorm(index)
                        expected = inputs / math.sqrt(13.0) * weight
                        torch.testing.assert_close(norm(inputs), expected)
                with self.assertRaises(IndexError):
                    checkpoint.load_input_rmsnorm(3)

    def test_matches_transformers_on_cuda(self) -> None:
        if not (MODEL_DIR / "model.safetensors").is_file() or not REFERENCE.is_file():
            self.skipTest("Requires the local Qwen3-0.6B checkpoint and reference tokens.")
        if not torch.cuda.is_available() or importlib.util.find_spec("transformers") is None:
            self.skipTest("Requires CUDA and Transformers.")

        from transformers import AutoModelForCausalLM

        device = torch.device("cuda:0")
        with safe_open(REFERENCE, framework="pt") as reference:
            input_ids = reference.get_tensor("input_ids").to(device)
        standard = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()
        with open_qwen3_checkpoint(MODEL_DIR, device=device, dtype=torch.bfloat16) as checkpoint:
            config = checkpoint.config
            embedding = checkpoint.load_token_embedding()
            norms = {index: checkpoint.load_input_rmsnorm(index) for index in (0, config.num_hidden_layers - 1)}

        with torch.inference_mode():
            inputs = embedding(input_ids)
            for index, norm in norms.items():
                with self.subTest(layer=index):
                    standard_norm = standard.model.layers[index].input_layernorm.to(device)
                    actual = norm(inputs)
                    expected = standard_norm(inputs)
                    self.assertEqual(actual.shape, (input_ids.numel(), config.hidden_size))
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    print(f"Qwen3 layer {index} BF16 CUDA input RMSNorm {tuple(actual.shape)}: exact match.")
