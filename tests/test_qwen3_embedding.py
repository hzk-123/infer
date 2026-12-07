import importlib.util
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


class Qwen3EmbeddingTests(unittest.TestCase):
    def test_loads_weight_and_looks_up_tokens(self) -> None:
        weight = torch.arange(12, dtype=torch.float16).reshape(4, 3)
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            save_file({"model.embed_tokens.weight": weight}, model_dir / "model.safetensors")
            with open_qwen3_checkpoint(model_dir, dtype=torch.float32) as checkpoint:
                embedding = checkpoint.load_token_embedding()
            actual = embedding(torch.tensor([3, 1, 3]))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertFalse(embedding.weight.requires_grad)
        torch.testing.assert_close(actual, weight[[3, 1, 3]].float(), rtol=0, atol=0)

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
        expected_embedding = standard.get_input_embeddings().to(device)
        with open_qwen3_checkpoint(MODEL_DIR, device=device, dtype=torch.bfloat16) as checkpoint:
            actual_embedding = checkpoint.load_token_embedding()
        with torch.inference_mode():
            actual = actual_embedding(input_ids)
            expected = expected_embedding(input_ids)

        self.assertEqual(actual.shape, (input_ids.numel(), standard.config.hidden_size))
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(f"Qwen3 BF16 CUDA embedding {tuple(actual.shape)}: exact match.")
