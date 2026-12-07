"""Generate the numerical reference for one fixed Qwen3-0.6B prefill."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from safetensors.torch import save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version


MODEL = "Qwen/Qwen3-0.6B"
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
PROMPT = "The capital of France is"
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/reference/qwen3-0.6b.safetensors")
    args = parser.parse_args()

    with (args.model_dir / "model.safetensors").open("rb") as weights:
        actual_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    if actual_hash != WEIGHTS_SHA256:
        raise ValueError(f"Unexpected Qwen3-0.6B weight checksum: {actual_hash}")

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    ).to(device).eval()

    tokens = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt")
    inputs = tokens.to(device)
    with torch.inference_mode():
        output = model(**inputs, use_cache=False)
        last_logits = output.logits[0, -1].to(device="cpu", dtype=torch.float32).contiguous()
    if last_logits.shape != (model.config.vocab_size,) or not torch.isfinite(last_logits).all():
        raise ValueError("Reference logits have an unexpected shape or non-finite values.")

    input_ids = inputs["input_ids"][0].cpu()
    next_id = int(last_logits.argmax())
    report = {
        "model": MODEL,
        "weights_sha256": actual_hash,
        "prompt": PROMPT,
        "model_dtype": "bfloat16",
        "attention": "eager",
        "pytorch": torch.__version__,
        "transformers": transformers_version,
        "next_token_id": next_id,
        "next_token_text": tokenizer.decode([next_id], clean_up_tokenization_spaces=False),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp_file:
        temporary_path = Path(temp_file.name)
    try:
        save_file(
            {"input_ids": input_ids, "last_logits": last_logits},
            temporary_path,
            metadata={"reference": json.dumps(report, sort_keys=True)},
        )
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(json.dumps({
        **report,
        "gpu": torch.cuda.get_device_name(device),
        "input_ids": input_ids.tolist(),
        "logits_count": last_logits.numel(),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
