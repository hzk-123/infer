# LLM 推理引擎

面向 RTX 4090 的小型推理引擎，首版计划支持 Qwen3 Dense 和 Llama 3.1。

- 自研分页 KV Cache、连续批处理与 CUDA 分页 Decode 算子。
- 参考 DeepInfer 的时间预算式 Prefill，优化 KV 重算调度。
- 用 Transformers 验证正确性，以 FlashInfer 和 vLLM 做性能对照。

## 目录

- `src/infer/` 引擎和模型适配。
- `scripts/` 参考实现和实验入口。
- `tests/` 正确性验证。

## 开发环境

Python 3.12

```bash
cd ~/infer
conda activate infer
python -m pip install -e . --no-deps
```
