**English** · [Русский](../onnx.md)

# ONNX and head quantization

ONNX export and dynamic int8 are an **experimental path**, not part of the service. ONNX/int8 makes sense when p95 exceeds the budget; with the current p50/p95 small heads get no gain, so `DecisionService` does not enable quantization.

## ONNX export

```bash
uv pip install "decision-cascade[onnx]"
python -m training.recipe.export_onnx \
  --pack checkpoints/packs/public-gpt2 \
  --out dist/onnx/public-gpt2
```

Each linear head is exported to its own `<question>.onnx` with `features: [batch, dim]` input and `logits` output; logits are already divided by the pack temperature, so `softmax`/`sigmoid` matches the service probabilities. A `manifest.json` with `temperature` and question specs is written next to it. `option_scoring` is explicitly out of scope for 1.x and is not exported: its option embeddings depend on the encoder, and an ONNX graph would have to carry the encoder. Exporting such a pack raises a `ValueError` with an explanation (`tests/test_onnx_export.py`); without `onnx` the command fails with a clear error and mandatory project dependencies are unchanged.

## Quantization measurement

```bash
python -m eval.quantization.run --dim 768 --batch 64 --repeats 100
```

CPU, three heads (noul/choice/score), batch 64:

| Mode | p50, ms | p95, ms | max abs logit diff |
| --- | ---: | ---: | ---: |
| float | **0.019** | **0.019** | — |
| dynamic int8 | 0.041 | 0.060 | 0.034–0.040 |

Quantization is **slower** at this size: dynamic-int8 overhead exceeds `Linear(768, k)` itself. PyTorch also marks `torch.ao.quantization` as deprecated. Therefore:
- the service does not enable it, there is no `DECISION_QUANTIZE`;
- `src/quantization.py` stays for reproducible measurement and future export;
- ONNX makes sense for an external runtime/batch offload when p95 actually exceeds budget; it is not needed for the current heads.

## Limits

- ONNX export supports linear packs only; option scoring is out of scope for 1.x because it needs the encoder.
- Dynamic int8 is CPU-only; the GPU path and mixed precision are not covered.
- The benchmark is synthetic: random features and heads, no encoder; numbers show the order of cost, not domain quality.
