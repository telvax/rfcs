# RFC: LoRA, QLoRA and supervised fine-tuning in Telvax

* Status: draft
* Pull request: #53
* Implementation: (none yet)

## Summary

Add LoRA and QLoRA adapters, 4-bit NF4 weight quantization, prompt-masked supervised fine-tuning and a `telvax finetune` command, all executing natively in Telvax with adapters and merged weights exported in Hugging Face-compatible safetensors.

## Motivation

The audit found zero occurrences of `lora`, `qlora`, `nf4`, `adamw`, `gradient accumulation`, `gradient checkpointing` or `mixed precision` in `telvax/telvax`. Current quantization (`compiler/semantic/src/lib.rs:16-34`, `runtime/src/tensor.rs:574-624`, CLI `--quantize int8|int8-channel|int4-channel`) is a dynamic per-call `matmul` scale with no calibration, interpreter-only for per-channel modes and explicitly *"Only `matmul`"* (`docs/design/status.md:107`); it is inference-only and not usable as QLoRA. A 3B FP32 full fine-tune with AdamW needs ~48 GB, while LoRA BF16 needs ~10-16 GB and QLoRA 4-bit ~8-12 GB, so adapters are the practical path to fine-tuning on a single 24 GB GPU.

## Design

* **LoRA** (`runtime/src/lora.rs`, `std.nn.LoRA`): parameter pair `A ∈ R^{r x in}` (Kaiming), `B ∈ R^{out x r}` (zeros), `ΔW = (alpha / r) * B @ A` with optional dropout; target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; base parameters frozen; `merge()` folds `ΔW` into the base and `unmerge()` reverses it.
* **QLoRA** (`runtime/src/quantization.rs`, `std.quantization`): blockwise NF4 (`block_size = 64`) with double quantization of absmax scales, stored in `uint8` tensors, dequantized to `bf16` on the compute device for the frozen base forward/backward while LoRA gradients stay in `f32`/`bf16` (RFC on autograd v2 and CUDA launcher). Keep existing `--quantize` inference modes intact.
* **SFT data** (`runtime/src/data.rs`, `std.data`): JSONL/Parquet dataset reader with `prompt`/`completion` fields, tokenizer integration (RFC decoder-only Transformer), batching/padding and label masking (`-100` on prompt tokens) so loss is computed only on assistant tokens.
* **Training API and CLI**:

```telvax
let model = std.transformer.load(dir)
let adapted = std.lora.wrap(model, std.lora.Options(r=16, alpha=32, dropout=0.05, targets=...))
let opt = std.optim.AdamW.new(2e-4, 0.9, 0.95, 1e-8, 0.0)
for batch in std.data.batches(dataset, 4):
    let loss = adapted.cross_entropy(batch)
    std.autograd.backward(loss)
    opt.step(adapted.params())
```

`telvax finetune --base <dir> --data <jsonl> --lora r=16,alpha=32 --epochs 2 --lr 2e-4 --out <dir>`; `telvax eval` for held-out metrics.

* **Export**: `adapter_model.safetensors` + `adapter_config.json` (PEFT-compatible names) and optional merged `model.safetensors`; round-trip reload into Telvax.
* **Tests**: `merge(unmerge(W)) == W` within tolerance; frozen base parameters have zero gradients; LoRA forward equals `W + ΔW` reference; NF4 dequantization error bound vs FP32 base; SFT loss ignores prompt tokens; adapter save/load reproduces identical logits; end-to-end 3B LoRA and QLoRA runs with perplexity decreasing on a held-out split and peak VRAM recorded.

## Alternatives

* Call Python PEFT from Telvax: rejected -- the training logic must be native Telvax, with no Python/PyTorch runtime dependency.
* Full fine-tuning only: ~48 GB for 3B FP32 AdamW, unnecessary for domain adaptation and slower to iterate.
* Prefix tuning / adapters in every layer: less ecosystem compatibility than LoRA/QLoRA and no standardized HF export.

## Open questions

* Default target modules and rank for Qwen vs Llama; whether to include rsLoRA/DoRA in v1.
* Whether NF4 dequantization and backward run on device or host when no CUDA launcher is available (`wgpu` path).
* Adapter metadata format and versioning for reproducibility.
* Numerical tolerance for BF16 LoRA vs PyTorch PEFT on the same seed.
