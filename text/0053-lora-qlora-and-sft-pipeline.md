# RFC: LoRA, QLoRA and supervised fine-tuning in Telvax

* Status: implemented
* Pull request: #53
* Issues: telvax/telvax#628
* Related: telvax/telvax#630, RFC 0048 (dtypes), RFC 0051 (autodiff/AdamW), RFC 0052 (Transformer/HF loading), RFC 0054 (checkpoints/benchmark)
* Implementation: telvax/telvax#651 (`3e9ab9a`), #660 (`ece2a8b`); verified on CPU tiny-model fixtures, 3B SFT deferred to GPU hardware

## Summary

Add LoRA adapters, blockwise NF4 QLoRA quantization, prompt-masked supervised fine-tuning data
handling and a `telvax finetune` command, all executing natively in Telvax with adapters and
merged weights exported in Hugging Face/PEFT-compatible safetensors. Core builtins live in
`std.lora`, `std.quantization` and `std.data`; the `learn.lora` name in #628 is a thin optional
`.tvx` façade over `std.lora` (see Open questions). Existing `--quantize` inference modes stay
unchanged. CPU tiny-model fixtures are the acceptance gate; 3B GPU validation is deferred.

## Motivation

The audit found zero occurrences of `lora`, `qlora`, `nf4`, `adamw`, `gradient accumulation`,
`gradient checkpointing` or `mixed precision` in `telvax/telvax`. Current quantization
(`compiler/semantic/src/lib.rs:16-34`, `runtime/src/tensor.rs:574-624`, CLI
`--quantize int8|int8-channel|int4-channel`) is a dynamic per-call `matmul` scale with no
calibration, interpreter-only for per-channel modes and *"Only `matmul`"*
(`docs/design/status.md:107`); it is inference-only and not usable as QLoRA. A 3B FP32 full
fine-tune with AdamW needs ~48 GB, while LoRA BF16 needs ~10-16 GB and QLoRA 4-bit ~8-12 GB, so
adapters are the practical path to fine-tuning on a single 24 GB GPU.

## Design

### 1. LoRA adapters (`runtime/src/lora.rs`, `std.lora`)

```text
std.lora.Options::new(r: Int, alpha: Float = 16.0, dropout: Float = 0.0,
                      targets: List[Text] = ["q_proj", "k_proj", "v_proj", "o_proj",
                                             "gate_proj", "up_proj", "down_proj"],
                      use_rslora: Bool = false) -> Options
std.lora.wrap(model: CausalLM, opts: Options, seed: Int = 0) -> Result[LoRAModel, Text]
std.lora.params(model: LoRAModel) -> Map[Text, std.autograd.Var[f32, ...]]
std.lora.set_eval(model: LoRAModel, eval: Bool) -> Unit
std.lora.merge(model: LoRAModel) -> Result[Unit, Text]
std.lora.unmerge(model: LoRAModel) -> Result[Unit, Text]
std.lora.merged_model(model: LoRAModel) -> Result[CausalLM, Text]
std.lora.save_adapter(model: LoRAModel, dir: Text) -> Result[(), Text]
std.lora.load_adapter(model: LoRAModel, dir: Text) -> Result[LoRAModel, Text]
std.lora.save_merged(model: LoRAModel, dir: Text) -> Result[(), Text]
```

* For every HF target projection `W` of shape `[Out, In]` (RFC 0052 key mapping), `wrap` creates
  `A` of shape `[r, In]` and `B` of shape `[Out, r]` in `f32`. `A` is initialized from the
  deterministic `std.random.Generator::new(seed)` with per-name salt as
  `U[-1/sqrt(In), 1/sqrt(In)]` (matching PyTorch `kaiming_uniform_(a, a=sqrt(5))` used by PEFT);
  `B` is all zeros, so `ΔW = 0` and the wrapped model starts identical to the base.
* Scaling is `scale = alpha / r`, or `alpha / sqrt(r)` when `use_rslora = true`. Base parameters
  are watched with `trainable = false` (RFC 0051) and always receive zero gradients; only `A`
  and `B` are trainable.
* Forward for a target linear: `y = x @ W^T + (dropout(x) @ A^T @ B^T) * scale`, equivalent to
  `x @ (W + scale * B @ A)^T`. Dropout uses a seeded `std.random.Generator`, is active only
  during training (`set_eval(false)`), and is disabled automatically inside
  `std.transformer.generate`. All matmuls follow RFC 0048 (`f32` accumulation; base `bf16`
  weights are converted to `f32` for accumulation and rounded once).
* `merge()` folds `W' = W + to_dtype(scale * B @ A, W.dtype)` into the base in place (tracked so
  `unmerge()` subtracts the same `ΔW` and restores `W`); `merged_model()` returns a plain
  `CausalLM` with folded weights, loadable by `std.transformer.load`-equivalent code.
* `save_adapter(dir)` writes `adapter_model.safetensors` (PEFT keys
  `base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.weight` / `lora_B.weight`, in
  `f32`) and `adapter_config.json` (`r`, `lora_alpha`, `lora_dropout`, `target_modules`,
  `bias = "none"`, `task_type = "CAUSAL_LM"`, `use_rslora`, `base_model_name_or_path`,
  `peft_version`, `telvax_version`). `save_merged(dir)` writes `model.safetensors`,
  `config.json` and `tokenizer.json` in HF layout.

### 2. QLoRA and NF4 quantization (`runtime/src/quantization.rs`, `std.quantization`)

```text
std.quantization.QuantizedTensor                      # opaque: codes, absmax, double_quant, shape, compute_dtype
std.quantization.quantize_nf4(w: Tensor[d, ...], compute_dtype: Text = "bf16",
                              block_size: Int = 64, double_quant: Bool = true) -> QuantizedTensor
std.quantization.dequantize_nf4(q: QuantizedTensor) -> Tensor[bf16|f16, ...]
std.quantization.quantize_model_nf4(model: CausalLM, compute_dtype: Text = "bf16",
                                    block_size: Int = 64, double_quant: Bool = true) -> Result[CausalLM, Text]
std.quantization.quantized_matmul(q: QuantizedTensor, x: Tensor[d, ..., K]) -> Tensor[d, ..., Out]
```

Exact NF4 contract (bitsandbytes-compatible layout):

* Flatten `w` in row-major order; split into blocks of `block_size = 64` (last block may be
  shorter only if the flattened length is not divisible by 64; for v1 the flattened length must
  be divisible by `block_size`). Per block, `absmax_b = max(1e-12, max_j |w_bj|)` computed in
  `f32`; normalized `u = w_bj / absmax_b` clamped to `[-1, 1]`.
* Quantize `u` to the nearest of the canonical 16-entry NF4 codebook (ties to the lower index):
  `[-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
   -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
   0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
   0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
   0.7229568362236023, 1.0]`.
  Two 4-bit codes are packed per `u8` (low nibble first), stored in `Tensor[u8, N/2]`.
* Dequantization is `w_hat_bj = absmax_b * codebook[code_bj]`, rounded to `compute_dtype`
  (`bf16` default, `f16` allowed) with round-to-nearest-even. All scaling and lookup arithmetic
  is `f32`; accumulation in downstream `quantized_matmul` follows RFC 0048.
* Double quantization: the `f32` `absmax` vector is quantized in groups of 64 to `u8` using the
  affine map `a_q = clamp(round((a - min_g) / ((max_g - min_g) / 255)), 0, 255)`, storing
  `min_g`, `max_g` per group in `f32`; dequantized absmax is
  `min_g + a_q * (max_g - min_g) / 255`. When a group is constant, `max_g - min_g` is treated as
  `1.0` and `a_q = 0`.
* `quantize_model_nf4` replaces frozen base linear weights with `QuantizedTensor` handles while
  leaving embeddings, norms, `lm_head` and LoRA `A`/`B` in `bf16`/`f32`. Forward dequantizes
  the frozen base weights to `compute_dtype` on the compute device (host on CPU) and computes
  `x @ W_hat^T`; no gradients flow into quantized codes. `std.lora.wrap` must be called before
  or after `quantize_model_nf4` with the same `Options` and `seed` (order-independent).
* Existing `--quantize int8|int8-channel|int4-channel` CLI and `qmatmul*` paths are untouched.

Errors:

```text
std.lora.Options::new: rank must be positive, found 0
std.lora.wrap: target `q_proj` not found in model; available: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
std.lora.merge: cannot merge an NF4-quantized base; dequantize first
std.lora.merge: cannot merge twice without std.lora.unmerge
std.lora.load_adapter: adapter_config.json rank 16 does not match Options rank 8
std.lora.load_adapter: adapter_config.json lists target `o_proj` which is absent from this model
std.quantization.quantize_nf4: block_size must be positive and divide the flattened length 1000
std.quantization.quantize_nf4: compute_dtype must be `bf16` or `f16`, found `f32`
```

### 3. SFT dataset and training API (`runtime/src/data.rs`, `std.data`)

```text
std.data.load_jsonl(path: Text) -> Result[Dataset, Text]          # {"prompt": Text, "completion": Text}
std.data.load_parquet(path: Text, prompt_col: Text, completion_col: Text) -> Result[Dataset, Text]
std.data.encode_sft(dataset: Dataset, tokenizer: std.tokenize.Tokenizer,
                    max_seq_len: Int, add_eos: Bool = true) -> Result[EncodedDataset, Text]
std.data.batches(encoded: EncodedDataset, batch_size: Int, pad_token_id: Int,
                 shuffle: Bool = false, seed: Int = 0) -> List[Batch]
std.lora.sft_loss(model: LoRAModel, batch: Batch) -> Tensor[f32, 1]
```

* `encode_sft` tokenizes `prompt` and `completion` with `Tokenizer.encode(...).ids()`, forms
  `input_ids = prompt_ids + completion_ids + [eos_token_id]` (when `add_eos`) and
  `labels = [-100] * len(prompt_ids) + completion_ids + [eos_token_id]`, then truncates to
  `max_seq_len`. `max_seq_len > 0` and `batch_size > 0` are required.
* `batches` right-pads `input_ids` with `pad_token_id`, builds `attention_mask` (`true` for real
  tokens, `false` for padding) and pads `labels` with `-100`. Optional shuffle uses
  `std.random.Generator::new(seed)` so a fixed seed gives the same batch order.
* `sft_loss` calls `std.transformer.forward` followed by shifted
  `std.nn.cross_entropy(..., ignore_index = -100)`, so prompt and padding tokens never
  contribute to the loss or its gradient.
* Training loop (concrete example, using RFC 0051 controls):

```telvax
let opts = std.lora.Options::new(16, 32.0, 0.05)
let base = std.transformer.load(base_dir)
let model = std.lora.wrap(base, opts, seed)          # base params frozen, A/B watched as Var handles
let opt = std.optim.AdamW::new(2e-4, 0.9, 0.95, 1e-8, 0.0)
opt.set_schedule(std.optim.CosineSchedule::new(total_steps, 0.0, warmup_steps))
let acc = std.optim.accumulate(4)
var t = 0
for epoch in 0..2:
    for batch in std.data.batches(encoded, 4, pad_id, true, seed):
        let tape = std.autograd.Tape::new()
        let loss = std.lora.sft_loss(model, batch)
        acc.backward(tape, loss)
        if acc.ready():
            std.optim.clip_grad_norm(tape, 1.0)
            opt.step(tape, t, acc)
            t = t + 1
```

* CLI: `telvax finetune --base <dir> --data <jsonl> [--lora r=16,alpha=32,dropout=0.05]
  [--quantize nf4] [--targets q_proj,v_proj] [--epochs 2] [--lr 2e-4] [--batch-size 4]
  [--grad-accum 4] [--max-seq-len 512] [--seed 0] [--out <dir>]`; `--quantize nf4` selects
  QLoRA, otherwise BF16 LoRA. `telvax eval` is specified in RFC 0054.
* Dataset errors: `std.data.encode_sft: record 3 is missing `completion``,
  `std.data.encode_sft: sample 17 has no completion tokens after truncation at max_seq_len 512`,
  `std.data.batches: batch_size must be positive, found 0`.

### 4. Acceptance tests (CPU tiny-model fixtures)

All acceptance tests use the tiny synthetic Qwen2/Llama checkpoint from RFC 0052 (hidden_size 32,
2 layers, GQA 2:1, BF16 and F32 variants), a tiny BPE `tokenizer.json`, and a synthetic 8-record
JSONL/Parquet SFT corpus; no GPU, no real 3B weights.

1. LoRA forward equals an explicit `W + (alpha/r) B A` reference on the tiny checkpoint within
   `1e-5` (f32) / `8e-3` (bf16); wrapped model logits equal base logits at step 0 (B = 0);
   frozen base parameters have exactly zero gradients; `dropout = 0` gives deterministic output.
2. `merge()`/`unmerge()` round trip returns `W` within `1e-5` (f32) and 1 ULP (bf16);
   `merged_model()` logits match the unmerged wrapped model within dtype tolerance; double merge
   and merging an NF4 base raise the named errors.
3. Adapter export/import: `save_adapter` produces PEFT-style keys and `adapter_config.json`;
   `load_adapter` restores bit-identical `A`/`B` and logits; a Python `peft` load check of the
   tiny fixture validates ecosystem compatibility; `save_merged` writes a directory that
   `std.transformer.load` reads with zero missing keys.
4. NF4: canonical 16-entry codebook constant matches bitsandbytes; block-64 absmax and double
   quantization round trip on normal-distributed tiny weights gives mean absolute error
   `<= 0.08 * mean(|W|)` and max error `<= 0.25 * max(|w|)` (single-quant path compared against
   bitsandbytes NF4 dequantization within `1e-3`); packed nibble layout and determinism tested;
   `quantized_matmul` matches the f32 reference within bf16 tolerance.
5. SFT data: JSONL and Parquet readers give identical token ids; `labels == -100` on every prompt
   and pad token; `sft_loss` matches a manually masked reference (changing prompt text with fixed
   completion tokens changes neither loss nor gradients on frozen base); deterministic shuffle and
   padding across seeds.
6. End-to-end tiny-model LoRA and QLoRA SFT: 20 AdamW steps with `accumulate(2)` and
   `clip_grad_norm` on 8 samples; held-out loss decreases; adapter reload reproduces the trained
   logits; CPU step time and peak RSS reported in the PR (no latency gate in CI).
7. Explicitly deferred to GPU hardware (RFC 0049, #622, RFC 0054, #630): 3B LoRA/QLoRA SFT,
   peak VRAM accounting, `benchmarks/llm-3b/` four-arm results, and device-resident NF4
   dequantization kernels.

## Alternatives

* **Call Python PEFT from Telvax**: rejected -- the training logic must be native Telvax, with no Python/PyTorch runtime dependency.
* **Full fine-tuning only**: ~48 GB for 3B FP32 AdamW, unnecessary for domain adaptation and slower to iterate.
* **Prefix tuning / adapters in every layer**: less ecosystem compatibility than LoRA/QLoRA and no standardized HF export.
* **Reuse the existing `--quantize int4-channel` mode for QLoRA**: it is dynamic, inference-only and has no calibrated absmax or NF4 codebook, so gradients and PEFT compatibility are impossible.

## Open questions

* Should `learn.lora` be a real `.tvx` package wrapping `std.lora`, or an alias in the checker? #628 uses `feat(learn.lora)` while core Rust modules live in `std.*` (RFC 0048/0051/0052).
* Default target modules and rank for Qwen vs Llama; whether to include rsLoRA/DoRA in v1 (`use_rslora` is included, DoRA is deferred).
* Exact bitsandbytes double-quantization absmax encoding: this RFC pins an affine uint8 contract; confirm bit-parity with bnb `quant_state` on a real QLoRA checkpoint.
* Whether NF4 dequantization and backward run on device or host when no CUDA launcher is available (RFC 0049 / `wgpu` path).
* Adapter metadata format and versioning for reproducibility; numerical tolerance for BF16 LoRA vs PyTorch PEFT on the same seed.