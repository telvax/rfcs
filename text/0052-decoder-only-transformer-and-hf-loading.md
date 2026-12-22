# RFC: native decoder-only Transformer and Hugging Face model loading

* Status: draft
* Pull request: #52
* Implementation: (none yet)

## Summary

Add decoder-only Transformer components to the Telvax standard library and a loader for Hugging Face `config.json` + `model.safetensors` (+ `tokenizer.json`), so Qwen 2.5 3B and Llama 3.2 3B can be loaded and run autoregressively in Telvax without ONNX export or Python at inference/training time.

## Motivation

The audit found zero occurrences of `attention`, `rope`/`rotary`, `rmsnorm`, `swiglu`, `gqa`, `kv_cache` or `autoregress` in the Telvax core. What exists is:

* `std.tokenize.load` using `tokenizers` 0.23 (`runtime/src/onnx.rs:613-629`, BPE/WordPiece/unigram) and `std.onnx.load`/`run` delegating inference to ONNX Runtime, restricted to `F32`, `I64` and `Bool` (`runtime/src/onnx.rs:795`).
* A `.tvx` beam-search decoder with `past_key_values.*` KV-cache pass-through in `marian-0.1.0/src/translate.tvx:133-241`, but for ONNX encoder-decoder models (MarianMT), not a native decoder-only architecture; no stochastic sampling (`top_k` in `onnx.rs:196-242` is deterministic).
* `std.model.load` reads safetensors written by Telvax and rejects any other file: `` "it has no Telvax metadata (a safetensors file from elsewhere?)" `` (`runtime/src/model.rs:338-345`). Hugging Face `model.safetensors` therefore cannot be opened.
* `tiktoken`, GGUF, Qwen and Llama have zero occurrences in the source, and `std.ai.llm.OpenAIClient` (`runtime/src/std_impl.rs:513-687`) is an HTTP client with an offline stand-in string (`:640,702`), not local inference.

## Design

* **HF safetensors reader** (`runtime/src/safetensors_hf.rs`, exposed as `std.model.load_safetensors(path) -> Map[Text, Tensor]`): validate the 8-byte header length and JSON, support `F32`, `F16`, `BF16`, `F64`, `I64`, `I32`, `BOOL` dtypes, shared-tensor (`__location__`) aliases and sharded index files (`model.safetensors.index.json`). No Telvax `__metadata__` requirement.
* **Model components** (`runtime/src/transformer.rs`, `std.transformer`): `Config` from `config.json`, `Embedding`, `RoPE` (including Qwen/Llama theta and RoPE scaling), `RMSNorm`, `GroupedQueryAttention` with causal mask and `KVCache` (append, slice, replay), `SwiGLU` FFN, `CausalLM` head, `forward` and `generate` with `temperature`, `top_p`, `top_k` and an explicit seed.
* **Loader**: `std.transformer.load(dir)` resolves `config.json`, weights and `tokenizer.json`/`tokenizer.model`, and maps HF parameter names (`model.layers.{i}.self_attn.q_proj.weight`, etc.) to the components; returns named, differentiable parameter tensors suitable for LoRA (RFC on LoRA).
* **CLI**: `telvax infer <dir> --prompt ...` and `telvax chat <dir>` for smoke tests and evaluation; `telvax doctor` reports tokenizer/HF loader availability.
* **Errors**: missing/unexpected tensor names, unsupported dtype, unknown `architectures` or RoPE scaling, and shape mismatch against `config.json` produce named diagnostics listing the offending keys.
* **Tests**: load every tensor of a small real Qwen/Llama checkpoint with no missing keys; layer-by-layer logit parity vs a PyTorch/HF reference within tolerance; KV-cached generation equals full-sequence forward; sampling determinism under a fixed seed; tokenization parity vs `tokenizers`/`tiktoken` on a fixed corpus; perplexity on `wikitext-2` within 1% of the reference.

## Alternatives

* Export Qwen/Llama to ONNX and drive it with `std.onnx` + a `.tvx` loop: inference only (RFC 0038 / #487), restricted to `F32`/`I64`/`Bool`, no native training or LoRA gradients, and no proof that all operators lower to ORT.
* Wrap `llama.cpp`/GGUF as an external native capability: useful for inference, but C/C++ dependency and no path to Telvax-native autograd/LoRA.
* Keep `std.model` safetensors format only: incompatible with the entire HF ecosystem.

## Open questions

* Dynamic vs static sequence length in the native backend (RFC half-precision).
* Chat template support (Jinja subset vs plain prompt formatting) and `tokenizer.json` vs `tiktoken` vocabulary for Qwen/Llama.
* Which architectures to declare supported in v1 (`Qwen2ForCausalLM`, `LlamaForCausalLM`) and whether to include sliding-window attention / tie-word-embeddings.
* License and redistribution policy for test fixtures (use small public checkpoints, never bundle weights in the repo).
