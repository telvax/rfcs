# RFC: native decoder-only Transformer and Hugging Face model loading

* Status: implemented
* Pull request: #52
* Issues: telvax/telvax#626, telvax/telvax#627
* Related: telvax/telvax#630, RFC 0048 (dtypes/ops), RFC 0051 (autodiff), RFC 0053 (LoRA/QLoRA), RFC 0054 (3B benchmark)
* Implementation: telvax/telvax#648 (`a5d2437`), #649 (`1c83792`); verified on CPU tiny-model fixtures, real 3B checkpoints deferred to GPU hardware

## Summary

Add a Hugging Face safetensors/sharded-index/config reader to `std.model` and a native
decoder-only Transformer in `std.transformer` (`Config`, `Embedding`, `RoPE`, `RMSNorm`,
`GroupedQueryAttention`, `SwiGLU`, `CausalLM`, `KVCache`, `forward`, `generate`, seeded
sampling) plus `telvax infer`/`telvax chat`. Qwen 2.5 3B and Llama 3.2 3B weights can be
loaded and run autoregressively without ONNX export or Python/PyTorch in the runtime. All
numerics use the `f32` accumulation contract of RFC 0048; CPU tiny-model fixtures are the
acceptance gate, with real 3B validation explicitly deferred to GPU hardware.

## Motivation

The audit found zero occurrences of `attention`, `rope`/`rotary`, `rmsnorm`, `swiglu`, `gqa`,
`kv_cache` or `autoregress` in the Telvax core. What exists is:

* `std.tokenize.load` using `tokenizers` 0.23 (`runtime/src/onnx.rs:613-629`, BPE/WordPiece/unigram) with `Tokenizer.encode`, `Encoding.ids` and `Tokenizer.decode`.
* `std.onnx.load`/`run` delegating inference to ONNX Runtime, restricted to `F32`, `I64` and `Bool` (`runtime/src/onnx.rs:795`), and a `.tvx` beam-search decoder (`marian-0.1.0/src/translate.tvx:133-241`) for ONNX encoder-decoder models, not a native decoder-only architecture.
* `std.model.load` reads safetensors written by Telvax and rejects any other file: `` "it has no Telvax metadata (a safetensors file from elsewhere?)" `` (`runtime/src/model.rs:338-345`). Hugging Face `model.safetensors` therefore cannot be opened.
* `std.ai.llm.OpenAIClient` (`runtime/src/std_impl.rs:513-687`) is an HTTP client, not local inference.

## Design

### 1. Hugging Face safetensors reader (`runtime/src/safetensors_hf.rs`)

```text
std.model.load_safetensors(path: Text) -> Result[Map[Text, Tensor], Text]
std.model.load_sharded(dir: Text) -> Result[Map[Text, Tensor], Text]
```

`std.model.load` keeps its Telvax-metadata format unchanged; the new entry points never require
`__metadata__` and never silently fall back to a different format.

File format validation:

* First 8 bytes are a little-endian `u64` header length, capped at `104857600` (100 MiB).
* Header is a UTF-8 JSON object; `"__metadata__"` is ignored; every other key maps to
  `{"dtype": Text, "shape": [Int, ...], "data_offsets": [begin, end]}` relative to the start of
  the data section (`8 + header_len`). Offsets must be non-negative, `begin <= end`, within the
  file length, and non-overlapping for distinct tensors.
* Supported dtypes: `F32`, `F16`, `BF16`, `F64`, `I64`, `I32`, `BOOL` mapped to `Prim::F32/F16/BF16/F64/I64/I32/Bool` (RFC 0048 for half dtypes). Row-major (C) layout only.
* Shared-tensor aliases (PyTorch sharded-index convention) use `"__location__"` (a shard filename), `"__dtype__"` and `"__shape__"`; the loader resolves the alias from the already-loaded or referenced shard without duplicating bytes.
* `load_sharded(dir)` reads `model.safetensors.index.json` (`{"metadata": {"total_size": N}, "weight_map": {"key": "shard_name"}}`), loads each distinct shard once, rejects absolute paths and `..` components, verifies that `total_size` (when present) equals the sum of loaded tensor byte sizes, and reports duplicate keys as errors.

Errors are named `Err`, never silently skipped:

```text
std.model.load_safetensors: header length 999999999 exceeds limit 104857600
std.model.load_safetensors: invalid JSON header: ...
std.model.load_safetensors: unsupported dtype `F8_E4M3FN` for tensor `w`; supported: F32, F16, BF16, F64, I64, I32, BOOL
std.model.load_safetensors: tensor `w` data offsets [10, 20] exceed file length 16
std.model.load_safetensors: tensor `w` shape [2, 3] does not match data byte length 16
std.model.load_sharded: weight_map entry `model.layers.1.self_attn.q_proj.weight` points to missing shard `model-00002-of-00002.safetensors`
std.model.load_sharded: path `../outside.safetensors` is not inside the model directory
std.model.load_sharded: total_size 1000 does not match loaded tensors 1100
```

### 2. Config and parameter mapping (`std.transformer.Config`, `std.transformer.load`)

```text
std.transformer.Config::from_file(path: Text) -> Result[Config, Text]
std.transformer.load(dir: Text) -> Result[CausalLM, Text]
```

`Config::from_file` reads `config.json` (using `std.json.parse`) into an opaque `Config` with
accessors `architectures()`, `hidden_size()`, `num_hidden_layers()`, `num_attention_heads()`,
`num_key_value_heads()`, `intermediate_size()`, `head_dim()`, `rope_theta()`, `rope_scaling()`,
`vocab_size()`, `max_position_embeddings()`, `rms_norm_eps()`, `tie_word_embeddings()`,
`eos_token_id()`. Supported `architectures` in v1: `Qwen2ForCausalLM`, `LlamaForCausalLM`.

Validation rules (checker at load time, named errors):

* `vocab_size > 0`, `hidden_size > 0`, `num_hidden_layers >= 1`, `num_attention_heads > 0`,
  `intermediate_size > 0`, `rope_theta > 0`, `rms_norm_eps > 0`;
* `num_key_value_heads = config.num_key_value_heads or num_attention_heads`, with
  `num_attention_heads % num_key_value_heads == 0`;
* `head_dim = config.head_dim or hidden_size / num_attention_heads`, with
  `head_dim * num_attention_heads == hidden_size`;
* `rope_scaling.rope_type` in `{default, linear, llama3}` (`yarn`, `dynamic` and `longrope`
  deferred; see Open questions).

`std.transformer.load(dir)` resolves `config.json`, `model.safetensors` or
`model.safetensors.index.json`, and `tokenizer.json` (or `tokenizer.model`), maps HF parameter
names into `CausalLM`, and returns named parameter tensors that can be wrapped with
`std.autograd.watch` (RFC 0051) and `std.lora.wrap` (RFC 0053). HF weights are stored in
`[out_features, in_features]` layout; every linear projects `x @ W^T`. Missing keys are a hard
error listing the offending names; unexpected keys are ignored unless `strict = true`.

| HF key | Component | Shape |
|---|---|---|
| `model.embed_tokens.weight` | `embed.weight` | `[V, C]` |
| `model.layers.{i}.input_layernorm.weight` | `blocks[i].input_norm.weight` | `[C]` |
| `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` | `blocks[i].attn.{q,k,v,o}.weight` | `[H*D, C]`, `[Hkv*D, C]`, `[Hkv*D, C]`, `[C, H*D]` |
| `model.layers.{i}.post_attention_layernorm.weight` | `blocks[i].post_norm.weight` | `[C]` |
| `model.layers.{i}.mlp.{gate,up,down}_proj.weight` | `blocks[i].ffn.{gate,up,down}.weight` | `[I, C]`, `[I, C]`, `[C, I]` |
| `model.norm.weight` | `norm.weight` | `[C]` |
| `lm_head.weight` | `head.weight` | `[V, C]`; tied to `embed.weight` if `tie_word_embeddings = true` and key absent |

Errors:

```text
std.transformer.load_config: unsupported architecture `GPT2LMHeadModel`; supported: Qwen2ForCausalLM, LlamaForCausalLM
std.transformer.load_config: num_attention_heads 6 is not divisible by num_key_value_heads 4
std.transformer.load: 3 missing keys: `model.layers.0.self_attn.q_proj.weight`, ... (expected by config.json)
std.transformer.load: shape mismatch for `model.layers.0.self_attn.q_proj.weight`: file [3072, 2048], config expects [4096, 2048]
std.transformer.load: tokenizer.json not found in `/path/to/model`
```

### 3. Forward equations and numerical rules

Tensors use `[B, T, C]`, attention `[B, H, T, S]` (or KV-cache `[B, Hkv, L, D]`). `C =
hidden_size`, `H = num_attention_heads`, `Hkv = num_key_value_heads`, `D = head_dim`, `I =
intermediate_size`, `V = vocab_size`. Weights are stored in their file dtype (typically BF16);
compute follows RFC 0048: `f32` accumulation for `f16`/`bf16`/`f32`, `f64` if any operand is
`f64`, and one rounding to the compute/output dtype at op boundaries. `forward` is
differentiable via RFC 0051; `generate` executes under `no_grad`.

For each layer `i` with input `x`:

1. `h = std.tensor.rms_norm(x, eps, -1, input_norm.weight)` (f32 accumulator, rounded to compute dtype).
2. `q = (h @ q_proj^T).reshape([B, T, H, D])`, `k = (h @ k_proj^T).reshape([B, T, Hkv, D])`,
   `v = (h @ v_proj^T).reshape([B, T, Hkv, D])`.
3. RoPE on `q` and `k` with absolute positions `p = 0..T` (or `past_len..past_len+T` when a
   `KVCache` is used), in `f32` then cast back:
   `inv_freq_j = 1 / (base^(2j/D))` for `j = 0..D/2` with `base = rope_theta` adjusted by
   `rope_scaling`; `freqs = p * inv_freq`; `cos(freqs)`, `sin(freqs)` broadcast over heads;
   rotate-half convention `rotate_half([x1, x2]) = [-x2, x1]` and
   `rope(x) = x * cos + rotate_half(x) * sin` (HF Llama/Qwen2 convention).
   `rope_scaling`: `default` uses `base = rope_theta`; `linear` divides `inv_freq` by `factor`;
   `llama3` (Llama 3.2 3B) uses `low_freq_wavelen = original_max_position_embeddings /
   low_freq_factor`, `high_freq_wavelen = original_max_position_embeddings / high_freq_factor`,
   `wavelen = 2*pi / inv_freq`, with `inv_freq / factor` below `high_freq_wavelen`, unchanged
   above `low_freq_wavelen`, and a linear `smooth` interpolation in between.
4. GQA: repeat each KV head `H / Hkv` times; `scores = (q @ k^T) * (1 / sqrt(D))` in `f32`,
   apply `causal_mask(T, S, offset = past_len)` (and `attention_mask` if provided) via
   `std.tensor.masked_fill(..., -1e9)` or `softmax(mask=...)`; `probs = softmax(scores)`;
   `attn = (probs @ v).reshape([B, T, C])`; `attn_out = attn @ o_proj^T`.
5. `x = x + attn_out`; `h = rms_norm(x, eps, -1, post_norm.weight)`;
   `ffn = down_proj^T_applied(silu(h @ gate_proj^T) * (h @ up_proj^T))`, i.e.
   `((silu(g) * u) @ down_proj^T)`; `x = x + ffn`.
6. Final `logits = (rms_norm(x, eps, -1, norm.weight) @ head.weight^T)` of shape `[B, T, V]`.

Training loss is causal shifted cross-entropy:
`std.nn.cross_entropy(logits[:, :-1, :].reshape([B*(T-1), V]), input_ids[:, 1:].reshape([B*(T-1)]), ignore_index = -100)`.

### 4. KV cache and generation API

```text
std.transformer.KVCache::new(config: Config, batch: Int, max_len: Int, dtype: DType) -> KVCache
std.transformer.KVCache::append(cache: KVCache, layer: Int,
                                k: Tensor[d, B, Hkv, S, D],
                                v: Tensor[d, B, Hkv, S, D]) -> Unit
std.transformer.KVCache::slice(cache: KVCache, layer: Int, start: Int, end: Int)
                           -> (Tensor[d, B, Hkv, end-start, D], Tensor[d, B, Hkv, end-start, D])
std.transformer.KVCache::len(cache: KVCache) -> Int
std.transformer.KVCache::clear(cache: KVCache) -> Unit

std.transformer.forward(model: CausalLM, input_ids: Tensor[i64, B, T],
                        cache: KVCache? = None,
                        attention_mask: Tensor[Bool, B, T]? = None)
                     -> (Tensor[d, B, T, V], KVCache?)
std.transformer.generate(model: CausalLM, tokenizer: std.tokenize.Tokenizer,
                         prompt: Text, max_new_tokens: Int,
                         temperature: Float = 1.0, top_p: Float = 1.0, top_k: Int = 0,
                         seed: Int = 0, cache: KVCache? = None) -> Text
```

* `KVCache` preallocates `[H or Hkv, B, max_len, D]` per layer at construction; `append` writes
  at `len(cache)` and advances the length (no reallocation), `slice` returns `[B, Hkv, S, D]`
  views for attention, `clear` resets the length to 0. RoPE positions are absolute
  (`past_len .. past_len + S`), and causal masking for a single decode step uses
  `offset = past_len` so every new token attends to the whole prefix.
* `generate` encodes the prompt with `tokenizer.encode(prompt).ids()` (checking
  `max_position_embeddings`), prefills with `forward`, then samples one token at a time using
  the cache until `eos_token_id` or `max_new_tokens`, and decodes with
  `tokenizer.decode(ids, true)`. Default parameters (`temperature = 1.0`, `top_p = 1.0`,
  `top_k = 0`) select greedy `std.tensor.argmax`; otherwise sampling delegates to
  `std.tensor.sample` with an explicit `std.random.Generator::new(seed)` (RFC 0048).
* CLI: `telvax infer <dir> --prompt <text> [--max-new-tokens N] [--temperature F] [--top-p F] [--top-k K] [--seed N]`
  and `telvax chat <dir>` (interactive loop over the same `generate`); `telvax doctor` reports
  HF loader and tokenizer availability. No Python or PyTorch at runtime.

Errors:

```text
std.transformer.forward: KVCache capacity 512 exceeded by sequence length 513
std.transformer.forward: input_ids dtype must be i64, found f32
std.transformer.KVCache::append: layer 3 is out of range for 2 layers
std.transformer.generate: temperature must be positive, found 0
std.transformer.generate: max_new_tokens must be positive, found 0
std.transformer.generate: eos_token_id is not set in config.json
std.transformer.generate: prompt length 9000 exceeds max_position_embeddings 8192
```

### 5. Acceptance tests (CPU tiny-model fixtures)

CI constructs a tiny synthetic Qwen2/Llama-format model directory on CPU (no real 3B weights
downloaded or bundled): `hidden_size = 32`, `num_hidden_layers = 2`, `num_attention_heads = 4`,
`num_key_value_heads = 2` (GQA 2:1), `intermediate_size = 64`, `vocab_size = 64`, `head_dim =
8`, `rms_norm_eps = 1e-5`, `rope_theta = 10000`, `eos_token_id = 2`, with a tiny BPE
`tokenizer.json`, an F32 variant and a BF16 variant, plus a 2-shard index with a tied
`lm_head.weight` alias.

1. `load_safetensors` reads every dtype (`F32`, `F16`, `BF16`, `F64`, `I64`, `I32`, `BOOL`),
   shared aliases and header metadata, with parity against Python `safetensors` (values,
   shapes, dtypes); malformed header length/JSON, unsupported dtype, bad offsets and shape/byte
   mismatch produce the named errors above.
2. `load_sharded` resolves `model.safetensors.index.json`, loads all shards with zero missing
   keys and exact `total_size`, and rejects missing shards and path traversal.
3. `Config::from_file` parses a real-format `config.json`, validates GQA/head_dim divisibility
   and rejects unknown architectures and unsupported `rope_scaling`.
4. `std.transformer.load` maps all keys, resolves `tie_word_embeddings`, and reports missing
   keys and shape mismatches against `config.json` by name.
5. Layer-by-layer forward parity against an independent NumPy/PyTorch reference implementing the
   same equations on the tiny fixture: RMSNorm, RoPE (`default`, `linear`, `llama3` vectors),
   GQA with repeat-kv, causal mask, SwiGLU and final logits within `1e-5` (F32) and `8e-3`
   (BF16) absolute/relative tolerance; shifted cross-entropy matches reference.
6. `KVCache` incremental generation (prompt + 8 tokens) equals full-sequence `forward` logits
   within dtype tolerance; `append`/`slice`/`len`/`clear` and capacity error tested.
7. Seeded `generate` is bit-identical across runs with the same seed; greedy default equals
   `argmax`; `top_k`/`top_p`/`temperature` obey RFC 0048 filtering and EOS stops generation;
   `telvax infer` on the tiny fixture produces the same tokens as the library call.
8. Differentiability smoke test (RFC 0051): backward through `forward` loss produces finite
   non-zero gradients for attention and FFN weights; frozen parameters receive zero gradients.

Explicitly deferred to GPU hardware (RFC 0049, #621, #630, RFC 0054): loading real Qwen 2.5 3B
or Llama 3.2 3B checkpoints with zero missing keys, `wikitext-2` perplexity within 1% of the HF
reference, layer-by-layer 3B logit parity, and 3B `telvax infer`/`chat` latency.

## Alternatives

* **Export Qwen/Llama to ONNX and drive it with `std.onnx` + a `.tvx` loop**: inference only (RFC 0038 / #487), restricted to `F32`/`I64`/`Bool`, no native training or LoRA gradients, and no proof that all operators lower to ORT.
* **Wrap `llama.cpp`/GGUF as an external native capability**: useful for inference, but a C/C++ dependency and no path to Telvax-native autograd/LoRA.
* **Keep `std.model` safetensors format only**: incompatible with the entire HF ecosystem.
* **Use f32-only compute for BF16 checkpoints**: simplifies kernels but doubles memory and loses TensorCore throughput on GPU; RFC 0048 already defines the f32-accumulate path used here.

## Open questions

* Static vs dynamic sequence length in the native backend (RFC 0048): KV-cached decode changes `T` by 1 per step.
* Chat template support (Jinja subset vs plain prompt formatting) and `tokenizer.json` vs `tiktoken` vocabulary for Qwen/Llama.
* Should `yarn`/`dynamic` RoPE scaling be added in v1 or a follow-up (needed for long-context Qwen variants)?
* Sliding-window attention and `tie_word_embeddings` edge cases in `lm_head` export.
* License and redistribution policy for test fixtures (synthetic tiny fixtures generated in CI; never bundle 3B weights in the repo).