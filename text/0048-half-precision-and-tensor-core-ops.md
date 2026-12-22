# RFC: f16/bf16 tensors, broadcasting, axis reductions and batched GEMM

* Status: draft
* Pull request: #48
* Implementation: (none yet)

## Summary

Extend `std.tensor` with `f16` and `bf16` dtypes, NumPy-style broadcasting, reductions with an `axis` and `keepdims`, the activation/normalization primitives needed by Transformers (`silu`, `gelu`, `rms_norm`, `layer_norm`, `causal_mask`, `concat`, `masked_fill`), and batched `matmul` over rank >= 2 tensors. All arithmetic accumulates in `f32` or `f64` and lowers to tiled native/BLAS/GPU GEMM.

## Motivation

An audit of `telvax/telvax@main` (`f97e7a37`) and `develop` (`4fa79ca`) found:

* `compiler/semantic/src/ty.rs:21-40` has `F32` and `F64` only; `fp16`, `bf16` and `nf4` have zero occurrences in the source. Qwen 2.5 3B and Llama 3.2 3B ship BF16 weights (~6 GB in BF16 vs ~12 GB in FP32).
* `runtime/src/tensor.rs:489-539` implements `matmul` as a scalar triple loop in `f64` with no BLAS or SIMD, and requires a rank-2 left operand (`:493`); multi-head attention needs batched 3D/4D `Q @ K^T`.
* `runtime/src/tensor.rs:177-183` and `compiler/semantic/src/stdlib.rs:2481` require identical shapes for elementwise ops; `std.tensor` has no broadcasting.
* `sum`, `mean` and `argmax` are global reductions; `softmax` works on the last dimension only (`:438-477`), with no causal mask. `silu`, `gelu`, `rms_norm`, `layer_norm`, `einsum`, `concat` and `sin`/`cos` are absent.

The code we want to write:

```telvax
let q: Tensor[bf16, 1, 8, 128] = std.tensor.matmul(x, wq)     # batched GEMM
let k: Tensor[bf16, 1, 8, 128] = std.tensor.matmul(x, wk)
let scores = std.tensor.mul(std.tensor.matmul(q, std.tensor.transpose(k)), scale)
let masked = std.tensor.masked_fill(scores, std.tensor.causal_mask(scores), -1e9)
let probs = std.tensor.softmax(masked)
let y = std.tensor.rms_norm(std.tensor.add(attn, residual), 1e-6)
```

## Design

* **Dtypes**: add `F16` and `BF16` to `Prim` (`compiler/semantic/src/ty.rs`), `TensorVal` (`runtime/src/tensor.rs:23-104`) and `target()` (`:148-175`), storing packed half/bfloat16 buffers with lossless conversion to `f32` for scalar paths. Mixed `bf16 + f32` promotes to `f32`; reductions and `matmul` accumulate in `f32` (or `f64` for `f64` inputs).
* **Broadcasting**: standard right-aligned NumPy rules with explicit shape errors naming both shapes, applied in `zip`/`elementwise` (`runtime/src/tensor.rs:177-205`, `stdlib.rs:2481`) and mirrored in the static shape checker (`stdlib.rs:2481-2609`). No implicit broadcast of `Tensor` into `Table` columns.
* **Reductions**: `sum(x, axis, keepdims)`, `mean(x, axis, keepdims)`, `max`, `argmax(x, axis)`; `softmax(x, axis)` with optional mask. Keep current 1-argument forms backwards compatible.
* **New ops**: `silu`, `gelu`, `rms_norm(x, eps, axis)`, `layer_norm`, `concat(xs, axis)`, `masked_fill`, `causal_mask`, `sin`, `cos`, `top_k` and deterministic `sample` (temperature/top_p/top_k with an explicit seed).
* **Batched GEMM**: `matmul` accepts `[...,M,K] x [...,K,N]` with broadcast batch dims; CPU path uses a blocked loop with NEON/AVX2; native path lowers to MLIR loops + vector ops (`compiler/ir/src/lower/tensor.rs:448-506`) and then to cuBLASLt or `wgpu` when a device buffer is available (RFC on CUDA launcher).
* **Errors**: shape mismatch errors report the full shapes and the operation, e.g. `` `matmul` cannot broadcast batch dims [2,1,4,128] and [3,4,128] ``.
* **Tests**: numerical parity vs an `f32` reference for every new op in `f32`, `f16` and `bf16`; broadcasting and error-message tests; batched GEMM parity vs interpreter; native backend parity; performance benchmark for `[B,T,C] x [C,4C]`.

## Alternatives

* Keep FP32 only: cannot load a 3B model on 16-24 GB GPUs and loses TensorCore throughput.
* Add half precision only inside `std.onnx`: ONNX Runtime supports inference only, so LoRA/SFT remains impossible.
* Put these ops in a new `learn.tensor` `.tvx` package: duplicates `std.tensor`, splits the type checker and prevents native lowering. The proposed `learn.*` module names from the audit map here to `std.tensor` because the existing `learn` tvpm package is classical ML.

## Open questions

* Static vs dynamic sequence/batch dimensions for the native backend (RFC 0041 keeps static shapes; decoder-only generation wants dynamic `T`).
* CPU fallback when the host lacks `F16C`/BF16 arithmetic: emulate via `f32` with documented accuracy.
* NaN/Inf propagation policy in half-precision reductions and loss scaling.
* Whether to add `einsum` in this RFC or a follow-up.
