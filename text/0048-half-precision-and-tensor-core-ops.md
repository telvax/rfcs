# RFC: f16/bf16 tensors, broadcasting, axis reductions and batched GEMM

* Status: implemented
* Pull request: #48
* Issues: telvax/telvax#619, telvax/telvax#620
* Related: telvax/telvax#630, RFC 0050 (accumulation contract), RFC 0051 (autodiff), RFC 0052 (Transformer)
* Implementation: telvax/telvax#644 (`60c228c`), telvax/telvax#647 (`1d5eb5e`) on CPU; native MLIR/LLVM lowering and NEON/AVX2 GEMM deferred

## Summary

Extend `std.tensor` with `f16` and `bf16` dtypes, NumPy-style right-aligned broadcasting,
reductions with `axis`/`keepdims`, the activation/normalization/sampling primitives needed by
Transformers, generalized `transpose` and batched `matmul` over rank >= 2 tensors. All
half-precision arithmetic converts to `f32` (or `f64`) for computation and rounds once on
storage, using the deterministic accumulation order defined in RFC 0050 (#50). Every op is
implemented first on the CPU interpreter and lowered through the existing native tensor path;
CUDA/cuBLASLt execution is a separate RFC.

## Motivation

An audit of `telvax/telvax@main` (`f97e7a37`) and `develop` (`4fa79ca`) found:

* `compiler/semantic/src/ty.rs:21-40` has `F32` and `F64` only; `fp16`, `bf16` and `nf4` have zero occurrences in the source. Qwen 2.5 3B and Llama 3.2 3B ship BF16 weights (~6 GB in BF16 vs ~12 GB in FP32), so Telvax cannot load them at all today.
* `runtime/src/tensor.rs:489-539` implements `matmul` as a scalar triple loop in `f64` with no BLAS or SIMD, requires a rank-2 left operand (`:493`), and `transpose` accepts rank 2 only (`stdlib.rs:2810-2820`); multi-head attention needs batched 3D/4D `Q @ K^T`.
* `runtime/src/tensor.rs:177-183` and `compiler/semantic/src/stdlib.rs:2481` require identical shapes for elementwise ops; `std.tensor` has no broadcasting.
* `sum`, `mean` and `argmax` are global reductions returning a scalar; `softmax` works on the last dimension only (`:438-477`) with no mask. `silu`, `gelu`, `rms_norm`, `layer_norm`, `concat`, `masked_fill`, `causal_mask`, `sin`, `cos`, `top_k` and seeded `sample` are absent.

The code we want to write (a single attention head over BF16 projections):

```telvax
let q: Tensor[bf16, 1, 8, 128] = std.tensor.matmul(x, wq)     # batched GEMM
let k: Tensor[bf16, 1, 8, 128] = std.tensor.matmul(x, wk)
let scores = std.tensor.scale(std.tensor.matmul(q, std.tensor.transpose(k)), 0.0883883476)
let masked = std.tensor.masked_fill(scores, std.tensor.causal_mask(8, 8), -1e9)
let probs = std.tensor.softmax(masked)                        # mask is optional here
let y = std.tensor.rms_norm(std.tensor.add(attn, residual), 1e-6, -1, norm_weight)
```

All ops in this RFC are pure tensor ops. Differentiability (adjoints for the tape) is specified in
RFC 0051 (#623); this RFC fixes their forward semantics, shapes, dtypes and error messages.

## Design

### 1. Dtypes and storage

Add `Prim::F16` and `Prim::BF16` to `compiler/semantic/src/ty.rs`, `TensorVal::F16` and
`TensorVal::BF16` to `runtime/src/tensor.rs:23-104` (packed 16-bit buffers via the `half` crate:
IEEE 754 binary16 and bfloat16), handle them in `target()` (`:148-175`), `to_f32_vec`/
`to_f64_vec`, `element()` and `std.model` serialization (safetensors `F16` / `BF16` codes).

The scalar `Float` type remains `f64` (no language-level `f16` or `bf16` scalar literal).
Half precision exists only as a tensor element type, written `Tensor[f16, ...]` and
`Tensor[bf16, ...]`; `zeros`, `from_vec` and `from_rows` keep contextual type inference.

Explicit conversions, each returning a tensor of the same shape:

```text
std.tensor.to_f16(x: Tensor[d, ...])  -> Tensor[f16, ...]
std.tensor.to_bf16(x: Tensor[d, ...]) -> Tensor[bf16, ...]
std.tensor.to_f32(x: Tensor[d, ...])  -> Tensor[f32, ...]
std.tensor.to_f64(x: Tensor[d, ...])  -> Tensor[f64, ...]
```

`f16 -> f32/f64` and `bf16 -> f32/f64` are exact. Conversions *to* `f16` or `bf16` round to
nearest, ties to even; overflow produces `+inf`/`-inf` and underflow produces subnormals or
signed zero (IEEE 754, no saturation).

### 2. Dtype promotion and numerical contract

For elementwise binary ops (`add`, `sub`, `mul`, `div`, `min`, `max`):

| left | right | result element |
|---|---|---|
| `f16` | `f16` | `f16` |
| `bf16` | `bf16` | `bf16` |
| `f16` | `bf16` (or reverse) | `f32` |
| `f16`/`bf16` | `f32` | `f32` |
| `f16`/`bf16`/`f32` | `f64` | `f64` |
| `f32` | `f32` | `f32` |
| `f64` | `f64` | `f64` |

`f16 + bf16` promotes to `f32` because neither format contains the other (bf16 has the wider
exponent, f16 the wider mantissa); silently choosing either would lose precision. A `Float`
scalar literal combined with an `f16`/`bf16` tensor promotes to `f32`. `std.tensor.scale(x,
s: Float)` is the exception: it keeps the element type of `x`, computes `x_acc * s` in the
accumulator and rounds once back to the element type.

Accumulation rule for `matmul`, `dot`, `sum`, `mean`, `softmax`, `rms_norm` and `layer_norm`:

* When every input element type is `f16`, `bf16` or `f32`, the accumulator is **`f32`**.
* If any input is `f64`, the accumulator is **`f64`**.
* The result element type of a reduction or GEMM is the promoted input element type; the
  accumulated value is rounded once, at the output store (`bf16 @ bf16` -> `bf16`, `bf16 @ f32`
  -> `f32`). Loss and scalar metrics stay in `f32` (RFC 0051).
* Deterministic order (RFC 0050, #50): split the reduction dimension into contiguous blocks of
  128 values, sum each block left-to-right in ascending index order, then pairwise-combine the
  block totals (halving left-to-right, odd tail last). A blocked/tiled GEMM may parallelize
  independent `(i, j)` output elements but must iterate the K dimension in ascending order in
  128-element chunks; results must not depend on thread count or CPU features.
* `softmax` uses the stable max-subtraction formula in the accumulator dtype: `m = max(x)`,
  `e = exp(x - m)`, `y = e / sum(e)` with the same pairwise sum.
* CPU implementations may convert `f16`/`bf16` to `f32` and use scalar or SIMD (NEON/AVX2/F16C)
  arithmetic, but must not use fast-math reassociation or FMA contraction in the reference path.
  Half hardware instructions are an optimization only when bit-equivalent to the `f32` path.
* NaN and Inf propagate by IEEE 754 rules; `-0.0` is preserved by unary ops; no loss scaling is
  introduced here (loss scaling for `f16` training is RFC 0051).

Error examples (all errors are `Result[T, Text]` or checker diagnostics, never silent casts):

```text
std.tensor.add: cannot combine Tensor[f16, 2, 4] and Tensor[bf16, 2, 4]; convert both to f32 first
std.tensor.to_f16: argument 1 must be a float tensor, found Tensor[i64, 3]
std.tensor.to_bf16: argument 1 must be a tensor, found Float
```

### 3. Broadcasting

NumPy-style right-aligned broadcasting for all elementwise ops, `masked_fill`, `concat` (on
non-concat axes) and batch dimensions of `matmul`: align trailing axes; each pair must be equal
or one of them must be `1`; a missing leading dimension is treated as `1`. Examples:
`Tensor[bf16, B, T, C] + Tensor[bf16, C]`, `Tensor[f32, B, H, T, S] + Tensor[Bool, B, 1, 1, S]`.

The static checker (`compiler/semantic/src/stdlib.rs:2481-2609`) applies the same rule to
`Dim::Lit` and `Dim::Named`, unifying equal named dimensions and permitting `1` against any
dimension; the runtime (`runtime/src/tensor.rs:177-205`) checks concrete shapes before allocation.
No implicit broadcast of `Tensor` into `Table` columns or `List` values.

```text
std.tensor.add: cannot broadcast shapes [2, 3, 4] and [2, 5, 4] at axis 1
std.tensor.mul: cannot broadcast shapes [4, 3] and [5, 4, 3] at axis 0
```

### 4. API signatures

`d` is the element type (`f16 | bf16 | f32 | f64`); `acc` is `f32` unless any input is `f64`
(in which case `f64`). Dimensions use existing static `Dim::Lit` / `Dim::Named` shape syntax.

```text
# Conversions (section 1)
std.tensor.to_f16 / to_bf16 / to_f32 / to_f64

# Shape and combination
std.tensor.transpose(x: Tensor[d, ...], dim0: Int = -2, dim1: Int = -1) -> Tensor[d, ...]
std.tensor.concat(xs: List[Tensor[d, ...]], axis: Int) -> Tensor[d, ...]

# Axis reductions: axis = None keeps today's scalar result; axis >= 0 or negative indexes rank
std.tensor.sum(x: Tensor[d, ...], axis: Int? = None, keepdims: Bool = false) -> d | Tensor[d, ...]
std.tensor.mean(x: Tensor[d, ...], axis: Int? = None, keepdims: Bool = false) -> d | Tensor[d, ...]
std.tensor.max(x: Tensor[d, ...], axis: Int? = None, keepdims: Bool = false) -> d | Tensor[d, ...]
std.tensor.argmax(x: Tensor[d, ...], axis: Int? = None, keepdims: Bool = false) -> Int | Tensor[i64, ...]

# Softmax and masking
std.tensor.softmax(x: Tensor[d, ...], axis: Int = -1, mask: Tensor[Bool, ...]? = None) -> Tensor[d, ...]
std.tensor.masked_fill(x: Tensor[d, ...], mask: Tensor[Bool, ...], value: Float) -> Tensor[d, ...]
std.tensor.causal_mask(rows: Int, cols: Int, offset: Int = 0) -> Tensor[Bool, rows, cols]

# Activations and normalization
std.tensor.silu(x: Tensor[d, ...]) -> Tensor[d, ...]                 # x * sigmoid(x)
std.tensor.gelu(x: Tensor[d, ...], approximate: Bool = true) -> Tensor[d, ...]
std.tensor.rms_norm(x: Tensor[d, ...], eps: Float, axis: Int = -1,
                    weight: Tensor[d, ...]? = None) -> Tensor[d, ...]
std.tensor.layer_norm(x: Tensor[d, ...], eps: Float, axis: Int = -1,
                      weight: Tensor[d, ...]? = None,
                      bias: Tensor[d, ...]? = None) -> Tensor[d, ...]
std.tensor.sin(x: Tensor[d, ...]) -> Tensor[d, ...]
std.tensor.cos(x: Tensor[d, ...]) -> Tensor[d, ...]

# Linear algebra
std.tensor.matmul(a: Tensor[d, ...,M,K], b: Tensor[d, ...,K,N]) -> Tensor[d, ...,M,N]
std.tensor.dot(a: Tensor[d, K], b: Tensor[d, K]) -> d

# Decoding helpers (explicit RNG, no hidden global state)
std.tensor.top_k(x: Tensor[d, N], k: Int) -> (Tensor[i64, N], Tensor[d, N])
std.tensor.sample(logits: Tensor[d, V], generator: std.random.Generator,
                  temperature: Float = 1.0, top_p: Float = 1.0, top_k: Int = 0) -> Int
```

Backwards compatibility: the 1-argument `sum`, `mean`, `argmax`, `dot`, `softmax`, rank-2
`transpose` and `[M,K] x [K]` / `[M,K] x [K,N]` `matmul` forms keep their current results and
return types.

Semantics of the new ops:

* `axis` is normalized mod rank; out-of-range axis is an error naming the rank. `keepdims = true`
  retains reduced axes as size 1; `keepdims = false` drops them.
* Polarity of boolean masks is uniform: **`true` means masked/blocked**. `causal_mask(rows,
  cols, offset)` has `true` at `(i, j)` iff `j > i + offset` (lower triangle including diagonal
  is allowed). `masked_fill` replaces elements where `mask` is `true` with `value`, where
  `value` is computed in `acc` and rounded to `d`. `softmax(..., mask=m)` sets positions where
  `m` is `true` to `-inf` before max subtraction; a fully masked row yields NaN and is an error
  for `sample`.
* `gelu(approximate=true)` is `0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`;
  `approximate=false` is `0.5*x*(1 + erf(x/sqrt(2)))`.
* `rms_norm`: `rms = sqrt(sum_acc(x^2, axis)/n + eps)`; `y = (x_acc / rms) * weight_acc` (weight
  broadcast over `axis`), output `d`. `layer_norm`: center by `mean_acc(x, axis)`, divide by
  `sqrt(mean_acc((x - mean)^2, axis) + eps)` (population variance, PyTorch convention), then
  apply `weight` and `bias`. `eps > 0` required.
* `concat` promotes all element types by section 2; non-concat axes must be identical after
  broadcasting is *not* applied (exact match required).
* `top_k` returns values descending and their flat indices; ties break by lowest index. `k`
  must be in `1..=N`.
* `sample` applies, in order: divide logits by `temperature` (`> 0`), keep the `top_k` largest
  (`top_k = 0` means no truncation), then nucleus (`top_p` in `(0, 1]`: sort descending, keep
  the shortest prefix whose pairwise-summed probabilities reach `top_p`, always keeping at least
  one token), then draw one categorical sample using `generator.float(0.0, 1.0)` from the
  existing `std.random.Generator` (xoshiro256**). Greedy decoding is `argmax` and does not call
  `sample`.
* `matmul` accepts rank >= 2 for both operands, with the right operand of rank 1 (`[K]`) still
  producing `[..., M]`; batch dims `a[..-2]` and `b[..-2]` broadcast right-aligned; inner
  dimensions must match. `transpose` on rank > 2 swaps `dim0` and `dim1` and is needed to form
  `K^T` in `[B,H,T,S]`.

Error messages (checker and runtime):

```text
std.tensor.matmul: cannot broadcast batch dims [2, 1, 4, 128] and [3, 4, 128]
std.tensor.matmul: inner dimensions 128 and 64 do not match
std.tensor.transpose: axis 3 is out of range for rank 3
std.tensor.softmax: `mask` shape [2, 5] cannot broadcast to [2, 4]
std.tensor.rms_norm: eps must be positive, found 0
std.tensor.sample: temperature must be positive, found 0
std.tensor.top_k: k is 12 but the last dimension is 8
std.tensor.causal_mask: rows and cols must be positive, found 0 and 8
```

### 5. Implementation boundary

* `runtime/src/tensor.rs`: half buffers, promotion, broadcasting, axis reductions, new ops,
  blocked CPU GEMM with a documented 128-element K-block accumulation, and `sin`/`cos`.
* `compiler/semantic/src/stdlib.rs`: signatures above, dtype promotion and static shape/error
  checks; `compiler/ir/src/lower/tensor.rs`: lower the same ops to MLIR loops + vector ops for
  `f32`/`f64`, and convert `f16`/`bf16` to `f32` inside the lowered kernel until native half
  vector intrinsics exist. Both paths must obey section 2 bit-for-bit on the same inputs.
* `std.model` reads/writes `F16`/`BF16` tensors (needed by RFC 0052).
* Deferred: PTX emission and cuBLASLt `f16`/`bf16` GEMM are RFC 0049 (#621); device-resident
  half kernels and device autograd are #622; NF4 is RFC 0053 (#628). This RFC does not depend
  on a GPU.

### 6. Acceptance tests (CPU only)

All acceptance tests run on the interpreter and native CPU backend with small fixed fixtures; no
GPU or 3B checkpoint is required.

1. Dtype conversion table: exact `f16`/`bf16` -> `f32`, round-to-nearest-even ties (`0.5`,
   `1.5`, `3.0` in bf16), overflow to `inf`, NaN/Inf propagation, and every row of the promotion
   table including `f16 + bf16 -> f32` and the named error for that pair.
2. Broadcasting: `[B,T,C] + [C]`, `[B,H,T,S] + [B,1,1,S]`, `[2,1,4,8] + [1,4,8]`; parity vs an
   explicit f32 expanded reference; shape-error diagnostics for both checker and runtime.
3. Axis reductions: `sum`/`mean`/`max`/`argmax` over positive and negative axes with
   `keepdims` true/false, 1-arg backward-compatible forms, and pairwise-128 order pinned against
   RFC 0050 vectors.
4. Elementwise/normalization ops: `silu`, `gelu` (both modes), `sin`, `cos`, `rms_norm`,
   `layer_norm`, `softmax` with and without `causal_mask`, `masked_fill`, `concat` against
   f32 reference in `f32`, `f16` and `bf16` within `1e-5` (`f32`), `2e-3` (`f16`), `8e-3`
   (`bf16`) absolute/relative tolerance (exact tolerance table to be pinned by the reference
   fixtures).
5. Batched GEMM: `[2,1,4,8] x [3,8,6] -> [2,3,4,6]`, `[B,H,T,D] x [B,H,D,S]` for attention
   scores, `[B,T,C] x [C,4C]` for FFN, rank-1 right operand, batch broadcast error and inner
   dimension error; interpreter vs native CPU bit-identity on `f32`/`f64` and dtype-converted
   parity for `f16`/`bf16`.
6. Decoding helpers: `top_k` tie-breaking by lowest index; `sample` determinism for the same
   `std.random.Generator` seed across `temperature`, `top_p` and `top_k`, plus all invalid-argument
   errors.
7. `std.model.save`/`load` round trip of an `f16`/`bf16` parameter map; CPU GEMM microbenchmark
   on `[4,16,64] x [64,256]` reported in the PR (no CI latency gate).

Explicitly deferred to GPU hardware (not part of RFC 0048 acceptance): cuBLASLt / PTX execution
(RFC 0049, #621), `wgpu` half-precision kernels (#622), and 3B-scale weights/sequences (RFC 0052,
#630).

## Alternatives

* **Keep FP32 only**: cannot load a 3B model on 16-24 GB GPUs and loses TensorCore throughput.
* **Add half precision only inside `std.onnx`**: ONNX Runtime supports inference only, so LoRA/SFT remains impossible.
* **Put these ops in a new `learn.tensor` `.tvx` package**: duplicates `std.tensor`, splits the type checker and prevents native lowering. The proposed `learn.*` module names from the audit map here to `std.tensor` because the existing `learn` tvpm package is classical ML.
* **Let `f16 + bf16` choose one operand's dtype**: cheaper but silently discards either exponent or mantissa bits; promoting to `f32` avoids hidden loss.
* **Unspecified/sequential K accumulation**: matches today's triple loop but conflicts with the deterministic pairwise-128 contract of RFC 0050 (#50) and RFC 0047 (#47); this RFC adopts that contract globally.

## Open questions

* Static vs dynamic sequence/batch dimensions for the native backend (RFC 0041 keeps static shapes; decoder-only generation wants dynamic `T`).
* Whether CPU `f16`/`bf16` kernels should use explicit SIMD intrinsics in v1 or stay on the documented `f32`-emulation path until native half lowering lands.
* NaN/Inf policy in masked softmax rows and in loss scaling (RFC 0051).
* Whether to add `einsum` in this RFC or a follow-up.