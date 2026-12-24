# RFC: generalized reverse-mode autodiff, AdamW and training controls

* Status: implemented
* Pull request: #51
* Issues: telvax/telvax#623, telvax/telvax#624, telvax/telvax#625
* Related: telvax/telvax#622, telvax/telvax#630, RFC 0041 (`std.nn` v1), RFC 0048 (tensor ops/dtypes), RFC 0050 (accumulation contract), RFC 0053 (LoRA), RFC 0054 (checkpoints)
* Implementation: telvax/telvax#650 (`139abbd`), #658 (`253bc19`), #659 (`915c7c5`); tape lifetime fix tracked in telvax/telvax#688

## Summary

Generalize the reverse-mode tape of RFC 0041 so that autodiff covers the differentiable
`std.tensor` ops of RFC 0048 with broadcasting and `unbroadcast`, supports multiple forward calls
per tape and explicit graph retention, and adds `AdamW` with persistent optimizer slots, LR
schedules, gradient clipping, gradient accumulation, activation checkpointing and BF16/F16 mixed
precision with FP32 master weights. The public API lives in `std.autograd` and `std.optim`;
existing `std.nn` v1 names remain aliases so RFC 0041 programs keep working. The target is the
native backend as well as the interpreter; device-resident CUDA autograd is a separate issue.

## Motivation

`std.nn` in `develop` (`runtime/src/nn.rs`, commit `823446b`) is real reverse-mode autodiff with 5
passing tests including `gradients_match_pytorch`, but is deliberately scoped to small networks.
RFC 0041 states *"This is not about training a large model"* (`:18`) and *"the tape and the
optimizers ... are interpreter-only in the first implementation"* (`:128`). Concretely:

* `NnTape` (`nn.rs:45-123`) records one forward pass over `Tensor[f32, ..]` with static shapes; `std.tensor` ops are not differentiable and `std.nn` is rejected by the native backend (`compiler/ir/src/lower.rs:1950-1952`).
* `Binary::Sub` and `Binary::Mul` (`nn.rs:537-555`) do not call `unbroadcast`, so gradients are only correct for equal shapes.
* `NnOptimizer` (`nn.rs:125-143,670-691`) has an immutable `lr: f64` plus `SGD` and `Adam`; `AdamW`, weight decay, LR schedules, clipping, accumulation and rematerialization have zero occurrences in the codebase.
* `std.model.save` (`runtime/src/model.rs:274-388`) persists values, not optimizer state, so a long run cannot be resumed (RFC 0054).

Fine-tuning a 3B model needs all of the above, plus `bf16` compute with FP32 master weights.

## Design

### 1. Module layout and compatibility

New Rust modules `runtime/src/autograd.rs` and `runtime/src/optim.rs`, registered in
`compiler/semantic/src/stdlib.rs` as `std.autograd` and `std.optim` (the `std.*` naming chosen in
RFC 0048; `learn.*` is reserved for `.tvx` packages). Opaque handles are `Tape`, `Var[d, ...]`
and `Grads` in `std.autograd`, and `SGD`, `Adam`, `AdamW`, `CosineSchedule`, `LinearWarmup`,
`Accumulator` and `StepReport` in `std.optim`.

Existing `std.nn` v1 names (`Tape::new`, `bind`, `param`, `init`, `linear`, `add`, `sub`, `mul`,
`matmul`, `scale`, `relu`, `sigmoid`, `tanh`, `softmax`, `sum`, `mean`, `mse`, `bce`,
`cross_entropy`, `backward`, `grad`, `SGD::new`, `Adam::new`, `step`) remain available as aliases
onto the same implementation. Their `f32` behaviour and numerical results do not change;
`std.nn.bind(tape, name, tensor)` is the v1 tape-scoped alias of
`std.autograd.watch(name, tensor)` (associating the resulting `Var` with `tape`), and
`std.nn.step(tape)` calls `std.optim.step` with the handle's optimizer.

### 2. Tape and variable API

```text
std.autograd.Tape::new() -> Tape
std.autograd.watch(name: Text, x: Tensor[d, ...],
                   trainable: Bool = true, no_decay: Bool = false) -> Var[d, ...]
std.autograd.Var::value(v: Var[d, ...]) -> Tensor[d, ...]
std.autograd.Var::requires_grad(v: Var[d, ...]) -> Bool
std.autograd.freeze(v: Var[d, ...]) -> Unit                  # same as watch(..., trainable=false)
std.autograd.detach(x: Tensor[d, ...]) -> Tensor[d, ...]
std.autograd.no_grad(tape: Tape, fn: () -> R) -> R           # dynamic scope; restores on error
std.autograd.retain_graph(tape: Tape) -> Unit
std.autograd.clear(tape: Tape) -> Unit                       # drops nodes/grads, keeps Var values
std.autograd.backward(tape: Tape, loss: Tensor[d, 1] | d,
                      retain_graph: Bool = false,
                      accumulate: Bool = false, scale: Float = 1.0) -> Grads
std.autograd.grad(grads: Grads, v: Var[d, ...]) -> Result[Tensor[grad_d, ...], Text]
std.autograd.checkpoint(tape: Tape, segment: (Tape) -> R) -> R
```

* `Var[d, ...]` carries its static shape and dtype, so the checker reuses the `std.tensor` shape
  and promotion rules (RFC 0048) for every op. `watch` creates a named parameter handle once,
  outside any single forward pass, so long-lived model parameters (RFC 0052/0053) work with
  multi-call tapes; any `Tape` that sees an op on that `Var` records its adjoint, and optimizer
  slots are keyed by `Var.name`. Reading `Var::value()` returns a fresh tensor, as in RFC 0041.
* A tape is **dynamic and multi-call**: every differentiable op invoked while `tape` is active
  appends a node with its inputs, output and backward closure. Sequential forward calls (e.g.
  `microsteps` of gradient accumulation or a KV-cached prefill and decode) append to the same
  graph. `backward` walks only the ancestor subgraph of `loss` in reverse topological order,
  accumulates gradients per `Var` in `grad_d` (`f32` for `f16`/`bf16`/`f32`, `f64` for `f64`),
  and by default consumes the tape (frees nodes and non-persistent grads). `retain_graph = true`
  or `std.autograd.retain_graph(tape)` keeps the graph for a second `backward`.
* With `accumulate = false` (default), `grads` replaces each `Var`'s gradient; with
  `accumulate = true`, it adds `scale * g` into the persistent buffer. Gradient sums use the
  deterministic pairwise-128 order of RFC 0050. `scale` must be finite.
* `no_grad`, `detach` and `freeze` prevent node recording and gradient updates; frozen variables
  report a zero tensor of matching shape from `grad` (or an explicit `no gradient` error with
  `std.autograd.grad: ...` if requested via `strict = true` in a future revision).
* `checkpoint` records a `Checkpoint` node holding only the segment inputs and the closure. During
  `backward`, the segment is re-executed on a temporary local tape to rebuild intermediates,
  adjoints are propagated through it, and the local tape is dropped before returning. It composes
  with `no_grad` and frozen parameters and lowers to the native backend as a re-invocable segment.

### 3. Differentiable operations and adjoints

Every op of RFC 0048 that produces a floating tensor is differentiable, with a registered backward
closure in `runtime/src/autograd.rs`. Existing `std.nn` op names are aliases to the same kernels.

| forward op | reverse rule |
|---|---|
| `add`, `sub`, `mul`, `div` | standard elementwise adjoints, then `unbroadcast` to each input shape |
| `scale(x, s)` | `g * s`, then `unbroadcast` |
| `sin`, `cos`, `exp`, `ln`, `relu`, `sigmoid`, `tanh`, `silu`, `gelu` | derivative times `g`, in `grad_d` |
| `matmul`, `dot` | `g @ b^T` and `a^T @ g` (batched, with `unbroadcast` over broadcast batch dims) |
| `transpose(x, d0, d1)` | swap `d0`, `d1` on `g` |
| `sum`, `mean`, `max`, `argmax` | scatter/broadcast `g`; mean divides by reduced element count; max routes to argmax; argmax has no gradient |
| `softmax(x, axis, mask)` | `(g - sum(g * y, axis, keepdims)) * y`; masked positions get zero gradient |
| `rms_norm`, `layer_norm` | standard normalized adjoints with `unbroadcast` over `weight`/`bias` |
| `concat(xs, axis)` | slice `g` along `axis` into the input shapes |
| `masked_fill(x, mask, value)` | zero `g` where `mask` is true |
| `mse`, `bce`, `cross_entropy(logits, labels, ignore_index=-100)` | scalar loss / per-token loss with `ignore_index` excluded from numerator and denominator |

`unbroadcast` sums gradient elements along every axis that was broadcast from size 1, in the
deterministic pairwise-128 order, and is applied to **all** elementwise ops (fixing the missing
`unbroadcast` in `Binary::Sub`/`Binary::Mul` at `nn.rs:537-555`). Operations on integer or boolean
tensors and `argmax` are non-differentiable and raise a named diagnostic if a watched variable
depends on them.

Numerical rules follow RFC 0048: forward compute and gradient accumulation are `f32` unless any
operand is `f64` (then `f64`), gradients are rounded once to `grad_d`, no fast-math reassociation
or FMA contraction in the reference path, NaN/Inf propagate.

### 4. Optimizers, schedules and controls

```text
std.optim.SGD::new(lr: Float, momentum: Float = 0.0) -> Optimizer
std.optim.Adam::new(lr: Float, beta1: Float = 0.9, beta2: Float = 0.999, eps: Float = 1e-8) -> Optimizer
std.optim.AdamW::new(lr: Float, beta1: Float = 0.9, beta2: Float = 0.95, eps: Float = 1e-8,
                     weight_decay: Float = 0.0, loss_scale: Float = 1.0,
                     master_weights: Bool = true) -> Optimizer
std.optim.LinearWarmup::new(warmup_steps: Int, start_factor: Float = 0.0) -> Schedule
std.optim.CosineSchedule::new(total_steps: Int, min_lr: Float = 0.0, warmup_steps: Int = 0) -> Schedule
std.optim.Schedule::step(schedule: Schedule, t: Int) -> Float        # multiplier on base lr
std.optim.Optimizer::set_schedule(opt: Optimizer, schedule: Schedule) -> Unit
std.optim.clip_grad_norm(tape: Tape, max_norm: Float, eps: Float = 1e-6) -> Float
std.optim.clip_grad_value(tape: Tape, max_value: Float) -> Unit
std.optim.accumulate(microsteps: Int) -> Accumulator
std.optim.Accumulator::backward(acc: Accumulator, tape: Tape, loss: Tensor[d, 1]) -> Unit
std.optim.Accumulator::ready(acc: Accumulator) -> Bool
std.optim.step(opt: Optimizer, tape: Tape, t: Int? = None,
               accumulator: Accumulator? = None) -> StepReport
std.optim.Optimizer::state(opt: Optimizer) -> Map[Text, Tensor[f32, ...]]
std.optim.Optimizer::load_state(opt: Optimizer, state: Map[Text, Tensor[f32, ...]]) -> Result[(), Text]
```

* `AdamW` implements decoupled weight decay with persistent FP32 moment slots keyed by `Var.name`:
  `m_t = b1*m_{t-1} + (1-b1)*g`, `v_t = b2*v_{t-1} + (1-b2)*g^2`, bias-corrected
  `m̂ = m_t/(1-b1^t)`, `v̂ = v_t/(1-b2^t)`,
  `p_t = p_{t-1} - lr_t*(m̂/(sqrt(v̂) + eps) + wd*p_{t-1})`.
  Decay is skipped for `no_decay = true` variables (biases and norm scales by caller choice;
  default `no_decay = false`). `SGD` and `Adam` keep their v1 semantics.
* LR schedule `step(t)` uses 0-based `t`: `LinearWarmup` returns
  `start_factor + (1 - start_factor) * min(1, t / warmup_steps)`; `CosineSchedule` applies linear
  warmup when `t < warmup_steps`, otherwise
  `min_lr + 0.5*(base_lr - min_lr)*(1 + cos(pi * clamp((t - warmup_steps)/(total_steps - warmup_steps), 0, 1)))`
  divided by `base_lr` as a multiplier. `t` must be supplied to `step` when a schedule is
  attached. `StepReport` records `step`, `lr`, `grad_norm` and `overflow`.
* `clip_grad_norm` returns the pre-clip L2 norm computed in `grad_d` with pairwise-128 reduction,
  and scales all gradients by `min(1.0, max_norm / (norm + eps))`. `clip_grad_value` clamps each
  gradient element to `[-max_value, max_value]`.
* `accumulate(microsteps)` sets `scale = 1/microsteps`; `acc.backward(tape, loss)` calls
  `backward(..., accumulate = true, scale = 1/microsteps)` and counts calls. `opt.step` applies
  one update and clears grads only when `acc.ready()`; otherwise it returns a `StepReport` with
  `step` unchanged. Calling `opt.step` with an accumulator before `microsteps` backward calls
  raises a named error.
* Mixed precision: when a `Var` holds `Tensor[bf16, ...]` or `Tensor[f16, ...]` and
  `master_weights = true`, the optimizer owns FP32 master copies, updates them in FP32 and writes
  back rounded-to-nearest-even values to the parameter tensor. `loss_scale` scales the loss before
  `backward` (or equivalently divides gradients before clipping/step); for `f16`, a static scale
  such as `256.0` is supported, and an inf/NaN gradient produces a named overflow error rather
  than a silently skipped step. `bf16` typically uses `loss_scale = 1.0`.
* Optimizer state is a flat map of FP32 tensors (`m`, `v`, `master`, `step` scalar) suitable for
  `std.checkpoint` in RFC 0054.

### 5. Native backend and errors

Lower `Tape`, `Var`, node recording, `backward`, `checkpoint`, schedules, clipping and `step` in
`compiler/ir/src/lower.rs:1950-1952` so a training loop compiles with `telvax build`; the
interpreter stays the correctness reference. No bytecode VM is introduced (#455 decision).
Device-resident tape values and CUDA `backward` dispatch over `DeviceTensor` (#622, RFC 0049)
are explicitly out of scope for CPU acceptance.

Named diagnostics (checker and runtime):

```text
std.autograd.backward: tape was already consumed; pass retain_graph = true or call std.autograd.retain_graph(tape)
std.autograd.grad: no gradient recorded for parameter `wq`; check watch(), freeze() and that loss depends on it
std.autograd.grad: gradient shape [4, 8] does not match parameter `wq` shape [8, 4]
std.autograd.grad: gradient dtype f32 does not match expected f32 for `wq`
std.autograd.no_grad: cannot record differentiable op `matmul` inside a no_grad scope
std.autograd.checkpoint: segment must return a differentiable tensor, found Int
std.autograd.watch: parameter `wq` is already watched
std.optim.step: `AdamW` has a schedule attached; pass the step index `t`
std.optim.clip_grad_norm: max_norm must be positive, found 0
std.optim.accumulate: expected 4 backward calls before step, got 3
std.optim.AdamW::load_state: slot `m:wq` shape [4, 8] does not match parameter shape [8, 4]
std.optim.step: loss scale overflow in parameter `wq` (inf/nan); reduce loss_scale
```

### 6. Acceptance tests (CPU tiny-model fixtures)

All acceptance tests run on the CPU interpreter and (where lowered) the native CPU backend with
tiny deterministic fixtures such as a 2-layer MLP `[8 -> 12 -> 4]` and a 2-block miniature
Transformer, no GPU and no 3B checkpoint.

1. Gradient check (central finite differences plus PyTorch reference on a fixed seed) for every
   op in section 3 and every broadcast case, including `unbroadcast` for `sub`/`mul`/`matmul`
   batch dims, `softmax` axis and mask, `rms_norm`/`layer_norm`, `concat`, `cross_entropy` with
   `ignore_index = -100`; gradient parity for `bf16` forward within `2e-3` of the `f32` reference.
2. Multi-call tape: two `backward` calls into one accumulated gradient, `retain_graph = true`
   second backward, named error without `retain_graph`, `no_grad`/`detach`/`freeze` producing zero
   gradients, and `clear` preserving `Var` values.
3. `AdamW` vs PyTorch AdamW on a fixed seed: exact parameter and slot values after 5 steps on
   a tiny MLP, including `weight_decay` and `no_decay`; `Adam` and `SGD` v1 regression tests
   unchanged (5/5 existing `std.nn` tests keep passing).
4. `CosineSchedule` + `LinearWarmup` LR sequence parity; `clip_grad_norm`/`clip_grad_value`
   exact factor and clamping; `accumulate(4)` equals one 4x batch within `1e-5` (f32) loss and
   gradients; incompatible accumulator error.
5. `checkpoint` produces gradients bit-identical to the uncheckpointed path on the same seed;
   a 4-block fixture demonstrates reduced peak activation memory and reports step-time overhead.
6. Mixed precision: `bf16` and `f16` params with FP32 master weights and `loss_scale = 256.0`
   match the FP32 reference within `8e-3` loss / `2e-3` gradients on the tiny MLP; `f16` overflow
   raises the named error.
7. `Optimizer::state` / `load_state` round trip restores bit-identical subsequent steps; native
   CPU training loop matches the interpreter within `1e-5` (f32) on the same seed (required test
   for native lowering).
8. Explicitly deferred to GPU hardware: device-resident tapes and CUDA `backward` (#622, RFC 0049),
   cuBLASLt half GEMM, and 3B LoRA/SFT end-to-end training (RFC 0052, RFC 0053, #630).

## Alternatives

* **Keep `std.nn` frozen as a small-network API and add a second `learn.autograd` `.tvx` package**: duplicates the tape and leaves the native backend behind. Aliasing `std.nn` onto `std.autograd` avoids both.
* **A static computation graph** (build once, run many times): faster per step but cannot express ordinary Telvax `if`/`for`; dynamic multi-call tapes keep training an ordinary program with explicit `retain_graph` and `checkpoint` controls.
* **Orchestrate training from Python/PyTorch**: explicitly out of scope -- the training logic must be native Telvax.
* **Forward-only `std.onnx` with gradients from ONNX Runtime**: ORT's training path is not exposed and does not give Telvax-native optimizers.

## Open questions

* Confirm the final `std.autograd` + `std.optim` names versus expanding `std.nn` only, and whether `learn.lora` (RFC 0053) should be a `.tvx` façade over `std.lora`.
* Should `Var::value()` keep returning a fresh tensor (RFC 0041) or an immutable view for large parameter maps?
* Deterministic gradient reduction order across multiple CUDA streams when device autograd (#622) lands.
* Should the tape enforce a configurable node memory budget with a named diagnostic, and what should the default be?
* Should `f16` overflow handling stay a named error with static loss scaling, or add dynamic loss scaling in a follow-up?