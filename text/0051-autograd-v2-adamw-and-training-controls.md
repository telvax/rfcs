# RFC: generalized reverse-mode autodiff, AdamW and training controls

* Status: draft
* Pull request: #51
* Implementation: (none yet)

## Summary

Generalize the reverse-mode tape introduced for `std.nn` so that autodiff works over all differentiable `std.tensor` and `std.nn` operations, with explicit parameter freezing, multi-call/retained tapes, `AdamW`, learning-rate schedules, gradient clipping, gradient accumulation and activation checkpointing. Add `bf16`/`f16` mixed precision with FP32 master weights. Target the native backend, not only the interpreter.

## Motivation

`std.nn` in `develop` (`runtime/src/nn.rs`, commit `823446b`) is a real reverse-mode autodiff implementation with 5 passing tests including `gradients_match_pytorch`, but it is deliberately scoped to small networks. RFC 0041 states *"This is not about training a large model"* (`:18`) and *"the tape and the optimizers ... are interpreter-only in the first implementation"* (`:128`). Concretely:

* `NnTape` (`nn.rs:45-123`) records one forward pass over `Tensor[f32, ..]` with static shapes; `std.tensor` ops are not differentiable and `std.nn` is rejected by the native backend (`compiler/ir/src/lower.rs:1950-1952`).
* `Binary::Sub` and `Binary::Mul` (`nn.rs:537-555`) do not call `unbroadcast`, so gradients are only correct for equal shapes.
* `NnOptimizer` (`nn.rs:125-143,670-691`) has `lr: f64` plus `SGD` and `Adam`; `adamw`, weight decay, LR schedules, gradient clipping, gradient accumulation and rematerialization have zero occurrences in the codebase.
* `std.model.save` (`runtime/src/model.rs:274-388`) persists values, not optimizer state, so a long run cannot be resumed.

Fine-tuning a 3B model needs all of the above, plus `bf16` compute with FP32 master weights.

## Design

* **Tape API** (`std.autograd`, or an explicit v2 of `std.nn`): `Tape.new`, `bind`/`watch`, `no_grad`, `grad(loss, params, retain_graph)`, `backward`, `grad` accessors, `detach`. Every differentiable `std.tensor`/`std.nn` op registers a backward closure; gradient shape is checked against parameter shape, including unbroadcast for elementwise ops.
* **Optimizers** (`std.optim`): `AdamW.new(lr, beta1, beta2, eps, weight_decay)` with decoupled decay, `SGD.new(lr, momentum)`, `CosineSchedule` and `LinearWarmup` applied through `step(t)`, `clip_grad_norm(params, max_norm)`, and `accumulate(microsteps)` that scales and accumulates gradients across forward/backward calls before one optimizer step.
* **Gradient checkpointing**: `std.autograd.checkpoint(fn, args)` records only the inputs and recomputes the segment during backward; required to keep activation memory bounded for 3B sequence lengths.
* **Mixed precision**: parameters stored as `Tensor[bf16, ..]` (or `f16`) with FP32 master copies on the optimizer (`RFC half-precision`), loss and reductions in `f32`, optional static loss scaling for `f16`.
* **Native lowering**: lower tape recording, `backward` and `step` in `compiler/ir/src/lower.rs` so a training loop compiles with `telvax build` (`#455` decision: grow the native subset rather than add a bytecode VM). Interpreter remains the correctness reference.
* **Errors**: missing gradient for a parameter, `backward` called twice without `retain_graph`, and dtype/shape mismatches produce named diagnostics pointing at the op.
* **Tests**: gradient check against PyTorch for every op including broadcast cases; `AdamW` and cosine schedule parity on a fixed seed; `accumulate(4)` equals one larger batch within tolerance; `checkpoint` produces identical gradients to the uncheckpointed path; native loop matches interpreter; `bf16` mixed precision matches FP32 reference within tolerance.

## Alternatives

* Keep `std.nn` frozen as a small-network API and add a second `learn.autograd` `.tvx` package: duplicates the tape and leaves the native backend behind.
* Orchestrate training from Python/PyTorch: explicitly out of scope -- the training logic must be native Telvax.
* Forward-only `std.onnx` with gradients computed by ONNX Runtime: ORT's training path is not exposed and does not give Telvax-native optimizers.

## Open questions

* Final module naming: `std.autograd` + `std.optim` vs expanding `std.nn`, and how to avoid colliding with the existing `learn` tvpm package if `learn.*` names are wanted.
* Backwards compatibility of the current `std.nn` API (`Tape.bind`, `std.nn.param`, `SGD::new`, `Adam::new`).
* Deterministic reduction order for GPU gradient accumulation.
* Tape memory budget and diagnostic when a graph exceeds it.
