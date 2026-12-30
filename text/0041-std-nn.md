# RFC: `std.nn` — tensors, reverse-mode autodiff and training in Telvax

* Status: implemented
* Pull request: #41
* Issues: telvax/telvax#490
* Implementation: telvax/telvax (`std.nn`, `std.autograd`, `std.optim`)

## Summary

Add `std.nn`: differentiable operations over the existing statically shaped `Tensor[f32, ...]`,
a reverse-mode tape, layers, losses and the SGD and Adam optimizers, so a small network can be
defined, trained, saved and served entirely in Telvax.

## Motivation

Today a model has to be trained in Python and exported before `std.onnx` can run it. A language
whose symbol is a tensor should be able to write the training loop in the same file that serves
the model. This is not about training a large model: it is about making the small, common case —
a linear or two-layer network on a tabular or synthetic dataset — a first-class program.

The code we want to write:

```telvax
fn train(seed: Int, xs: Tensor[f32, 8, 2], ys: Tensor[f32, 8, 1]) -> (Tensor[f32, 2, 4], Tensor[f32, 4, 1]):
    var w1: Tensor[f32, 2, 4] = std.nn.init(seed, 1)
    var b1: Tensor[f32, 4] = std.nn.init(seed, 2)
    var w2: Tensor[f32, 4, 1] = std.nn.init(seed, 3)
    var b2: Tensor[f32, 1] = std.nn.init(seed, 4)
    let opt = std.nn.Adam.new(0.05, 0.9, 0.999, 1e-8)
    for epoch in 0..200:
        let tape = std.nn.Tape.new()
        let p1 = tape.var("w1", w1)
        let p2 = tape.var("b1", b1)
        let p3 = tape.var("w2", w2)
        let p4 = tape.var("b2", b2)
        let h = std.nn.relu(tape, std.nn.linear(tape, xs, p1, p2))
        let out = std.nn.linear(tape, h, p3, p4)
        let loss = std.nn.mse(tape, out, ys)
        tape.backward(loss)
        opt.step(tape)
        # the loop carries the updated values into the next iteration
        w1 = p1.value()
        b1 = p2.value()
        w2 = p3.value()
        b2 = p4.value()
    (w1, b1, w2, b2)
```

Because a model is an ordinary tuple/struct of tensors, the existing `std.model.save` writes it
and an `@endpoint` can `std.model.load` it and call the same `forward` function. No new model
file format is introduced.

## Design

### 1. Values and shape checking

`Tensor[f32, ...]` is unchanged: an Arrow-backed immutable buffer with a static shape. `std.nn`
adds four opaque handles, implemented like the existing `std.ml` handles (`std.nn.Tape`,
`std.nn.Var`, `std.nn.Linear`, `std.nn.SGD` / `std.nn.Adam`). A `Var` is a named parameter that
holds a tensor and an optimizer slot; `Tape.var(name, tensor)` records it in the tape.

Shapes are checked by the checker from the static tensor types, using the same rules as
`std.tensor`. In particular:

* `std.nn.linear(tape, x: Tensor[f32, N, I], w: Var, b: Var) -> Tensor[f32, N, O]` checks that
  `w` has shape `[I, O]` and `b` has `[O]`; the `Var` handles carry their static shape as part of
  the type rule, so a mismatch is a check-time error naming the two shapes.
* `std.nn.init(seed, salt) -> Tensor[f32, ...]` uses the contextual expected type, like
  `std.tensor.zeros`, so the shape is written once in the annotation.
* `backward` and `step` return `Unit`; the updated tensors are read back with `Var.value()`.

An error looks like:

```
std.nn.linear: weight is Tensor[f32, 3, 4] but x has 2 columns
std.nn.init: cannot infer the tensor type; annotate it, e.g. `let w: Tensor[f32, 2, 4] = std.nn.init(seed, 1)`
```

### 2. Differentiable operations

Every operation takes the tape explicitly and records its inputs and output. The supported set is
deliberately small and each entry has a written adjoint:

| operation | forward | reverse |
|---|---|---|
| `add`, `sub` | elementwise | pass the gradient through (negate for `sub`) |
| `mul` | elementwise | `g*a` and `g*b` |
| `scale` | multiply by a scalar | `g*s` |
| `matmul` | `X @ W` | `g @ Wᵀ` and `Xᵀ @ g` |
| `relu`, `sigmoid`, `tanh` | elementwise | derivative times `g` |
| `softmax` | over the last axis | `(g - sum(g*y)) * y` |
| `sum`, `mean` | reduce | broadcast, divided by the element count for `mean` |
| `mse`, `bce`, `cross_entropy` | scalar loss | the usual derivative divided by the element count |

`backward` walks the recorded nodes in reverse order, accumulates gradients by parameter name and
stores them on the tape; `opt.step(tape)` applies them once. Gradients are always `f32` tensors.
The tape is dynamic — it is created and dropped inside each loop iteration — because Telvax loops
and conditionals are not a static graph.

### 3. Optimizers

* `SGD.new(learning_rate)` — `param -= lr * grad`.
* `Adam.new(learning_rate, beta1, beta2, epsilon)` — the standard bias-corrected update, with
  moment slots kept in the parameter handle so a new tape does not reset momentum.

Both are deterministic for a given seed and update only parameters that received a gradient.
AdaGrad, RMSProp, weight decay, schedules and gradient clipping are out of scope for the first
implementation.

### 4. Random initialization

`std.nn.init(seed, salt)` fills the expected tensor with a deterministic value derived from
`(seed, salt)` using the same xoshiro256** generator as `std.random.Generator`, scaled by the
fan-in of the tensor. Changing this formula is a breaking change: it changes the numbers a seeded
program prints. It is a stand-in for a distribution family; `normal` and `uniform` with explicit
bounds can be added after the first implementation.

### 5. Saving and serving

Model parameters are plain tensors, so `std.model.save((w1, b1, w2, b2), "model.safetensors")`
already writes a file that Python's `safetensors` reads and that `std.model.load` checks on read.
The serving function reconstructs the same calls used in training with `std.tensor.matmul` and
`std.tensor.relu` (they are the non-differentiable equivalents); the RFC does not add an opaque
model type that `std.model` would need to understand.

### 6. Native backend

The tape and the optimizers are native values and are interpreter-only in the first
implementation, like `std.ml` handles: `telvax build` reports them as unsupported constructs with
a span rather than miscompiling. Forward inference on plain tensors already lowers to MLIR, so a
trained model can be built natively for serving. A native training loop is a follow-up, tracked
as an issue linked from the implementation.

## Alternatives

* **A static computation graph** (build once, run many times). Faster per step but requires a new
  syntax for graph building and cannot express ordinary Telvax `if` and `for`; the dynamic tape
  keeps training an ordinary program.
* **Reuse `std.onnx` with an exporter.** Training would still happen in Python, which is the
  problem being solved. ONNX remains the right format for pretrained models.
* **Tensors as nested lists.** No static shapes, no Arrow sharing, and no native lowering; the
  existing tensor type already solves both.

## Open questions

* Should `Var.value()` return a fresh tensor or a view of the parameter buffer? The first
  implementation returns a fresh tensor, consistent with the immutable tensor API.
* Should the tape record operations on plain tensors that are not variables? Only named
  parameters receive gradients in the first implementation.
* Is a mixed-precision or integer optimizer needed? Out of scope until there is a concrete model
  that needs it.
