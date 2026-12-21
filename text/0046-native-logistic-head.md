# RFC: native logistic head fitting in `std.ml`

* Status: draft
* Pull request: #46
* Issues: telvax/telvax#582
* Implementation: (link, when there is one)

## Summary

Add `std.ml.fit_logistic`, a native kernel that runs the whole L-BFGS fit of a multinomial logistic head from a
sparse matrix and integer class numbers. It uses the same objective, direction and step arithmetic that
`learn.linear.fit_logistic` runs today through the interpreter, so delegating to it does not change the model value or
the numbers. The goal is to make fitting a head over a few thousand rows competitive with scikit-learn.

## Motivation

The head of the fruit-classification benchmark is a `learn.linear.LogisticRegression`: the images are featurised once,
then a small hyperparameter grid (3 values of C x 3 iteration counts = 9 fits) trains a softmax head on the pooled
features. The Python side calls compiled scikit-learn for those fits; the Telvax side runs `learn.optimize.minimize`
in the tree-walking evaluator, calling a native kernel only for the objective and the L-BFGS direction.

On the large split (5000 train / 200 validation / 100 test rows, features batched through ONNX at 64 images), the
end-to-end numbers in telvax/telvax#582 are:

| | Telvax | Python (sklearn) |
|---|---:|---:|
| wall clock | 5.717 s | 7.386 s |

That is only 1.3x, and the head fit is the dominant cost: every gradient step pays for the interpreted `dot`, `axpy`,
`largest` and backtracking loop even though the expensive inner loops are already native. The program one would like
to write is unchanged:

```telvax
from learn.linear import fit_logistic, predict_logistic, sparse_rows

let model = fit_logistic(sparse_rows(features), labels, 1.0, 200)
let predicted = predict_logistic(model, sparse_rows(test_features))
```

What is missing is an implementation of `fit_logistic` whose loop is native. This RFC proposes that implementation as
a `std.ml` primitive. Training the CNN itself is a different problem (telvax/telvax#490) and out of scope.

## Design

### 1. Signature and value

```telvax
std.ml.fit_logistic(x: Sparse, y: List[Int], classes: Int, c: Float, iterations: Int) -> List[Float]
```

* `x` is the same CSR `Sparse` matrix that `std.ml.logistic_objective` takes; `y` holds class numbers from 0 to
  `classes - 1`, as that kernel already requires. Mapping `Text` labels to those numbers stays in `learn.linear`, so
  the kernel does not need a label type or a generator.
* The result is `theta`: `features * classes` weights feature by feature, then `classes` intercepts, the same layout
  as `std.ml.logistic_objective` and the `minimize` result in `learn.optimize`. `learn.linear.fit_logistic` keeps
  splitting it into `weights` and `intercept` and keeps building the same `LogisticRegression` value.
* `c` must be positive and `iterations` at least 0; other arguments are validated exactly as
  `logistic_objective` validates them. An error names the kernel and the offending argument, e.g.
  `std.ml.fit_logistic: c is 0; it must be above 0`.

### 2. The arithmetic is the interpreted path, moved into Rust

The kernel is a literal translation of `learn.optimize.minimize` (RFC-0036-style native inner loop, but for the
optimiser rather than a model field) with the fixed arguments that `learn.linear.fit_logistic` passes today:

* start at all zeros, `tol = 1.0e-6`, at most `iterations` steps, ten L-BFGS corrections;
* stop when the largest gradient part is under `tol * max(1, largest(g0))`, when no backtracked step lowers the
  value, when the relative value change is at most `2.2e-9`, or at the iteration limit;
* a step is `axpy(theta, step, direction)` with a halving backtrack of at most 40 tries and the `1.0e-4 * step *
  slope` Armijo test; a correction `(s, y)` is kept when `dot(s, y) > 1.0e-12`, oldest first;
* the value and gradient come from `std.ml.logistic_objective`, the direction from `std.ml.lbfgs_direction`, and
  `dot`, `axpy` and `largest` are summed in the same order as the Telvax functions in `learn.optimize`.

This is a deliberate choice: the kernel is not "a better solver", it is the same solver without interpreting its
loop. The tests require the result to be **bit-for-bit** the result of the current Telvax path on the same data, and
to agree with scikit-learn to the tolerance the `learn` suite already uses. Any future change of the solver is a
separate RFC with its own differential test.

### 3. Adoption

`learn.linear.fit_logistic` changes from

```telvax
let theta = minimize((t: List[Float]) => objective(x, target, k, t, c), start, iterations, 1.0e-6)
```

to

```telvax
let theta = std.ml.fit_logistic(x, target, k, c, iterations)
```

`probabilities`, `predict_logistic`, `sparse_rows` and the `LogisticRegression` type do not change; this RFC does not
add a native prediction kernel. The adoption is a follow-up pull request in `telvax/learn`: the primitive is added to
the runtime first, and `learn` declares the minimum Telvax version that provides it, as it already does for the
current `std.ml` kernels. Programs that do not call the new function keep the old behaviour.

### 4. Verification

* Deterministic-seed tests generate the rows with `std.random.Generator(seed)` and compare the native fit, the
  current interpreted `learn.optimize.minimize` path and scikit-learn on the same data; equal seed, equal numbers.
* Checker tests check the new signature and its errors; runtime tests check validation and the known gradients of
  `logistic_objective` are unchanged.
* The reference page is regenerated with `UPDATE_REFERENCE=1 cargo test -p telvax_hir --test reference`.
* `benchmarks/fruit-classification` gains a head-only benchmark on the 5000/200/100 split: one discarded warm-up,
  then the median of 5 runs of the native fit and the interpreted fit on the same rows, plus the scikit-learn time.
  Phase 1 is done when the native fit is at least as fast as sklearn on that split and the differential tests pass;
  beating sklearn is a goal for later phases, not a precondition.

## Alternatives

* **Micro-optimise the interpreter.** The direction and objective are already native; what remains is the optimiser
  loop. Making the evaluator faster there would help every program a little but would not make nine fits on 5000 rows
  competitive with a compiled solver.
* **Parallelise only the objective.** It helps the row loop but leaves every gradient step interpreted, which is the
  cost the issue measures. It can be layered onto the kernel later without changing its signature.
* **Lower the whole `learn` package to native code.** The models are Telvax values and programs; a compiler path for
  arbitrary user functions is a much larger change than one std primitive and is not needed for the head.
* **Call scikit-learn or add a native optimiser dependency.** Telvax does not depend on Python, and a second solver
  (e.g. L-BFGS from a linear-algebra crate) would change the stopping point and the numbers. Rejected because the
  requirement is to keep the current results.
* **Train the backbone.** That is telvax/telvax#490 and needs an autodiff design; the frozen backbone is not the
  bottleneck here.

## Open questions

* Should `predict_logistic`/`probabilities` also become a native kernel? It is a separate hot loop (every class of
  every row), but it is not part of fitting; leave it for a follow-up unless the new benchmark shows it dominates.
* Should the kernel take `Text` labels and do the mapping itself? Keeping `List[Int]` matches `logistic_objective`
  and leaves label policy in `learn`.
* Should the L-BFGS correction history length (10) become a parameter? It is fixed today; exposing it would change
  the API without a caller that needs it.
