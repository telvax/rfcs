# RFC: native streaming SGD kernel and numerical accumulation contract

* Status: implemented
* Pull request: #50
* Issues: telvax/telvax#634, telvax/telvax#635, telvax/telvax#636, telvax/telvax#638
* Implementation: telvax/telvax#639 (deterministic pairwise accumulation contract, #635), telvax/telvax#642 (native streaming logistic SGD kernel, #634)

## Summary

Add `std.ml.fit_logistic_sgd`, a native streaming kernel that fits L2-regularized logistic regression by
mini-batch SGD over typed f64 Arrow batches or tensors without fixed-size padding, and specify the
floating-point accumulation order for `std.tensor.matmul` and vector dot products. The kernel keeps memory
bounded by one mini-batch, and the accumulation contract makes the 20-epoch optimization trajectory agree
with the BLAS/NumPy reference within the benchmark's AUC/F1/log-loss tolerances.

## Motivation

The training stage of the fraud detection benchmark (`telvax/telvax-benchmarks`, pinned to Telvax
v1.1.0-rc.2, commit `f97e7a3`, small = 100k rows, 2 vCPU / 11 GB server, median of 7) is characterized in
`docs/parity.md`:

* Cleaned rows and 9 features are split 80/20 temporally (79k train / 19,827 test with ~17k train rows
  after cleaning) and standardized using train-only mean and population std.
* The reference trains with mini-batch SGD: 20 epochs, deterministic sequential batches (no shuffle),
  `learning_rate = 0.01`, `batch_size = 4096`, `l2 = 0.0001`, `w = 0`, `b = 0`, stable sigmoid.
* Telvax runs 20 epochs over zero-padded `Tensor[f64, 4096, 9]` chunks using native
  `std.tensor.matmul` / `sigmoid` / `transpose`, with `0.5` targets for padded rows: **14.071 s** for
  training and **336 MB** peak RSS for the whole pipeline (Python: 0.170 s total / 254 MB; Rust: 0.139 s
  / 42 MB).

The padding forces a fixed 4096-row tensor allocation and an extra mask/target path on the last batch of
every epoch. More importantly, the accumulation order of native `std.tensor.matmul` is unspecified and
differs from BLAS:

| Quantity | Python (reference) | Telvax v1.1.0-rc.2 |
|---|---:|---:|
| Features / train-only standardization | reference | ~3.4e-12 max difference |
| First SGD mini-batch gradient | reference | ~1e-11 max difference |
| AUC | 0.830499 | 0.813009 |
| F1 | 0.008734 | 0.000000 |
| Log loss | 0.261214 | 0.155128 |

A ~1e-11 perturbation at the first batch amplifies over 20 epochs into a different trajectory, outside the
configured `auc_tolerance = 0.001`, `f1_tolerance = 0.001` and `log_loss <= Python + 0.001`. Quality parity
is a benchmark requirement (`docs/spec.md`), and the current interpreter-level SGD loop is too slow to
close the time and memory gap.

The program one would like to write streams batches straight from the columnar feature pipeline:

```telvax
let model = std.ml.fit_logistic_sgd(
    x_train, y_train,        # Arrow batches or Tensor[f64, N, D], no padding
    epochs=20, learning_rate=0.01, batch_size=4096, l2=0.0001
)
let p = std.ml.predict_logistic_sgd(model, x_test)
```

## Design

### 1. `std.ml.fit_logistic_sgd`

Two entry points share one native kernel:

* `std.ml.fit_logistic_sgd(x: Tensor[f64, N, D], y: Tensor[f64, N], epochs: Int, learning_rate: Float,
  batch_size: Int, l2: Float) -> LogisticSGDModel`
* `std.ml.fit_logistic_sgd_batches(batches: BatchStream[f64, D], y_column: Text, epochs: Int,
  learning_rate: Float, batch_size: Int, l2: Float) -> LogisticSGDModel`, where `BatchStream[f64, D]` is
  produced by the Arrow columnar pipeline in RFC 0047 (#47).

`LogisticSGDModel` holds `weights: Tensor[f64, D]` and `bias: Float`. `predict_logistic_sgd(model, x)`
computes the stable sigmoid of `x @ weights + bias` using the same accumulation contract as training.
Arguments are validated up front: `epochs >= 0`, `learning_rate > 0`, `batch_size >= 1`, `l2 >= 0`, `D >= 1`,
and `y` values in `{0.0, 1.0}`; errors name the kernel and the offending argument, e.g.
`std.ml.fit_logistic_sgd: batch_size is 0; it must be at least 1`.

### 2. Exact update semantics

Per epoch, split `N` into contiguous batches of `batch_size` rows with **no shuffle and no padding**; the
last batch has `n = N % batch_size` rows (or `batch_size` when divisible) and divides sums by its actual
`n`. For each batch, with `z_i = sum_j x_ij * w_j + b`:

* stable sigmoid: `z >= 0 ? 1/(1+exp(-z)) : exp(z)/(1+exp(z))`;
* `e_i = sigmoid(z_i) - y_i`;
* `grad_j = (sum_i x_ij * e_i) / n + l2 * w_j`;
* `db = (sum_i e_i) / n`;
* simultaneous update `w_j -= learning_rate * grad_j`, `b -= learning_rate * db`.

This is the same objective, batch order and update rule as `docs/spec.md` section 5 and
`implementations/python/pipeline.py`. No regularization is applied to `b`.

### 3. Numerical accumulation contract

Define one deterministic order for f64 dot products, `std.tensor.matmul` (matrix-vector and
matrix-matrix), and the table reductions `AVG`/`STDDEV_POP`/`sum`/`mean` (RFC 0047, #47):

* **Pairwise summation**: split the reduction dimension into contiguous blocks of 128 values, sum each
  block left-to-right in index order, then pairwise-combine the block totals (halving left-to-right, odd
  tail last). For `matmul`, each output element is the pairwise sum of products over the reduction
  dimension in ascending index order.
* The order is fixed by the contract, not by the CPU, thread count or BLAS library; parallel execution of
  independent output elements must not change any output bit.
* `sigmoid` uses the branch formula above with no fused multiply-add reassociation and no fast-math
  flags.

The first mini-batch gradient must match the Python/NumPy BLAS reference within `1e-9` on small, and the
full 20-epoch trajectory must satisfy `|AUC - AUC_python| <= 0.001`, `|F1 - F1_python| <= 0.001`,
`log_loss <= log_loss_python + 0.001` on both small and medium. Differential tests in the runtime compare
the kernel against the Python reference outputs committed to the benchmark results for fixed seeds, and
check run-to-run bit-identity of `weights`, `bias` and predictions. If pairwise summation does not meet
the trajectory tolerances on medium, the accumulation order is revisited as an explicit BLAS-compatible
sequential mode in this same RFC before implementation, not silently tuned per benchmark.

### 4. Memory budget

The kernel owns at most: one contiguous `batch_size x D` f64 input buffer (4096 x 9 x 8 B = 295 KB),
one `batch_size` f64 error vector (32 KB), one `D` f64 gradient vector, and the `D + 1` model parameters.
No padded tail tensor, no `List[List[Float]]`, no per-row `Value` boxing, and no full-dataset copy of `X`.
For `fit_logistic_sgd_batches`, batches are consumed and dropped as the stream advances, so kernel memory
is O(`batch_size * D`) independent of `N` and of the number of epochs. Combined with the columnar
pipeline, the whole small run targets peak RSS ≤ 178 MB (30% below Python's 254 MB).

### 5. Verification

* `scripts/run-all.sh small` and `scripts/check-parity.py` in `telvax/telvax-benchmarks`: training stage
  competitive with Python's total budget (small total ≤ 0.170 s), inference throughput ≥ 1.5x Python's,
  peak RSS ≤ 178 MB, and quality within the tolerances above.
* Same-checks on `scripts/run-all.sh medium` for trajectory parity and bounded memory scaling.
* Runtime unit tests: unpadded final batch, `batch_size > N`, `epochs = 0`, `l2 = 0`, invalid arguments,
  and bit-identity across repeated runs with fixed data.

## Alternatives

* **Keep padded 4096x9 tensors and tune `std.tensor.matmul`.** Fixing accumulation alone would address
  quality but keeps the fixed padding and its extra target/mask work; memory would still scale with a
  padded batch and the interpreter would still drive epoch/batch loops.
* **Translate the interpreter SGD loop into Rust without specifying accumulation order.** Faster, but
  the quality divergence in `docs/parity.md` would remain undefined and non-reproducible across backends.
* **Match BLAS bit-for-bit by calling an external BLAS.** Telvax does not add a Python or system BLAS
  dependency; the contract is documented and tested against the reference instead.
* **Full autodiff / `std.nn` training (RFC 0041).** Much larger scope; SGD on 9 features needs a fixed
  gradient kernel, not a general autodiff engine.

## Open questions

* Should the pairwise block size (128) be fixed in the language contract or implementation-defined with
  differential checksum tests? Fixing it is required for bit-reproducible reductions across backends.
* Should `std.tensor.matmul` adopt the pairwise contract globally, or only in `std.ml.fit_logistic_sgd`?
  This RFC proposes globally, with the existing `std.tensor` tests updated and differential coverage added.
* Should `predict_logistic_sgd` live in this RFC or in a follow-up? It shares the accumulation contract
  and is included here so checksum parity of predictions is testable end to end.
