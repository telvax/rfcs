# RFC: native standardization and evaluation metrics over compact columns

* Status: implemented
* Pull request: #55
* Issues: telvax/telvax#664, telvax/telvax#665
* Related: RFC 0047, RFC 0050

## Summary

Add native, deterministic `std.tensor.standardize` and `std.metrics` (`auc`,
`f1`, `log_loss`, `rank_sum`) over compact `f64` columns and Arrow buffers so
data preparation and model evaluation no longer run interpreted per-element
loops in the Telvax fraud-detection benchmark.

## Motivation

Measured on the 100k-row fraud benchmark (median of 7, commit `569f664`,
2 vCPU / 11 GB): Telvax total 0.523 s vs Python 0.170 s, with exact AUC/F1/
log loss and SHA-256 parity already achieved. Two stages dominate the gap:
`split+standardize` 0.113 s vs Python 0.0056 s (20x) and `evaluation`
0.103 s vs Python 0.0171 s (6x). Both are currently interpreted loops over
lists of lists and `Pair` structs, while training (0.073 s vs 0.076 s) and
inference (0.00062 s vs 0.00074 s) are already native and competitive.

## Design

### 1. `std.tensor.standardize`

```text
std.tensor.standardize(x: Tensor[f64, N, D], mu?: Tensor[f64, D], sd?: Tensor[f64, D]) -> (Tensor[f64, N, D], Tensor[f64, D], Tensor[f64, D])
```

With `mu`/`sd` omitted, compute column means and population standard
deviations over the *first* `N` rows using the pairwise-128 accumulation
contract of RFC 0050; zero-variance columns use `sd = 1.0`. Return standardized
`x` plus `mu`/`sd` so the same statistics can be applied to a test tensor
without recomputation. Named errors on shape mismatch or non-finite statistics.
Native lowering operates directly on the compact `f64` buffer without
`List[Row]` or `List[List[Float]]` materialization.

### 2. `std.metrics`

```text
std.metrics.auc(scores: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N]) -> Float
std.metrics.f1(scores: ..., labels: ..., threshold: Float = 0.5) -> Float
std.metrics.log_loss(probabilities: ..., labels: ...) -> Float
```

`auc` is rank-based with average ranks for ties (matching scikit-learn's
`roc_auc_score`), computed natively over a compact `(score, label)` index and
native sort with `-0.0 == 0.0` and NaN last (RFC 0047). `f1` and `log_loss`
use the same clip `[1e-15, 1 - 1e-15]` and pairwise-128 summation as the
existing benchmark contract. Errors name which input has the wrong length,
dtype or out-of-range label.

### 3. Interpreter integration

The compiled vectorized expression path (RFC 0047 §4 / `runtime/src/vec_kernel.rs`,
`runtime/src/f64_expr.rs`) must recognize `standardize` and `std.metrics.*`
calls on compact `VecVal` and Arrow columns, with a correct interpreter
fallback (never silent miscompilation). `telvax build` diagnoses any construct
that cannot be lowered natively.

## Alternatives

* Keep the pure Telvax implementations of standardization and AUC — rejected:
  they are 20x and 6x slower than Python and dominate the benchmark gap.
* Add an external NumPy/Polars dependency — rejected: it would defeat the
  core-benchmark modality (equivalent algorithms implemented in Telvax).
* Change the benchmark tolerance to hide the gap — rejected: exact parity is
  already achieved and must be preserved.

## Open questions

* Should `standardize` accept `Tensor[f32, ..]` as well, with `f64` statistics
  and `f32` output (RFC 0048 promotion), or keep `f64` only for the first slice?
* Should `std.metrics` live under `std.ml` instead of a new `std.metrics` module?
* Should `auc` return `Result[Float, Text]` for empty classes instead of 0.5?