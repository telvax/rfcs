# RFC: Arrow-native columnar feature pipeline and deterministic reductions

* Status: implemented
* Pull request: #47
* Issues: telvax/telvax#631, telvax/telvax#632, telvax/telvax#633, telvax/telvax#635, telvax/telvax#636, telvax/telvax#637, telvax/telvax#638
* Implementation: telvax/telvax#640 (`std.bytes.from_floats` / #637), #641 (native sort / #633), #643 (amortized list append / #632), #645 (Arrow-native feature pipeline lowering / #631), #646 (measured status / #636). Companion deterministic f64 accumulation (#635, #639) and native streaming SGD (#634, #642) follow RFC 0050.

## Summary

Add typed, lazy columnar transforms over `Table[Row]` that keep data in Arrow record batches end to end,
with zero-copy column access for native kernels, order-preserving deduplication, a native sort that accepts
`Float` keys, and deterministic pairwise summation for `AVG`/`STDDEV_POP`/`sum`/`mean`. The aim is to remove
`List[Row]` materialization and interpreter per-row work from feature engineering and train/test
standardization, so the fraud detection pipeline reaches Python's time and memory on the same data and
reproduces its feature SHA-256 checksum exactly.

## Motivation

On the fraud detection benchmark (`telvax/telvax-benchmarks`, pinned to Telvax v1.1.0-rc.2, commit `f97e7a3`),
small (100k rows, 2 vCPU / 11 GB server, 2 warm-up + 7 measured, median), Telvax takes **40.908 s / 336 MB**
against Python's **0.170 s / 254 MB**:

| Stage | Telvax | Python / reference |
|---|---:|---:|
| Ingestion | 0.288 s | Polars `scan_parquet` |
| Features (DataFusion SQL: `ROW_NUMBER` dedup + 3 joins + `ORDER BY row_idx`) | 9.022 s | 0.030 s (Polars) |
| Split + standardize | 15.039 s | single-pass columnar |
| Training | 14.071 s | separate RFC |
| Inference | 0.355 s | — |
| Evaluation | 1.073 s | — |

The 9 features and train-only standardization already match Python to ~3.4e-12 on the first 4096 standardized
rows, so the arithmetic is right; the cost is representation. The SQL pipeline converts Arrow batches into
row-oriented values for deduplication, joins and sorting, and the split/standardize step pulls columns out into
`List[Row]` and `List[Float]` (its `xtr = xtr + [x]` loop was O(n²) at 579 s, and replacing it with
`std.iter.map` only brought it to 15.039 s). Peak RSS of 336 MB is above Python's 254 MB despite the smaller
language runtime, against a benchmark goal of ≤ 178 MB (-30%).

Column aggregation order also matters for checksum parity: Python/Rust/Julia/Mojo all obtain **exact SHA-256
parity** on the 9-feature matrix using Polars-compatible pairwise summation, while Telvax currently has no
specified summation order for `AVG`/`STDDEV_POP`/`sum`/`mean`.

The program one would like to write keeps the data in typed Arrow columns from `lazy_parquet` to the native
training kernel:

```telvax
type Clean:
    row_idx: Int
    amount: Float
    transaction_timestamp: Int
    country_code: Text?
    payment_method: Text
    device_id: Int?
    customer_id: Int
    merchant_id: Int

let t: Table[Clean] = std.table.lazy_parquet("transactions-small.parquet", 65536)
let f = t.where(col("amount").is_not_null() & (col("amount") > 0.0)
                & col("country_code").is_not_null())
         .dedup_by("transaction_id")       # first occurrence in physical row order
         .sort_by_key(col("row_idx"))
         .with_column("log_amount", (col("amount") + 1.0).ln())
         .with_column("amount_z", (col("amount") - avg(col("amount"))) / stddev_pop(col("amount")))
         ...                              # 9 features, all f64
let x: Column[Float] = f.column("amount_z") # zero-copy view of the Arrow buffer
```

## Design

### 1. Columnar transform plan (RFC 0042 extension)

`Table[Row]` keeps its static type and its eager/lazy dual representation (RFC 0042). Add a typed column
expression DSL whose nodes carry column names and static types, and lower each transform to Arrow compute
kernels over `RecordBatch` streams:

* `t.where(expr)` — batch-wise boolean mask; no row structs allocated.
* `t.with_column(name, expr)` / `t.select({...})` — evaluate unary and binary arithmetic, comparisons,
  casts, `ln`, null checks and `is_in` on Arrow arrays; append or replace one column buffer.
* `t.join_aggregate(on, expr)` — hash aggregation of cleaned rows keyed by `customer_id`/`merchant_id`,
  producing `count` and pairwise `mean(amount)`, and a hash broadcast join back onto the driver batches.
  The plan preserves `row_idx` so the final `sort_by_key(col("row_idx"))` restores physical row order.
* `t.dedup_by(key)` — hash-set deduplication that visits rows in batch order and emits the **first**
  occurrence of each key in physical row order; equivalent to `ROW_NUMBER() OVER (PARTITION BY key ORDER BY
  row_idx) = 1` without building a row-number window table.

Each call returns a new lazy table that appends one typed transform to the plan; the receiver is unchanged.
The benchmark's DataFusion SQL statement can be expressed either with these transforms or lowered from the
same typed expression subset when `t.sql(...)` is used on a `Table[Row]` with a declared schema. Expressions
referencing unknown columns, nullable columns in non-nullable arithmetic, or unsupported functions are
compile/checker diagnostics naming the column, its declared type and the source span.

### 2. Deterministic pairwise summation contract

`AVG`, `STDDEV_POP`, `sum`, `mean` and the column expression reductions `avg`/`stddev_pop` use one documented
algorithm: partition the f64 input into contiguous blocks of 128 values, sum each block with sequential f64
addition in index order, then pairwise-sum the block totals (recursively halving, left-to-right, odd tail
last). Nulls are skipped; the order of surviving values is the physical batch order. `STDDEV_POP` computes
`sqrt(mean((x - mean(x))^2))` with the same summation for both passes.

This matches Polars' pairwise summation so that `customer_amount_mean`, `amount_z` and train-only feature
statistics are bit-identical to the Python reference and produce the same feature SHA-256. Checker/runtime
tests pin the algorithm against fixed vectors with cancellation-heavy ordering and against the Python reference
checksum. `std.table.sum`/`std.table.mean` (RFC 0044) adopt the same order; RFC 0050 (#50) defines the
matching contract for tensor kernels.

### 3. Order-preserving dedup and sort semantics

* `dedup_by(key)` is stable by definition: rows are emitted in increasing `row_idx` (physical input) order,
  and the first row for a key wins. Null keys are treated as equal to each other, distinct from any non-null
  key, matching Polars `unique(keep="first")`.
* `sort_by_key(expr, ascending)` accepts `Int`, `Float`, `Text`, `Date` and `Timestamp` keys (including
  nullable keys, with nulls last by default) and uses a native Rust comparator over Arrow arrays, never an
  interpreted comparator. `Float` keys compare by total order on finite values with `-0.0 == 0.0`; NaN is
  rejected with a diagnostic naming the column, or sorts last if explicitly requested. The tie-breaker is
  the input row index, so sorting is stable. This also makes `std.iter.sort_by_key` accept `Float` keys
  through the same native comparator path for the evaluation step's 19,827 probabilities.

### 4. Zero-copy column access

Add `t.column(name: Text) -> Column[Float]` (and the other primitive element types) plus
`std.table.to_tensor(column: Column[Float]) -> Tensor[f64, N]` where `N` is statically known or checked at
the boundary. `Column[T]` is an immutable view over the Arrow buffer(s) with an optional validity bitmap;
accessing a column of a contiguous single batch performs no copy and no per-element `Value` boxing. A lazy
table is materialized only at the point where a contiguous buffer is required; multi-batch columns expose
batch views to native kernels (RFC 0050, #50) so split, standardization, training and inference read Arrow
buffers directly instead of `List[List[Float]]`.

### 5. Verification and targets

* `scripts/run-all.sh small` and `scripts/check-parity.py` in `telvax/telvax-benchmarks`:
  features stage ≤ 0.030 s, split+standardize ≤ 0.050 s, total ≤ 0.170 s, peak RSS ≤ 178 MB,
  and **exact** SHA-256 parity of the 9-feature matrix with Python on small (and medium).
* Differential tests over generated Arrow batches compare `dedup_by`, `join_aggregate`, `sort_by_key`
  (Float and Int keys, nulls, duplicate keys) and both reductions against the Python/Polars reference.
* Evaluation's `sort_by_key` over 19,827 `Float`-derived keys drops from 432 s (interpreted comparator) /
  1.1 s (integer workaround) to native-comparator speed, with no integer scaling workaround in the pipeline.

## Alternatives

* **Optimize the DataFusion SQL plan only.** Rewriting `ROW_NUMBER` + joins with an `ORDER BY` into
  hash dedup and hash aggregation would cut the features stage, but data would still cross into `List[Row]`
  for split/standardize and peak RSS would stay above the 178 MB target.
* **Materialize a `List[Row]` with a preallocated builder.** This removes the O(n²) append but keeps one
  heap object per row and per feature vector; it does not reach Python's time or Rust's 42 MB footprint.
* **Use unspecified/sequential summation for speed.** It is marginally cheaper but breaks exact feature
  checksum parity with the other four languages, which is a hard benchmark requirement.
* **Add a native `sort_by` comparator cache without typed column expressions.** This fixes evaluation but
  leaves the 9.022 s features stage and the 15.039 s split/standardize stage untouched.

## Open questions

* Should `t.sql(...)` lower the typed expression subset automatically, with a diagnostic naming the
  construct that blocks lowering (as in RFC 0028 / #615), or should the pipeline call the transform API
  directly and leave DataFusion for ad-hoc SQL?
* Is `Column[T]` a new static type in the checker, or an opaque handle accepted only by native functions
  (`std.table.to_tensor`, `std.ml.*`)? An opaque handle avoids changing public type syntax while still
  preventing `List[Row]` materialization.
* Should the 128-element pairwise block size be part of the documented contract (needed for bit-for-bit
  parity) or is block size implementation-defined subject to differential checksum tests? This RFC
  chooses 128 to make the order reproducible across backends.