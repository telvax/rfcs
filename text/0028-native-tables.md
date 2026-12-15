# RFC: native backend for tables and column operations

* Status: implemented
* Pull request: #28
* Issues: telvax/telvax#486
* Implementation: telvax/telvax#523

## Summary

Compile the hot table operations (`filter`, `select`, `group_by` and typed column reductions) to Arrow-backed native
code instead of running them in the interpreter. `telvax build` keeps the same programs and the same results; the
interpreter stays the reference for `telvax run` and for differential tests. The goal is to make a Telvax data
pipeline at least as fast as pandas on the same table, then faster.

## Motivation

Tables are the part of a data program that touches every row. Today `cargo build` only lowers the numeric subset:
tables, SQL and most of `std` stay in the tree-walking evaluator. That is why a program that looks like pandas is still
much slower than pandas.

Measured on the development server (Ubuntu 24.04, 2-core arm64, release CLI with LTO, pandas 3.1.2):

| Workload, 1,000,000 rows | Python stdlib | pandas | Telvax |
|---|---:|---:|---:|
| Read CSV + column mean | 1554 ms | 78 ms | 208 ms |
| `read_csv(...).describe().to_json(...)` | 3429 ms | 715 ms | 2041 ms |

Telvax is faster than a plain Python loop, but **2.7x to 2.9x slower than pandas** for the same work. The syntax is
already short:

```telvax
fn main():
    let df = read_csv("data.csv")
    df.describe().to_json("profile.json")
```

What we cannot write today is the same program with pandas-like speed. This RFC proposes the smallest native slice
that makes it possible without changing the language.

## Design

### 1. Native value and static schema

Add an Arrow-backed value to `compiler/ir` for `Table[Row]`:

* the value holds an `arrow::record_batch::RecordBatch` plus its `Schema`, with the row struct as the compile-time
  type;
* columns keep the same representation as the interpreter (`t.col` is a typed column; `T?` columns hold nulls);
* a native function lowers only when every table operation it uses has a lowering; otherwise `telvax build` emits a
  diagnostic naming the **first unsupported construct and its source span**, and keeps the function on the
  interpreter path. No silently slower program, no miscompile.

Programs, types and results do not change. `telvax run` keeps using the interpreter; `telvax build` uses the native
path when available.

### 2. First operations to lower

Phase 1, chosen to cover the benchmark above and the common cleaning steps:

* `std.table.read_csv` with a declared row type (and the inferred `Frame` read used by the pandas-like mode);
* `filter` (row predicate over typed columns), `select`, `head`, `tail`, `sort_by`;
* `group_by` with `sum`, `mean`, `min`, `max`, `count` over a typed column;
* the reductions behind `describe()`: `len`, null count, distinct values;
* `with_column`, `dropna`, `concat` if they fall out of the same Arrow kernels.

Each lowering reuses the Arrow/DataFusion kernels already linked into the runtime, so no new runtime dependency is
needed. Null handling, `Date`/`Timestamp` parsing and IANA-zone behaviour must be **identical** to the interpreter:
the test for each lowering runs both paths on the same file and compares the output value and the error message.

### 3. Native `Frame` and the dynamic mode

The dynamic `Frame` of the pandas-like mode is backed by the same Arrow batch. In native code its column names are
known at run time, so `describe()` and `to_json()` lower to a scan plus a hash set of distinct values, not a per-row
interpreted call. The typed `Table[Row]` mode keeps compile-time schema checks; both share the native table value.

### 4. Ownership and capabilities

A native table owns its buffers and frees them when the value is dropped, with the same borrow/sharing rules `Vec`
and `Map` already use. This must be tested against both the JIT and the AOT path: an earlier attempt to add a
native allocation ledger broke AOT linking because the object files referenced JIT-only symbols (see the history of
telvax/telvax#455). The lowering must introduce no new symbol that `telvax build` cannot resolve.

File reads and writes keep the same capabilities as the interpreter (`fs.read` / `fs.write`); a native program may not
read or write a path the interpreted program would refuse.

### 5. Reporting and benchmarks

* `telvax build --emit=...` (and `telvax doctor`) reports which functions lowered and which stayed interpreted, with
  the construct that prevented lowering.
* `benchmarks/` gains a differential table for the phase-1 operations: interpreter vs native vs pandas vs Python stdlib,
  reported as a median of 5 runs after a discarded warm-up, on the same machine and with the same input, following the
  rule of telvax/telvax#408 (a tie within 5% is not a win).
* Phase 1 is done when the native path is at least as fast as pandas on `describe()` and on a filter/group_by benchmark.
  Beating pandas is the goal of later phases, not a precondition for merging phase 1.

### 6. Later phases (tracked separately)

Typed joins, `pivot`/`melt`, `rolling`/`resample` and SQL lowering can be added one group at a time, each with its own
differential tests. Lazy and streaming tables are telvax/telvax#483 and are out of scope here.

## Alternatives

* **Micro-optimise the interpreter instead**, as telvax/telvax#491 did for `Set` loops. It gave a real 4–5x win over
  CPython there, but a per-statement evaluator cannot match pandas on a column scan without becoming a second,
  ad-hoc interpreter. Rejected as the main path; the fused-loop idea can still help operations that do not lower.
* **Use DuckDB or Polars as a runtime dependency and delegate whole queries.** It would close the performance gap
  quickly, but adds a large native dependency, a second type system and a second set of null/date semantics. It can be
  an implementation choice for SQL lowering later, not the public design.
* **Lower everything at once.** One diff would touch every table method, SQL, joins and time-series operations. The
  first unsupported construct would be hard to diagnose and the differential tests would be impossible to review.
  The phased approach keeps each lowering provably equivalent.
* **Change the syntax to look more like pandas.** Not needed: the current method calls and `|>` are already close, and
  the measured gap is in execution, not in the source text.

## Open questions

* Should `std.table.sql(...)` lower through DataFusion's logical plan in phase 1, or stay interpreted until phase 2?
* Which reduction is the best second step after `describe()`: `group_by` with `mean`, or `filter` on a typed predicate?
* How should an unsupported nested expression inside a lowered `filter` be reported — reject the whole function, or
  fall back to the interpreter for that expression only? This RFC chooses a whole-function diagnostic for phase 1.
* Whether a native table may be sent with `std.dist` (Arrow Flight already has a separate path); left for a later RFC.
