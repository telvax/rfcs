# RFC: native scalar reductions and the C-ABI scalar bridge

* Status: draft
* Pull request: #44
* Issues: telvax/telvax#486 (follow-up to RFC 0028)
* Implementation: (link, when there is one)

## Summary

Extend the native table backend with typed column reductions that return a scalar
(`std.table.sum`/`std.table.mean`) and with a scalar marshalling layer in the C ABI: a native call
can hand back a `Float`, an `Int` or a nullable scalar, not just a table handle or an `i64`. This is
the first, reviewable step of the mixed interpreter/native execution bridge: the boundary at which
a native function returns an ordinary value that the interpreter can consume.

## Motivation

RFC 0028 shipped native lowering for `filter`, `select`, `group_by` and the `describe()` scan, but the
native ABI still only marshals table handles and `i64` results (`len`). Everything else is a handle.
The remaining item on telvax/telvax#486 is one AOT binary running native functions alongside
interpreted ones, which needs the native side to return ordinary scalars with the right type,
including nulls.

A second, smaller gap is visible to users: the only way to total a typed column today is a
`group_by` followed by a column pick. A direct reduction reads better and is the natural place to
prove that a native function can return a scalar:

```telvax
type Row:
    id: Int
    units: Int?
    price: Float
    when: Date

fn main():
    let t: Table[Row] = read_csv("data.csv")
    print(std.table.mean(t, "price"))
    print(std.table.sum(t, "units"))
```

The mean of a nullable column must be a nullable `Float?`; a column that is all null reduces to
`None`, exactly as the interpreter's `group_by` reduction does. `Date`/`Timestamp` columns are not
numeric and must be rejected with a diagnostic that names the column and its type.

## Design

### 1. `std.table.sum` / `std.table.mean`

* `std.table.sum(t: Table[Row], column: Text) -> Int | Int? | Float | Float?`
* `std.table.mean(t: Table[Row], column: Text) -> Float | Float?`

The result type is derived from the declared column type (the same way `group_by` derives its
output columns): an integer column sums to `Int`, possibly `Int?` when nullable; any numeric column
means to `Float`, possibly `Float?`. Nulls are skipped and an empty/all-null column gives `None` for
a nullable column and `0` for a non-nullable one, matching the interpreter. `sum` on non-numeric or
`Date`/`Timestamp` columns, and an unknown column name, are diagnostics that name the column, its
type and the source span. `mean` is always a float and never overflows; `sum` of integers uses the
same checked addition as `group_by`, with the same overflow message.

### 2. Scalar marshalling in the C ABI

The lowering currently reads an `i64` result with `tv_nt_i64`. Add:

* `tv_nt_f64(handle) -> f64` for floating results;
* `tv_nt_is_null(handle) -> i32` for a nullable scalar result, and reuse `tv_nt_error` for the
  diagnostic carried on a failed call.

A scalar result is produced by the same `tv_nt_call` dispatcher; the handle is a boxed
`Arc<Value>` holding the scalar (not a table), and the lowering knows from the static result type
which accessor to call. The lowering drops the handle at the return, so no allocation is leaked.
The `Arc` and the box stay inside the runtime: generated code only sees an opaque pointer and an
`f64`/`i64`/`i32`, which keeps the AOT and JIT symbol sets identical (the hazard noted in RFC 0028,
section 4).

### 3. Static schema and diagnostics

A reduction is lowered only when the receiver has a declared `Table[Row]` row type and the column is
a literal `Text` naming a primitive numeric field. A dynamic column name, an inferred `Frame`, or a
non-numeric column keeps the function on the interpreter path with a diagnostic pointing at the
first unsupported construct. `telvax build` prints that construct, as RFC 0028 already requires.

### 4. Identical semantics

The native reduction calls the very same interpreter function the `telvax run` path uses; only the
return value crosses the ABI as a scalar. Differential tests in `compiler/ir/tests/native_tables.rs`
run one program on the JIT and the interpreter against the same CSV, including an all-null column,
a `Date` column and an integer overflow, and compare both values and error messages.

### 5. Benchmark

`cargo run --release -p telvax_bench --bin ingest` gains a case that times `sum`/`mean` on the native
path and on the interpreter path over the same generated table, reported alongside the existing
`ingest` numbers.

## Alternatives

* **Lower the reduction to a one-row table and keep the handle ABI.** It avoids a new accessor but
  keeps allocating a table for a scalar, which is exactly the overhead the native path is removing,
  and it does not exercise the scalar boundary the AOT bridge needs.
* **Return a tagged scalar struct by value from the ABI.** A struct return has platform-dependent
  calling conventions and would add a different ABI for JIT and AOT. Opaque handle plus typed
  accessor is the same pattern already used for tables.
* **Delegate to DataFusion.** It would work but adds a second null/date semantic to keep in sync;
  reusing the interpreter function keeps the two paths equal by construction.

## Open questions

* Should `sum` of an empty non-nullable column be `0` or an error? This RFC chooses `0` to match the
  existing `group_by` sum of a group with no non-null values.
* Should the scalar accessors be generated for every primitive, or only `i64`/`f64`/null? Only the
  three above are needed until another native construct returns a scalar; a wider set can follow.
* Does this slice also enable interpreted functions to *call* native ones in one binary? No — full
  mixed execution also needs the C-ABI call bridge in the other direction, which stays a later
  step. This RFC only proves the return direction with a typed scalar.
