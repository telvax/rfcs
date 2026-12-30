# RFC: light syntax completion (no `let`, no `type`, no `std.`)

* Status: implemented
* Pull request: #60
* Implementation: telvax/telvax#747, #748, #749, #750, #751, #752

## Summary

Complete RFC 0032, RFC 0034 and RFC 0056 so a whole Telvax program can be written without `let`, without `type` declarations, without parameter/return annotations and without `std.` prefixes, using inference and short module names everywhere the compiler can resolve them. Explicit `let`, `type`, annotations and full `std.*` paths remain valid and unchanged in edition 2026.

## Motivation

After RFC 0056 and the documentation pass (`telvax/telvax#738`, `#745`), almost every example in `README.md`, the tour and the use cases reads like Python with inferred types:

```telvax
fn main():
    sales = read_csv("examples/dataframe/sales.csv")
    mean = sales.sql("SELECT AVG(price) AS mean_price FROM t")
    for row in mean:
        print(f"mean price: {row.mean_price}")

    by_region = sales.sql("SELECT region, SUM(units * price) AS revenue FROM t GROUP BY region")
    for row in by_region:
        print(f"{row.region}: {row.revenue}")
```

Six gaps in the checker/parser still force explicit syntax in a handful of guides:

1. `?` and `return Err(...)` need `-> Result[..., E]` (`telvax/telvax#747`), including `-> Result[..., Status]` on `@endpoint`.
2. Lazy and batch table readers need `let lazy: Table[...]` / `let parts: List[Table[...]]` (`#748`).
3. Nullable columns (`None` in `table.from_rows`, `T?` from `read_csv`) and `Date`/`Timestamp` columns need `type Row` (`#749`).
4. Tuple destructuring needs `let key, value = ...` (`#750`).
5. An untyped `0` next to `u64` (`len()`) needs `-> u64` (`#751`).
6. Short module names work for calls (`table.sql`) but not in type positions or `<module>.<Type>.<fn>` constructors (`time.Duration`, `random.Generator`) (`#752`).

## Design

The detailed designs and diagnostics live in the six implementation issues above. In brief:

* **Result error inference.** Give each light function an `Infer` variable for its `Result` error type; unify it with `Err(expr)`, with the `E` of any `Result[T, E]` used under `?`, and default to `Status` for `@endpoint` functions whose errors are `Status.*`. Emit `E-INFER-RESULT-ERROR` when unresolved or conflicting.
* **Reader schemas.** Extend the check-time schema read of RFC 0056 §3 to `lazy_parquet`, `lazy_csv`, `lazy_ipc`, `read_csv_batches`, `read_parquet_batches` and `read_ipc_batches` when the path is a literal, a top-level constant or a `main` default string.
* **Nullability and semantic column types.** Unify `None` with `T` to `T?` in structural record fields used by `table.from_rows`; add ISO literal constructors (`date(...)`, `timestamp(...)`) or an optional schema argument to pin `Date`/`Timestamp`/`f64?`; add a stdlib operation to drop `None` from a `List[T?]` so aggregated `read_csv` columns work without a row type.
* **Bare destructuring.** Parse `a, b = expr` as a non-mutable destructuring declaration when both names are new and not shadowing anything, keeping `let`/`var` destructuring and mutable reassignment unchanged.
* **Integer literal defaulting.** When an inference context mixes an unsuffixed integer literal with `u64`, default that literal to `u64`.
* **Short names in types.** Apply the non-shadowing rule of `short_module_field` to type paths and `<module>.<Type>.<fn>` constructor chains.

Every inferred type is written back to HIR, so native lowering, LSP and edition-2026 programs are unaffected.

## Alternatives

* Keep the annotations in the guides and document them as required. Rejected: it makes the light syntax look incomplete and forces readers to learn type syntax before writing a first data pipeline.
* Remove `T?` inference from `read_csv` (infer non-nullable columns). Rejected: CSV files read from multiple sources often have empty cells; nullable is the sound default (see `compiler/semantic/src/csv_infer.rs`).
* Drop `std.*` at the syntax level by removing the `std` prefix from the standard library. Rejected: would break edition-2026 compatibility and every existing import.

## Open questions

* Should bare destructuring of existing mutable `var` names reassign them or require `var a, b = ...`?
* Should `@endpoint` infer `Status` as the error type only for `Status.*` errors, or also allow `Text` error bodies with an automatic 400?
* What should the null-dropping operation on `List[T?]` be named (`compact`, `without_nulls`, `filter_some`)?
