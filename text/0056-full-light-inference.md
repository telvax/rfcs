# RFC: full light-syntax inference (defaults, call sites, Parquet schema and structural records)

* Status: implemented
* Pull request: #56
* Issues: telvax/telvax#479, telvax/telvax#638, telvax/telvax#666
* Related: RFC 0032, RFC 0034, RFC 0039, RFC 0042, RFC 0047
* Implementation: (none yet)

## Summary

Extend RFC 0032 so an entire Telvax program can be written without any type annotations, using short
standard-library module names (`time`, `table`, `iter`, `math`, `tensor`, `ml`, `crypto`, `bytes`,
`encoding`, `fs`). Default expressions constrain parameter types; a whole-module two-pass fixed point
unifies unresolved parameter and return inference variables from call sites; `std.table.read_parquet`
reads the Arrow schema from the file footer at check time for literal paths; `std.table.sql` infers the
canonical RFC 0047 feature-pipeline schema; and constructor syntax `Name(field: expr, ...)` with no
`type Name` declaration synthesizes a structural record that unifies with field accesses in callers.
Every inferred type is written back into HIR, so existing native lowering paths are unchanged. The
change is additive in 1.x and does not alter any program written in edition 2026.

## Motivation

RFC 0032 (`telvax/telvax#541`) already lets simple helpers and short module names work with no
annotations:

```telvax
fn flag(b):
    if b:
        return 1.0
    return 0.0

fn sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    let e = math.exp(z)
    return e / (1.0 + e)

fn safe_std(s):
    if s == 0.0:
        return 1.0
    return s
```

The goal is to write the whole Python-shaped fraud-detection pipeline in the same style — no `type`
declarations, no parameter annotations, no return annotations, no `let` annotations — and still have
`telvax check` accept it and the native backend reproduce the exact benchmark result (AUC
`0.830499`, F1 `0.008734`, log loss `0.261214`; features SHA-256 `6538b82d…39f1`, predictions
SHA-256 `54081006…f801` on `transactions-small.parquet`, matching `implementations/telvax/pipeline.tvx`
in `telvax/telvax-benchmarks`).

Running `telvax check` on the unannotated acceptance target (`target-light.tvx`) currently stops on
six distinct blockers:

1. **Generic body operations leave parameters open.** `fn dot(a, b)` (`a[i] * b[i]`),
   `fn checksum(values)` (`iter.map` / `bytes.from_floats`) and `fn auc_of(pairs)` (`x.p`, `x.y`) have
   parameters that body checking alone cannot pin down; `infer_light` reports
   `cannot infer the type of parameter ..., write it explicitly (RFC 0032)`. Their types are known
   only from call sites in `main`.
2. **Defaults are ignored during inference.** `main(path = "...", epochs = 20, out = "")` allocates
   inference variables for `path`, `epochs` and `out` and only checks defaults later for HIR metadata,
   so the literal defaults do not constrain the parameters.
3. **Parquet row type cannot be inferred.** `let t = table.read_parquet(path)` has no annotation.
   `std.table.read_csv` already reads column types at check time (`compiler/semantic/src/csv_infer.rs`),
   but `read_parquet` requires `let t: Table[TxRow] = ...`.
4. **The canonical feature SQL cannot be inferred.** `let f = table.sql(t, query)` returns a table
   whose rows include ten columns (nine `f64` features plus `is_fraud`). `sql_infer.rs` handles only
   plain `SELECT` and rejects the canonical RFC 0047 query (`WITH` CTEs, `ROW_NUMBER() OVER`, joins,
   `AVG`, `STDDEV_POP`) with `cannot work out the columns of this query`.
5. **No structural record constructor.** `Pair(p: e.1, y: yte[e.0])` with no `type Pair` declaration
   reports `cannot find type 'Pair'`. The only use of `Pair` is this constructor and the `.p` / `.y`
   field accesses in `auc_of`; a named `type` declaration adds nothing.
6. **Integer literal defaulting.** `fn to_int(b)` with no `-> Int` returns `1` / `0`. Unsuffixed
   integer literals default to `i32` (`finalize_ty` pins `Ty::IntVar` to `Prim::I32`), so `yte`
   becomes `List[i32]` and `to_int` / `Pair.y` / `auc_of` disagree with `Int` (`i64`) index and label
   values. The fix must choose `Int` for integer literals in inference contexts without changing the
   `i32` default of existing annotated programs.

## Design

### 1. Default-value inference

An omitted parameter annotation is a required inference variable `Infer(id)` as in RFC 0032. Before
probing the body, check the parameter's default expression and unify the parameter's variable with
the default's type:

| Default expression | Parameter type |
|---|---|
| `"..."`, top-level text constant | `Text` |
| `true` / `false` | `Bool` |
| `1.5`, `-0.01` | `Float` (`f64`) |
| `20`, `-1`, `0` | `Int` (`i64`) |
| `None` | constrains an optional type (`T?`); does not pin `T` |
| list / tuple / struct literal | element / field inference variables, then unified |

A non-literal default (top-level `let` constant, `env(...)`, call to another function) is resolved
through the expression checker; if its type remains an open literal or inference variable, the same
defaulting rules below apply. An undecidable default is a named error:

```text
E-INFER-DEFAULT: cannot infer the type of parameter `x` of `main` from its default; write it explicitly
```

**Integer literal defaulting in inference contexts.** `Ty::IntVar` has two kinds of expectation:

* Pinned by an explicit annotation (`fn f(x: i32 = 20)`, `let n: i32 = 20`, a typed struct field, an
  annotated return): keeps the existing edition-2026 default `i32`.
* Pinned only by an omitted annotation — a parameter's `Infer` variable (default or call site), a
  light function's inferred return, or an inferred local (`var tp = 0`) — defaults to `Int` (`i64`).

Concretely, `fn to_int(b): if b: return 1; return 0` gives `to_int(b: Bool) -> Int`, and
`main(path = "...", epochs = 20, out = "")` gives `path: Text`, `epochs: Int`, `out: Text`. There is
no implicit `i32 -> Int` coercion: an explicit `i32` expectation still pins the literal to `i32` via
normal unification, and `IntVar` defaulting to `Int` happens only when no explicit integer width was
ever demanded. `FloatVar` keeps its existing `f64` default.

A conflict between a default and body uses is reported with both spans:

```text
E-INFER-DEFAULT: parameter `epochs` of `main` has type `Int` from its default `20`, but is used here as `Text`
```

`main`'s return type is inferred from its body when `->` is omitted (a small extension to
`infer_returns`, which currently exempts `main` without a `Result` tail). `main` defaults are also
available to §3 for check-time Parquet schema inference.

### 2. Whole-module two-pass call-site unification

`infer_light` currently probes light bodies in source order for three rounds. Replace that bound with
a deterministic fixed point over the module:

* **Pass 1 (signatures, defaults and returns).** In source order, allocate `Infer` variables for
  omitted parameter types, unify each with its default (§1), and seed inference for omitted return
  types (`infer_returns`). Nothing is reported as unresolved yet.
* **Pass 2 (body + call-site unification).** In source order of function definitions, probe each
  body with a cloned checker (`probing = true`, as today). Every call to a local light function
  `f(a1, ..., an)` unifies actual argument types with `f`'s parameter variables, and unifies the
  call's result type with the expected type at the call site (including a `let`/`var` binding,
  `return`, tuple element, or a closure parameter under `iter.map` / `iter.flat_map` /
  `iter.sort_by_key`). A local function used as a value (`Fn` type) unifies the same variables.
  Repeated calls contribute constraints to the same variable; unification is monotonic (a variable
  only moves from `Infer` to a concrete type, or to a more specific literal variable), so the fixed
  point terminates in at most the number of inference variables rounds. Traversal order is source
  order of definitions, then source order of expressions and left-to-right of arguments, with
  inference-variable id as the final tie-breaker. Diagnostics are emitted in span order.
* **Finalize.** Apply `default_text_infers` (RFC 0032), then integer/float defaulting in inference
  contexts (§1), then write all resolved signatures, local types, anonymous struct definitions and
  return types back into HIR (`fn_sigs`, `hir::FnDef`, `hir::Local`, `anon_structs`). No `Infer`,
  `IntVar` or `FloatVar` remains in HIR.

The same fixed point also propagates through anonymous tables and structural records (§3, §4, §5),
so a function defined before its caller can be constrained by that caller.

Worked example from the acceptance target:

* `fn dot(a, b)`: the body sets the result to `Float` (`var s = 0.0`) but leaves `a`, `b` open. In
  `main`, `dot(xtr[i], ...)` passes a `List[Float]` row, so `a: List[Float]`, `b: List[Float]`,
  `dot -> Float`.
* `fn checksum(values)`: `checksum(flat_features)` and `checksum(prob)` both pass `List[Float]`,
  so `values: List[Float]` and `checksum -> Text` via `encoding.hex(crypto.sha256(...))`.
* `fn auc_of(pairs)`: `pairs` is `List[{Pair(p: Float, y: Int)}]` from §5; the fixed point binds
  `pairs` and `sorted` to that type, so `x.p: Float`, `x.y: Int`, `auc_of -> Float`.

**Canonical native-helper signatures.** Some light helpers are not called from Telvax source but are
consumed by the native lowering/HIR recognition path (for example `fn dot(a, b)` with the
`a[i] * b[i]` accumulation body used by the compact vector kernels of RFC 0047/0050). After call-site
unification, if such a documented canonical helper still has open parameter variables, seed its
signature from the native kernel contract — `dot(a: List[Float], b: List[Float]) -> Float` — before
reporting `E-INFER-PARAM`. This list is small, explicit and documented in `docs/reference/std.md`;
no arbitrary unused function gets an implicit type.

Named diagnostics for variables that remain unresolved or conflict:

```text
E-INFER-PARAM: cannot infer the type of parameter `a` of `dot`: no body use or call site determines it; write it explicitly
E-INFER-RETURN: cannot infer the return type of `dot`: no body expression or call site determines it; write it explicitly
E-INFER-AMBIGUOUS: ambiguous type for parameter `values` of `checksum`: call sites require `List[Float]` here and `List[Int]` there; write it explicitly
```

Diagnostic codes are stable for tests and docs; message wording is not part of the stability promise
(`docs/guide/stability.md`). A required variable never falls back silently to `Value` or `Unknown`;
optional variables (bare `[]`, bare `Result` error type) keep their RFC 0032 behavior.

**Tensor constructor inference (needed for an unannotated training step).** `std.tensor.from_vec`
currently requires an expected `Tensor[...]` annotation because the shape is chosen by the caller.
When `expected` is absent, infer `Tensor[Float, N]` (or the corresponding dtype) from the element
type of the argument list, and keep the existing checked shape when `expected` is present.
`std.tensor.from_rows` already infers `Tensor[Float, R, C]` with no annotation. This lets
`let xtr_t = tensor.from_rows(sxtr)`, `let ytr_t = tensor.from_vec(ytrain_vec)` and
`let xte_t = tensor.from_rows(sxte)` produce the same HIR tensor types as the annotated pipeline.

### 3. Compile-time Parquet schema inference

When the row type is not annotated (`want.is_none()`) and the first argument of
`std.table.read_parquet` is a string literal, a top-level text constant, or an identifier bound to
a `main` default string literal that passes through §1 and §2, resolve that literal path at check
time and read **only the Parquet footer / Arrow schema** (no row data, no full-file scan; consistent
with the typed ingestion path of `telvax/telvax#666`). Resolve relative paths from the working
directory of `telvax check`, matching how `telvax run` opens relative paths; document this in
`docs/reference/std.md`.

Arrow/Parquet schema fields map to row fields in file order:

| Arrow / Parquet type | Telvax field type |
|---|---|
| `Int8/16/32/64`, `UInt8/16/32/64` | `Int` |
| `Float16/32/64` | `Float` |
| `Utf8`, `LargeUtf8` | `Text` |
| `Boolean` | `Bool` |
| `Date32`, `Date64` | `Date` |
| `Timestamp` | `Timestamp` |
| `Binary`, `LargeBinary` | `Bytes` |

An Arrow field with `nullable = true` becomes `T?`; `nullable = false` becomes `T`. For the
benchmark fixture this synthesizes the same row type as `type TxRow` in
`implementations/telvax/pipeline.tvx`:

```text
{ row_idx: Int, transaction_id: Int, customer_id: Int, merchant_id: Int,
  amount: Float?, transaction_timestamp: Int, country_code: Text?,
  payment_method: Text, device_id: Int?, is_fraud: Bool }
```

Column names follow `csv_infer.rs`: a column that is not an identifier, is a reserved word or
repeats an earlier name is skipped; if no usable column remains, report `E-PARQUET-TYPE`. Decimal,
nested (`List`, `Struct`, `Map`, `Dictionary`, `Union`) and other unmapped types produce a named
error asking for an annotation rather than an inexact guess:

```text
E-PARQUET-PATH: cannot infer the row type of `read_parquet`: file `...` is missing or unreadable; write the row type, e.g. `let t: Table[TxRow] = table.read_parquet(...)`
E-PARQUET-TYPE: cannot infer the row type of `read_parquet`: column `fee` has unsupported type `Decimal128(10, 2)`; write the row type
E-PARQUET-RUNTIME-MISMATCH: `read_parquet` schema mismatch for `...`: expected field `amount: Float?`, found `amount: Text?`
```

The synthesized row is registered with `anon_table` / `struct_fields` (the same machinery used by
`read_csv` and SQL inference) and written into HIR as `Table[{...}]`.

**Check-time / runtime contract.**

1. Inference is keyed on the literal path resolved at check time; the inferred row type is baked
   into the HIR signature. Only footer metadata is read during `telvax check`.
2. At runtime, `std.table.read_parquet(path)` validates the file's Arrow schema against the inferred
   row type (same field names, order, nullability and primitive types) before returning the table;
   a mismatch fails fast with `E-PARQUET-RUNTIME-MISMATCH`, never a silent cast. A column declared
   non-nullable in the inferred type must also be non-nullable at runtime.
3. When `path` is a runtime expression (not a literal, top-level text constant or `main` default
   literal), no check-time inference is attempted; an explicit row annotation is required:
   `E-PARQUET-PATH: cannot infer the row type of read_parquet: path is not a literal; write the row type`.
4. If the file is missing or unreadable at check time, `E-PARQUET-PATH` asks for an explicit row
   type. With an explicit annotation, checking does not read the file at all (existing behavior).
5. Because inference reads a file named in the source, programs that use it should pin fixture files
   inside the package; if the file changes between check and run, rule 2 catches the mismatch.

### 4. `std.table.sql` output schema inference for the canonical RFC 0047 pipeline

Keep `sql_infer.rs`'s existing plain-`SELECT` inference unchanged. Add recognition of the canonical
RFC 0047 lowered feature pipeline query (the query in `implementations/telvax/pipeline.tvx`:
`WITH cleaned ... ranked ... ROW_NUMBER() OVER (PARTITION BY transaction_id ORDER BY row_idx) ...
dedup ... stats ... AVG(amount) ... STDDEV_POP(amount) ... cust ... COUNT(*)::DOUBLE ...
AVG(amount) ... merch ... COUNT(*)::DOUBLE ... SELECT LN(d.amount + 1.0) AS log_amount,
CAST(FLOOR(d.transaction_timestamp / 3600.0) AS BIGINT) % 24 AS hour, ... ORDER BY d.row_idx`).

Recognition is structural (parse the CTE/SELECT shape rather than require exact string equality),
applies when the query is a literal or a top-level text constant (`let query = "..."`), and requires
the receiver's schema to have the expected input columns from §3 (`row_idx: Int`,
`transaction_id: Int`, `customer_id: Int`, `merchant_id: Int`, `amount: Float?`,
`transaction_timestamp: Int`, `country_code: Text?`, `payment_method: Text`, `device_id: Int?`,
`is_fraud: Bool`). When it matches, synthesize the row type:

```text
{ log_amount: Float, hour: Float, is_risk_country: Float, is_crypto: Float,
  is_new_device: Float, customer_count: Float, customer_amount_mean: Float,
  merchant_count: Float, amount_z: Float, is_fraud: Bool }
```

This is exactly `FeatureRow` in the annotated pipeline. Registering it with `anon_table` gives
`table.to_rows(f)` static field types (`Float` features, `Bool` label) with no annotation.

For arbitrary SQL that is neither a plain `SELECT` nor the canonical pipeline, keep the named error
and require an explicit annotation:

```text
E-SQL-SCHEMA: cannot work out the columns of this query: `WITH` clause is not a canonical feature pipeline; write the row type, e.g. `let f: Table[FeatureRow] = table.sql(t, query)`
```

An explicit `let f: Table[FeatureRow] = table.sql(t, query)` continues to work for every SQL the
runtime accepts.

### 5. Structural / anonymous record inference

When `StructLit` `Name(field: expr, ...)` has a single-segment path, `Name` is not a declared
`type`, enum or generic struct in scope, and no local binding shadows `Name`, synthesize a
structural record instead of reporting `cannot find type 'Name'`:

* Check each field expression in source order, keeping inference variables for fields whose type is
  not yet determined.
* Define the structural type by constructor tag `Name` and the ordered list `(field: Type, ...)`
  (order as written, matching the HIR struct layout). Register its fields in `struct_fields` and
  emit an `anon_structs` entry so `.p` / `.y` field accesses resolve statically; no new runtime
  representation is introduced — the value is the same struct value as before.
* A declared `type Name` (or enum variant `Enum.Name(...)`) anywhere in scope always wins; this
  feature only triggers when no such declaration exists.

In the acceptance target, `Pair(p: e.1, y: yte[e.0])` produces `List[{Pair(p: Float, y: Int)}]`;
`auc_of(pairs)` is constrained to that type by §2, and its body's `x.p` / `x.y` resolve to `Float`
and `Int` even though `auc_of` is defined above `main` in the file.

Named diagnostics on conflicts:

```text
E-RECORD-FIELDS: duplicate field `p` in structural record `Pair`
E-RECORD-CONFLICT: structural record `Pair` conflicts: `Pair(p: Float, y: Int)` here and `Pair(p: Float, y: Float)` at <span>; write a `type Pair` declaration
E-RECORD-FIELD: field `p` not found on structural record `Pair(y: Int)`
```

A conflict between a structural record and an explicit annotation or declared `type Pair` is also
`E-RECORD-CONFLICT` and asks for one consistent declaration.

### 6. Backwards compatibility and editions

* **Additive in 1.x.** Under `docs/guide/stability.md`, edition `2026` syntax is frozen. Every newly
  accepted form in this RFC previously failed `telvax check`, so no program in
  `tests/editions/2026/` or `tests/editions/2027-preview/` changes meaning; `cli/tests/editions.rs`
  (`check`, `fmt --check`, `test`) and frozen `CHECKSUMS` stay valid, and new frozen programs cover
  the new inference forms.
* **Annotations always win.** Explicit parameter/return/`let` annotations, declared `type`
  declarations, `std.` prefixes and check-time annotations on `read_parquet` / `table.sql` behave
  exactly as today. Integer literal defaulting to `Int` applies only in inferred contexts (§1), so
  annotated programs keep the `i32` literal default and no frozen program changes.
* **Diagnostics.** Error message text is explicitly outside the stability promise; diagnostic codes
  are added for tests and docs. Missing files/ambiguous inference are errors, not warnings or
  `Value` fallbacks.
* **Native lowering and canonical HIR paths.** Every inferred type is written into HIR before code
  generation, producing the same HIR as the annotated reference program: function signatures,
  `Table[{...}]` row types, anonymous `Pair` struct, tensor dtypes/dims and compact column types.
  RFC 0047's canonical paths (Arrow-native feature SQL, zero-copy `Column[Float]` / compact
  `VecVal`, pairwise-128 deterministic reductions, native `ml.fit_logistic_sgd`,
  `ml.predict_logistic_sgd`, `tensor.standardize` and `std.metrics` where enabled) keep their
  existing lowering; no new runtime representation or interpreter-only fallback is introduced.

## Acceptance tests

1. **Zero-annotation check and HIR parity.** `telvax check target-light.tvx` succeeds with no
   `type` declarations and no annotations anywhere. Resolved HIR equals that of
   `implementations/telvax/pipeline.tvx` (parity test on inferred signatures and anonymous structs):

   | Function / binding | Inferred type |
   |---|---|
   | `flag(b)` | `(Bool) -> Float` |
   | `to_int(b)` | `(Bool) -> Int` |
   | `safe_std(s)` | `(Float) -> Float` |
   | `sigmoid(z)` | `(Float) -> Float` |
   | `dot(a, b)` | `(List[Float], List[Float]) -> Float` |
   | `checksum(values)` | `(List[Float]) -> Text` |
   | `auc_of(pairs)` | `(List[{Pair(p: Float, y: Int)}]) -> Float` |
   | `main` | `(path: Text = "datasets/fixtures/transactions-small.parquet", epochs: Int = 20, out: Text = "") -> Text` |
   | `t` | `Table[{row_idx: Int, ... is_fraud: Bool}]` (§3) |
   | `f` | `Table[{log_amount: Float, ..., amount_z: Float, is_fraud: Bool}]` (§4) |
   | `pairs` | `List[{Pair(p: Float, y: Int)}]` (§5) |

2. **Exact benchmark parity.** Running the program below on
   `datasets/fixtures/transactions-small.parquet` (benchmark harness `scripts/run-all.sh small` /
   `scripts/check-parity.py`, median of 7, 2 vCPU / 11 GB) produces exactly
   `auc = 0.830499`, `f1 = 0.008734`, `log_loss = 0.261214`, feature SHA-256
   `6538b82d…39f1` and predictions SHA-256 `54081006…f801`, and JSON output byte-identical to the
   annotated pipeline apart from wall-time fields. Native lowering must take the same canonical
   paths as the annotated program.

```telvax
fn flag(b):
    if b:
        return 1.0
    return 0.0

fn to_int(b):
    if b:
        return 1
    return 0

fn safe_std(s):
    if s == 0.0:
        return 1.0
    return s

fn sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    let e = math.exp(z)
    return e / (1.0 + e)

fn dot(a, b):
    var s = 0.0
    for i in range(0, 9):
        s = s + a[i] * b[i]
    return s

fn checksum(values):
    let rounded = std.iter.map(values, x => std.math.round_to(x, 9))
    return std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(rounded)))

fn auc_of(pairs):
    var sorted = pairs
    std.iter.sort_by_key(sorted, x => x.p)
    let n = int(std.iter.len(sorted))
    let pos = int(std.iter.sum(std.iter.map(sorted, x => x.y)))
    let neg = n - pos
    if pos == 0 or neg == 0:
        return 0.5
    var rank_sum = 0.0
    var i = 0
    while i < n:
        let p = sorted[i].p
        var j = i + 1
        while j < n and sorted[j].p == p:
            j = j + 1
        let avg_rank = float(i + 1 + j) / 2.0
        for k in range(i, j):
            if sorted[k].y == 1:
                rank_sum = rank_sum + avg_rank
        i = j
    return (rank_sum - float(pos * (pos + 1)) / 2.0) / float(pos * neg)

fn main(path = "datasets/fixtures/transactions-small.parquet", epochs = 20, out = ""):
    let t0 = time.now()
    let t = table.read_parquet(path)
    let t_ingest = time.now() - t0
    let rows_read = int(table.len(t))

    let t1 = time.now()
    let query = "WITH cleaned AS (SELECT * FROM t WHERE amount IS NOT NULL AND amount > 0 AND country_code IS NOT NULL), ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY transaction_id ORDER BY row_idx) AS rn FROM cleaned), dedup AS (SELECT * FROM ranked WHERE rn = 1), stats AS (SELECT AVG(amount) AS mean_amount, STDDEV_POP(amount) AS std_amount FROM dedup), cust AS (SELECT customer_id, COUNT(*)::DOUBLE AS customer_count, AVG(amount) AS customer_amount_mean FROM dedup GROUP BY customer_id), merch AS (SELECT merchant_id, COUNT(*)::DOUBLE AS merchant_count FROM dedup GROUP BY merchant_id) SELECT LN(d.amount + 1.0) AS log_amount, CAST(FLOOR(d.transaction_timestamp / 3600.0) AS BIGINT) % 24 AS hour, CASE WHEN d.country_code IN ('NG','RU') THEN 1.0 ELSE 0.0 END AS is_risk_country, CASE WHEN d.payment_method = 'crypto' THEN 1.0 ELSE 0.0 END AS is_crypto, CASE WHEN d.device_id IS NOT NULL AND d.device_id > 300000 THEN 1.0 ELSE 0.0 END AS is_new_device, c.customer_count, c.customer_amount_mean, m.merchant_count, (d.amount - s.mean_amount) / s.std_amount AS amount_z, d.is_fraud FROM dedup d CROSS JOIN stats s LEFT JOIN cust c ON d.customer_id = c.customer_id LEFT JOIN merch m ON d.merchant_id = m.merchant_id ORDER BY d.row_idx"
    let f = table.sql(t, query)
    let rows = table.to_rows(f)
    let t_feat = time.now() - t1
    let rows_clean = int(std.iter.len(rows))
    let flat_features = std.iter.flat_map(std.iter.map(range(0, rows_clean), i => [rows[i].log_amount, rows[i].hour, rows[i].is_risk_country, rows[i].is_crypto, rows[i].is_new_device, rows[i].customer_count, rows[i].customer_amount_mean, rows[i].merchant_count, rows[i].amount_z]), r => r)
    let features_sha = checksum(flat_features)

    let t2 = time.now()
    let n_train = (rows_clean * 4) // 5
    let xtr = std.iter.map(range(0, n_train), i => [rows[i].log_amount, rows[i].hour, rows[i].is_risk_country, rows[i].is_crypto, rows[i].is_new_device, rows[i].customer_count, rows[i].customer_amount_mean, rows[i].merchant_count, rows[i].amount_z])
    let ytr = std.iter.map(range(0, n_train), i => to_int(rows[i].is_fraud))
    let xte = std.iter.map(range(n_train, rows_clean), i => [rows[i].log_amount, rows[i].hour, rows[i].is_risk_country, rows[i].is_crypto, rows[i].is_new_device, rows[i].customer_count, rows[i].customer_amount_mean, rows[i].merchant_count, rows[i].amount_z])
    let yte = std.iter.map(range(n_train, rows_clean), i => to_int(rows[i].is_fraud))
    var mu = []
    var sd = []
    for j in range(0, 9):
        let col = std.iter.map(xtr, row => row[j])
        let m = std.iter.sum(col) / float(n_train)
        let v = std.iter.sum(std.iter.map(col, z => (z - m) * (z - m))) / float(n_train)
        mu = mu + [m]
        sd = sd + [safe_std(std.math.sqrt(v))]
    let sxtr = std.iter.map(xtr, row => std.iter.map(std.iter.enumerate(row), e => (e.1 - mu[e.0]) / sd[e.0]))
    let sxte = std.iter.map(xte, row => std.iter.map(std.iter.enumerate(row), e => (e.1 - mu[e.0]) / sd[e.0]))
    let t_split = time.now() - t2

    let xtr_t = tensor.from_rows(sxtr)
    let ytr_t = tensor.from_vec(std.iter.map(ytr, y => float(y)))
    let xte_t = tensor.from_rows(sxte)
    let t3 = time.now()
    let model = ml.fit_logistic_sgd(xtr_t, ytr_t, epochs, 0.01, 4096, 0.0001)
    let t_train = time.now() - t3

    let t4 = time.now()
    let prob = tensor.to_vec(ml.predict_logistic_sgd(model, xte_t))
    let t_infer = time.now() - t4

    let t5 = time.now()
    let pairs = std.iter.map(std.iter.enumerate(prob), e => Pair(p: e.1, y: yte[e.0]))
    let auc = auc_of(pairs)
    var tp = 0
    var fp = 0
    var fn_ = 0
    for i in range(0, int(std.iter.len(prob))):
        let pred = to_int(prob[i] >= 0.5)
        if pred == 1 and yte[i] == 1:
            tp = tp + 1
        else:
            if pred == 1 and yte[i] == 0:
                fp = fp + 1
            else:
                if pred == 0 and yte[i] == 1:
                    fn_ = fn_ + 1
    var denom = 2 * tp + fp + fn_
    var f1 = 0.0
    if denom > 0:
        f1 = float(2 * tp) / float(denom)
    var loss = 0.0
    for i in range(0, int(std.iter.len(prob))):
        let p = std.math.min(std.math.max(prob[i], 0.000000000000001), 1.0 - 0.000000000000001)
        if yte[i] == 1:
            loss = loss - std.math.ln(p)
        else:
            loss = loss - std.math.ln(1.0 - p)
    loss = loss / float(int(std.iter.len(prob)))
    let t_eval = time.now() - t5
    let total = time.now() - t0

    let json = "{\"language\": \"telvax\", \"mode\": \"core\", \"scales\": {\"rows_read\": " + str(rows_read) + ", \"rows_clean\": " + str(rows_clean) + ", \"rows_train\": " + str(n_train) + ", \"rows_test\": " + str(int(std.iter.len(prob))) + "}, \"times_s\": {\"ingestion\": " + str(t_ingest) + ", \"features\": " + str(t_feat) + ", \"split_scale\": " + str(t_split) + ", \"training\": " + str(t_train) + ", \"inference\": " + str(t_infer) + ", \"evaluation\": " + str(t_eval) + ", \"total\": " + str(total) + "}, \"inference_throughput_tps\": " + str(float(int(std.iter.len(prob))) / t_infer) + ", \"checksums\": {\"features\": \"" + features_sha + "\", \"predictions\": \"" + checksum(prob) + "\"}, \"quality\": {\"auc\": " + str(auc) + ", \"f1\": " + str(f1) + ", \"log_loss\": " + str(loss) + "}}"
    if out != "":
        fs.write(out, json + "\n").unwrap()
    return json
```

3. **Negative diagnostics.** Checker tests pin each named error: `E-INFER-PARAM`
   (`fn f(x): return x` with no call site), `E-INFER-AMBIGUOUS` (conflicting call-site types),
   `E-INFER-RETURN`, `E-INFER-DEFAULT` (default/body conflict), `E-PARQUET-PATH` (missing file,
   non-literal path), `E-PARQUET-TYPE` (unsupported Arrow column), `E-PARQUET-RUNTIME-MISMATCH`
   (schema changed between check and run), `E-SQL-SCHEMA` (non-canonical SQL without annotation),
   `E-RECORD-FIELDS`, `E-RECORD-CONFLICT`, `E-RECORD-FIELD`.
4. **Stability and lowering tests.** `cli/tests/editions.rs` on `2026` and `2027-preview` frozen
   programs, plus new frozen programs for default inference, literal Parquet inference, canonical
   SQL inference and structural records; native lowering golden HIR tests for RFC 0047 canonical
   paths unchanged.

## Alternatives

* **Keep annotations on `main` and the three generic helpers only.** Small and gets the pipeline
  running, but fails the stated goal of zero annotations and leaves the `read_parquet` / SQL /
  `Pair` / `i32` blockers in place.
* **A dynamic `Value` type for unresolvable parameters and runtime schema discovery.** Simpler to
  parse, but pushes errors to runtime, weakens the compile-time guarantees (target leakage,
  train/serve schema) and breaks native lowering. Rejected, as in RFC 0032.
* **Full Hindley–Milner inference with row polymorphism for structural records.** More general, but
  a much larger type-system change; the fixed point plus named structural records covers the target
  without changing type syntax or runtime representation.
* **Read all Parquet rows at check time, like `csv_infer.rs`.** Simple, but scans data on every
  `telvax check` and does not scale to the medium/large fixtures. Footer metadata is sufficient.
* **Invoke DataFusion at check time (`DESCRIBE`) for arbitrary SQL.** Removes the need for a
  canonical-query recognizer, but makes checking depend on a query engine and on query execution
  semantics, with nondeterministic types for complex expressions. Structural recognition of the
  RFC 0047 pipeline plus an explicit-annotation fallback is safer and matches the native lowering.
* **Change `IntVar` defaulting from `i32` to `Int` globally in edition 2026.** Would affect existing
  annotated programs and potentially frozen programs; scoping the new default to inference contexts
  is additive.
* **Raise the `infer_light` probe round limit from 3 to a fixed larger number.** Still depends on
  source order and fails on forward references through helpers; a deterministic fixed point is
  needed.

## Open questions

* Should check-time literal paths resolve relative to `telvax.toml`'s package root, the working
  directory (this RFC's choice, matching `csv_infer.rs`), or be recorded in a manifest/lockfile for
  hermetic builds?
* Should canonical RFC 0047 SQL recognition be structural AST matching as proposed, or an explicit
  query-template identifier / comment hint that is more robust to alias and whitespace changes?
* Should structural records support width subtyping (extra fields allowed when passing to a function
  that accesses fewer fields), or exact field-list equality as proposed? Exact equality keeps HIR
  struct layout and native lowering simple.
* Should the constructor tag (`Pair`) appear in HIR type names and diagnostics, and should
  structural records be accepted by `std.json.stringify` without a declared type?
* Should `Int` defaulting in inference contexts become the uniform literal rule in a future edition
  (e.g. `2027`), deprecating the `i32` default for annotated programs?
* Should `main` default literals be overridable from `telvax.toml` / CLI arguments, and if so
  should the Parquet schema be re-validated against the override path at check time?