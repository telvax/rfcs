# RFC: lazy and streaming tables

* Status: draft
* Pull request: #42
* Issues: telvax/telvax#483
* Implementation: (link, when there is one)

## Summary

Let a `Table[Row]` hold a stream of Arrow record batches that are read on demand instead of one
joined batch in memory. `lazy_csv` and `lazy_parquet` open a file without reading it, and `take`,
`filter` and `map` add transformations that are applied batch by batch only when a result is asked
for. The row type and every value semantic stay exactly as they are for an eager table.

## Motivation

`docs/design/status.md` describes a table as one in-memory Arrow batch. There are `split` and
`read_*_batches` today, but both are eager: `read_parquet_batches(path, n)` reads the whole file into
a `List[Table[Row]]` before the program can look at the first row. A pipeline that only needs a
head, a filtered sample or a row count pays to decode every row of a file that does not fit in
memory.

```telvax
type Row:
    id: Int
    region: Text
    price: Float
    when: Date?

fn sample() -> List[Row]:
    let t: Table[Row] = std.table.lazy_parquet("events.parquet", 65536)
    t.filter(fn(r): r.region == "north").take(100).to_rows()
```

Today the program above has to read the entire Parquet file before it can filter, and a file larger
than the memory available cannot be processed at all. The syntax should not change: the same
`filter`, `take`, `to_rows` and `len` calls should work on an eager and a lazy table.

## Design

### 1. One row type, two representations

`Table[Row]` stays the static type. At run time a table is either *eager* (one `RecordBatch`, as
today) or *lazy* (a file descriptor, a batch size and an ordered list of transformations). The
checker does not learn a new type and programs do not change. A lazy value carries the declared row
type, so a `Date?` column or a null stays the same `Value` at every step.

### 2. Opening a stream

* `std.table.lazy_csv(path: Text, batch_rows: Int) -> Table[Row]`
* `std.table.lazy_parquet(path: Text, batch_rows: Int) -> Table[Row]`

The row type is declared by the annotation, exactly as for `read_csv`/`read_parquet`:
`let t: Table[Row] = std.table.lazy_csv(path, 65536)`. Opening validates the path and reads the
header/schema only; no data batch is decoded until a forcing point. `batch_rows` must be at least 1.
These functions need the same `fs.read` capability as the eager readers.

### 3. Lazy transformations

* `t.take(n: Int) -> Table[Row]`: keep the first `n` rows across batches, stopping as soon as `n` is
  reached. Never negative; larger than the file keeps everything.
* `t.filter(keep: (Row) -> Bool) -> Table[Row]`: apply the predicate to one row at a time while a
  batch is in flight; the resulting batch keeps only the rows where it is `Bool(true)`. Any other
  result is the same error the eager `filter` raises.
* `t.map(f: (Row) -> Row) -> Table[Row]`: build a new row from each row and emit it in the declared
  schema.

Each call returns a new lazy table that appends the transformation to a copy of the list. The
receiver is left unchanged, so a stream can be reused. `head`, `tail` and `split` keep their eager
behaviour; they force the stream first.

### 4. Forcing points

A lazy table is read only when a result is needed. The forcing points are:

* `std.table.to_rows(t)`: materialise the rows that survive the transformations as a `List[Row]`;
* `std.table.len(t)` and `t.len()`: count the surviving rows by streaming, without keeping them;
* `std.table.collect(t)`: join the surviving batches into one eager `Table[Row]` (the only point
  that holds the whole result);
* any other table operation (`head`, `sql`, `write_csv`, a chart, a model fit): forces the stream
  through the same path an eager table takes, so the two paths cannot disagree;
* `std.table.lazy_csv(...).len()` forces only the count, not the rows.

After forcing, the result is cached in the value: a second forcing point reuses the materialised
batch instead of reading the file twice.

### 5. Identical semantics

Every batch is conformed to the declared row type with the same `conform` helper the eager reader
uses. Column order, missing columns, empty cells in non-nullable columns, `Date`/`Timestamp`
parsing and IANA-zone behaviour therefore cannot drift. Nulls stay nulls through `filter` and
`map`; a predicate that returns `None` is the same error as in the eager path. Differential tests
run the lazy and the eager reader on the same file and compare the rows, the JSON summary and the
error message.

### 6. Tests and benchmark

* A test writes a CSV larger than a small configured memory budget, proves that a bounded `take`
  plus `to_rows` reads only the first batches, and that a full `collect` over the budget reports a
  clear diagnostic instead of exhausting memory.
* A benchmark in `benchmarks/tables/` compares `lazy_csv(...).filter(...).take(...).to_rows()`
  against the eager `read_csv(...).filter(...).tail(...)` on the same file, reporting the peak
  resident memory as well as the time.

### 7. Documentation

`docs/guide/tour.md` gains a short streaming example and `docs/design/status.md` records that a
table may now be lazy. The std reference entries are regenerated with
`UPDATE_REFERENCE=1 cargo test -p telvax_hir --test reference`.

## Alternatives

* **Return a generator/iterator of tables.** It would work, but it would add a third collection
  type and force users to write loops for operations that are already methods on `Table[Row]`. The
  lazy table keeps one type and one vocabulary.
* **Memory-map the whole file and slice batches.** This is what `read_ipc` already does; it does not
  help with compressed Parquet or with CSV, and it cannot apply a row predicate before decoding.
* **Change `read_csv_batches` to be lazy.** Those functions already return
  `List[Table[Row]]` and are used as such; changing their meaning would be a breaking change. New
  `lazy_*` names make the streaming behaviour explicit and leave existing programs alone.
* **A separate `LazyTable[Row]` type in the checker.** It would make laziness visible in the type,
  but every table operation would then need two signatures. Keeping `Table[Row]` means the same
  code works for both representations.

## Open questions

* Should `len()` stream-count or materialise? This RFC chooses stream-count, so a row count never
  needs memory proportional to the file.
* Should a lazy table be lowerable by the native backend? The first slice keeps it on the
  interpreter path; native streaming is a separate piece of work.
* Should the memory budget be a public std function or only a test hook? The first slice makes it
  internal and uses it to prove the on-demand behaviour; a user-facing budget can follow.
