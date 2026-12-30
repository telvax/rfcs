# RFC: operators for Date, Timestamp and Duration

* Status: implemented
* Pull request: #40
* Issues: telvax/telvax#481
* Implementation: [telvax/telvax#614](https://github.com/telvax/telvax/pull/614)

## Summary

`Date`, `Timestamp` and `Duration` get the operators data languages use: `date + 1`,
`timestamp + duration`, `duration_a + duration_b`, and the usual comparisons and equality. The
types keep their current representation — ISO text for dates and timestamps, a seconds-backed
named value for durations — so table columns and JSON do not change. The checker desugars the
operators to std functions, the same way tensor operators already work.

## Motivation

`std.time` can build dates, read their parts and work in IANA zones, but every calculation goes
through a function call:

```telvax
let t = std.time.now()
let d = std.time.duration(5.0)
let later = std.time.add(t, d)
let longer = d.add(std.time.duration(1.0))
if d1.compare(d2) == -1:
    ...
```

Programs that read a table of ISO dates want to write `date + 1`, `t + d`, `d1 < d2` and
`d1 == d2`. Most data languages offer these, and writing `compare(...) == -1` for a comparison is
both slow to read and easy to get backwards.

## Design

### Representation: keep what exists, add overloads

No new primitive is introduced.

* `Date` is `Prim::Date`, an ISO `YYYY-MM-DD` text value (`Value::Str`) and an Arrow `Date32`
  column. `Timestamp` is `Prim::Timestamp`, an ISO `YYYY-MM-DDTHH:MM:SSZ` text value and an Arrow
  `Timestamp(µs, UTC)` column. Both remain text in the language, so the ISO string stored in a
  `Table` column and the JSON string produced by `to_json` are byte-for-byte what they are today.
* `Duration` is the existing named std type `std::time::Duration`, a finite number of seconds held
  as `Value::Native(Native::Duration(f64))`. It stays a named type, not a primitive, because it has
  methods (`seconds`, `minutes`, `hours`, `days`) that keep working unchanged.

Operators are overloads resolved by the checker in `check.rs::binary` and lowered to std calls,
exactly as `a + b` on tensors is lowered to `std.tensor.add`. The interpreter needs no new opcode:
`ExprKind::Binary` over two text values already compares ISO text, and the new std functions use
the same chrono code as `std.time.add_days`. The native backend sees an ordinary `Extern` call;
where the backend cannot lower a std time function it emits its existing "unsupported" diagnostic,
so an operator is never silently miscompiled.

### Operators

| Expression | Lowered to | Result type |
|---|---|---|
| `date + n`, `date - n` | `std.time.add_days(date, ±n)` | `Date` |
| `t + d`, `d + t` | `std.time.add(t, d)` | `Timestamp` |
| `t - d` | `std.time.sub(t, d)` | `Timestamp` |
| `a + b` (both `Duration`) | `std.time.duration_add(a, b)` | `Duration` |
| `a - b` (both `Duration`) | `std.time.duration_sub(a, b)` | `Duration` |
| `d1 < d2`, `<=`, `>`, `>=` | binary comparison on the seconds | `Bool` |
| `d1 == d2`, `!=` | binary equality on the seconds | `Bool` |
| `date1 < date2`, `t1 == t2`, ... | binary comparison/equality on the ISO text | `Bool` |

`std.time.add` becomes type-preserving: given a `Timestamp` it returns a `Timestamp` (the shifted
ISO text), given a `Date` it returns a `Date`, and given seconds since 1970 it keeps returning
`Float` as today. `std.time.sub`, `std.time.duration_add` and `std.time.duration_sub` are new
functions, added to the std registry and the reference. A `Duration` is seconds, so adding one to
a `Date` is not defined; `Date + Int` and `Timestamp + Duration` are the supported pairs.

`n` in `date + n` must be an integer number of days; a `Float` is an error. The result keeps the
type of the left operand: `Date + Int` is a `Date`, not a bare `Float`, and `Timestamp + Duration`
is a `Timestamp`, not a bare `Float`.

### Comparisons

ISO 8601 strings of the same shape sort in chronological order, so `<`, `<=`, `>`, `>=`, `==` and
`!=` on `Date` and `Timestamp` compare the text directly. `Duration` compares by its seconds;
`NaN` cannot occur because `std.time.duration` rejects non-finite lengths. Mixing types is an
error: comparing a `Date` with a `Timestamp`, or a `Duration` with a number, reports the two types.

`value::compare` is extended with the `Duration` case so generic sort/order helpers agree with the
operators, and `Value::equals` gains `Native::Duration` so `==` and `!=` work inside vectors and
maps as well as in a direct expression.

### Diagnostics

```text
error: cannot apply `+` to `Date` and `Duration`
  --> example.tvx:3:12
   |
 3 | let x = date + wait
   |         ^^^^^^^^^^^
   = note: add whole days to a Date with `date + 1`; add a Duration to a Timestamp
```

The error names both operand types. Unsupported mixes (`Date + Duration`, `Timestamp + Int`,
`Duration + Float`) are compile errors rather than runtime surprises.

### Alternatives

* **A new `Duration` primitive (`Prim::Duration`).** It would make operator dispatch a little
  shorter, but it duplicates the named type, its methods, its JSON form and every place that
  recognises std types. The named type already has a runtime value and a method table; overloads
  are less code and keep the type visible in the reference.
* **A `Time` primitive carrying an instant and a zone.** A larger change. It would alter the
  representation of `Table` columns and JSON, which this RFC explicitly preserves, and it does not
  help with calendar-day arithmetic on `Date`.
* **Operator methods on the types (`extend Date:`).** Telvax resolves operators in the checker, not
  through user `extend` blocks, so this would add a second overload system for three cases.
* **Interpret `Date + Int` as seconds.** It would make `date + 1` mean "one second", which is not
  what a date means in a table or in Python's `date`. Days are the unit of `std.time.add_days`.

## Open questions

* Whether `Timestamp - Timestamp` should produce a `Duration`. It is a natural next step but needs
  a decision about precision (the operands are microsecond ISO text and the duration is a float
  number of seconds); this RFC leaves it out.
* Whether zone-aware arithmetic (`add_days_in_zone` returns a `Result`) should have an operator.
  Operators cannot express the error path cleanly, so the function form stays.
