# RFC: script mode — no `let`, no `?`, no declared types

* Status: implemented
* Pull request: #34
* Issues: telvax/telvax#479
* Implementation: telvax/telvax#546

## Summary

Add a script mode in which a data program reads like Python: bindings are bare assignments, errors propagate
automatically, and CSV/JSON/endpoint data are dynamic (`Frame`/`Value`) instead of requiring declared structs.

## Motivation

The fruit-classification program is now short, but it still requires three things the author does not want to write:

```telvax
type Row:
    file: Text
    label: Text

type PredictRequest:
    path: Text

let img = image.load(path)?
let train: Table[Row] = table.read_csv("train.csv")
```

Bare assignment already works (RFC for optional `let`, #477): `x = 1` compiles. What remains is `?`, the `let` keyword
in the other bindings, and the `type` declarations needed by a typed CSV reader and by an endpoint payload.

## Design

### 1. Bindings without `let`/`var`

`x = expr` declares a new binding when `x` is not in scope (already implemented in #477); `var` remains for explicit
reassignment. No syntax change is needed.

### 2. Implicit error propagation

Inside a function whose return type is `Result[T, E]`, a call whose type is `Result[U, E]` used where `U` is expected
propagates the error automatically — as if `?` had been written. Example:

```telvax
fn preprocess(path) -> Result:
    img = image.load(path)        # Result<_, Text> -> auto-propagated
    small = image.resize(img, 160, 160)
    Ok(tensor.to_vec(small))
```

Explicit `?` keeps working and can still be used to make propagation visible. In a function that does not return
`Result`, a `Result` value used as `T` remains a type error. No exception is thrown and no error is swallowed.

### 3. Dynamic CSV

`std.frame.read_csv(path) -> Result[Frame, Text]` reads the header and values without a declared row type. `Frame`
already exists for the pandas-like mode: `columns()`, `describe()`, `to_json()`, `std.json.stringify(frame)`. Add
dynamic column access:

* `frame.column(name: Text) -> Column` where `Column` is a typed `List[T?]` chosen from the values at check time;
* `frame.rows() -> List[Value]` for record-by-record access when the schema is not known.

A typed `Table[Row] = read_csv(path)` keeps working and keeps its compile-time schema checks.

### 4. Dynamic endpoint payload

An `@endpoint` may declare its payload as `Value` (JSON as it came) instead of a named struct:

```telvax
@endpoint(POST, "/predict")
fn predict(req: Value) -> Result:
    path = req.get("path").unwrap().as_text().unwrap()
    ...
    Ok({"path": path, "label": label})
```

Validation still happens: the body must be JSON; a missing or wrongly typed field is a 400 with a message naming the
field. A declared struct payload remains valid and gives stronger validation.

### 5. Output and compatibility

`std.json.stringify` accepts `Frame`, `Value`, `Map` and structs, so the report can be built dynamically. All existing
programs keep working: explicit `let`, `?`, `Table[Row]` and struct payloads are unchanged. Script mode is selected
per function by the shapes above, not by a global flag.

## Alternatives

* **A global `script` pragma that turns on dynamic typing everywhere.** Simpler to parse but would silently weaken
  every function in the file; per-shape selection keeps typed code checked.
* **Require `?` and explicit types but add aliases.** Already done in RFC 0032; it does not meet the request.
* **Return `Option` and drop errors.** Loses the reason a file or model failed, which is essential for a data tool.

## Open questions

* Should an implicitly propagated error keep the source span of the call that produced it? This RFC says yes.
* Should `frame.column(name)` on a missing column return an empty `Column` or an error? This RFC says an error naming
  the column and the available ones.
* Whether script mode should also allow bare `for` indices without `in`; left for later.
