# RFC: lighter syntax for std imports and inferred types

* Status: implemented
* Pull request: #32
* Issues: telvax/telvax#479
* Implementation: telvax/telvax#541

## Summary

Let a program use short module names (`image.load`, `table.read_csv`, `ml.accuracy`, `json.stringify`) after importing
them, and omit parameter and return type annotations when the body determines them. The goal is to let a port of a
Python data-science script keep its shape while still being checked by Telvax.

## Motivation

The migrated fruit-classification program is correct but noisy compared with the Kaggle notebook:

```telvax
fn preprocess(path: Text) -> Result[List[f32], Text]:
    let img = std.image.load(path)?
    let small = std.image.resize(img, 160, 160)
    let x = std.image.normalize(small, MEAN, STD)
    Ok(std.tensor.to_vec(x))
```

The author wants to write:

```telvax
import http.Status
from onnx import OnnxModel

fn preprocess(path) -> Result:
    let img = image.load(path)
    let small = image.resize(img, 160, 160)
    let x = image.normalize(small, MEAN, STD)
    Ok(tensor.to_vec(x))
```

Telvax currently answers `a parameter or a field needs a type` on line 1. Issue #479 already tracks the import part:
`from std.text import trim` works for user functions, but std modules have no general import mechanism.

## Design

### 1. Short module names

* `import http.Status` brings `Status` into scope from `std.http`.
* `from onnx import OnnxModel` resolves `onnx` to `std.onnx` and brings the named type into scope.
* `image.load(...)` is sugar for `std.image.load(...)` when `image` is not a local name. The same applies to the other
  std modules (`table`, `tensor`, `time`, `ml`, `fs`, `json`, `model`, `onnx`, `http`).
* A local binding with the same name wins: `let model = onnx.load(...)` shadows the `model` module in that scope. To
  save a model in that scope, write `std.model.save(...)` or import it explicitly (`from model import save`).

### 2. Inferred parameter types

* A parameter written without a type gets a checker variable. It is inferred from uses in the body:
  `image.load(path)` constrains `path` to `Text`.
* Every parameter must be determined at the end of checking. An unconstrained one is an error that names the
  parameter and asks for a type. Generic code that cannot infer must still annotate.
* Inferred types are written back into the HIR, so the native backend and the docs see the same signature as if it
  had been written explicitly.

### 3. Inferred result and collection types

* `-> Result` with no arguments is `Result[List[f32], Text]` here because the body returns `Ok(tensor.to_vec(x))`;
  the error type defaults to `Text` when a `?` or an `Err` in the body does not say otherwise.
* `-> (List, List)` infers each element type from the returned tuple.
* `var paths = []` infers `List[Text]` from later `paths.push(r.file)` calls where `r.file: Text`.
* Ambiguous inference is an error naming the expression, never a silent `Value` fallback.

### 4. Compatibility

Everything written today keeps working: explicit `std.` prefixes, explicit types and `from std.* import` remain valid.
The change is additive; no frozen program under `tests/editions/` changes meaning.

## Alternatives

* **Only add module aliases and keep explicit types.** Much smaller and unblocks the `std.` noise, but the port still
  needs `path: Text` and `-> Result[List[f32], Text]`, which is the part the author singled out.
* **A dynamic `Value` type for untyped parameters.** Simpler to parse but pushes errors to runtime and weakens the
  compile-time guarantees (target leakage, train/serve schema) that make Telvax useful. Rejected.
* **Require an annotation on every public function but allow inference in local helpers.** Reduces ambiguity but does
  not match the Python-shaped program; can be added later as a lint rule if inference proves too permissive.

## Open questions

* Should an untyped parameter used only as `print(x)` default to `Text`? This RFC says no — leave it unconstrained and
  report an error, so a typo does not silently become a display format.
* Should `import image` without `from` also bring every function into scope as bare `load`? This RFC says no; only the
  `module.function` form is added.
* How far to infer through `Result` combinators (`?`, `and_then`) before asking for an annotation; the first
  implementation handles direct uses and falls back to an error otherwise.
