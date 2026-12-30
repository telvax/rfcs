# RFC: importing names from std modules

* Status: implemented
* Pull request: #39
* Issues: telvax/telvax#479
* Implementation: telvax/telvax (`from ... import`, `use std.<module>.*`)

## Summary

`from std.time import now, duration` brings named items of any std module into a file under their
short names, and `use std.time.*` brings every public item of a module in at once. Both spellings
keep the full `std::…` path in HIR, so diagnostics, the language server and profiling still show
where a value came from. A name that arrives from two places, or that collides with a local
binding, is an error that names both sources.

## Motivation

Short programs are dominated by prefixes:

```telvax
let t = std.time.now()
let d = std.time.duration(5.0)
let s = std.string.trim(input)
```

RFC 0032 made `time.now()` and `import http.Status` legal, but there is no documented rule for
bringing several names into one file, for `duration` without the module, or for what happens when
two imports want the same short name. A reader should be able to tell from the source which `now`
a call means, and a tool should be able to show the same path the compiler resolved.

The code we want to write is:

```telvax
from std.time import now, duration
use std.text.*

fn main() -> Float:
    let start = now()
    let wait = duration(2.5)
    trim("  ready  ")
    start + wait.seconds()
```

## Design

### Syntax

Two top-level lines are recognised. Both end at a newline.

```telvax
from std.time import now, duration
from std.time import now as clock
use std.time.*
```

* `from <path> import <name>[, <name>]*` imports one or more items. `<path>` is a dotted path and
  may start with `std.` or with a short module name (`from time import now` means the same thing).
  An optional `as <name>` renames the item in this file.
* `import <path>` keeps its RFC 0032 meaning and brings the last segment of `<path>` into scope.
  `import std.time.now` and `from std.time import now` are equivalent.
* `use <path>.*` imports every public function and type declared directly in that module. It never
  imports submodules, methods or private (underscore-prefixed) names. It is exactly the list of
  names one would get by writing a `from` import for each item, so there is no new name resolution.
* The short-module spelling of RFC 0032 (`now()` written as `time.now()`) stays. It applies only
  when no local binding or import owns `time`.

`from std.time import now, duration` is the spelling to prefer when a file uses a couple of names;
`use std.text.*` is for a file that uses most of a module. Both have identical type rules: an
imported function is the function of the full path, with the same signature and the same runtime
implementation as `std.time.now()`. An import is a compile-time alias; it emits no code and has no
runtime cost.

### HIR and tooling

The checker stores every resolved use as the full path in HIR: `now()` becomes
`Extern(["std", "time", "now"])`, displayed as `std::time::now`. `Program.imports` holds the full
path of each imported item and `Program.import_spans` the span of the short name, so the formatter,
the unused-import lint, hover, go-to-definition and the profiler all see the same name the checker
used. Renaming with `as` changes only the source spelling, never the HIR path.

### Conflicts

A short name has exactly one meaning in a file. The checker reports an error when two imports give
the same local name, when an import and a top-level declaration share a name, or when a local
binding (`let`, `var` or a parameter) shadows an imported name. Each diagnostic names both sources
by full path and points at both spans:

```text
error: the name `min` is imported from both `std::math::min` and `std::iter::min`
  --> example.tvx:2:26
   |
 2 | from std.math import min
   |                          ^^^ first imported here from `std::math::min`
 3 | from std.iter import min
   |                          ^^^ imported again from `std::iter::min`
```

For a local binding the second label reads "bound here as a local". Explicit `from` imports win
over names supplied by a `use …*` in the same file only when they agree on the path; when they
disagree the conflict above is reported. Within one `use …*` names are unique by construction.

### Alternatives considered

* **Only one name at a time.** This is what RFC 0032 left us; it works, but a file that uses most of
  `std.text` still needs a long import line, and it leaves the wildcard question unanswered. We keep
  it as the focused form and add `use` for the other case.
* **Rust-style `use std::time::{now, duration}` and `use std::time::*`.** Telvax writes paths with
  dots and groups with commas, so this would introduce a second path syntax. The `from`/`use`
  spellings above stay close to what programs already write.
* **A new primitive per time type.** Not needed here: imports only alias existing items, so no
  representation changes and no runtime work.
* **Silent last-import-wins.** Cheap, but a reader cannot tell which `now` a call means and a tool
  would disagree with the compiler. An error is a small price for an unambiguous file.

## Open questions

* Whether a `use std.*` that imports every top-level std name should be allowed. The current rule
  requires a module path, so `use std.*` is a parse error; the useful case is a leaf module.
* Whether the unused-import lint should treat names from `use …*` individually. The first
  implementation reports each unused short name separately, which is noisier than reporting the
  whole line; this can be tuned once the form is in use.
