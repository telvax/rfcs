# RFC: native capability packages for `tvpm`

* Status: implemented
* Pull request: #36
* Issues: telvax/telvax#398
* Implementation: (none yet)

## Summary

Replace the separate statically-linked `telvax-onnx` binary with a normal Telvax binary plus an installable native
capability package (`tvpm install onnx-runtime`). Users download a shared library only for the features they use.

## Motivation

Today we ship `telvax`, `telvax-lite` and `telvax-onnx`. The ONNX build is 276 MB because ONNX Runtime and its C++
runtime are linked statically; it created a stream of glibc/libstdc++ compatibility bugs on Ubuntu 22.04 and Colab.
Most users never call `std.onnx` and should not pay for it.

`tvpm` already is the package manager for `.tvx` packages. This RFC extends it to **native capabilities** so the
same one-line workflow installs optional runtimes.

## Design

### 1. Capability-aware core

The normal `telvax` binary is built with `ort`'s `load-dynamic` feature, so ONNX Runtime is loaded at runtime instead
of linked. `std.onnx` and `std.tokenize` become capabilities: calling them without the installed library is an `Err`
naming the install command, never a build-time error.

```
std.onnx: ONNX Runtime is not installed; run `tvpm install onnx-runtime`
```

The first capability is `onnx-runtime`. `tokenizers` is pure Rust and can stay in the core unless measurements show it
is worth splitting.

### 2. `tvpm` native packages

```sh
tvpm install onnx-runtime          # latest compatible artifact for this target
tvpm install onnx-runtime@1.32.0   # specific version
tvpm caps                           # list installed capabilities and versions
tvpm remove onnx-runtime
```

A capability package is declared in the registry with:

```toml
[package]
name = "onnx-runtime"
version = "1.32.0"
type = "native"

[artifacts]
x86_64-unknown-linux-gnu = "libonnxruntime.so.1.32.0"
aarch64-unknown-linux-gnu = "libonnxruntime.so.1.32.0"
aarch64-apple-darwin = "libonnxruntime.1.32.0.dylib"
```

Each artifact has a `.sha256`, is downloaded from the official release, verified, and installed under
`~/.telvax/caps/<target>/<name>-<version>/`. The executable finds it via `TELVAX_CAP_PATH` or that default.

### 3. Compatibility checks

* The capability declares the ONNX Runtime minor version expected by the `ort` version in the binary; `tvpm` refuses a
  mismatch and prints the two versions.
* A capability built for a different target is rejected before download.
* Native code is trusted code: packages must come from the official registry/release and checksum verification is
  mandatory.

### 4. Distribution and transition

* `telvax` and `telvax-lite` remain the only downloadable executables.
* `telvax-onnx` stays as a transitional asset for one release, then is removed. A deprecation notice in `docs/guide/models.md`
  tells users to switch.
* The Docker image gets the capability via a build arg; `telvax build --serve` generated images copy it from the
  builder stage when the program uses `std.onnx`.
* Colab installs the normal binary plus `tvpm install onnx-runtime` in two small steps.

### 5. Verification

* `std.onnx.load` works with the dynamically loaded library and fails with the named install hint without it.
* Download/resolution/removal tests with a local registry fixture (no network).
* Checksum mismatch and target/version mismatch produce clear errors.
* Release benchmark compares the capability binary against the old static `telvax-onnx` and against Python.

## Alternatives

* **Keep three binaries.** Simpler today but keeps the compatibility cost forever and makes every release rebuild a 276 MB asset.
* **Use a pure-Rust ONNX runtime** (no C++ at all). Removes dlopen entirely but supports fewer models and is a much larger engineering effort; can be offered later as another capability.
* **Dynamic loading without `tvpm`**, e.g. an environment variable only. Too manual and error-prone; the package manager already handles versions and checksums.

## Open questions

* Should `tvpm install` automatically install capabilities declared by a program's `telvax.toml` (`[capabilities] onnx = "^1.32"`)? This RFC says yes as a follow-up, not in the first implementation.
* Should capabilities be shareable across projects via a global cache? This RFC says yes, under the user's home.
* How to sign capability artifacts beyond SHA-256; left for a later RFC.
