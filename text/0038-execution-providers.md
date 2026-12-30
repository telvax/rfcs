# RFC: execution providers and the first GPU path

* Status: implemented
* Pull request: #38
* Issues: telvax/telvax#487
* Related: #489 (DLPack), #490 (`std.nn`), RFC 0036 (native capability packages)
* Implementation: telvax/telvax#591

## Summary

Let a Telvax program choose the ONNX Runtime execution provider for a model, ship provider-specific ONNX Runtime
capabilities through `tvpm`, and add the first native GPU kernels over device buffers. The default build and the
default `onnx-runtime` capability stay CPU-only in behaviour; asking for a provider is explicit and fails with a
named error when the hardware, driver or capability is missing.

## Motivation

`std.onnx.load` always runs on the CPU. The pinned `ort` build has prebuilt artifacts with other execution providers —
CUDA and TensorRT together, DirectML in every Windows build, CoreML in every macOS build — but a Telvax program has no
way to select them. `cuda_array_interface` already lets the PyO3 bridge adopt NVIDIA device buffers without a copy,
yet Telvax has no kernel of its own that can use one; a model has to be exported from Python and served from Python
hardware even when the program already holds the tensor.

The code we want to write:

```telvax
match std.onnx.load("encoder.onnx", "cuda"):
    case Err(e):
        return Err(e)
    case Ok(model):
        let input = std.onnx.floats(features, [1, 768])
        model.run({"input": input})
```

Today the second argument is an error and the model silently uses the CPU. A program that needs a GPU cannot express
which device it wants, cannot check what a deployment supports, and cannot tell a missing driver from a missing model.

AMD has a working path that does not need ROCm: every Windows build of ONNX Runtime ships the DirectML provider, and
it runs on Radeon GPUs. ONNX Runtime removed the ROCm execution provider after 1.23 in favour of MIGraphX, whose
supported list (gfx1030, gfx110x, gfx120x and Instinct) does not include the RDNA1 gfx1010 of a Radeon RX 5600 XT —
and AMD's MIGraphX wheels are Ubuntu-only. DirectML is therefore the AMD provider on Windows; DLPack/Vulkan (#489) is
the path for native kernels and for Linux. This RFC does not pretend a CUDA API covers AMD.

## Design

### 1. Provider selection at `load`

```text
std.onnx.load(path: Text, provider: Text = "cpu") -> Result[OnnxModel, Text]
std.onnx.providers() -> List[Text]
```

`provider` is one of `cpu`, `cuda`, `tensorrt`, `directml` or `coreml`. `providers()` reports the providers compiled
into this build; a capability containing them is still required at run time. A program or a health endpoint can
therefore say what the binary supports; the call returns an error with the install hint when the capability is missing.

Errors name the missing piece and are returned as `Err`, never silently downgraded to CPU:

```text
std.onnx.load: provider `cuda` is not in this runtime; available: cpu, directml
std.onnx.load: provider `cuda` needs the onnx-runtime-cuda capability; run `tvpm install onnx-runtime-cuda`
std.onnx.load: provider `cuda` was requested but no compatible NVIDIA driver was found
std.onnx.load: provider `tensorrt` needs the onnx-runtime-cuda capability on this target
```

`cpu` keeps today's behaviour exactly. A provider is chosen per model, not globally: a service may load a small model
on the CPU and a large one on the GPU. `run_batch` and `OnnxValue` keep their shapes and semantics whichever provider
ran the model; the value stays on the device and is copied only when a Telvax operation asks for `floats()`.

### 2. Provider capabilities

RFC 0036 already installs ONNX Runtime as a capability. This RFC adds provider variants to the same mechanism instead
of new binaries:

| Capability | Targets | Providers |
|---|---|---|
| `onnx-runtime` | Linux x86_64/aarch64, macOS aarch64, Windows x86_64-msvc | CPU, DirectML on Windows, CoreML on macOS |
| `onnx-runtime-cuda` | Linux x86_64, Windows x86_64-msvc | CPU, CUDA, TensorRT (DirectML on Windows) |

```sh
tvpm install onnx-runtime-cuda          # latest compatible artifact for this target
tvpm install onnx-runtime-cuda@1.31.0   # pinned
tvpm caps                               # lists name, version, target and providers
```

The manifest extends `[package]` with `providers = ["cuda", "tensorrt"]`. `tvpm` verifies the SHA-256, the target,
the ONNX Runtime minor version expected by the `ort` version in the binary, and refuses to install a capability whose
providers do not match its name. Capabilities live under `~/.telvax/caps/<target>/<name>-<version>/` as today;
`TELVAX_CAP_PATH` overrides the root.

`telvax` and `telvax-lite` remain the only executables. There is no `telvax-onnx-cuda` static binary: that would bring
back the 276 MB asset and the glibc/libstdc++ bugs that RFC 0036 removed. The Docker image gets the capability from a
build arg, and a program that declares `[capabilities] onnx = "^1.31"` in `telvax.toml` gets the right variant from
its provider choice (a follow-up to the same idea in RFC 0036).

### 3. GPU buffers and the first kernels

Device buffers are adopted, not copied:

* `std.onnx.from_tensor` and `OnnxValue` keep their zero-copy rule. When a provider produced a device tensor, the
  `OnnxValue` holds a device pointer plus its shape and kind; `floats()` is the explicit host copy and says so.
* The first native kernels are element-wise f32 operations (`add`, `mul`, `scale`) and a matmul over tensors whose
  buffer is a CUDA device pointer. The interpreter is the reference in correctness tests; `telvax build` lowers the
  same operations to these kernels.
* An operation that cannot run on a device tensor is an error naming the construct, consistent with the native
  backend's other unsupported-construct diagnostics (#455). No implicit host round trip is inserted.
* For model inference on AMD, `directml` is the provider on Windows — no ROCm stack is needed. Native kernels for AMD
  go through DLPack capsules (#489) and `wgpu` with Vulkan, not through `cuda_array_interface`. `rocm`/MIGraphX is a
  later RFC, for a supported AMD GPU and a Linux distribution with AMD's wheels; gfx1010 (RX 5600 XT) is not supported.

The `ort` crate needs the `cuda` feature for the provider, and `preload-dylibs` (or equivalent DLL preloading) so the
CUDA 13 / cuDNN 9 runtime libraries are found on Windows without asking users to edit `PATH`. The Python smoke test
showed exactly this: without preloading, the provider is listed but the session silently falls back to CPU.

### 4. Verification

* On NVIDIA hardware: an RTX 1000 Ada machine (driver 581.60, CUDA 13.0) loads a small ONNX model with
  `provider = "cuda"`; `std.onnx.providers()` contains `cuda`, the output matches the CPU path to a stated tolerance,
  and `nvidia-smi` showed 58% GPU utilisation and 359 MiB during 20 Add ops over 4096x4096 tensors.
* On AMD hardware: a Windows 11 Pro machine with a Radeon RX 5600 XT loads the same kind of model with
  `provider = "directml"` from the `onnxruntime-directml` DLL; `DmlExecutionProvider` activates in Python and
  `std.onnx.load(..., "directml")` plus 20 `run` calls succeed in Telvax on the RDNA1 GPU.
* Without hardware: CI uses stand-in provider objects to check option parsing, the availability list and every error
  message above; a missing capability and a missing driver are separate tests.
* DLPack and device-pointer tests from NumPy, PyTorch and JAX stay pointer-equality tests (#489).
* `docs/guide/models.md` gets a provider matrix per target, the install commands, the host-copy rule and the
  statement that the default build is unchanged.

## Alternatives

* **A `telvax-onnx-cuda` binary with the provider statically linked.** Rejected: it repeats the size and compatibility
  problems of RFC 0036 and forces a rebuild of every release for one provider.
* **Pick the best provider automatically.** Rejected: a program could change device between machines, results would
  differ at the last decimal, and a failure would be hard to attribute.
* **An environment variable or command-line flag only.** Rejected: not reproducible from `telvax.toml` and invisible
  to a test; the program itself should state what it needs.
* **A typed `Provider` enum instead of `Text`.** Attractive, but it adds a new type to the std signature; this RFC
  starts with a string and leaves the enum to a later edition if strings prove too loose.
* **CUDA array interface for AMD too.** Rejected: NVIDIA-specific; DLPack is the protocol PyTorch, JAX and ROCm speak.
  For *inference* on Windows AMD GPUs, DirectML is used instead.
* **Compile ONNX Runtime from source in CI for every provider.** Rejected: over an hour per build; use the signed
  prebuilt artifacts and verify their attestation.

## Open questions

* Is `Text` the right type for the provider argument, or should the enum be part of 1.x now?
* Should a provider that is requested but unavailable be an `Err` (this RFC) or a warning with CPU fallback? The RFC
  says `Err` so a service cannot quietly lose its GPU.
* Which CUDA minor version should `onnx-runtime-cuda` require, and should the DLLs be bundled with the capability or
  preloaded from a user's PyTorch/ROCm stack?
* Are element-wise ops plus matmul the right first kernels, or should `std.nn` (#490) define the op set they must
  support before any kernel is written?
* When should `rocm`/MIGraphX be proposed for Linux and a supported AMD GPU, given that the RX 5600 XT (gfx1010)
  is outside its supported list?
