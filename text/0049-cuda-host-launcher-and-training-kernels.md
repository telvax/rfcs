# RFC: CUDA host launcher and device-resident training kernels

* Status: accepted (slice (a) and real-GPU CUDA functional validation on RTX 1000 Ada implemented; RTX 5090 sm_120 / 3B slice pending)
* Pull request: #49
* Issues: telvax/telvax#621, telvax/telvax#622
* Related: telvax/telvax#592, telvax/telvax#613, telvax/telvax#630, RFC 0038 (#38), RFC 0041 (#41), RFC 0048 (#48), RFC 0050 (#50), RFC 0051 (#51)
* Implementation: slice (a) in telvax/telvax#661 (`cd46b47`) and telvax/telvax#662 (`559e783`); real-GPU acceptance slice (b) tracked in telvax/telvax#687

## Summary

Give Telvax a real CUDA execution path: dynamically load `libcuda.so.1` and `libcublasLt.so`, launch the PTX kernels that `compiler/accel/src/ptx.rs` already emits, expose a runtime-owned CUDA buffer to `DeviceTensor`, and run the differentiable `std.tensor` / `std.autograd` ops on that buffer without host round trips. This completes the CUDA half of RFC 0038 and #592 and supplies the device backend for RFC 0048, RFC 0050 and RFC 0051.

The proposal has two acceptance slices with different hardware requirements:

* **Server-compileable slice** (any Linux x86_64 CI box, no GPU, no CUDA driver): exact C-ABI layer, PTX/half kernel emission, feature gating, diagnostics, and autograd/ownership tests against a stand-in driver library. This is the slice that can be built and tested on the server.
* **RTX 5090 slice** (one NVIDIA Blackwell machine, `sm_120`, CUDA 13 / driver ≥ 570): real PTX launches, cuBLASLt GEMM parity, pointer-equality DLPack/`cuda_array_interface` round trips with PyTorch/JAX, and a device training step compared with the CPU reference.

## Motivation

Evidence from `telvax/telvax@develop` (`a658a60f`, merged #613 and #639):

* `compiler/accel/src/ptx.rs:4` describes `cuModuleLoadData` + `cuLaunchKernel` in a comment only; `ptx.rs:196-243` emits 11 verified `f32` kernels via LLVM 22 NVPTX and `every_kernel_verifies_and_lowers_to_ptx` passes, but `docs/design/status.md` states: *"it has never been executed on an NVIDIA GPU and there is no CUDA host launcher"*.
* `runtime/src/device_tensor.rs:182-190` carries a foreign CUDA/DLPack pointer without copy but refuses kernels and `to_host` on it: *"`{op}` needs a Telvax-allocated device buffer"*. `python/src/cuda.rs` refuses `__dlpack__` and `__cuda_array_interface__` on Telvax-managed buffers because their handle is an opaque integer, not a `CUdeviceptr`.
* `wgpu` kernels (`Metal`, `Vulkan`, `DX12`) are real and fast — 34.63 ms vs 182.05 ms interpreter on an RTX 1000 Ada (`docs/design/status.md`) — but are forward-only `f32`, use an opaque Vulkan/Metal handle, and are not wired to `std.nn`/`std.autograd`.
* `runtime/src/accum.rs` (RFC 0050, #635; RFC 0048, #619/#620) fixes a deterministic pairwise-128 accumulation contract for `f32`/`f64`, while `compiler/accel/src/ptx.rs` currently uses `atomicrmw fadd` for reductions (non-deterministic order) and sequential `fadd` for `matmul`. The launcher must not ship kernels that violate the language's numerical contract.
* `ort` with `ort/cuda` (RFC 0038, `onnx-cuda = ["ort/cuda"]`) enables ONNX Runtime's CUDA execution provider for `std.onnx`; it does not expose the CUDA driver API or cuBLASLt to Telvax's own kernels. A user who wants both needs explicit feature gating and clear errors, not a silent CPU fallback.

Without this, no Telvax training loop can use an NVIDIA GPU at all.

## Design

### 1. Scope, features and backend selection

**No build-time CUDA toolkit.** The launcher is a dynamic FFI table; `cargo build` needs no `nvcc`, `cuda-sys`, `cudart` or `CUDA_PATH`. Prebuilt `telvax` binaries keep working on machines without an NVIDIA driver.

New Cargo features (mirroring the `onnx-dynamic` pattern in `runtime/Cargo.toml` and `cli/Cargo.toml`):

```toml
# telvax_runtime
cuda = ["dep:libloading"]            # libcuda.so.1 / nvcuda.dll + libcublasLt.so* / cublasLt.dll
# telvax_cli
cuda = ["telvax_runtime/cuda"]
```

`Device` in `runtime/src/interp.rs` gains `Cuda`; `--device cuda` and `TELVAX_DEVICE=cuda` select it. The existing `Gpu` variant remains the `wgpu` path. `std.tensor.to_device` / `to_host` keep their current static signature (`tensor_unary`: `Tensor[d, ...] -> Tensor[d, ...]`); residency is a runtime property carried by `Value::Native(Native::DeviceTensor(...))`, not a new language type. Static shapes and dtypes (including `f16`, `bf16` from RFC 0048) are checked as today.

Interaction with `ort` and `std.onnx` (RFC 0038):

| Build | Dynamic CUDA launcher | `wgpu` path | `std.onnx` CUDA EP | `to_device` result |
|---|---|---|---|---|
| default (`tables,live,onnx-dynamic`) | disabled | off | CPU only; `provider="cuda"` returns the RFC 0038 capability error | error: enable `cuda` feature |
| `--features cuda` | on if `libcuda.so.1` found | off | unchanged (CPU only) | `DeviceKind::Cuda` buffer |
| `--features gpu` | disabled | on | unchanged | `DeviceKind::Vulkan`/`Metal` buffer |
| `--features cuda,gpu` | on if driver found | on | unchanged | `DeviceKind::Cuda` for `TELVAX_DEVICE=cuda` or an adopted CUDA pointer; `wgpu` otherwise |
| `--features cuda,onnx-cuda` + `tvpm install onnx-runtime-cuda` | on if driver found | off | on (`ort/cuda`, `ort/preload-dylibs` on Windows) | `DeviceKind::Cuda` buffer |
| `telvax-lite` / wasm32 | disabled | off | disabled | error: feature not compiled |

* `ort/cuda` and `cuda` are **independent**: enabling one never enables the other. `ort/preload-dylibs` loads CUDA/cuDNN DLLs for ONNX Runtime only; our loader resolves its own symbols explicitly (section 2).
* ONNX Runtime's CUDA EP creates its own context and stream. In v1, `OnnxValue` device buffers remain ORT-owned and are never passed to Telvax kernels implicitly; sharing a `CUcontext`/`CUstream` with `ort` is listed under Open questions.
* Backend precedence when both `cuda` and `gpu` are compiled: explicit `TELVAX_DEVICE` / `--device cuda` wins; without it, a CUDA DLPack/`__cuda_array_interface__` pointer routes to the CUDA launcher, otherwise the existing `wgpu` selection applies. A requested CUDA backend with a missing driver is always an error — never a silent fallback to Vulkan or CPU (same rule as RFC 0038).
* `telvax doctor` grows three lines: `CUDA (--device cuda) yes/no`, `CUDA driver: yes/no (<version>, device 0: <name>, sm_<major><minor>)`, `cuBLASLt: yes/no (<path>)`, plus `ONNX Runtime CUDA EP: yes/no` reflecting the RFC 0038 capability.

### 2. Exact C-ABI / driver API surface

Implementation: `runtime/src/cuda/driver.rs` (function-pointer table loaded with `libloading::Library`, `OnceLock`-cached per process) and `runtime/src/cuda/blas.rs` (same pattern). All functions are `extern "C"`; pointers are `*const c_void` / `*mut c_void`, opaque handles are non-null pointer-sized structs, and `CUdeviceptr` is `u64`.

**Library lookup order**

* Linux: `libcuda.so.1` via `dlopen` (`RTLD_NOW | RTLD_LOCAL`); `libcublasLt.so.13`, `libcublasLt.so.12`, `libcublasLt.so` in that order, honouring `TELVAX_CUDA_PATH` and `TELVAX_CUBLASLT_PATH` (explicit directory or full path) before system search.
* Windows: `nvcuda.dll` and `cublasLt.dll` via `LoadLibraryA`, honouring the same env overrides; `ort/preload-dylibs` is not relied on.
* macOS / other: no CUDA driver; `cuda::probe()` returns `UnsupportedPlatform` with a named error. `wgpu`/Metal remains the GPU path there.

**CUDA Driver API (`cuda.h`) — the complete v1 symbol table**

```c
typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef unsigned long long CUdeviceptr;   /* u64 */
typedef size_t CUsize_t;
typedef unsigned int CUuint32_t;

CUresult cuInit(unsigned int Flags);                             /* Flags = 0 */
CUresult cuDeviceGetCount(int *count);
CUresult cuDeviceGet(CUdevice *device, int ordinal);
CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice dev);
CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev);
CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);  /* flags = 0 */
CUresult cuCtxGetCurrent(CUcontext *pctx);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuCtxPushCurrent_v2(CUcontext *pctx);
CUresult cuCtxPopCurrent_v2(CUcontext *pctx);
CUresult cuCtxDestroy_v2(CUcontext ctx);
CUresult cuModuleLoadData(CUmodule *module, const void *image);
CUresult cuModuleLoadDataEx(CUmodule *module, const void *image,
                            unsigned int numOptions, CUjit_option *options,
                            void **optionValues);
CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags);  /* CU_STREAM_NON_BLOCKING = 1 */
CUresult cuStreamSynchronize(CUstream hStream);
CUresult cuStreamDestroy_v2(CUstream hStream);
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
CUresult cuMemFree_v2(CUdeviceptr dptr);
CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N);
CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra);      /* sharedMemBytes = 0, extra = NULL */
CUresult cuGetErrorName(CUresult error, const char **pstr);
CUresult cuGetErrorString(CUresult error, const char **pstr);
```

Fixed constants used by the loader: `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75`, `..._MINOR = 76`; `CU_JIT_ERROR_LOG_BUFFER = 5`, `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6`, `CU_JIT_OPTIMIZATION_LEVEL = 7`, `CU_JIT_TARGET = 9`, `CU_JIT_FMA = 24`; `CU_JIT_TARGET` value is `major * 10 + minor` (e.g. `120` for an RTX 5090), `CU_JIT_OPTIMIZATION_LEVEL = 3`, `CU_JIT_FMA = 0` when available; `CU_STREAM_NON_BLOCKING = 0x1`. `_v2` variants are mandatory for 64-bit `CUdeviceptr` and `size_t`. `cuMemAlloc_v2` allocations are 256-byte aligned; `cuMemsetD32_v2(out, 0, n)` zeroes `n` 32-bit words.

**cuBLASLt C-ABI (`cublasLt.h`) — the complete v1 symbol table**

```c
typedef enum { CUBLAS_STATUS_SUCCESS = 0, /* ... */ } cublasStatus_t;
typedef enum { CUDA_R_32F = 0, CUDA_R_16F = 2, CUDA_R_16BF = 14 } cudaDataType_t;
typedef enum { CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_32F_FAST_16F = 74,
               CUBLAS_COMPUTE_32F_FAST_16BF = 75 } cublasComputeType_t;
typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 } cublasOperation_t;
typedef struct cublasLtContext *cublasLtHandle_t;
typedef struct cublasLtMatmulDescOpaque_t *cublasLtMatmulDesc_t;
typedef struct cublasLtMatrixLayoutOpaque_t *cublasLtMatrixLayout_t;
typedef struct cublasLtMatmulPreferenceOpaque_t *cublasLtMatmulPreference_t;
typedef struct { cublasLtMatmulAlgo_t algo; cublasStatus_t state;
                 size_t workspaceSize; float wavesCount; int reserved[4]; }
        cublasLtMatmulHeuristicResult_t;

cublasStatus_t cublasLtCreate(cublasLtHandle_t *lightHandle);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle);
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *matmulDesc,
                                        cublasComputeType_t computeType,
                                        cudaDataType_t scaleType);
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc);
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc,
                                              cublasLtMatmulDescAttributes_t attr,
                                              const void *buf, size_t sizeInBytes);
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *matLayout,
                                          cudaDataType_t type,
                                          uint64_t rows, uint64_t cols, int64_t ld);
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout);
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout,
                                                cublasLtMatrixLayoutAttribute_t attr,
                                                const void *buf, size_t sizeInBytes);
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref);
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref);
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref,
                                                    cublasLtMatmulPreferenceAttributes_t attr,
                                                    const void *buf, size_t sizeInBytes);
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle,
                                              cublasLtMatmulDesc_t operationDesc,
                                              cublasLtMatrixLayout_t Adesc,
                                              cublasLtMatrixLayout_t Bdesc,
                                              cublasLtMatrixLayout_t Cdesc,
                                              cublasLtMatrixLayout_t Ddesc,
                                              cublasLtMatmulPreference_t preference,
                                              int requestedAlgoCount,
                                              cublasLtMatmulHeuristicResult_t results[],
                                              int *returnCount);
cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle,
                              cublasLtMatmulDesc_t computeDesc,
                              const void *alpha,
                              const void *A, cublasLtMatrixLayout_t Adesc,
                              const void *B, cublasLtMatrixLayout_t Bdesc,
                              const void *beta,
                              const void *C, cublasLtMatrixLayout_t Cdesc,
                              void *D, cublasLtMatrixLayout_t Ddesc,
                              const cublasLtMatmulAlgo_t *algo,
                              void *workspace, size_t workspaceSizeInBytes,
                              cudaStream_t stream);
```

* Descriptor attributes: `CUBLASLT_MATMUL_DESC_TRANSA`, `TRANSB`, `EPILOGUE`, `BIAS_POINTER`, `FAST_ACCUM` (always `0`); layout attributes `CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT` and `CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET`; preference attribute `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` (32 MiB by default, allocated once per context with `cuMemAlloc_v2`).
* `alpha`/`beta` point to host `float` (`1.0f` / `0.0f` by default); `A`, `B`, `C`, `D` are `CUdeviceptr` bits cast to `*const c_void`; epilogue bias is a **device** pointer. `cudaStream_t` is `struct CUstream_st *`, i.e. the very same `CUstream` handle created by `cuStreamCreate` (documented CUDA driver/runtime stream ABI compatibility). A foreign stream is not accepted unless we created it or verified it belongs to our current context.
* `cublasLtCreate` and the workspace are created lazily on the first GEMM when `libcublasLt.so` is present. GEMM with no cuBLASLt available returns a named error (or uses the emitted PTX `matmul` kernel in `deterministic` mode, section 4).

**Context, stream and module lifetime**

`cuda::init()` calls `cuInit(0)`, `cuDeviceGet(&dev, ordinal)`, `cuDeviceComputeCapability`, `cuCtxCreate_v2(&ctx, 0, dev)` and `cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING)`. The context is process-wide per `(ordinal)` and set with `cuCtxSetCurrent` at the start of every launcher call. `cuCtxPushCurrent_v2` / `cuCtxPopCurrent_v2` bracket calls into foreign code. All driver and cuBLASLt handles are released by a `Drop` guard at process exit, after every `DeviceTensor` buffer has been freed. `cuLaunchKernel` is asynchronous on our stream; `cuStreamSynchronize` runs at explicit boundaries: before `cuMemcpyDtoH_v2` (`to_host`), before `cuMemcpyDtoD_v2` from a foreign pointer whose producer stream is unspecified, and before `cuMemFree_v2` of a buffer that might still be in flight on our stream. Repeated launches within one expression or training step do not synchronize.

Modules are cached in `Mutex<HashMap<(i32, u32, u64, GemmMode), CachedModule>>` keyed by `(device_ordinal, sm = major*10+minor, hash(ptx_text), gemm_mode)`; each entry holds the `CUmodule` and a `HashMap<String, CUfunction>` from `cuModuleGetFunction`. `cuModuleLoadDataEx` gets the NUL-terminated PTX text and a 4 KiB `CU_JIT_ERROR_LOG_BUFFER`; on failure the JIT log is included verbatim in the error. A device with `major*10+minor < 80` is rejected before JIT with an unsupported-SM error naming both the device capability and the minimum.

### 3. PTX execution, kernel ABI and GEMM mapping

`compiler/accel/src/ptx.rs` keeps its LLVM 22 NVPTX emission; `telvax build --emit ptx --sm sm_80` output is passed unchanged to `cuModuleLoadDataEx`. `ptx()` gains `sm` derived from `cuDeviceComputeCapability` at run time (with `--sm` as an explicit override), and the launch layer parses `.entry` names from the `Ptx` struct's `kernels` vector.

`cuLaunchKernel` uses `blockDim = (256, 1, 1)` for every kernel except reductions/combine, `gridDim = (ceil(n / 256), 1, 1)` for elementwise kernels, `sharedMemBytes = 0`, `extra = NULL`, and `kernelParams` as pointers to the C-ABI arguments in declaration order (`ptr addrspace(1)` = `CUdeviceptr` as `u64`; `i32` = `i32`; `float` = `f32`). Exact v1 signatures:

| Entry point | `kernelParams` (in order) | Grid / block | Notes |
|---|---|---|---|
| `add_f32`, `sub_f32`, `mul_f32`, `div_f32` | `*const u64 a, *const u64 b, *const u64 out, *const i32 n` | `ceil(n/256)` / 256 | one thread per output element |
| `scale_f32` | `a, out, n, *const f32 s` | `ceil(n/256)` / 256 | |
| `relu_f32`, `sigmoid_f32` | `a, out, n` | `ceil(n/256)` / 256 | `sigmoid` uses stable formula; see section 4 |
| `matmul_f32` | `a, b, out, *const i32 m, *const i32 k, *const i32 n` | `ceil(m*n/256)` / 256 | pairwise-128 K loop |
| `softmax_f32` | `a, out, *const i32 rows, *const i32 cols` | `ceil(rows/128)` / 128 | one thread per row; stable max-subtraction |
| `partial_sum_f32`, `partial_dot_f32` | `a, [b,] partials, *const i32 n` | `ceil(n/16384)` / 128 | replaces atomic reduction; one thread per 128-value block |
| `combine_f32` | `partials, out, *const i32 num_partials, *const i32 n, *const i32 mean` | 1 / 1 | exact `combine` tree of `accum.rs`; `mean != 0` divides by `(f32)n` with `fdiv.rn.f32` |
| `*_f16`, `*_bf16` (elementwise + `matmul`) | as `f32` counterparts with `f16`/`bf16` storage | as above | load → convert to `f32` → compute → round once (`cvt.rn.f16.f32` / `cvt.rn.bf16.f32`) |

Reduction note: `partial_*` launches 128 threads per block, each thread handling one contiguous 128-element block at index `blockIdx.x * 128 + threadIdx.x` (`grid = ceil(n / 16384)`, `block = 128`), summing left-to-right in ascending order and writing `partials[block_idx]`; no global atomics are used. `combine_f32` then performs the halving left-to-right / odd-tail-last tree in a single thread, with `mean = 0` for `sum`/`dot` and `mean = 1` for `mean` (exact `fdiv.rn.f32` by `(f32)n`, matching CPU `pairwise_sum / n` bit for bit); `out` is a one-element device buffer (`cuMemAlloc_v2(4)`). `sum`/`mean`/`dot` results therefore remain device-resident and feed directly into `grad` or optimizer kernels. This replaces the `atomicrmw fadd` in current `reduce()`.

Half kernels extend `ptx.rs` using LLVM NVPTX `half`/`bfloat` conversions; `bf16` requires `sm_80+`, `f16` `sm_53+`, both satisfied by the `sm_80` minimum. `f32` `matmul` and half `matmul` use FP32 accumulation with pairwise-128 K blocks in `deterministic` mode.

**cuBLASLt GEMM mapping (row-major Telvax buffers, no transposes or copies)**

cuBLASLt is column-major; a row-major `C[M,N] = A[M,K] @ B[K,N]` is exactly the column-major product `Cᵀ[N,M] = Bᵀ[N,K] @ Aᵀ[K,M]`. With row-major pointers passed directly and `opA = opB = CUBLAS_OP_N`:

* `Adesc` (cuBLASLt's left operand = Telvax `B`): `type = dtype`, `rows = N`, `cols = K`, `ld = N`.
* `Bdesc` (cuBLASLt's right operand = Telvax `A`): `type = dtype`, `rows = K`, `cols = M`, `ld = K`.
* `Cdesc`/`Ddesc` (Telvax `C`): `type = dtype`, `rows = N`, `cols = M`, `ld = N`.
* `cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)` with `FAST_ACCUM = 0`; `dtype` is `CUDA_R_32F`, `CUDA_R_16F` or `CUDA_R_16BF`; `alpha = 1.0f`, `beta = 0.0f`, `C = D`.
* Optional epilogue from the caller: `CUBLASLT_EPILOGUE_BIAS` / `RELU_BIAS` / `GELU_BIAS` with `CUBLASLT_MATMUL_DESC_BIAS_POINTER` set to a device-resident bias `CUdeviceptr`.
* Batched GEMM (RFC 0048): when both batch strides are uniform, `CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT` + `CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET` express the batch; broadcast batch dims are materialized as batched views via strides of 0 where cuBLASLt permits, otherwise a single-stream loop over the outer batch launches one `cublasLtMatmul` per batch with no host copies. Broadcast/inner-dimension validation uses the same errors as `runtime/src/tensor.rs`.
* `cublasLtMatmulAlgoGetHeuristic(..., requestedAlgoCount = 1, ...)` result is cached per `(sm, dtype, M, N, K, batch, epilogue, cublasLt_version)` together with its `workspaceSize`; `cublasLtMatmul` receives that exact `algo`, workspace and our `CUstream`.

### 4. Deterministic accumulation contract (RFC 0050 / `runtime/src/accum.rs`)

`runtime/src/accum.rs` defines `BLOCK = 128`: contiguous 128-value blocks summed in ascending index order, then `combine` (halving left-to-right, odd tail last), for both `f32` and `f64`, with no FMA contraction and no fast-math. RFC 0048 adds that half and `f32` inputs accumulate in `f32`, `f64` inputs in `f64`, and the result is rounded once on store. The CUDA launcher offers two **explicitly declared** modes; there is no implicit switching:

* `deterministic` (default, `--cuda-matmul ptx` / `TELVAX_CUDA_MATMUL=ptx`): every reduction and GEMM implements the exact pairwise-128 order of `runtime/src/accum.rs` on device, with `CU_JIT_FMA = 0` and LLVM IR generated without fast-math flags or FMA contraction. Reductions use `partial_*` + `combine_f32`, GEMM iterates K in ascending 128-element blocks and combines block totals with the same tree. `unbroadcast` and gradient accumulation use the same kernels. For inputs without transcendental ops this is **bit-identical to the CPU reference** on the same data, independent of thread count or SM count. `sigmoid` and `softmax` use `ex2.approx.f32` unless exact `expf` is selected; their documented GPU tolerance is `2e-5` relative (`1e-4` absolute for `f32` outputs), so a program that needs bit-identity for those ops stays on the interpreter. `f64` device tensors are not supported in v1.
* `cublaslt` (opt-in, `--cuda-matmul cublaslt` / `TELVAX_CUDA_MATMUL=cublaslt`): uses `cublasLtMatmul` with FP32 accumulation as specified above, fixed cached heuristic algo and fixed workspace. This is deterministic **on a fixed stack** (same driver, cuBLASLt version, SM and algo id, which are recorded in `StepReport`/`telvax doctor`), but TensorCore tile accumulation does **not** implement pairwise-128 and is therefore not bit-identical to `runtime/src/accum.rs`. Training parity in this mode is checked against the CPU reference within `1e-4` (`f32`), `2e-3` (`f16`) and `8e-3` (`bf16`); cross-backend bit-reproducibility is explicitly not claimed. A program that needs reproducible checkpoints must name its matmul mode and stack version, or use `deterministic`.

Elementwise ops, softmax and reductions always use the emitted PTX kernels; only `matmul`/GEMM is mode-selected. Modes are per `Interp`/native binary, set before any tensor call, and reported by `telvax doctor`. Whether RFC 0050 should be amended to register `cublaslt-fixed-algo-v1` as a second named numerical contract is an open question (section "Open questions").

### 5. Buffer ownership, explicit transfers and interop

`DeviceTensor` (`runtime/src/device_tensor.rs`) gains a `dtype` (`F32 | F16 | BF16`) and a `CudaBuffer` variant alongside the existing `wgpu` `GpuBuf`:

```rust
pub struct CudaBuffer {
    ptr: u64,                 // CUdeviceptr, real CUDA address
    bytes: usize,
    device_id: i32,
    ctx: Arc<CudaContext>,    // keeps CUcontext alive
}
```

Cloning a `DeviceTensor` clones the `Arc<CudaBuffer>`; `Drop` of the last `Arc` calls `cuMemFree_v2(ptr)` on its context, so VRAM is released deterministically by value lifetime and by `runtime/src/native_alloc.rs` per-call frames (frames hold `Arc` handles and drop them in `tv_native_leave`; `Drop` does the `cuMemFree_v2` when the refcount reaches zero). Adopted foreign pointers own no `CudaBuffer` and are never freed by Telvax; they hold an opaque `owner` token (`PyOwner` on the Python side) to keep the producer's memory alive.

* `std.tensor.to_device(x: Tensor[d, ...])` uploads via `cuMemAlloc_v2` + `cuMemcpyHtoD_v2` into a `DeviceTensor` with a real `CUdeviceptr`. For an adopted CUDA pointer on the **same** device and current context, `to_device` uses `cuMemcpyDtoD_v2` into a Telvax-owned buffer (no host round trip); for a different device ordinal or an unconfirmed context it returns a named error. `to_host` calls `cuStreamSynchronize` then `cuMemcpyDtoH_v2`. These are the only host/device transfers in the runtime; kernels never copy through the host.
* Because Telvax CUDA buffers have a real `CUdeviceptr`, `python/src/cuda.rs` can now export `__dlpack__` and `__cuda_array_interface__` from a `CudaBuffer` with pointer equality (owner token holds the `Arc<CudaBuffer>`), removing the RFC 0038/#613 limitation for CUDA-allocated buffers. Telvax-managed `wgpu` buffers still refuse export because their handle is not a CUDA address. Adopted foreign pointers remain pointer-equal on export and are rejected by kernels until explicitly uploaded, consistent with `docs/guide/models.md` "Device-copy rules".
* `Value::Native(Native::DeviceTensor)` is opaque to host-only std functions (`std.onnx.from_tensor`, `std.model.save`, `std.table`, JSON): passing one is an error naming the function and pointing to `std.tensor.to_host`, never an implicit download.

### 6. Device-resident autograd and optimizer (RFC 0051)

`NnTape`/`Tape` (`runtime/src/nn.rs`, `runtime/src/autograd.rs`) keeps its dynamic multi-call graph; node values become `Arc<DeviceTensor>` when any input is device-resident, with node identity keyed by the stable `Arc` address (as today for `Arc<TensorVal>`). Rules:

1. **Uniform residency.** A differentiable op's operands must all be device tensors on the same `(device_id, backend)` or all be host tensors. Mixing host and device tensors raises `std.autograd: cannot mix host Tensor and device DeviceTensor in <op>; call to_device or to_host explicitly`. Scalars (`scale` factor, `eps`, loss scale, `alpha`, `beta`, learning rate) are host kernel parameters, not buffers, and do not trigger copies.
2. **Forward on device.** `std.autograd.watch` / `std.nn.bind` registers `Arc<DeviceTensor>` parameters; `Var::value()` returns the device tensor; forward calls dispatch to the CUDA kernel or cuBLASLt GEMM. Every intermediate stays in a `CudaBuffer` until the frame releases it.
3. **Backward on device.** `backward(tape, loss)` accepts a 1-element device tensor (or a host scalar for host-only tapes). The seed is the device buffer filled with `1.0` via `cuMemsetD32_v2` (bit pattern `0x3f800000`) or the seed scalar passed to the first adjoint kernel — no `cuMemcpyDtoH_v2`. `backward` walks only the ancestor subgraph in reverse topological order and dispatches the adjoints below, accumulating per-parameter gradients as `DeviceTensor`s in `Grads` (`grad_d = f32` for `f16`/`bf16`/`f32`; `f64` unsupported on CUDA in v1). `std.autograd.grad(grads, var)` returns a `DeviceTensor` for a device parameter. No `to_host` call occurs anywhere in `forward`, `backward` or `step`; only the program reading the loss for logging/metrics or calling `std.model.save` crosses to the host explicitly.

| Forward op | Device adjoint rule |
|---|---|
| `add`, `sub`, `mul`, `div` | standard elementwise adjoints in `grad_d`, then `unbroadcast` via the pairwise-128 partial+combine kernels |
| `scale(x, s)`, `sin`, `cos`, `relu`, `sigmoid`, `tanh`, `silu`, `gelu` | derivative times `g` in `grad_d` |
| `matmul`, `dot` | `g @ bᵀ` and `aᵀ @ g` (batched, `unbroadcast` over broadcast batch dims); cuBLASLt transpose descriptors or PTX kernel |
| `transpose(x, d0, d1)` | swap `d0`, `d1` on `g` (metadata-only) |
| `sum`, `mean`, `max`, `argmax` | broadcast/scatter `g`; `mean` divides by reduced count; `max` routes to argmax; `argmax` has no gradient |
| `softmax(x, axis, mask)` | `(g - sum(g * y, axis, keepdims)) * y` with pairwise-128 reduction; masked positions zero |
| `rms_norm`, `layer_norm` | normalized adjoints with `unbroadcast` over `weight`/`bias` |
| `concat`, `masked_fill` | slice `g` along `axis`; zero where `mask` is true |
| `mse`, `bce`, `cross_entropy(logits, labels, ignore_index)` | device scalar/per-token loss and adjoints; `ignore_index` excluded from numerator and denominator |
| `no_grad`, `freeze`, `detach`, `retain_graph`, `checkpoint` | same semantics as RFC 0051; `checkpoint` re-executes the segment on device; frozen vars report a zero `CudaBuffer` of matching shape |

4. **Gradient accumulation and optimizer state.** `accumulate = true` uses a device pairwise-128 add into the persistent gradient `CudaBuffer`; gradient buffers are zeroed with `cuMemsetD32_v2(..., 0, n)` on `clear`/`step`. `clip_grad_norm` computes its L2 norm with the device pairwise-128 reduction; the pre-clip scalar crosses to the host once only if returned in `StepReport`, otherwise the clip factor stays on device. `std.optim.SGD`/`Adam`/`AdamW` (RFC 0051) keep `m`, `v` and FP32 master weights as `CudaBuffer`s keyed by `Var.name` and apply updates with device elementwise kernels; LR/schedule scalars stay on the host as kernel params. `std.optim.step` therefore performs zero implicit transfers. Loss scaling for `f16` is device-side; overflow checks read a one-element device flag, never the full gradient tensor.

### 7. Named errors and diagnostics

Every failure is an `Err`/`Result`, never a silent CPU or Vulkan fallback, and names the missing capability, device and requested bytes where applicable:

```text
cuda: feature `cuda` is not enabled in this build; rebuild with `cargo build --features cuda`
cuda: libcuda.so.1 not found (tried: /path, system loader); install the NVIDIA driver and run `telvax doctor`
cuda: cuInit returned CUDA_ERROR_NO_DEVICE (100) for device 0; no NVIDIA GPU is available
cuda: device 0 has compute capability sm_75; Telvax CUDA kernels require sm_80 or newer
cuda: cuModuleLoadDataEx failed for sm_80: <JIT error log>
cuda: cuMemAlloc_v2(123456789 bytes) failed with CUDA_ERROR_OUT_OF_MEMORY on device 0
cuda: libcublasLt.so.13 / .so.12 not found (tried: ...); install the CUDA runtime or set TELVAX_CUBLASLT_PATH
cuda: cublasLtMatmul failed with CUBLAS_STATUS_NOT_SUPPORTED for f16 [16,64] x [64,32] on sm_120
std.tensor.to_host: adopted cuda pointers are carried without copy (call to_device first)
std.autograd: cannot mix host Tensor and device DeviceTensor in matmul; call to_device or to_host explicitly
std.onnx.from_tensor: expected a host Tensor, found a device tensor; call std.tensor.to_host first
```

### 8. Acceptance tests

#### (a) Server-compileable tests (no GPU, no CUDA driver)

Run on a 2 vCPU / 11 GB Linux server with `cargo test -p telvax_accel --features llvm` and `cargo test -p telvax_runtime --features cuda` plus a stand-in shared library `libtelvax_fake_cuda.so` exported by a test crate that implements the exact C-ABI table of section 2 (and a matching `libtelvax_fake_cublasLt.so`), loaded via `TELVAX_CUDA_PATH`/`TELVAX_CUBLASLT_PATH`:

1. **PTX emission and ABI**: all 11 existing kernels plus `partial_sum_f32`, `partial_dot_f32`, `combine_f32` and the `f16`/`bf16` elementwise/matmul kernels verify with LLVM 22 and contain `.target sm_80`, `.address_size 64`, the exact `.visible .entry <name>` signatures of section 3, no `atom.global.add.f32`, and no `fma.rn.f32` in `deterministic` mode. Compare `Ptx.kernels` against the launch table.
2. **Driver symbol resolution and launch recording**: `cuInit`, `cuDeviceComputeCapability`, `cuCtxCreate_v2`, `cuModuleLoadDataEx` (JIT option values, error log buffer), `cuModuleGetFunction`, `cuLaunchKernel` (grid/block, `kernelParams` byte layout for `u64`/`i32`/`f32`), `cuStreamSynchronize` counts, `cuMemAlloc_v2`/`cuMemFree_v2` byte accounting (allocated == freed after `Drop` and `tv_native_leave`), `cuMemcpyHtoD_v2` / `DtoH` / `DtoD` / `cuMemsetD32_v2` call counts.
3. **cuBLASLt descriptor recording**: verify `CUBLAS_COMPUTE_32F`, `FAST_ACCUM = 0`, `CUDA_R_32F/16F/16BF`, `transa/transb = CUBLAS_OP_N`, `lda = N`, `ldb = K`, `ldc = N`, `alpha = 1.0`, `beta = 0.0`, epilogue bias is a device pointer, workspace size and the passed `CUstream`; check that a missing `libcublasLt.so*` in `cublaslt` mode returns the named error while `deterministic` mode still launches PTX.
4. **Diagnostics with driver absent**: build without `cuda` → feature error; `libloading` failure with no `libcuda.so.1` → driver error and `telvax doctor` output (`CUDA driver: no`); `cuInit` returning `CUDA_ERROR_NO_DEVICE`, capability `sm_75`, `cuMemAlloc_v2` OOM with requested bytes, and JIT error log propagation each produce the exact named error of section 7.
5. **Deterministic contract tests**: run the cancellation-heavy vectors of `runtime/tests/accum_contract.rs` (`[1e16, 1, -1, -1e16, ...]`, lengths 127/128/129/255/256/257/383/384/513/4096) through the `partial_*` + `combine_f32` reference logic against `runtime/src/accum.rs` block totals; assert bit-identity and that `sum`, `mean`, `dot` and `matmul` agree.
6. **Autograd on the stand-in device**: a tiny `std.autograd`/`std.nn` forward+backward+`AdamW.step` program with `watch`/`Var` on device tensors; assert the recorded kernels are all device launches (no `cuMemcpyDtoH_v2` during forward/backward/step, exactly one on explicit `to_host`), zero `CudaBuffer`s are leaked after the frame exits, and mixed host/device operands raise the named error.
7. **Pointer-equality stand-in interop**: extend `runtime/tests/device_tensor.rs` with stand-in `__cuda_array_interface__` and CUDA DLPack capsules; adopted pointers round trip pointer-equal and are refused by kernels until `to_device` copies them via `cuMemcpyDtoD_v2`; Telvax `CudaBuffer` export reports the same `CUdeviceptr` as `device_ptr()`.

#### (b) RTX 5090 tests (NVIDIA hardware, sm_120)

One Linux x86_64 machine with an NVIDIA RTX 5090 (driver ≥ 570, CUDA 13, `libcuda.so.1` + `libcublasLt.so.13`), plus an optional Windows `nvcuda.dll` smoke check:

1. `telvax doctor` reports `CUDA driver: yes (... RTX 5090, sm_120)`, `cuBLASLt: yes`, and `--device cuda` initializes on device 0 with a non-null `CUcontext`/`CUstream`.
2. Every emitted PTX kernel (11 existing + new partial/combine/half kernels, both `sm_80` JIT and `sm_120` native) is launched on real device memory; output matches the interpreter within `1e-4` (`f32`), `2e-3` (`f16`) and `8e-3` (`bf16`) absolute/relative. In `deterministic` mode, `sum`/`mean`/`dot` and `matmul` on the cancellation vectors of test (a).5 are **bit-identical** to `runtime/src/accum.rs`.
3. `cublasLtMatmul` GEMM in `f32`/`f16`/`bf16` with FP32 accumulation (including batched GEMM, broadcast batch dims and bias/GELU epilogues) matches the interpreter and PyTorch `torch.matmul` on the same seeded inputs within the tolerances above; the cached heuristic algo id and workspace size are printed in the test report.
4. Pointer-equality DLPack round trips with PyTorch, JAX and CuPy CUDA tensors: adopted pointers are unchanged on `__dlpack__` / `__cuda_array_interface__` export; a Telvax `CudaBuffer` exported via `telvax.from_dlpack` / `torch.from_dlpack` / `from_dlpack` reports the same `CUdeviceptr`; no `cuMemcpyDtoH_v2` occurs during the round trip.
5. A tiny `std.nn`/`std.autograd` training step over `DeviceTensor` on the same seed as the CPU reference: loss, gradients and updated parameters agree within `1e-4` (`f32`) / `8e-3` (`bf16`); an instrumented copy counter records zero host transfers during forward+backward+optimizer step, with a transfer only at explicit `to_host`. `nvidia-smi` VRAM returns to baseline after `Drop` and per-call frame release.
6. Benchmarks on the same seeded batch: interpreter, CUDA PTX launcher, cuBLASLt mode and `std.onnx` CUDA EP (RFC 0038), reported in the implementation PR with no CI latency gate. `telvax build --emit device` / `--emit ptx` prints the kernels and transfers used and names unsupported constructs.

## Alternatives

* **Run everything through `wgpu` with Vulkan on NVIDIA (RFC 0038, #613).** Works today for forward `f32` but has no CUDA driver path for emitted PTX, no real `CUdeviceptr` for CUDA DLPack export, no cuBLASLt TensorCores, and no device autograd.
* **Depend on ONNX Runtime's CUDA EP (`ort/cuda`).** Inference only; no autograd, LoRA or SFT training, and ONNX Runtime's buffers stay ORT-owned.
* **Link the CUDA toolkit / CUDA Runtime (`cudart`) statically or dynamically at build time.** Breaks distribution of prebuilt binaries across CUDA minor versions and adds a toolkit requirement to every build; `dlopen` of `libcuda.so.1` + `libcublasLt.so*` follows RFC 0036/0038's capability model.
* **Use cuBLASLt for every GEMM and drop the `deterministic` PTX mode.** Faster, but TensorCore tile order does not implement the pairwise-128 contract of RFC 0050 / `runtime/src/accum.rs` and would make CPU/GPU bit-reproducibility impossible.
* **Implicitly copy adopted foreign pointers to host or into a Telvax buffer.** Simpler, but violates the no-silent-copy rule in `docs/guide/models.md` and silently changes ownership/device; RFC 0038 and #489 both require explicit transfers.
* **Add a `DeviceTensor` type to the language.** Would require new static types and checker rules for residency; the existing `tensor_unary` signature plus runtime `Value::Native` keeps RFC 0048 and RFC 0051 signatures unchanged.

## Open questions

* **Minimum driver / compute capability.** This RFC proposes `sm_80` for PTX (Ampere+) with JIT to the device's `sm_120` on an RTX 5090; should the supported floor be `sm_90` or `sm_120` for TensorCore half GEMM, and what minimum NVIDIA driver version is advertised in `telvax doctor`?
* **Fixed `sm_80` PTX vs device-matched `CU_JIT_TARGET`.** Emitting `sm_80` once maximizes module-cache reuse via JIT; emitting `sm_120` uses Blackwell instructions. Which is the default, and is `--sm` an explicit override only?
* **Numerical contract amendment.** Should RFC 0050 register a second named mode (`cublaslt-fixed-algo-v1`) so that `StepReport` can name a reproducible GEMM contract, or must all training runs use `deterministic`?
* **Stream/context sharing with `ort`.** Can `OnnxValue` device buffers be adopted into Telvax kernels safely by sharing the CUDA EP's context and stream, or should v1 keep an explicit `cuMemcpyDtoD_v2` boundary between ORT and Telvax?
* **Multi-GPU.** Is `cudaSetDevice` / per-device `CUcontext` map in v1, or deferred to a follow-up RFC? Adopted DLPack pointers already carry `device_id`.
* **Backend precedence.** With both `cuda` and `gpu` features compiled, should `TELVAX_DEVICE=cuda` be mandatory, or should any adopted CUDA pointer force the CUDA launcher even without the env var (as proposed)?
* **CUDA `f64` and half-precision adjoints.** `f64` device buffers and TensorCore-adjacent half kernels are deferred; confirm they are not needed for the first 3B SFT slice (RFC 0053).
* **Windows packaging.** Exact `nvcuda.dll` / `cublasLt.dll` lookup order and whether `tvpm` should ship a `cublaslt` capability for systems without a CUDA toolkit install.