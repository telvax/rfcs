# RFC: CUDA host launcher and device-resident training kernels

* Status: draft
* Pull request: #49
* Implementation: (none yet)

## Summary

Give Telvax a real CUDA execution path: dynamically load `libcuda.so.1` and `libcublasLt.so`, launch the PTX kernels that `compiler/accel/src/ptx.rs` already emits, expose a runtime-owned device buffer to `DeviceTensor` and `std.tensor`, and make the differentiable operations run on that buffer. This completes RFC 0038 and issue #592, which cover ONNX providers and `wgpu` kernels but not a CUDA host launcher.

## Motivation

* `compiler/accel/src/ptx.rs:4` describes `cuModuleLoadData` + `cuLaunchKernel` in a comment only; `ptx.rs:196-243` emits 11 verified `f32` kernels via LLVM 22 NVPTX and `cargo test -p telvax_accel --features llvm` passes (`every_kernel_verifies_and_lowers_to_ptx`), but `docs/design/status.md:49,51` states explicitly: *"it has never been executed on an NVIDIA GPU and there is no CUDA host launcher"*.
* `telvax-gpu/runtime/src/device_tensor.rs:182-190` carries a foreign CUDA/DLPack pointer without copy but refuses kernels and `to_host` on it: *"`{op}` needs a Telvax-allocated device buffer"*.
* `wgpu` kernels (`Metal`, `Vulkan`, `DX12`) are real and fast -- 34.63 ms vs 182.05 ms interpreter on an RTX 1000 Ada (`docs/design/status.md:50`) -- but they are forward-only `f32` and `std.nn` never touches `DeviceTensor` (0 occurrences of `DeviceTensor` in `runtime/src/nn.rs`).

Without this, no Telvax training loop can use an NVIDIA GPU at all.

## Design

* **Dynamic driver layer** (`runtime/src/cuda_launcher.rs`, optional `cuda` feature): `dlopen("libcuda.so.1")` / `libcublasLt.so.12`, resolving `cuInit`, `cuDeviceGet`, `cuCtxCreate_v2`, `cuModuleLoadData`, `cuModuleGetFunction`, `cuLaunchKernel`, `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuStreamCreate`, `cuStreamSynchronize`. No build-time CUDA toolkit dependency; prebuilt binaries keep working, and `telvax doctor` reports `CUDA driver: yes/no`.
* **PTX execution**: `telvax build --emit ptx --sm sm_80` output is loaded through `cuModuleLoadData` and launched with grid/block sizes derived from tensor shape; cache compiled modules per `(sm, kernel)` pair. Reuse LLVM 22 NVPTX emission and extend it for `bf16`/`f16` GEMM with FP32 accumulate.
* **GEMM**: prefer `cuBLASLt` for `matmul` (`f32`, `f16`, `bf16`, FP32 accumulate, epilogue bias/GELU); fall back to emitted PTX kernels for elementwise/softmax/reductions.
* **Buffer ownership**: `DeviceTensor` owns a `cuMemAlloc` allocation with an explicit `to_host`/`to_device` transfer; foreign DLPack/`cuda_array_interface` pointers remain zero-copy *carried* values and are rejected by kernels until explicitly uploaded, consistent with `docs/guide/models.md:184-194`. A `Drop` impl frees the allocation; per-call frames (`runtime/src/native_alloc.rs`) bound lifetime.
* **Autograd on device**: tape values and gradients stay on the device; `backward` dispatches to the same CUDA kernels; only loss scalars cross to the host.
* **Errors**: missing driver / unsupported SM / out-of-memory errors name the capability, device and requested bytes, with a hint to `telvax doctor`.
* **Tests**: PTX kernel output matches interpreter on RTX hardware (tolerance `1e-4` `f32`, `1e-2` `bf16`); pointer-equality DLPack round trips with PyTorch/JAX; `nvidia-smi` VRAM returns to baseline after `to_host`/`Drop`; training step on device matches CPU `std.nn` reference; benchmark vs interpreter and `std.onnx`.

## Alternatives

* Run everything through `wgpu` with Vulkan on NVIDIA: works today for forward `f32` but does not give a CUDA driver path for existing PTX output, DLPack CUDA interop or cuBLASLt TensorCores.
* Depend on ONNX Runtime's CUDA EP: inference only, no autograd or LoRA training.
* Link the CUDA toolkit statically at build time: breaks distribution of prebuilt binaries across driver versions.

## Open questions

* Minimum supported CUDA driver / compute capability (`sm_80`?).
* Async stream and synchronization points between the interpreter, `std.onnx` and native code.
* Multi-GPU (`cudaSetDevice`) in v1 vs a later RFC.
* `wgpu` and CUDA backend selection when both are available (`TELVAX_DEVICE` or explicit `to_device`).
