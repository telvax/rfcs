# RFC: resumable training checkpoints and a reproducible 3B validation benchmark

* Status: draft
* Pull request: #54
* Implementation: (none yet)

## Summary

Define a resumable training checkpoint format for Telvax (weights/adapters, optimizer state, LR scheduler, step, epoch and RNG seed) and a public, reproducible benchmark that proves a 3B Qwen/Llama model can be fine-tuned and evaluated natively in Telvax.

## Motivation

`std.model.save` (`runtime/src/model.rs:274-388`) serializes values to Telvax-flavored safetensors with `__metadata__`, but has no notion of optimizer state or training progress: `NnOptimizer.slots` (`runtime/src/nn.rs:125-143`) lives only in memory and is not persisted. A run interrupted at epoch 1 of 2 cannot be resumed.

`/home/ubuntu/telvax-benchmarks` is a fraud-detection pipeline (Python small only in `results/aggregated/summary.json`; `implementations/mojo/` and `implementations/julia/` are empty), and the Telvax core has zero LLM tests. There is therefore no objective way to demonstrate that Telvax improves a 3B model.

## Design

* **Checkpoint API** (`runtime/src/checkpoint.rs`, `std.checkpoint`): `save(path, state)` and `load(path)` writing one or more safetensors files plus a JSON manifest with `telvax_version`, `step`, `epoch`, `rng_seed`, `scheduler_state`, `optimizer_slots` (AdamW moment estimates) and `git_commit`. `load` restores a run bit-for-bit on the same hardware and dtype; incompatible versions produce a named error.
* **Evaluation API** (`std.eval` / `telvax eval`): perplexity on a tokenized held-out split, exact-match/accuracy on labeled prompts, and rubric-based response scoring with a fixed prompt set; generation latency p50/p95, TTFT and tokens/s.
* **Benchmark spec** (`benchmarks/llm-3b/`): train and eval datasets strictly separated; four arms -- (1) base Qwen 2.5 3B / Llama 3.2 3B, (2) base + LoRA BF16, (3) base + QLoRA NF4, (4) PyTorch + PEFT reference on the same seed/data for quality calibration. Report perplexity, accuracy, qualitative response samples, latency, tokens/s, peak VRAM (`nvidia-smi`), training wall time and FLOPs/token. CI runs a small-model smoke test; the 3B run is documented with exact hardware, commands and checksums.
* **Hardware prerequisite**: NVIDIA GPU with >= 24 GB VRAM for LoRA BF16 (>= 16 GB for QLoRA NF4); the current Linux ARM CI host (2 cores, 11 GiB RAM, no GPU) can only run unit/smoke tests.

## Alternatives

* Keep `std.model.save` and let each program store ad-hoc fields: no resume guarantee, no optimizer restoration.
* Rely on training loss alone: does not measure generalization or serving performance.
* Benchmark only against ONNX inference: does not exercise the training path this roadmap adds.

## Open questions

* Maximum single checkpoint shard size and sharding policy for 3B+ models.
* Dataset hosting and license for the benchmark (public subsets only; no bundled model weights).
* Whether `telvax eval` should support semantic/LLM-judge scoring or stay deterministic (exact match + perplexity) in v1.
* GPU runner and cadence for CI (self-hosted RTX 3090/4090 vs manual benchmark runs).
