# RFC: resumable training checkpoints and a reproducible 3B validation benchmark

* Status: implemented
* Pull request: #54
* Issues: telvax/telvax#629, telvax/telvax#630
* Related: RFC 0048 (dtypes/accumulation), RFC 0050 (deterministic reductions), RFC 0051 (optimizer state), RFC 0052 (HF models), RFC 0053 (LoRA/QLoRA/SFT)
* Implementation: telvax/telvax#660 (`ece2a8b`); four-arm 3B benchmark specification and harness only, real 3B results deferred to GPU hardware

## Summary

Define a versioned, integrity-checked resumable checkpoint format (`std.checkpoint`) that stores
parameters/adapters, AdamW optimizer slots and FP32 master weights, scheduler state, step/epoch
and `std.random.Generator` RNG state, plus deterministic evaluation APIs (`std.eval`, `telvax
eval`) and the `benchmarks/llm-3b/` specification. CPU tiny-model fixtures are the CI acceptance
gate; the real 3B four-arm validation is explicitly deferred to >= 24 GB NVIDIA GPU hardware.

## Motivation

`std.model.save` (`runtime/src/model.rs:274-388`) serializes values to Telvax-flavored
safetensors with `__metadata__`, but has no notion of optimizer state or training progress:
`NnOptimizer.slots` (`runtime/src/nn.rs:125-143`) lives only in memory and is not persisted. A run
interrupted at epoch 1 of 2 cannot be resumed, and no persisted RNG state means dropout, shuffling
and sampling cannot be reproduced.

`/home/ubuntu/telvax-benchmarks` currently benchmarks only a fraud-detection pipeline (Python
small only in `results/aggregated/summary.json`; `implementations/mojo/` and
`implementations/julia/` are empty), and the Telvax core has zero LLM tests. There is therefore no
objective way to demonstrate that Telvax improves a 3B model.

## Design

### 1. Checkpoint API (`runtime/src/checkpoint.rs`, `std.checkpoint`)

```text
std.checkpoint.State::new(params: Map[Text, Tensor],
                          optimizer: std.optim.Optimizer? = None,
                          schedule: std.optim.Schedule? = None,
                          rng: std.random.Generator? = None,
                          step: Int = 0, epoch: Int = 0,
                          meta: Map[Text, Text] = {{}}) -> State
std.checkpoint.save(dir: Text, state: State, force: Bool = false) -> Result[(), Text]
std.checkpoint.load(dir: Text) -> Result[State, Text]
std.checkpoint.State::step(state: State) -> Int
std.checkpoint.State::epoch(state: State) -> Int
std.checkpoint.State::params(state: State) -> Map[Text, Tensor]
std.checkpoint.State::optimizer(state: State) -> Result[std.optim.Optimizer, Text]
std.checkpoint.State::schedule(state: State) -> Result[std.optim.Schedule, Text]
std.checkpoint.State::rng(state: State) -> Result[std.random.Generator, Text]
std.checkpoint.State::meta(state: State) -> Map[Text, Text]
```

`State::new` snapshots tensor values, the optimizer's flat FP32 state map (`m`, `v`, `master`,
`step` from RFC 0051), the schedule's kind/parameters and current step, and the 4×`u64`
xoshiro256** state of `std.random.Generator` (RFC 0048). It is a pure value: mutating the
optimizer or RNG afterwards does not mutate the snapshot.

### 2. On-disk layout and integrity contract

A checkpoint is a directory written atomically (to `<dir>.tmp-<pid>`, fsynced, then renamed) with
deterministic shard assignment in sorted key order so identical states produce identical bytes:

* `checkpoint.json` — UTF-8 manifest, 2-space indent, lexicographically sorted keys:
  ```json
  {
    "format": "telvax-checkpoint",
    "version": 1,
    "telvax_version": "1.2.0",
    "git_commit": "f97e7a37",
    "created_at": "2026-12-22T00:00:00Z",
    "step": 100,
    "epoch": 1,
    "seed": 0,
    "rng": {"algorithm": "xoshiro256**", "state": [0, 0, 0, 0]},
    "dtype": "bf16",
    "shards": [{"file": "params-00001-of-00002.safetensors", "tensors": ["..."], "byte_size": 0, "sha256": "<hex>"}],
    "optimizer": {
      "kind": "AdamW", "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
      "weight_decay": 0.0, "loss_scale": 1.0, "master_weights": true,
      "shards": [{"file": "opt-00001-of-00001.safetensors", "tensors": ["m:wq", "v:wq", "master:wq", "step"], "byte_size": 0, "sha256": "<hex>"}]
    },
    "scheduler": {"kind": "CosineSchedule", "total_steps": 1000, "min_lr": 0.0, "warmup_steps": 50, "base_lr": 0.0002, "step": 100},
    "meta": {"base_model_sha256": "<hex>", "data_sha256": "<hex>", "command": "telvax finetune ..."}
  }
  ```
* Parameter shards `params-0000N-of-0000M.safetensors` use the standard HF safetensors format
  (RFC 0052 `load_safetensors` reader; no Telvax `__metadata__` requirement), default maximum
  shard size `2 GiB`. Each tensor keeps its exact in-memory dtype (`bf16`, `f16`, `f32`, `f64`)
  and shape; no conversion on save or load.
* Optimizer slot shards `opt-0000N-of-0000M.safetensors` hold FP32 tensors only, keyed as
  `<slot>:<param_name>` plus a scalar `step`; omitted when `optimizer = None`.
* When the state contains LoRA adapters (RFC 0053), `adapter_model.safetensors` and
  `adapter_config.json` are also written so the directory can be consumed directly by
  `std.lora.load_adapter` or Python PEFT.
* On load, verify `format == "telvax-checkpoint"`, `version == 1`, every shard's SHA-256 and
  byte size, absence of duplicate/missing keys, optimizer slots against parameter names, and
  scheduler compatibility with the optimizer's `base_lr`.

Numerical and reproducibility rules:

* Resume **on the same hardware, dtype, seed and Telvax version** reproduces bit-identical
  parameters, optimizer slots, scheduler LR, RNG state and next-step outputs. This relies on the
  deterministic pairwise-128 accumulation contract of RFC 0048/0050 for CPU execution.
* Across different hardware/BLAS backends (e.g. CPU -> CUDA), the checkpoint is semantically
  identical (same tensors, shapes, dtypes, step, epoch, RNG) but bit-identity is not promised;
  GPU step parity is bounded by `1e-4` (f32) and `8e-3` (bf16).

Errors:

```text
std.checkpoint.save: unsupported format version 2; this runtime supports version 1
std.checkpoint.save: refusing to overwrite checkpoint at step 200 with older step 150; pass force = true
std.checkpoint.load: checkpoint.json not found in `/path/to/ckpt`
std.checkpoint.load: checksum mismatch for `params-00001-of-00002.safetensors`: expected <hex>, got <hex>
std.checkpoint.load: `optimizer.slots` is missing `m:wq` required by parameter `wq`
std.checkpoint.load: RNG algorithm `pcg64` is unsupported; expected `xoshiro256**`
std.checkpoint.load: scheduler base_lr 2e-4 differs from optimizer base_lr 3e-4
std.checkpoint.State::optimizer: state has no optimizer (saved with optimizer = None)
```

### 3. Evaluation API (`std.eval`, `telvax eval`)

```text
std.eval.perplexity(model: CausalLM, dataset: EncodedDataset, batch_size: Int) -> Float
std.eval.exact_match(model: CausalLM, prompts: List[Text], references: List[Text],
                     generate_opts: GenerateOptions, seed: Int = 0) -> Float
std.eval.latency(model: CausalLM, tokenizer: std.tokenize.Tokenizer,
                 prompts: List[Text], generate_opts: GenerateOptions,
                 warmup: Int = 3, runs: Int = 20) -> LatencyReport
```

* `perplexity` is `exp(sum(shifted NLL over labels != -100) / count(labels != -100))`, using the
  same causal shifted cross-entropy and `f32` accumulation as RFC 0052, in `batch_size` batches
  with no padding effect on the mean (`-100` masked). Non-finite logits or zero non-masked tokens
  raise `std.eval.perplexity: non-finite logits in batch 3` /
  `std.eval.perplexity: no supervised tokens in dataset`.
* `exact_match` compares generated text to the reference after whitespace collapse and
  lowercasing (the documented normalization); deterministic if greedy
  (`temperature = 1.0, top_p = 1.0, top_k = 0`) or a fixed `seed` is used.
* `LatencyReport` has `p50_ms`, `p95_ms`, `ttft_ms` (time to first token, median), and
  `tokens_per_s` (generated tokens / total generation seconds); `warmup` and `runs` are
  recorded in the report.
* CLI: `telvax eval --base <dir> [--adapter <dir>] --data <eval.jsonl> [--batch-size 4]
  [--seed 0] [--out <report.json>]` writes a JSON report containing all metrics plus the
  command, model checksum and data checksum. No Python/PyTorch at runtime.

### 4. Reproducible 3B benchmark specification (`benchmarks/llm-3b/`)

Run on `Qwen/Qwen2.5-3B` or `meta-llama/Llama-3.2-3B` with strictly separated train and eval
splits recorded by SHA-256 in `benchmarks/llm-3b/manifest.json`; no eval prompt may occur in
train. Four arms share the same seed, tokenizer, data, `max_seq_len`, optimizer and LR schedule:

1. `base` — unmodified checkpoint, eval only.
2. `lora-bf16` — BF16 base + LoRA `r=16, alpha=32, dropout=0.05` (RFC 0053).
3. `qlora-nf4` — NF4 block-64 + double quantization + BF16 compute + LoRA (RFC 0053).
4. `pytorch-peft-reference` — PyTorch + PEFT + bitsandbytes LoRA on the same seed/data for
   quality calibration.

Every arm records: held-out perplexity, exact-match/accuracy on labeled prompts, qualitative
samples on a fixed prompt set, latency p50/p95, TTFT, tokens/s, peak VRAM (`nvidia-smi` sampled
every 100 ms during training and generation), training wall time, FLOPs/token (documented formula
`6 * active_params` for a training step and `2 * active_params` for generation), exact commands,
hardware/software versions (GPU, driver, CUDA, Telvax commit, Python/PyTorch/PEFT versions), and
model/dataset URLs with SHA-256 checksums. Results are committed to
`benchmarks/llm-3b/results/`.

Acceptance for the 3B run: base vs LoRA shows measurable held-out perplexity and quality
improvement; adapter reload reproduces the trained logits and metrics; checkpoint resume
reproduces the uninterrupted run bit-identically on the same hardware; Telvax LoRA is within 1%
relative held-out perplexity and `0.01` absolute accuracy of the PyTorch+PEFT reference.

Hardware prerequisite: NVIDIA GPU with >= 24 GB VRAM for LoRA BF16 (>= 16 GB for QLoRA NF4). The
Linux ARM CI host (2 cores, 11 GiB RAM, no GPU) runs only the tiny-model tests below; the full 3B
run is a documented manual/scheduled GPU job (RFC 0049, #621, #630), never a CI gate.

### 5. Acceptance tests (CPU tiny-model fixtures)

Using the tiny synthetic Qwen2/Llama checkpoint and 8-record SFT / 4-record held-out eval splits
from RFC 0052 and RFC 0053, no real 3B weights:

1. `State::new` + `save`/`load` round trip at `step = 3, epoch = 0` with AdamW slots, cosine
   schedule and xoshiro256** RNG: manifest schema and checksums verified, zero missing keys,
   exact dtype/shape preservation, `optimizer`/`schedule`/`rng` accessors restore expected values.
2. Resume parity: run 6 AdamW steps uninterrupted vs save at step 3 + `load` + 3 more steps ->
   bit-identical parameters, FP32 master weights, `m`/`v` slots, LR and RNG state, in both `f32`
   and `bf16` (with FP32 master weights) and with seeded dropout/shuffle.
3. Integrity/error tests: version 2 manifest, corrupted shard checksum, missing `m:<param>` slot,
   unsupported RNG algorithm, scheduler/optimizer `base_lr` mismatch, overwrite of a newer step
   without `force`, missing `checkpoint.json`, and no leftover partial directory after a failed
   write.
4. `std.eval.perplexity` matches an explicit NLL calculation on the tiny eval split;
   `exact_match` matches hand-computed scores on 4 canned prompts for greedy and seeded sampling;
   `LatencyReport` fields and `p50`/`p95`/`TTFT`/`tokens_per_s` math verified on canned timings;
   `telvax eval` JSON report matches library calls.
5. Benchmark harness dry run on the tiny CPU fixture: all four arm configurations execute (base,
   LoRA, QLoRA, reference-formula), `manifest.json` with checksums and a results JSON are
   produced, and the report schema passes validation. No GPU or 3B metrics are asserted.
6. Explicitly deferred to GPU hardware: real 3B checkpoint loading, four-arm training and
   evaluation, VRAM/latency numbers, PyTorch+PEFT quality parity, and CUDA checkpoint resume
   (RFC 0049/#621, #630).

## Alternatives

* **Keep `std.model.save` and let each program store ad-hoc fields**: no resume guarantee, no optimizer restoration, no integrity checks.
* **Store one giant safetensors file with custom `__metadata__` keys**: breaks HF tooling, makes 3B checkpoints hard to shard/stream, and hides optimizer tensors from standard loaders.
* **Rely on training loss alone**: does not measure generalization or serving performance.
* **Benchmark only against ONNX inference**: does not exercise the training path this roadmap adds.

## Open questions

* Maximum single checkpoint shard size and sharding policy for 3B+ models (`2 GiB` default chosen here).
* Dataset hosting and license for the benchmark (public subsets only; never bundle model weights in the repo).
* Whether `telvax eval` should support semantic/LLM-judge scoring or stay deterministic (exact match + perplexity) in v1.
* GPU runner and cadence for CI (self-hosted RTX 3090/4090 vs manual benchmark runs).
* Should `checkpoint.json` embed the full command line and environment or only a `meta` map supplied by the caller, to avoid leaking paths/secrets?