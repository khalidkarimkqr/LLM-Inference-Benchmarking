# Full-model serving: vLLM on Tesla T4

## Setup

- GPU: NVIDIA Tesla T4, 15,360 MiB, compute capability 7.5, driver 580.82.07.
- Model: `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- Engine: vLLM 0.10.2, FP16.
- Concurrency: 1, 4, 8; 24 measured requests per run, two runs per setting; maximum 64 generated tokens.
- All 144 measured requests succeeded, with complete server-reported token usage.

## Results

Each row below averages the two runs at that concurrency. The p95 columns are means of per-run percentiles, not pooled percentiles.

| Concurrency | Output tok/s | p95 TTFT (ms) | p95 TPOT (ms) | p95 service latency (ms) | Peak sampled GPU memory (MiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 48.81 | 65.07 | 23.97 | 1575.46 | 11435 |
| 4 | 183.94 | 96.26 | 23.39 | 1533.87 | 11435 |
| 8 | 320.13 | 197.75 | 25.08 | 1700.23 | 11435 |

The best individual run produced 343.59 output tokens/s. Mean aggregate throughput increased 6.56x from concurrency 1 to 8, while mean p95 TTFT rose from 65.07 to 197.75 ms. This is a serving throughput/latency trade-off, not a 6.56x single-request speedup or a change to vLLM's internals.

## Measurement details

TTFT is client-observed time to the first nonempty streamed text chunk. TPOT is an approximation based on the first and last text chunks and server-reported output token counts. GPU memory is sampled device-wide; this does not establish exact peak allocator consumption. With 24 requests per repetition, tail percentiles are descriptive rather than stable population estimates.

The two runs at concurrency 8 achieved 343.59 and 296.67 tokens/s respectively. Run-to-run variability warrants additional repetitions before drawing conclusions about production capacity.

## SGLang status

The initial SGLang attempt encountered a port conflict. Subsequent isolated Python 3.11 attempts failed dependency resolution: SGLang 0.5.4.post2 depends on flashinfer-python 0.4.1, which requires apache-tvm-ffi 0.1.0b15. Explicitly requesting this prerelease still failed in the tested package environment. No SGLang inference measurements were collected; no cross-engine performance claim is made.

The full-model run is separate from the earlier RMSNorm and KV-cache microbenchmarks and is not an official MLPerf result.
