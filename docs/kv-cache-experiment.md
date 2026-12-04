# Experiment 01: KV-cache allocation and decode latency

## Question

Does preallocating the KV cache reduce decode-time copy overhead relative to repeated tensor concatenation?

## Implementation

The baseline calls `torch.cat` for K and V on every decode step. The optimized implementation allocates capacity once, writes the new key/value into a slice, and passes a view of the valid prefix to scaled dot-product attention. This isolates allocation and copy costs; it is not a replacement for a production paged-attention allocator.

## Measured CPU results

Single-threaded PyTorch 2.10.0+cpu, FP32, batch 1, 8 heads, head dimension 64, 64 decode steps; two warmups and seven alternating repetitions per variant. Median wall-clock time, excluding cache initialization.

| Prefix tokens | Baseline decode (ms) | Static cache decode (ms) | Speedup | Max output error |
|---:|---:|---:|---:|---:|
| 128 | 3.551 | 2.608 | 1.36x | 0 |
| 512 | 9.939 | 6.066 | 1.64x | 0 |
| 2048 | 81.792 | 16.862 | 4.85x | 0 |

![Measured CPU decode latency](kv-cache-cpu.svg)

## Interpretation

At a 2,048-token prefix, median decode time decreased from 81.79 ms to 16.86 ms (79.4% lower). The append-only microbenchmark improved 83.09x, but the complete attention loop improved 4.85x because attention computation still scales with context length. Both cache contents and attention outputs matched for these inputs. These measurements are from an isolated CPU workload; they do not establish end-to-end model serving speed or GPU speedup.

The static cache reserves its maximum capacity upfront, so it can waste memory on short or abandoned sequences. Dynamic batching and variable-length workloads require a separate allocator or paging strategy. The logical tensor write count is analytical, not measured memory-bus traffic.

## Reproduce on CUDA

Open `GPU-Lab.ipynb` in Google Colab, select a GPU runtime and run all cells, or run `python kernels/kv_cache.py --device cuda --dtype float16 --prefixes 128 512 2048 4096 --output results/kv-cache-gpu.json` on a machine with CUDA-enabled PyTorch. GPU timings are recorded separately, including synchronized CUDA-event durations, and validation runs before measurement. Measured results on Tesla T4 are available in the [GPU experiment report](gpu-t4-results.md), including short-prefix regressions.

Raw measurements: [cpu.json](../examples/kv-cache/cpu.json).
