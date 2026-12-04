# Measured GPU experiments: NVIDIA Tesla T4

**Run:** 2026-12-04, user-executed Colab GPU notebook. Environment: Tesla T4 (15,360 MiB reported), NVIDIA driver 580.82.07, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0. Source files in the results archive match the repository kernels byte-for-byte. The uploaded raw timing samples were checked against the reported medians; these are not independently rerun measurements.

## Experiment 01 — KV-cache allocation

FP16, batch 1, eight attention heads, head dimension 64, 64 decode steps, three warmups and ten alternating measured repetitions per variant. Cache construction is excluded. CUDA event durations cover the decode loop; this is synthetic attention, not an LLM serving benchmark.

| Prefix tokens | Concatenation (ms) | Preallocation (ms) | Speedup | Latency change | Max attention error |
|---:|---:|---:|---:|---:|---:|
| 128 | 5.778 | 6.855 | 0.84x | +18.6% | 0 |
| 512 | 5.942 | 6.930 | 0.86x | +16.6% | 0 |
| 2,048 | 11.379 | 9.725 | 1.17x | -14.5% | 0 |
| 4,096 | 22.482 | 18.533 | 1.21x | -17.6% | 0 |

![CUDA decode latency](../examples/gpu-t4/gpu-latency.svg)

At 4,096 prefix tokens, preallocation lowers median decode latency by 17.6% (1.21x); append-only latency improves 1.45x. At 128 and 512 tokens, preallocation is slower. A plausible explanation is slice/copy and launch overhead dominating small workloads; this hypothesis has not been confirmed by profiling. Static capacity also trades flexibility for allocation savings. All tested attention outputs matched exactly. The logical byte counts are analytical rather than measured memory traffic.

## Experiment 02 — fused RMSNorm

4,096 rows, FP16 input/output, FP32 accumulation. The custom Triton kernel fuses normalization and weighting, autotuning warp counts. Both Triton and TorchInductor outputs are checked against eager PyTorch with rtol=0.02 and atol=0.02 before timing with Triton's `do_bench`.

| Hidden width | Eager (ms) | Inductor (ms) | Triton (ms) | Triton vs eager | Triton vs Inductor |
|---:|---:|---:|---:|---:|---:|
| 768 | 0.62109 | 0.05905 | 0.05461 | 11.37x | 1.08x |
| 1,024 | 0.73777 | 0.07566 | 0.07249 | 10.18x | 1.04x |
| 4,096 | 2.85768 | 0.31325 | 0.28528 | 10.02x | 1.10x |

The largest observed improvement was 11.37x (91.2% lower latency) against eager PyTorch at width 768. The custom kernel was only 1.04–1.10x faster than TorchInductor across the tested shapes. The comparison is implementation-level: Triton reuses a preallocated output, while eager and compiled paths allocate their outputs. It is not an allocation-matched kernel comparison. RMSNorm correctness assertions passed, but no exact maximum error or per-repetition timing samples were recorded for RMSNorm. Repeat independent runs and compare allocation-matched variants before asserting a general performance advantage.

## Reproduce

Run `GPU-Lab.ipynb` in Colab with a GPU runtime, or use:

```bash
python kernels/kv_cache.py --device cuda --dtype float16 --prefixes 128 512 2048 4096 --warmup 3 --repeats 10 --output results/kv-cache-gpu.json
python kernels/rmsnorm.py --rows 4096 --widths 768 1024 4096 --output rmsnorm-gpu.json
```

Raw evidence: [KV-cache samples](../examples/gpu-t4/kv-cache-gpu.json), [RMSNorm results](../examples/gpu-t4/rmsnorm-gpu.json), [environment](../examples/gpu-t4/environment.txt), [RMSNorm log](../examples/gpu-t4/rmsnorm-log.txt), and exact executed source snapshots in `examples/gpu-t4/`. Live vLLM/SGLang, standalone CUDA C++, CUTLASS, NCCL, MLPerf and cluster experiments remain unvalidated by this run.
