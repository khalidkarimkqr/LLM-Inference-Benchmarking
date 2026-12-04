# Measured CUDA KV-cache benchmark

GPU: Tesla T4

| Prefix | Baseline (ms) | Static (ms) | Device speedup | Max error |
|---:|---:|---:|---:|---:|
| 128 | 5.778 | 6.855 | 0.84x | 0 |
| 512 | 5.942 | 6.930 | 0.86x | 0 |
| 2048 | 11.379 | 9.725 | 1.17x | 0 |
| 4096 | 22.482 | 18.533 | 1.21x | 0 |

Synthetic FP16 attention workload; not full-model serving. See JSON for raw samples and configuration.
