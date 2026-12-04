# GPU experiments and deployment notes

The matrix below describes experimental designs; RMSNorm and KV-cache microbenchmarks have measured T4 results in the [GPU report](gpu-t4-results.md). Other rows remain proposed experiments. Engine-specific flags change across releases: inspect `vllm serve --help` or `python -m sglang.launch_server --help` and use the documentation matching the installed version. Retain a copy of the exact launch command and server logs alongside each report.

| Experiment | Control | Change | Inspect |
|---|---|---|---|
| Prefix caching | No shared prefix | 50–90% shared prefix; cache on/off | TTFT, cache hits |
| Speculative decoding | Same target model | Compatible draft model and speculative configuration | TPOT, acceptance rate, throughput |
| CUDA Graphs | Eager execution | Graph capture/replay when supported | Launch overhead, memory |
| Tensor parallelism | TP=1 | TP=2/4 on matching devices | NCCL latency, throughput |
| Pipeline parallelism | PP=1 | PP>1 for large model | Stage bubbles, throughput |
| Data parallelism | One replica | Multiple replicas and load balancing | Goodput and tail latency |
| Expert parallelism | MoE baseline | Supported expert distribution | All-to-all and imbalance |
| Prefill/decode split | Unified server | Separate pools and supported KV transfer backend | TTFT, TPOT, transfer cost |
| RMSNorm | Eager PyTorch | Inductor / Triton | Correctness, kernel ms |
| Reduction | CUDA row sum | Different row widths | Effective bandwidth |
| GEMM | Upstream CUTLASS profiler | Different supported shapes/layouts | Profiler output |

Example vLLM TP run (two GPUs required): `TP=2 bash scripts/launch_engine.sh vllm`. For other launch modes, use the installed engine documentation and pass supported flags through the launcher. Multi-node and disaggregated inference require separate infrastructure and are not automatically deployed by this repository.

## Profiling

```bash
nsys profile --trace=cuda,nvtx,osrt -o reduction ./build/row_sum 4096 4096
ncu --set basic -o reduction ./build/row_sum 4096 4096
```

Review kernel duration, DRAM throughput, occupancy, warp stalls and launch overhead. Use the unprofiled CUDA event timings for performance comparisons. The row sum code calculates effective bandwidth from input and output size, not measured DRAM traffic. RMSNorm timings include per-call allocation for eager/compiled paths; the Triton path reuses an output buffer, so interpret these as implementation-level timings, not a pure kernel comparison.

## Container isolation

On a Linux host with Docker and NVIDIA Container Toolkit, CPU and memory limits are enforced through cgroups; GPU visibility is configured via the GPU device runtime, not an ordinary CPU/memory cgroup quota. Inspect with `docker inspect` and `/proc/self/cgroup`. For example, `docker run --rm --cpus=2 --memory=2g --gpus device=0 <compatible-cuda-image> nvidia-smi`. The included Dockerfile is a CPU client image. Kubernetes GPU scheduling needs a device plugin and GPU resource requests on the engine pods; the client Job does not request a GPU.

Containerd/CRI-O and CRIU checkpoint/restore experiments are future work, particularly GPU context restoration, which is not guaranteed by standard CRIU. No checkpointing results are claimed.
