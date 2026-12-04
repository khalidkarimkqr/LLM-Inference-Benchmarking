# InferBench | LLM Inference Benchmarking

A research-oriented harness for measuring streaming LLM serving performance and testing GPU kernel optimizations. It separates client-side load generation from model serving, records per-request timings and token usage, and exports reproducible reports rather than relying on a single throughput number.

**Status:** CPU benchmark client and local HTTP fixture tested; KV-cache and Triton RMSNorm experiments measured on an NVIDIA Tesla T4. End-to-end vLLM serving measured on Tesla T4; SGLang, standalone CUDA C++, NCCL, cluster jobs and CUTLASS integration remain unvalidated. This repository is an AI-assisted implementation, not an upstream vLLM contribution or an official MLPerf submission.

## Architecture

```mermaid
flowchart LR
    A[Seeded workload] --> B[Arrival scheduler]
    B --> C[Bounded worker pool]
    C --> D[OpenAI-compatible SSE client]
    D --> E[vLLM or SGLang]
    D --> F[Local HTTP fixture]
    D --> G[Per-request timings and usage]
    G --> H[JSON and Markdown reports]
    I[CUDA / Triton / NCCL probes] --> J[GPU measurements]
```

## Quick start (no GPU required)

Python 3.10+; the client uses only the standard library.

```bash
python -m venv .venv
source .venv/bin/activate # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
python -m inferbench run --engine mock --requests 32 --concurrency 4 --output results/mock.json
pip install pytest
python -m pytest -q
```

Run a concurrency sweep from Bash:

```bash
bash scripts/sweep.sh
```

The mock endpoint returns scripted SSE chunks and synthetic token counts. It is useful for validating the HTTP client, not estimating model or GPU performance. An actual CPU fixture sweep is included under [`examples/mock-run`](examples/mock-run/comparison.md).

## Live inference

Install vLLM or SGLang in separate environments using their official installation instructions. Choose a model supported by your engine and GPU memory (for example, `Qwen/Qwen2.5-0.5B-Instruct`). Record engine versions, model revision, GPU, driver and launch arguments. Use a different terminal for the client.

```bash
export MODEL=Qwen/Qwen2.5-0.5B-Instruct
# Engine environment: vLLM
bash scripts/launch_engine.sh vllm
# Client environment
python -m inferbench run --engine vllm --model "$MODEL" --requests 64 \
  --words 128 --max-tokens 32 --concurrency 8 --output results/vllm.json
```

Stop the first engine and run `bash scripts/launch_engine.sh sglang` in its own environment. Repeat the client command with `--engine sglang --output results/sglang.json`. Compare:

```bash
python -m inferbench compare results/vllm.json results/sglang.json --output results/comparison.md
```

For API authentication, set `INFERBENCH_API_KEY` in the client environment; do not commit secrets. The default endpoints are local. Never benchmark a third-party endpoint without permission.

### Load model and metrics

- `--rate 0`: all requests are offered at once, limited by the worker pool. A positive rate generates seeded Poisson arrivals.
- `--shared-prefix`: fraction of prompt words reused across requests; useful for prefix cache experiments. Word count is **not** tokenizer count.
- TTFT: time from worker start to first nonempty streamed text chunk, including HTTP/network and server work. Not a GPU-only measure.
- TPOT: approximate elapsed time between first and last text chunks divided by reported completion tokens minus one. Chunks may contain multiple tokens; missing usage produces null, not a guessed token count.
- End-to-end latency includes client-side queuing; service latency excludes that queue. Goodput counts successful requests meeting the TTFT and end-to-end SLOs.
- Output throughput uses server-reported completion tokens divided by measured wall time; missing usage suppresses aggregate throughput. Failed requests are retained separately.

See [methodology](docs/methodology.md) for experimental controls and [GPU experiments](docs/gpu-experiments.md) for profiling, parallelism and kernel workflows.

## Measured optimization: KV-cache allocation

Repeated `torch.cat` grows and copies the KV cache every decode step. A preallocated cache writes only new entries and exposes the valid prefix as a view. In a **measured CPU** attention microbenchmark (not full-model inference), preallocation reduced median decode time from 81.79 ms to 16.86 ms at a 2,048-token prefix (4.85× faster, zero observed output error). See the [experiment report](docs/kv-cache-experiment.md) for all configurations, limitations, and raw samples.

![Measured CPU KV-cache latency](docs/kv-cache-cpu.svg)

**No local GPU?** Upload [GPU-Lab.ipynb](GPU-Lab.ipynb) to [Google Colab](https://colab.research.google.com/), select a GPU runtime, and run all cells. It exports CUDA measurements, correctness checks, environment details, and a chart. GPU access is subject to availability. The measured Tesla T4 run is included below.

## Measured NVIDIA Tesla T4 results

FP16 microbenchmarks collected on a Colab T4 runtime on December 4, 2026:

| Experiment | Baseline | Optimized | Observed speedup |
|---|---:|---:|---:|
| RMSNorm, 4,096 rows × 768, eager vs Triton | 0.62109 ms | 0.05461 ms | 11.37x |
| RMSNorm, 4,096 rows × 768, Inductor vs Triton | 0.05905 ms | 0.05461 ms | 1.08x |
| KV-cache + attention, 4,096-token prefix, 64 steps | 22.482 ms | 18.533 ms | 1.21x |

The fused RMSNorm implementation passed reference tolerance checks; KV-cache attention outputs matched exactly. Preallocation regressed at short prefixes, and the RMSNorm comparison includes output allocation differences. These are isolated workloads, not full-model throughput improvements. See the [GPU experiment report](docs/gpu-t4-results.md) for the complete results, negative findings, methodology and limitations. Raw GPU JSON, environment information and executed source snapshots are in [`examples/gpu-t4/`](examples/gpu-t4/).

## Full-model serving results

Qwen2.5-1.5B-Instruct served through vLLM 0.10.2 on Tesla T4 completed all 144 measured requests. Mean aggregate output throughput increased from 48.81 to 320.13 tokens/s (6.56x) as concurrency increased from 1 to 8, with mean p95 TTFT rising from 65.07 to 197.75 ms. The peak individual run reached 343.59 tokens/s. SGLang installation remains blocked by an unavailable package dependency, so no cross-engine comparison is reported.

See the [full-model experiment report](docs/full-model-t4-results.md) and [six-run summary CSV](examples/full-model-t4/summary.csv) for the measurements and limitations.

![Measured throughput and TTFT by concurrency](docs/full-model-t4.svg)

Run the [full-model notebook](Full-Model-Lab.ipynb) to reproduce the vLLM sweep. The standalone [experiment runner](experiments/serving_lab.py) also supports SGLang as a separate target; the published measurements cover vLLM only. See [serving methodology](docs/full-model-serving.md) for the setup and controls.

## GPU performance lab

With a compatible CUDA toolkit, PyTorch and Triton:

```bash
python kernels/rmsnorm.py --widths 768 1024 4096 8192 --output rmsnorm.json
cmake -S kernels -B build -DCMAKE_CUDA_ARCHITECTURES=80 # example: A100; adapt to GPU
cmake --build build --config Release
./build/row_sum 4096 4096
# Multi-GPU node, with NCCL-enabled PyTorch:
torchrun --standalone --nproc-per-node=2 kernels/nccl_probe.py
```

The RMSNorm benchmark compares eager PyTorch, TorchInductor (`torch.compile`) and an autotuned fused Triton kernel, checking outputs against the reference before measuring. The CUDA C++ reduction uses coalesced loads, warp shuffles, shared-memory partial reductions and stream-ordered CUDA events. The NCCL probe measures all-reduce latency across ranks. The CUTLASS script invokes an existing upstream profiler; it does not claim to implement CUTLASS kernels.

## Design decisions

- **Keep the load generator separate from the serving engine.** Both engines expose an OpenAI-compatible streaming endpoint, so the same request scheduler and timing code can be used for each. This avoids mixing engine-specific client behavior into the comparison.
- **Record individual requests, not just averages.** Queue delay and tail latency matter under concurrency. Keeping raw timings also makes it possible to recalculate metrics without rerunning the workload.
- **Compare against two RMSNorm baselines.** Eager PyTorch shows the benefit of fusion; TorchInductor provides a more competitive compiled baseline. The latter comparison is much closer, so the 11.37x figure should not be interpreted as a speedup over compiled inference.
- **Test cache allocation across sequence lengths.** Preallocation reduces copying at long prefixes, but the short-prefix regression shows why it is worth measuring a range of shapes rather than reporting only the best case.
- **Keep correctness separate from timing.** Check reference outputs before measuring; preserve the configuration and raw samples alongside the summary so the experiment can be repeated.

## Repository map

| Path | Purpose |
|---|---|
| `inferbench/` | Workload generator, SSE parser, concurrent HTTP client, metrics, CLI |
| `tests/` | CPU unit and integration tests, including real HTTP fixture |
| `kernels/` | Triton RMSNorm, CUDA row reduction and NCCL probe |
| `scripts/` | Concurrency sweep, engine launcher, Slurm and CUTLASS wrappers |
| `deploy/` | Docker client and Kubernetes Job template |
| `docs/` | Reproduction methodology and GPU experiment matrix |
| `examples/` | CPU mock reports, CPU KV-cache and measured T4 microbenchmarks |
| `.github/workflows/` | CPU test and fixture sweep CI |

## Deployment

```bash
docker build -f deploy/Dockerfile -t inferbench:local .
docker run --rm inferbench:local
# On Slurm, activate the engine environment and adjust site-specific GPU directives:
export MODEL=Qwen/Qwen2.5-0.5B-Instruct
sbatch scripts/slurm_benchmark.sh
```

The Kubernetes Job is a client template; an inference service, suitable image distribution and results PVC must be supplied. It is not a complete GPU cluster installer. Docker, Slurm and Kubernetes execution have not been validated in the development environment. The two GPU microbenchmarks above were run externally on a T4.

## References

- [vLLM server CLI](https://docs.vllm.ai/en/stable/cli/serve/)
- [SGLang documentation](https://docs.sglang.ai/)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
- [MLCommons inference benchmarks](https://github.com/mlcommons/inference)

## Limitations and next steps

Repeat GPU microbenchmarks across independent sessions and collect live inference data before drawing system-level conclusions. Record engine launch configurations and model revisions, add confidence intervals across independent repetitions, validate tokenizer usage, and run official MLPerf LoadGen and accuracy rules if pursuing comparable MLPerf results. This project is a standalone harness, not a modification to vLLM/SGLang, a submitted MLPerf result, or a claimed upstream contribution. License selection is left to the repository owner.
