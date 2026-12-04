# Serving experiment methodology

The full-model experiment complements the isolated normalization and KV-cache benchmarks. The published run uses Qwen/Qwen2.5-1.5B-Instruct, pinned model revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, on a Tesla T4.

## Reproduce

Open [Full-Model-Lab.ipynb](../Full-Model-Lab.ipynb) on a T4 runtime. The notebook embeds the same runner and streaming client used in the experiment. The default target is vLLM 0.10.2; SGLang is an additional target without published measurements. Engine installation requires network access and a compatible CUDA environment.

```bash
python -m experiments.serving_lab --install --engines vllm --concurrency 1 4 8 --requests 24 --repetitions 2 --max-tokens 64 --output results/vllm
```

## Design decisions

- FP16 on Turing; vLLM V0 with XFormers attention, eager execution and prefix caching disabled.
- A 1,024-token context limit, maximum 64 generated tokens, fixed revision and deterministic workloads.
- Four warm-up requests precede each engine sweep. Installation, download and startup are excluded from benchmark timing.
- Bounded worker pool for burst workloads; results are not steady-state service capacity estimates.
- Separate Python environments and a FastAPI compatibility pin isolate dependencies.
- Server-reported token usage is required for aggregate output throughput. Missing values are not estimated.
- TTFT and TPOT are client-observed streaming estimates. GPU telemetry is sampled device-wide, not exact allocator peak. Per-run tail percentiles are descriptive with only 24 requests.

See [results](full-model-t4-results.md) and the [six-run CSV](../examples/full-model-t4/summary.csv). The notebook export includes request-level data and diagnostic logs. This is not an official MLPerf submission.
