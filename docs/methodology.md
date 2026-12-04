# Experimental methodology

## Question

How do serving configuration and offered load affect latency, throughput and SLO-constrained goodput? A separate kernel lab examines whether fusion and reduction strategies improve device-side execution.

## Controlled variables

Record GPU model/count, clocks and power limits, driver/CUDA versions, engine versions or git SHAs, model revision, precision, tensor/pipeline/data parallelism, request arrival rate, concurrency, context limits, cache state, output lengths and seeds. Keep sampling parameters, model and workloads identical when comparing engines. Store engine commands separately from client labels. The report stores the client environment, not remote server metadata.

## Protocol

1. Use a dedicated GPU or document other tenants. Save `nvidia-smi -q` before each experiment.
2. Start a fresh server, wait for health and run untimed warmup. For cache-specific experiments, define whether warmup seeds the same prefix or a different prefix; the built-in warmup uses a different seed and no shared prefix.
3. Sweep concurrency (1, 4, 8, 16) and then fixed arrival rates (e.g. 1, 4, 16 requests/s). Vary prompt words, max output tokens and prefix fraction independently.
4. Run each condition at least three times, randomizing condition order where practical. Capture engine logs and per-request JSON. Compare success rates and token-usage coverage before comparing latency.
5. Present throughput versus p95 TTFT and p95 end-to-end latency, together with SLO goodput. A configuration is Pareto dominated if another has at least as much throughput and no more latency, with at least one strict improvement.
6. Profile selected conditions independently of normal timings; instrumentation perturbs performance.

## Interpretation

TTFT is a first-text-chunk proxy, not a prefill-kernel timer. Streaming chunks can bundle tokens; TPOT is a request-level estimate, not measured inter-token latency. For clients lacking final usage events, output tokens are unknown. The HTTP client opens a connection per request, so connection cost is included. Worker queuing may dominate offered burst loads. The HTTP timeout is a socket-operation timeout, supplemented by elapsed checks on SSE events, not a guaranteed whole-request deadline.

## MLPerf distinction

This harness's workload and metrics are custom. To use MLPerf, follow the model/scenario-specific reference implementation and official LoadGen, accuracy and submission rules at https://github.com/mlcommons/inference. Do not label these reports MLPerf scores. The standalone project does not include an official LoadGen adapter or submission.
