"""Workload scheduling, streaming transport and reproducible summary metrics."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import time
import urllib.request
from typing import Iterable


@dataclass(frozen=True)
class Request:
    id: int
    prompt: str
    max_tokens: int
    offset_s: float = 0.0


@dataclass
class Result:
    id: int
    queue_s: float
    latency_s: float
    ttft_s: float | None = None
    output_tokens: int | None = None
    input_tokens: int | None = None
    last_content_s: float | None = None
    chunks: int = 0
    error: str | None = None
    finish_reason: str | None = None

    @property
    def tpot_s(self):
        if self.output_tokens is None or self.output_tokens <= 1 or self.ttft_s is None or self.last_content_s is None:
            return None
        return max(0.0, self.last_content_s - self.ttft_s) / (self.output_tokens - 1)


def workload(n: int, words: int, max_tokens: int, rate: float = 0, seed: int = 42, shared_prefix: float = 0.0):
    if min(n, words, max_tokens) < 1 or not math.isfinite(rate) or rate < 0 or not 0 <= shared_prefix <= 1:
        raise ValueError("positive sizes, finite nonnegative rate, prefix in [0,1] required")
    rng = random.Random(seed)
    vocab = "amber river orbit cedar signal tensor cloud memory latency kernel matrix vector engine stream cache".split()
    prefix = rng.choices(vocab, k=int(words * shared_prefix))
    offset = 0.0
    for i in range(n):
        if i and rate:
            offset += rng.expovariate(rate)
        tail = rng.choices(vocab, k=words-len(prefix))
        yield Request(i, " ".join(prefix + tail), max_tokens, offset)


def sse_events(lines: Iterable[bytes]):
    """Decode SSE data fields, including multiline events and comments."""
    data = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)


class OpenAIEngine:
    def __init__(self, url: str, model: str, timeout: float = 120, api_key: str | None = None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout
        self.api_key = api_key or os.getenv("INFERBENCH_API_KEY")

    def run(self, req: Request, scheduled: float):
        start = time.monotonic()
        r = Result(req.id, max(0.0, start-scheduled), 0.0)
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        payload = dict(model=self.model, messages=[{"role":"user", "content":req.prompt}],
                       max_tokens=req.max_tokens, temperature=0, stream=True,
                       stream_options={"include_usage": True})
        done = False
        try:
            request = urllib.request.Request(self.url, json.dumps(payload).encode(), headers)
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for event in sse_events(response):
                    if time.monotonic()-start > self.timeout:
                        raise TimeoutError("request exceeded time budget")
                    if event == "[DONE]":
                        done = True
                        break
                    item = json.loads(event)
                    if item.get("error"):
                        raise RuntimeError(str(item["error"]))
                    usage = item.get("usage") or {}
                    if usage.get("completion_tokens") is not None:
                        r.output_tokens = int(usage["completion_tokens"])
                    if usage.get("prompt_tokens") is not None:
                        r.input_tokens = int(usage["prompt_tokens"])
                    for choice in item.get("choices", []):
                        if choice.get("finish_reason") is not None:
                            r.finish_reason = choice["finish_reason"]
                        if (choice.get("delta") or {}).get("content"):
                            elapsed = time.monotonic()-start
                            if r.ttft_s is None:
                                r.ttft_s = elapsed
                            r.last_content_s = elapsed
                            r.chunks += 1
            if not done and r.finish_reason is None:
                raise RuntimeError("stream ended without completion marker")
            if r.ttft_s is None:
                raise RuntimeError("no text content received")
        except Exception as exc:
            r.error = f"{type(exc).__name__}: {exc}"
        r.latency_s = time.monotonic()-start
        return r


def execute(engine, requests, concurrency: int):
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    start = time.monotonic()
    futures = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for request in requests:
            scheduled = start+request.offset_s
            time.sleep(max(0, scheduled-time.monotonic()))
            futures.append(pool.submit(engine.run, request, scheduled))
        results = [f.result() for f in futures]
    return results, time.monotonic()-start


def percentile(values, p):
    if not 0 <= p <= 100:
        raise ValueError("invalid percentile")
    vals = sorted(values)
    if not vals:
        return None
    index = (len(vals)-1)*p/100
    low, high = math.floor(index), math.ceil(index)
    return vals[low]+(vals[high]-vals[low])*(index-low)


def distribution(values):
    vals = list(values)
    return {"count":len(vals), "mean":sum(vals)/len(vals) if vals else None,
            **{f"p{p}":percentile(vals,p) for p in (50,95,99)}}


def summarize(results, duration, ttft_slo=0.5, e2e_slo=5.0):
    if duration <= 0:
        raise ValueError("duration must be positive")
    ok = [r for r in results if r.error is None]
    known = [r for r in ok if r.output_tokens is not None]
    slo = [r for r in ok if r.ttft_s is not None and r.ttft_s <= ttft_slo and r.latency_s+r.queue_s <= e2e_slo]
    return dict(requests=len(results), successful=len(ok), failed=len(results)-len(ok), duration_s=duration,
                request_throughput_rps=len(ok)/duration, output_token_throughput_tps=sum(r.output_tokens for r in known)/duration if len(known)==len(ok) and ok else None,
                token_usage_coverage=len(known)/len(ok) if ok else None, goodput_rps=len(slo)/duration,
                slo={"ttft_s":ttft_slo,"e2e_s":e2e_slo},
                ttft_s=distribution(r.ttft_s for r in ok if r.ttft_s is not None),
                tpot_s=distribution(r.tpot_s for r in ok if r.tpot_s is not None),
                latency_s=distribution(r.latency_s for r in ok),
                end_to_end_s=distribution(r.latency_s+r.queue_s for r in ok),
                queue_s=distribution(r.queue_s for r in ok))
