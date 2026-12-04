"""CLI for single runs and comparison reports."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import threading
from .core import OpenAIEngine, execute, summarize, workload
from .mock import server


def gpu_info():
    try:
        return subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],text=True,timeout=5).strip().splitlines()
    except (OSError,subprocess.SubprocessError):
        return None


def bench(a):
    fixture = None
    if a.engine == "mock":
        fixture = server()
        threading.Thread(target=fixture.serve_forever,daemon=True).start()
        url = f"http://127.0.0.1:{fixture.server_port}/v1"
    else:
        url = a.url
    try:
        engine = OpenAIEngine(url,a.model,a.timeout)
        if a.warmup:
            warm, _ = execute(engine,workload(a.warmup,a.words,a.max_tokens,seed=a.seed+1),a.concurrency)
            if any(r.error for r in warm):
                raise RuntimeError("warmup failed: "+str(next(r.error for r in warm if r.error)))
        requests = list(workload(a.requests,a.words,a.max_tokens,a.rate,a.seed,a.shared_prefix))
        results, duration = execute(engine,requests,a.concurrency)
        config = {k:v for k,v in vars(a).items() if k not in ("fn","output","url")}
        report = {"schema_version":1,"source":"mock_fixture" if fixture else "live_endpoint", "created_at":datetime.now(timezone.utc).isoformat(),
                  "config":config, "environment":{"client_platform":platform.platform(),"python":platform.python_version(),"client_gpu":gpu_info()},
                  "summary":summarize(results,duration,a.ttft_slo,a.e2e_slo), "results":[asdict(r)|{"tpot_s":r.tpot_s} for r in results]}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(json.dumps(report["summary"],indent=2))
        return 1 if report["summary"]["failed"] else 0
    finally:
        if fixture:
            fixture.shutdown()
            fixture.server_close()


def compare(a):
    reports = [json.loads(p.read_text()) for p in a.files]
    if len({r["source"] for r in reports}) != 1:
        raise ValueError("mock and live results cannot be compared")
    fields = ("model","requests","words","max_tokens","rate","seed","shared_prefix","ttft_slo","e2e_slo","warmup")
    if any(tuple(r["config"][k] for k in fields)!=tuple(reports[0]["config"][k] for k in fields) for r in reports):
        raise ValueError("workload differs between runs")
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"
    lines = [f"# Benchmark comparison ({reports[0]['source']})", "", "| Run | Concurrency | OK / total | Req/s | Output tok/s | p95 TTFT (s) | p95 E2E (s) | Goodput (req/s) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p,r in zip(a.files,reports):
        s=r["summary"]
        lines.append(f"| {p.stem} | {r['config']['concurrency']} | {s['successful']}/{s['requests']} | {fmt(s['request_throughput_rps'])} | {fmt(s['output_token_throughput_tps'])} | {fmt(s['ttft_s']['p95'])} | {fmt(s['end_to_end_s']['p95'])} | {fmt(s['goodput_rps'])} |")
    output="\n".join(lines)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(output)
    print(output)
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(prog="inferbench")
    sub=parser.add_subparsers(required=True)
    p=sub.add_parser("run")
    p.add_argument("--engine",choices=["mock","vllm","sglang","openai"],default="mock")
    p.add_argument("--url",default="http://127.0.0.1:8000/v1")
    p.add_argument("--model",default="fixture")
    for k,d in [("requests",32),("words",128),("max-tokens",16),("concurrency",4),("warmup",2),("seed",42)]:
        p.add_argument("--"+k,type=int,default=d)
    for k,d in [("rate",0),("shared-prefix",0),("timeout",120),("ttft-slo",.5),("e2e-slo",5)]:
        p.add_argument("--"+k,type=float,default=d)
    p.add_argument("--label",default="baseline",help="record server-side settings in the run label")
    p.add_argument("--output",type=Path,default=Path("results/run.json"))
    p.set_defaults(fn=bench)
    p=sub.add_parser("compare")
    p.add_argument("files",type=Path,nargs="+")
    p.add_argument("--output",type=Path)
    p.set_defaults(fn=compare)
    a=parser.parse_args(argv)
    if a.fn is bench and (a.timeout<=0 or a.warmup<0 or a.ttft_slo<=0 or a.e2e_slo<=0):
        parser.error("invalid timeout, warmup or SLO")
    try:
        return a.fn(a)
    except (ValueError,RuntimeError) as e:
        parser.exit(2,f"error: {e}\n")

if __name__ == "__main__":
    raise SystemExit(main())
