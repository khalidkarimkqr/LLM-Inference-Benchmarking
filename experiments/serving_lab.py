"""Run a controlled, single-GPU serving comparison. No mock results are accepted."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import csv
import json
import os
from pathlib import Path
import random
import shutil
import socket
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error

from inferbench.core import OpenAIEngine, Request, execute, summarize

MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
VERSIONS = {'vllm': '0.10.2', 'sglang': '0.5.4.post2'}
TASKS = [
    'Explain the trade-offs between batch size and latency for a software engineer.',
    'Describe how a database index changes the cost of a range query.',
    'Explain how a cache eviction policy can affect an application under load.',
    'Compare threads and processes for a CPU-bound Python workload.',
    'Explain how to diagnose a slow network service using latency percentiles.',
    'Describe why a memory allocator can become a bottleneck in a server.',
    'Explain why a distributed system needs retries and idempotent requests.',
    'Describe how to make a performance experiment reproducible.',
]


def requests_for(n, limit, seed):
    rng = random.Random(seed)
    return [Request(i, f'Case {rng.getrandbits(48):012x}. {rng.choice(TASKS)} '
                       'Write a detailed technical explanation with concrete examples.', limit)
            for i in range(n)]


def query_gpu():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,compute_cap,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=10)
    rows = list(csv.reader(out.splitlines(), skipinitialspace=True))
    if len(rows) != 1:
        raise RuntimeError('This experiment requires exactly one visible GPU')
    i, uuid, name, driver, cap, total, used, util = [x.strip() for x in rows[0]]
    return dict(index=i, uuid=uuid, name=name, driver=driver, compute_cap=cap, total_mib=int(total), used_mib=int(used), utilization_percent=int(util) if util.isdigit() else None)


class GPUSampler:
    def __init__(self):
        self.rows = []
        self.stop = threading.Event()
        self.errors = []

    def __enter__(self):
        self.started = time.monotonic()
        def sample():
            while not self.stop.is_set():
                try:
                    row = query_gpu()
                    self.rows.append({'elapsed_s':time.monotonic()-self.started, **row})
                except Exception as exc:
                    self.errors.append(str(exc))
                self.stop.wait(.5)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def summary(self):
        util = [r['utilization_percent'] for r in self.rows if r['utilization_percent'] is not None]
        return {'sample_count':len(self.rows), 'peak_used_mib':max((r['used_mib'] for r in self.rows),default=None), 'mean_sampled_utilization_percent':statistics.mean(util) if util else None, 'errors':self.errors}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def revision_for(model):
    with urllib.request.urlopen('https://huggingface.co/api/models/'+model, timeout=30) as f:
        return json.load(f)['sha']


def command_for(engine, python, model, revision, cap):
    env = os.environ.copy()
    env.pop('INFERBENCH_API_KEY', None)
    common = ['--host','127.0.0.1','--port','8000','--dtype','float16','--revision',revision]
    if engine == 'vllm':
        if float(cap) < 8:
            env.update(VLLM_USE_V1='0', VLLM_ATTENTION_BACKEND='XFORMERS')
        cmd = [str(python),'-m','vllm.entrypoints.openai.api_server','--model',model,*common,'--max-model-len','1024','--gpu-memory-utilization','0.75','--max-num-seqs','16','--enforce-eager','--no-enable-prefix-caching','--generation-config','vllm']
    else:
        cmd = [str(python),'-m','sglang.launch_server','--model-path',model,*common,'--context-length','1024','--mem-fraction-static','0.75','--max-running-requests','16','--attention-backend','triton','--sampling-backend','pytorch','--disable-cuda-graph','--disable-radix-cache']
    return cmd, env


def wait_ready(process, timeout=900):
    end = time.monotonic()+timeout
    failures = 0
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f'Server exited with status {process.returncode}; inspect server.log')
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=3) as f:
                return json.load(f)['data'][0]['id']
        except urllib.error.HTTPError as exc:
            if exc.code >= 500:
                failures += 1
                print(f'Readiness HTTP {exc.code} ({failures}/3); inspect server.log', flush=True)
                if failures >= 3:
                    raise RuntimeError('Repeated HTTP server errors during readiness; inspect server.log') from exc
            time.sleep(3)
        except (OSError, ValueError, KeyError, IndexError):
            time.sleep(3)
    raise TimeoutError('Server failed readiness check; inspect server.log')


def stop_server(p):
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def sweep(engine, model_id, out, concurrency, n, repetitions, limit):
    client = OpenAIEngine('http://127.0.0.1:8000/v1', model_id, timeout=180, api_key=None)
    warm, _ = execute(client, requests_for(4,limit,90000), min(4,max(concurrency)))
    dump(out/'warmup.json',[asdict(r) for r in warm])
    if any(r.error or r.output_tokens is None for r in warm):
        raise RuntimeError('Warmup or usage accounting failed; inspect warmup.json')
    for rep in range(repetitions):
        order = list(concurrency)
        random.Random(401+rep).shuffle(order)
        for c in order:
            seed = 42+rep
            requests = requests_for(n,limit,seed)
            with GPUSampler() as gpu:
                results, duration = execute(client,requests,c)
            summary = summarize(results,duration,1.0,15.0)
            record = {'source':'live_endpoint','engine':engine,'concurrency':c,'repetition':rep,'seed':seed,'max_tokens':limit,'duration_s':duration,'summary':summary,'gpu':gpu.summary(),'gpu_samples':gpu.rows,'requests':[asdict(q) for q in requests],'results':[asdict(r)|{'tpot_s':r.tpot_s} for r in results]}
            dump(out/f'c{c}-rep{rep}.json',record)
            print(engine, 'concurrency', c, 'rep', rep, 'success', summary['successful'], '/',n,'output tok/s',summary['output_token_throughput_tps'],flush=True)


def run_engine(engine, args, revision, gpu, output):
    out = output/engine
    out.mkdir(exist_ok=True)
    envdir = output.parent/('inferbench-env-'+engine)
    process = None
    try:
        # Never accidentally benchmark a server already listening on this port.
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 8000))
        if args.install:
            if envdir.exists():
                shutil.rmtree(envdir)
            python = envdir/'bin/python'
            package = ('vllm' if engine=='vllm' else 'sglang')+'=='+VERSIONS[engine]
            print('Installing',package,'in an isolated Python 3.11 environment',flush=True)
            with (out/'install.log').open('w') as log:
                def install_step(label, cmd, timeout):
                    print(label, flush=True)
                    log.write(label+'\n'); log.flush()
                    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
                uv = shutil.which('uv')
                if uv:
                    uv_cmd = [uv]
                else:
                    install_step('Install uv', [sys.executable,'-m','pip','install','--no-cache-dir','uv'], 300)
                    uv_cmd = [sys.executable,'-m','uv']
                install_step('Provision Python 3.11', [*uv_cmd,'python','install','3.11'], 600)
                install_step('Create environment without ensurepip', [*uv_cmd,'venv','--python','3.11',str(envdir)], 300)
                install_step('Install engine packages', [*uv_cmd,'--no-cache','pip','install','--python',str(python),package,'transformers<5','fastapi==0.120.4'], 2400)
                install_step('Verify interpreter', [str(python),'--version'], 30)
                smoke = "from fastapi import FastAPI; from fastapi.testclient import TestClient; app = FastAPI(); app.get('/health')(lambda: {'ok': True}); response = TestClient(app).get('/health'); assert response.status_code == 200, response.text; print('FastAPI HTTP smoke test passed')"
                install_step('Verify FastAPI HTTP compatibility', [str(python),'-c',smoke], 60)
            with (out/'packages.txt').open('w') as f:
                subprocess.run([*uv_cmd,'pip','freeze','--python',str(python)],stdout=f,check=True)
        else:
            python = Path(sys.executable)
            with (out/'packages.txt').open('w') as f:
                subprocess.run([str(python),'-m','pip','freeze'],stdout=f,check=True)
        cmd, env = command_for(engine,python,args.model,revision,gpu['compute_cap'])
        dump(out/'server-config.json',{'argv':cmd,'env_overrides':{k:v for k,v in env.items() if k in ('VLLM_USE_V1','VLLM_ATTENTION_BACKEND')},'revision':revision,'gpu':gpu})
        print('Starting',engine,flush=True)
        with (out/'server.log').open('w') as log:
            process = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            served_id = wait_ready(process)
            sweep(engine, served_id, out,args.concurrency,args.requests,args.repetitions,args.max_tokens)
        runs = [json.loads(p.read_text()) for p in out.glob('c*-rep*.json')]
        complete = len(runs) == len(args.concurrency)*args.repetitions and all(r['summary']['successful']==args.requests and r['summary']['token_usage_coverage']==1 and r['gpu']['sample_count']>0 for r in runs)
        dump(out/'status.json',{'status':'completed' if complete else 'incomplete', 'runs':len(runs)})
    except Exception as exc:
        dump(out/'status.json',{'status':'failed','error':str(exc)})
        print(engine,'FAILED:',exc,flush=True)
    finally:
        stop_server(process)
        if args.install and envdir.exists():
            shutil.rmtree(envdir)
        time.sleep(5)


def report(output):
    runs = [json.loads(p.read_text()) for p in sorted(output.glob('*/c*-rep*.json'))]
    cols = ['engine','concurrency','repetition','successful','requests','token_usage_coverage','output_tps','ttft_p50_ms','ttft_p95_ms','ttft_p99_ms','tpot_p50_ms','tpot_p95_ms','tpot_p99_ms','service_p50_ms','service_p95_ms','service_p99_ms','peak_used_mib','mean_sampled_utilization_percent']
    def ms(d,p):
        return None if d[p] is None else d[p]*1000
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(cols)
        for r in runs:
            s=r['summary']
            w.writerow([r['engine'],r['concurrency'],r['repetition'],s['successful'],s['requests'],s['token_usage_coverage'],s['output_token_throughput_tps'],*[ms(s[m],p) for m in ['ttft_s','tpot_s','latency_s'] for p in ['p50','p95','p99']],r['gpu']['peak_used_mib'],r['gpu']['mean_sampled_utilization_percent']])
    lines=['# Full-model serving experiment','','Real pretrained model; client-observed metrics. Missing values are not estimated.','','| Engine | Concurrency | Repetition | OK/total | Output tok/s | p95 TTFT ms | p95 TPOT ms | p95 service ms | Peak GPU MiB |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'—' if x is None else f'{x:.2f}'
    for r in runs:
        s=r['summary']
        lines.append(f"| {r['engine']} | {r['concurrency']} | {r['repetition']} | {s['successful']}/{s['requests']} | {fmt(s['output_token_throughput_tps'])} | {fmt(ms(s['ttft_s'],'p95'))} | {fmt(ms(s['tpot_s'],'p95'))} | {fmt(ms(s['latency_s'],'p95'))} | {fmt(r['gpu']['peak_used_mib'])} |")
    lines+=['','Peak GPU memory is sampled device-wide, not exact allocator peak. TTFT/TPOT are streaming text-chunk approximations. Check raw token counts and failed requests before comparing. Small-sample p99 is descriptive, not a stable population estimate.','','## Engine status']
    for p in sorted(output.glob('*/status.json')):
        lines.append(f"- {p.parent.name}: {json.loads(p.read_text())}")
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    return runs


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--engines',nargs='+',choices=VERSIONS,default=list(VERSIONS));p.add_argument('--install',action='store_true');p.add_argument('--model',default=MODEL);p.add_argument('--concurrency',nargs='+',type=int,default=[1,4,8]);p.add_argument('--requests',type=int,default=24);p.add_argument('--repetitions',type=int,default=2);p.add_argument('--max-tokens',type=int,default=64);p.add_argument('--output',type=Path,required=True);a=p.parse_args(argv)
    os.environ.pop('INFERBENCH_API_KEY',None)
    if len(set(a.concurrency))!=len(a.concurrency) or len(set(a.engines))!=len(a.engines): p.error('duplicate sweep configuration')
    if min(a.requests,a.repetitions,a.max_tokens,*a.concurrency)<1 or max(a.concurrency)>16 or a.max_tokens>512: p.error('invalid sweep dimensions')
    a.output.mkdir(parents=True,exist_ok=False)
    try:
        gpu=query_gpu();revision=revision_for(a.model)
        dump(a.output/'experiment.json',{'model':a.model,'revision':revision,'gpu':gpu,'versions':VERSIONS,'concurrency':a.concurrency,'requests':a.requests,'repetitions':a.repetitions,'max_tokens':a.max_tokens,'engine_order':a.engines,'python':sys.version})
        for engine in a.engines:
            run_engine(engine,a,revision,gpu,a.output)
    finally:
        report(a.output)
    return 0 if all((a.output/e/'status.json').exists() and json.loads((a.output/e/'status.json').read_text())['status']=='completed' for e in a.engines) else 1

if __name__=='__main__':
    raise SystemExit(main())
