"""Compare reallocating vs preallocated KV caches in an isolated decode workload.

Uses real PyTorch tensors and scaled dot-product attention; not a full LLM.
Run the same experiment on CPU or CUDA. All inputs are synthetic and seeded.
"""
from __future__ import annotations
import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def inputs(batch, heads, prefix, steps, dim, device, dtype):
    gen = torch.Generator(device=device).manual_seed(42)
    def rand(shape):
        return torch.randn(shape, generator=gen, device=device, dtype=dtype)
    shape = (batch, heads, prefix, dim)
    step_shape = (steps, batch, heads, 1, dim)
    return rand(shape), rand(shape), rand(step_shape), rand(step_shape), rand(step_shape)


class CatCache:
    def __init__(self, k, v, steps):
        self.k, self.v = k, v

    def append(self, k, v):
        self.k = torch.cat((self.k, k), dim=2)
        self.v = torch.cat((self.v, v), dim=2)
        return self.k, self.v


class StaticCache:
    def __init__(self, k, v, steps):
        self.length = k.shape[2]
        shape = (*k.shape[:2], self.length + steps, k.shape[-1])
        self.k = torch.empty(shape, dtype=k.dtype, device=k.device)
        self.v = torch.empty_like(self.k)
        self.k[:, :, :self.length].copy_(k)
        self.v[:, :, :self.length].copy_(v)

    def append(self, k, v):
        i = self.length
        if i >= self.k.shape[2]:
            raise ValueError('KV cache capacity exceeded')
        self.k[:, :, i:i+1].copy_(k)
        self.v[:, :, i:i+1].copy_(v)
        self.length += 1
        return self.k[:, :, :self.length], self.v[:, :, :self.length]


@torch.inference_mode()
def validate(data):
    k, v, ks, vs, qs = data
    a, b = CatCache(k,v,len(ks)), StaticCache(k,v,len(ks))
    max_error = 0.0
    for i in range(len(ks)):
        ak,av = a.append(ks[i],vs[i])
        bk,bv = b.append(ks[i],vs[i])
        torch.testing.assert_close(ak,bk,rtol=0,atol=0)
        torch.testing.assert_close(av,bv,rtol=0,atol=0)
        # Single-query decode sees the entire valid prefix; no causal mask is needed.
        ao = F.scaled_dot_product_attention(qs[i],ak,av)
        bo = F.scaled_dot_product_attention(qs[i],bk,bv)
        torch.testing.assert_close(ao,bo,rtol=.02,atol=.005)
        max_error = max(max_error, (ao.float()-bo.float()).abs().max().item())
    return max_error


@torch.inference_mode()
def measure(cls, data, attention):
    k,v,ks,vs,qs = data
    device = k.device
    cuda = device.type == 'cuda'
    # Construction/prefill deliberately excluded from the decode-only timing.
    cache = cls(k,v,len(ks))
    if cuda:
        torch.cuda.synchronize(device)
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
    start_wall = time.perf_counter()
    for i in range(len(ks)):
        kk,vv = cache.append(ks[i],vs[i])
        if attention:
            F.scaled_dot_product_attention(qs[i],kk,vv)
    if cuda:
        end.record()
        end.synchronize()
    wall_ms = (time.perf_counter()-start_wall)*1000
    return {'wall_ms':wall_ms, 'device_ms':start.elapsed_time(end) if cuda else None}


def experiment(args, prefix, device, dtype):
    data = inputs(args.batch,args.heads,prefix,args.steps,args.dim,device,dtype)
    error = validate(data)
    variants = {'concat':CatCache,'static':StaticCache}
    modes = {}
    for mode in ('append_only','append_and_attention'):
        attention = mode == 'append_and_attention'
        timings = {name:[] for name in variants}
        for i in range(args.warmup + args.repeats):
            order = list(variants) if i%2==0 else list(reversed(variants))
            for name in order:
                sample = measure(variants[name],data,attention)
                if i>=args.warmup:
                    timings[name].append(sample)
        medians = {name:statistics.median(s['wall_ms'] for s in samples) for name,samples in timings.items()}
        modes[mode] = {'samples':timings,'median_wall_ms':medians,'wall_speedup':medians['concat']/medians['static']}
        if device.type=='cuda':
            gpu = {name:statistics.median(s['device_ms'] for s in samples) for name,samples in timings.items()}
            modes[mode].update(median_device_ms=gpu,device_speedup=gpu['concat']/gpu['static'])
    # Logical tensor bytes written by cat outputs vs in-place new entries, not measured DRAM traffic.
    bytes_per_token = 2*args.batch*args.heads*args.dim*data[0].element_size()
    cat_bytes = bytes_per_token*(args.steps*prefix+args.steps*(args.steps+1)//2)
    static_bytes = bytes_per_token*args.steps
    return {'prefix_tokens':prefix,'max_attention_abs_error':error,'logical_cache_write_bytes':{'concat':cat_bytes,'static':static_bytes},'modes':modes}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--prefixes',type=int,nargs='+',default=[128,512,2048])
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--heads',type=int,default=8)
    p.add_argument('--dim',type=int,default=64)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--dtype',choices=['float32','float16'],default='float32')
    p.add_argument('--output',type=Path,default=Path('results/kv-cache.json'))
    a=p.parse_args()
    if min(a.prefixes+[a.steps,a.batch,a.heads,a.dim,a.threads,a.repeats])<1 or a.warmup<0:
        p.error('positive sizes, threads and repetitions required')
    if a.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but no CUDA device is available; no GPU results produced')
    torch.set_num_threads(a.threads)
    device=torch.device(a.device)
    dtype=getattr(torch,a.dtype)
    report={'experiment':'kv_cache_decode_microbenchmark','source':'measured_'+a.device,'environment':{'torch':str(torch.__version__),'platform':platform.platform(),'cpu_count':os.cpu_count(),'cpu_model':platform.processor(),'threads':torch.get_num_threads(),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if a.device=='cuda' else None},'config':{k:v for k,v in vars(a).items() if k!='output'},'measurements':[experiment(a,prefix,device,dtype) for prefix in a.prefixes]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for m in report['measurements']:
        print(f"prefix={m['prefix_tokens']}: append {m['modes']['append_only']['wall_speedup']:.2f}x; decode {m['modes']['append_and_attention']['wall_speedup']:.2f}x; max error {m['max_attention_abs_error']:.3g}")

if __name__=='__main__':
    main()
