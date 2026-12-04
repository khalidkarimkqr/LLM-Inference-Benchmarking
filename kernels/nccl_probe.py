"""All-reduce latency probe; launch with torchrun --nproc-per-node=2."""
import argparse
import json
import os
import torch
import torch.distributed as dist


def main():
    p=argparse.ArgumentParser(); p.add_argument('--elements',type=int,nargs='+',default=[1024,65536,1048576]); p.add_argument('--iterations',type=int,default=100); a=p.parse_args()
    if a.iterations<1 or min(a.elements)<1: p.error('positive sizes required')
    local=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local); dist.init_process_group('nccl')
    rank=dist.get_rank(); world=dist.get_world_size(); measurements=[]
    try:
        for n in a.elements:
            x=torch.ones(n,device='cuda',dtype=torch.float32)
            dist.all_reduce(x); torch.testing.assert_close(x,torch.full_like(x,world))
            for _ in range(10): x.zero_(); dist.all_reduce(x)
            dist.barrier(); torch.cuda.synchronize()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(a.iterations): dist.all_reduce(x)
            end.record(); end.synchronize()
            ms=torch.tensor([start.elapsed_time(end)/a.iterations],device='cuda'); dist.all_reduce(ms,op=dist.ReduceOp.MAX)
            if rank==0: measurements.append({'elements':n,'world_size':world,'max_rank_ms':ms.item(),'algorithm_GBps':n*4/ms.item()/1e6})
        if rank==0: print(json.dumps(measurements,indent=2))
    finally: dist.destroy_process_group()

if __name__=='__main__': main()
