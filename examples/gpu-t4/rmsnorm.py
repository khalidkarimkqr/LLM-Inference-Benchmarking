"""Fused row-wise RMSNorm with explicit correctness and CUDA timing checks."""
import argparse
import json
import torch
import triton
import triton.language as tl


@triton.autotune(configs=[triton.Config({},num_warps=w) for w in (4,8,16)],key=['N'])
@triton.jit
def rms_kernel(X,W,Y,N:tl.constexpr,B:tl.constexpr,EPS:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,B)
    x=tl.load(X+row*N+col,col<N,other=0).to(tl.float32)
    w=tl.load(W+col,col<N,other=0).to(tl.float32)
    inv=tl.rsqrt(tl.sum(x*x,0)/N+EPS)
    tl.store(Y+row*N+col,x*inv*w,col<N)


def run(rows,n,dtype):
    x=torch.randn(rows,n,device='cuda',dtype=dtype)
    w=torch.randn(n,device='cuda',dtype=dtype)
    y=torch.empty_like(x)
    def fused():
        rms_kernel[(rows,)](x,w,y,n,triton.next_power_of_2(n),1e-5)
        return y
    def eager():
        v=x.float()
        return (v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1e-5)*w.float()).to(dtype)
    expected=eager()
    torch.testing.assert_close(fused(),expected,atol=.02,rtol=.02)
    compiled=torch.compile(eager,fullgraph=True)
    torch.testing.assert_close(compiled(),expected,atol=.02,rtol=.02)
    from triton.testing import do_bench
    results={name:do_bench(fn) for name,fn in [('eager',eager),('inductor',compiled),('triton',fused)]}
    return {'rows':rows,'width':n,'dtype':str(dtype),'ms':results,'triton_vs_eager':results['eager']/results['triton']}


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--rows',type=int,default=4096); p.add_argument('--widths',type=int,nargs='+',default=[768,1024,4096,8192]); p.add_argument('--output',default='rmsnorm.json'); a=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('NVIDIA CUDA GPU required')
    if a.rows<1 or any(n<1 or n>16384 for n in a.widths): p.error('width must be 1..16384; rows positive')
    torch.manual_seed(42)
    result={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,'triton':triton.__version__,'measurements':[run(a.rows,n,torch.float16) for n in a.widths]}
    with open(a.output,'w') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
