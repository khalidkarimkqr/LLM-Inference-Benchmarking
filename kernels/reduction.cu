// CUDA row sum: one block per row, coalesced loads, warp shuffle, shared partials.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e)); return 1;} } while(0)
__device__ float warp_sum(float x) {
  for(int d=16;d>0;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
  return x;
}
__global__ void row_sum(const float* x,float* y,int n) {
  __shared__ float partial[8]; // launch exactly 256 threads
  float sum=0;
  for(int j=threadIdx.x;j<n;j+=blockDim.x) sum+=x[(size_t)blockIdx.x*n+j];
  sum=warp_sum(sum);
  if(threadIdx.x%32==0) partial[threadIdx.x/32]=sum;
  __syncthreads();
  if(threadIdx.x<32){sum=threadIdx.x<8?partial[threadIdx.x]:0; sum=warp_sum(sum); if(threadIdx.x==0)y[blockIdx.x]=sum;}
}
int main(int argc,char** argv){
  int rows=argc>1?atoi(argv[1]):4096, n=argc>2?atoi(argv[2]):4096;
  if(rows<1||n<1||rows>65536||n>32768)return 2;
  size_t count=(size_t)rows*n;
  std::vector<float> x(count), y(rows);
  for(size_t i=0;i<count;i++)x[i]=float(int(i%31)-15)/32.0f;
  float *dx,*dy; CHECK(cudaMalloc(&dx,count*sizeof(float))); CHECK(cudaMalloc(&dy,rows*sizeof(float)));
  cudaStream_t stream; CHECK(cudaStreamCreate(&stream));
  CHECK(cudaMemcpyAsync(dx,x.data(),count*sizeof(float),cudaMemcpyHostToDevice,stream));
  row_sum<<<rows,256,0,stream>>>(dx,dy,n); CHECK(cudaGetLastError());
  CHECK(cudaMemcpyAsync(y.data(),dy,rows*sizeof(float),cudaMemcpyDeviceToHost,stream)); CHECK(cudaStreamSynchronize(stream));
  for(int i=0;i<rows;i++){double ref=0;for(int j=0;j<n;j++)ref+=x[(size_t)i*n+j];if(std::abs(ref-y[i])>1e-4){fprintf(stderr,"Mismatch row %d\n",i);return 3;}}
  cudaEvent_t a,b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  CHECK(cudaEventRecord(a,stream)); for(int i=0;i<100;i++)row_sum<<<rows,256,0,stream>>>(dx,dy,n); CHECK(cudaGetLastError()); CHECK(cudaEventRecord(b,stream)); CHECK(cudaEventSynchronize(b));
  float ms; CHECK(cudaEventElapsedTime(&ms,a,b)); ms/=100;
  printf("{\"rows\":%d,\"width\":%d,\"kernel_ms\":%.6f,\"effective_GBps\":%.3f,\"correct\":true}\n",rows,n,ms,(count+rows)*sizeof(float)/ms/1e6);
  CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b)); CHECK(cudaStreamDestroy(stream)); CHECK(cudaFree(dx)); CHECK(cudaFree(dy));
}
