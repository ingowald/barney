// tmabench: dependent random gathers of 128-byte nodes, the access pattern of
// BVH traversal. Each lane chases its own chain: node = nodes[next], next =
// f(node data). Per warp-step a warp fetches 32 nodes:
//   mode 0: each lane loads its node with 8 x LDG.128 (today's m3 pattern)
//   mode 1: TMA tile::gather4 (cp.async.bulk.tensor.2d ... gather4): the 32 row
//           indices go to shared memory, one lane issues 8 gather4 (4 rows each)
//           into the warp's 4 KB buffer (128B swizzle), mbarrier complete_tx,
//           every lane reads its row with 8 x LDS.128
//   mode 2: mode 1, but nodes below HOT (the top of the tree) are read from a
//           per-block shared-memory copy and only the rest is gathered
// usage: tmabench MODE NUM_NODES [STEPS] [HOT]
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda/ptx>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while (0)

enum { WARPS = 8, BLOCK = 32*WARPS, HOTMAX = 256 };

__device__ __forceinline__ uint32_t mix(uint4 a, uint4 b, uint32_t n)
{ return (a.x ^ a.y ^ b.z ^ b.w) % n; }

template<int MODE>
__global__ void __launch_bounds__(BLOCK)
chase(const uint4 *nodes, uint32_t n, int steps, uint32_t *out,
      const __grid_constant__ CUtensorMap tmap, uint32_t hot)
{
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t next = (blockIdx.x * BLOCK + threadIdx.x) * 2654435761u % n;
  uint32_t acc = 0;
  if constexpr (MODE == 0) {
    for (int s = 0; s < steps; s++) {
      const uint4 *p = nodes + 8*(size_t)next;
      uint4 c[8];
#pragma unroll
      for (int k = 0; k < 8; k++) c[k] = __ldg(p+k);
      acc += c[3].x + c[7].y;
      next = mix(c[0],c[6],n);
    }
  } else {
    __shared__ alignas(1024) uint4 buf[WARPS][32][8];     // 4 KB per warp
    __shared__ alignas(16) uint32_t idx[WARPS][32];
    __shared__ alignas(8) uint64_t bar[WARPS];
    __shared__ alignas(16) uint4 hotNodes[MODE == 2 ? HOTMAX : 1][8];
    if (MODE == 2)
      for (uint32_t i = threadIdx.x; i < hot*8; i += BLOCK)
        hotNodes[i/8][(i%8) ^ ((i/8) & 7)] = nodes[i];   // swizzled: no bank conflicts
    if (lane == 0) {
      cuda::ptx::mbarrier_init(&bar[warp],1);
      cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release,cuda::ptx::scope_cluster);
    }
    __syncthreads();
    uint32_t phase = 0;
    for (int s = 0; s < steps; s++) {
      const bool fromHot = MODE == 2 && next < hot;
      const uint32_t need = __ballot_sync(~0u,!fromHot);
      const int m = __popc(need);
      const int row = __popc(need & ((1u << lane) - 1));
      if (!fromHot) idx[warp][row] = next;
      __syncwarp();
      if (m) {
        if (lane == 0) {
          const int groups = (m + 3) / 4;
          cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_release,cuda::ptx::scope_cta,
                                               cuda::ptx::space_shared,&bar[warp],groups*4*128);
          for (int g = 0; g < groups; g++) {
            int32_t c[5];
            c[0] = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) c[1+k] = (int32_t)idx[warp][min(4*g+k,m-1)];
            cuda::ptx::cp_async_bulk_tensor_tile_gather4(cuda::ptx::space_shared,cuda::ptx::space_global,
                                                         &buf[warp][4*g][0],&tmap,c,&bar[warp]);
          }
        }
        while (!cuda::ptx::mbarrier_try_wait_parity(&bar[warp],phase)) {}
        phase ^= 1;
      }
      uint4 c[8];
      if (fromHot) {
#pragma unroll
        for (int k = 0; k < 8; k++) c[k] = hotNodes[next][k ^ (next & 7)];
      } else {
        // 128B swizzle: 16-byte chunk k of row r sits at slot k ^ (r & 7)
#pragma unroll
        for (int k = 0; k < 8; k++) c[k] = buf[warp][row][k ^ (row & 7)];
      }
      acc += c[3].x + c[7].y;
      next = mix(c[0],c[6],n);
      __syncwarp();
    }
  }
  out[blockIdx.x * BLOCK + threadIdx.x] = acc + next;
}

int main(int argc, char **argv)
{
  const int mode = atoi(argv[1]);
  const uint32_t n = (uint32_t)atol(argv[2]);
  const int steps = argc > 3 ? atoi(argv[3]) : 200;
  const uint32_t hot = argc > 4 ? (uint32_t)atoi(argv[4]) : 0;
  std::vector<uint4> h((size_t)n*8);
  std::mt19937 rng(1);
  for (auto &v : h) v = make_uint4(rng(),rng(),rng(),rng());
  // skew: half the chains' next indices land in the first 'hot' nodes, like
  // the top of a BVH (only when hot > 0)
  if (hot) for (size_t i = 0; i < n; i++) if (rng() & 1) { h[i*8].x = rng() % hot; h[i*8].y = 0; h[i*8+6].z = 0; h[i*8+6].w = 0; }
  uint4 *d; CK(cudaMalloc(&d,h.size()*16)); CK(cudaMemcpy(d,h.data(),h.size()*16,cudaMemcpyHostToDevice));
  int sms; CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
  // exactly one wave: as many blocks as fit (per mode)
  int per = 0;
  if (mode == 0) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,chase<0>,BLOCK,0));
  else if (mode == 1) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,chase<1>,BLOCK,0));
  else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,chase<2>,BLOCK,0));
  const int blocks = sms * per;
  uint32_t *out; CK(cudaMalloc(&out,(size_t)blocks*BLOCK*4));

  CUtensorMap tmap{};
  PFN_cuTensorMapEncodeTiled_v12000 encode = 0;
  cudaDriverEntryPointQueryResult q;
  CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&encode,cudaEnableDefault,&q));
  cuuint64_t gdim[2] = {32, n};             // 32 uint32 per row (128 B), n rows
  cuuint64_t gstr[1] = {128};
  cuuint32_t box[2]  = {32, 1};
  cuuint32_t es[2]   = {1, 1};
  CUresult r = encode(&tmap,CU_TENSOR_MAP_DATA_TYPE_UINT32,2,d,gdim,gstr,box,es,
                      CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
                      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { printf("encode failed %d\n",(int)r); return 1; }

  auto run = [&]() {
    if (mode == 0) chase<0><<<blocks,BLOCK>>>(d,n,steps,out,tmap,hot);
    else if (mode == 1) chase<1><<<blocks,BLOCK>>>(d,n,steps,out,tmap,hot);
    else chase<2><<<blocks,BLOCK>>>(d,n,steps,out,tmap,hot);
  };
  run(); CK(cudaDeviceSynchronize());
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a); for (int i = 0; i < 5; i++) run(); cudaEventRecord(b);
  CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms,a,b); ms /= 5;
  const double warpSteps = (double)blocks*WARPS*steps;
  printf("mode %d (%d blocks/SM) nodes %u (%.1f MB) hot %u: %.3f ms, %.1f ns per warp-step per SM, %.2f Gnodes/s\n",
         mode,per,n,n*128.0/1e6,hot,ms,ms*1e6/(warpSteps/sms),warpSteps*32/ms/1e6);
  return 0;
}
