// L1 data-stage wavefront rules on GB200 for BVH-node-like gathers.
// Each kernel: every warp issues REPS gather loads into an L1-resident
// pool of 128-B lines (random line per lane / group). ncu metric:
// l1tex__data_pipe_lsu_wavefronts_mem_lg (per request = per warp instr).
#include <cstdio>
#include <cstdint>
#define LINES 512          // 64 KB pool: L1-resident
#define REPS  256
__device__ __forceinline__ uint32_t hash(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
__device__ __forceinline__ float4 ldnc(const float4 *p){ return __ldg(p); }

// T1: lane -> own random line, 16 B at offset 0 (all lanes same bank group)
__global__ void t1_same_ofs(const float4 *pool, float *out){
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0;
  for(int r=0;r<REPS;r++){ s=hash(s); const float4 v=ldnc(pool+(s%LINES)*8+0); acc+=v.x+v.y+v.z+v.w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
// T2: lane -> own random line, 16 B at offset (lane&7)*16 (swizzled banks)
__global__ void t2_swz_ofs(const float4 *pool, float *out){
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0; const int o=threadIdx.x&7;
  for(int r=0;r<REPS;r++){ s=hash(s); const float4 v=ldnc(pool+(s%LINES)*8+o); acc+=v.x+v.y+v.z+v.w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
// T3: groups of 8 lanes share a random line, lane reads chunk lane&7 (1 node per 8 lanes)
__global__ void t3_coop8(const float4 *pool, float *out){
  uint32_t s=(threadIdx.x>>3)+blockIdx.x*977; float acc=0; const int o=threadIdx.x&7;
  for(int r=0;r<REPS;r++){ s=hash(s); const float4 v=ldnc(pool+(s%LINES)*8+o); acc+=v.x+v.y+v.z+v.w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
// T4: groups of 4 lanes share a line, lane reads chunk (lane&3) and (lane&3)+4 (2 instr)
__global__ void t4_coop4(const float4 *pool, float *out){
  uint32_t s=(threadIdx.x>>2)+blockIdx.x*977; float acc=0; const int o=threadIdx.x&3;
  for(int r=0;r<REPS;r++){ s=hash(s); const float4 *p=pool+(s%LINES)*8; const float4 a=ldnc(p+o), b=ldnc(p+o+4); acc+=a.x+a.y+a.z+a.w+b.x+b.y+b.z+b.w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
// T5: lane -> own random line, whole 128-B node as 7 x 16 B (today's m3 pattern)
__global__ void t5_node7(const float4 *pool, float *out){
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0;
  for(int r=0;r<REPS/8;r++){ s=hash(s); const float4 *p=pool+(s%LINES)*8;
    float4 v[7];
#pragma unroll
    for(int k=0;k<7;k++) v[k]=ldnc(p+k);
#pragma unroll
    for(int k=0;k<7;k++) acc+=v[k].x+v[k].y+v[k].z+v[k].w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
// T6: like T5 with 256-bit loads (ld.global.nc.v8.f32, sm_100): 4 loads per node
__global__ void t6_node256(const float4 *pool, float *out){
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0;
  for(int r=0;r<REPS/8;r++){ s=hash(s); const float *p=(const float*)(pool+(s%LINES)*8);
#pragma unroll
    for(int k=0;k<4;k++){ float a,b,c,d,e,f,g,h;
      asm volatile("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        :"=f"(a),"=f"(b),"=f"(c),"=f"(d),"=f"(e),"=f"(f),"=f"(g),"=f"(h):"l"(p+8*k));
      acc+=a+b+c+d+e+f+g+h; } }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
// T7: like T5 but 7 chunks rotated per line (swizzled node layout): chunk k at slot (k+line)&7
__global__ void t7_node7swz(const float4 *pool, float *out){
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0;
  for(int r=0;r<REPS/8;r++){ s=hash(s); const uint32_t line=s%LINES; const float4 *p=pool+line*8;
    float4 v[7];
#pragma unroll
    for(int k=0;k<7;k++) v[k]=ldnc(p+((k+line)&7));
#pragma unroll
    for(int k=0;k<7;k++) acc+=v[k].x+v[k].y+v[k].z+v[k].w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }

// T8: 256-bit loads, 4 x 32-B chunks rotated by line index
__global__ void t8_node256swz(const float4 *pool, float *out){
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0;
  for(int r=0;r<REPS/8;r++){ s=hash(s); const uint32_t line=s%LINES; const float *p=(const float*)(pool+line*8);
#pragma unroll
    for(int k=0;k<4;k++){ float a,b,c,d,e,f,g,h;
      asm volatile("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        :"=f"(a),"=f"(b),"=f"(c),"=f"(d),"=f"(e),"=f"(f),"=f"(g),"=f"(h):"l"(p+8*((k+line)&3)));
      acc+=a+b+c+d+e+f+g+h; } }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
// T9: today's pattern with only 13 of 32 lanes active (bounce-ray SIMT)
__global__ void t9_node7_13(const float4 *pool, float *out){
  if ((threadIdx.x&31) >= 13) return;
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0;
  for(int r=0;r<REPS/8;r++){ s=hash(s); const float4 *p=pool+(s%LINES)*8;
    float4 v[7];
#pragma unroll
    for(int k=0;k<7;k++) v[k]=ldnc(p+k);
#pragma unroll
    for(int k=0;k<7;k++) acc+=v[k].x+v[k].y+v[k].z+v[k].w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
__global__ void t10_node7swz_13(const float4 *pool, float *out){
  if ((threadIdx.x&31) >= 13) return;
  uint32_t s=threadIdx.x+blockIdx.x*977; float acc=0;
  for(int r=0;r<REPS/8;r++){ s=hash(s); const uint32_t line=s%LINES; const float4 *p=pool+line*8;
    float4 v[7];
#pragma unroll
    for(int k=0;k<7;k++) v[k]=ldnc(p+((k+line)&7));
#pragma unroll
    for(int k=0;k<7;k++) acc+=v[k].x+v[k].y+v[k].z+v[k].w; }
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc; }
int main(){
  float4 *pool; float *out; cudaMalloc(&pool,LINES*128); cudaMalloc(&out,1<<24);
  cudaMemset(pool,0,LINES*128);
  dim3 g(152*8), b(256);
  for(int it=0;it<2;it++){
    t1_same_ofs<<<g,b>>>(pool,out); t2_swz_ofs<<<g,b>>>(pool,out); t3_coop8<<<g,b>>>(pool,out);
    t4_coop4<<<g,b>>>(pool,out); t5_node7<<<g,b>>>(pool,out); t6_node256<<<g,b>>>(pool,out);
    t7_node7swz<<<g,b>>>(pool,out); t8_node256swz<<<g,b>>>(pool,out);
    t9_node7_13<<<g,b>>>(pool,out); t10_node7swz_13<<<g,b>>>(pool,out); }
  printf("%s\n", cudaGetErrorString(cudaDeviceSynchronize()));
}
