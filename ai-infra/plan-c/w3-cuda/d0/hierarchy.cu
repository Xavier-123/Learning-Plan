#include "bench.h"

// 线程层级：thread -> warp -> block -> grid
__global__ void whoami(int* out) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;        // 全局线程编号
    int lane = threadIdx.x & 31;                          // warp 内的第几个线程
    int warp_in_block = threadIdx.x >> 5;                 // block 内的第几个 warp
    if (g == 0 || g == 31 || g == 32 || g == 39 || g == 40 || g == 71) {
        printf("global=%2d  block=%d  thread=%2d  ->  warp_in_block=%d  lane=%2d  warpSize=%d\n",
               g, blockIdx.x, threadIdx.x, warp_in_block, lane, warpSize);
    }
    out[g] = g;
}

__global__ void demo(int* p) { *p = 1; }

int main() {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("gridDim=(2,1,1) blockDim=(40,1,1)\n");
    int* d;
    CUDA_CHECK(cudaMalloc(&d, 320));
    whoami<<<2, 40>>>(d);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 不依赖 ncu 也能拿到的两个硬信息：每个 kernel 用了多少寄存器 / shared，以及理论 occupancy
    cudaFuncAttributes a{};
    CUDA_CHECK(cudaFuncGetAttributes(&a, demo));
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, demo, 256, 0));
    printf("demo: regs/thread=%d  static smem=%d B  maxThreadsPerBlock=%d  -> %d blocks(256 thr)/SM  = %.0f%% occupancy\n",
           a.numRegs, (int)a.sharedSizeBytes, a.maxThreadsPerBlock, blocks,
           100.0 * blocks * 256 / p.maxThreadsPerMultiProcessor);
    cudaFree(d);
    return 0;
}