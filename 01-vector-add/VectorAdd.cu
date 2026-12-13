//
// Created by jxmwa on 10/7/2026.
//
#include <cuda_runtime.h>
#include <iostream>

#include "timer.cuh"

#include <random>
#include <vector>
constexpr int N = 100000000;

void random_gen(std::vector<float> &A, std::vector<float> &B) {
    std::mt19937 rng(42);

    std::uniform_real_distribution<float> dist(-10000.0f, 10000.0f);

    for (int i = 0; i < N; i++) {
        A[i] = dist(rng);
        B[i] = dist(rng);
    }
}

__global__ void vector_add_kernel(float *A, float *B, float *C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        C[idx] = A[idx] + B[idx];
    }
}

__global__ void vector_add_grid_stride(float *A, float *B, float *C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        C[i] = A[i] + B[i];
    }
}

void vector_add_cpu(float *A, float *B, float *C, int n) {
    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

void vector_add() {
    std::vector<float> A(N), B(N), C(N), C1(N);

    random_gen(A, B);


    float *d_A, *d_B, *d_C;

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;

    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    cudaMemcpy(d_A, A.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    BenchResult result_gpu = benchmark_gpu([&]() {

        vector_add_kernel<<<numBlocks, blockSize>>>(d_A, d_B, d_C, N);
    });

    // Each element: read A[i] and B[i], write C[i] -> 3 floats moved per element.
    const size_t total_bytes = 3ULL * N * sizeof(float);

    report("Regular_parallel", result_gpu, total_bytes);


    BenchResult result_gpu_2 = benchmark_gpu([&]() {
       vector_add_grid_stride<<<504, blockSize>>>(d_A, d_B, d_C, N);
    });

    report("Grid_Stride", result_gpu_2, total_bytes);

    // CPU baseline. Writes into C1 so it doesn't touch C (filled from d_C below).
    // Fewer warmup/reps than the GPU defaults (5/30): one pass over N = 1e8
    // floats takes on the order of 100 ms on the CPU, so 35 runs would be slow.
    BenchResult result_cpu = benchmark_cpu([&]() {
        vector_add_cpu(A.data(), B.data(), C1.data(), N);
    }, 1, 5);

    // No `bytes` argument on purpose: report() measures utilization against
    // the GPU's theoretical DRAM bandwidth, which is meaningless for the CPU.
    report("CPU", result_cpu);


    cudaMemcpy(
        C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}