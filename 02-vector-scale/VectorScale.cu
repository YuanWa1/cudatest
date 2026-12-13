//
// Created by jxmwa on 10/7/2026.
//
// Unit 02: y = a * x, out-of-place.
// For each size in a list, every GPU kernel's output is checked element-wise
// against a CPU reference, then timed with the shared tools in timer.cuh.
//
#include <cuda_runtime.h>
#include <iostream>

#include "timer.cuh"

#include <random>
#include <vector>

namespace {

// `a` in y = a * x.
constexpr float kScale = 2.0f;

constexpr int kBlockSize = 256;

// Fixed grid for the grid-stride kernel, same value as unit 01 uses.
constexpr int kGridStrideBlocks = 504;

void random_gen(std::vector<float> &x) {
    std::mt19937 rng(42);

    std::uniform_real_distribution<float> dist(-10000.0f, 10000.0f);

    for (float &v : x) {
        v = dist(rng);
    }
}

// Compare GPU output `got` with the CPU reference `ref`, print PASS/FAIL.
//
// Exact `!=` on purpose: y = a * x is a single IEEE-754 multiply, correctly
// rounded on both CPU and GPU, so the results must match bit for bit.
bool verify(const char *name, const std::vector<float> &got, const std::vector<float> &ref) {
    std::size_t mismatches = 0;
    std::size_t first_bad = 0;

    for (std::size_t i = 0; i < got.size(); i++) {
        if (got[i] != ref[i]) {
            if (mismatches == 0) {
                first_bad = i;
            }
            mismatches++;
        }
    }

    if (mismatches == 0) {
        std::cout << name << " verify: PASS\n";
        return true;
    }

    std::cout << name << " verify: FAIL, " << mismatches << " / " << got.size()
              << " mismatches, first at i = " << first_bad
              << " (got " << got[first_bad] << ", expected " << ref[first_bad] << ")\n";
    return false;
}

} // namespace

__global__ void vector_scale_kernel(float *A, float *B, float scale, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        B[idx] = A[idx] * scale;
    }
}

__global__ void vector_scale_grid_stride(float *A, float *B, float scale, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < size; i += stride) {
        B[i] = A[i] * scale;
    }
}

void vector_scale_cpu(float *A, float *B, float scale, int size) {
    for (int i = 0; i < size; i++) {
        B[i] = A[i] * scale;
    }
}

// Run, verify and time every variant once for a single size `n`.
static void vector_scale_n(int n) {
    std::cout << "==== vector_scale, n = " << n << " ====\n";

    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);

    // y gets the GPU result copied back; y_ref is the CPU reference. Kept
    // separate so the comparison is between two independent computations.
    std::vector<float> x(n), y(n), y_ref(n);

    random_gen(x);

    float *d_x, *d_y;

    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_y, bytes);

    cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice);

    // CPU first: y_ref must exist before any GPU kernel can be checked.
    // Fewer warmup/reps than the GPU defaults (5/30): at n = 1e8 one pass
    // takes on the order of 100 ms, so 35 runs would be slow.
    BenchResult result_cpu = benchmark_cpu([&]() {
        vector_scale_cpu(x.data(), y_ref.data(), kScale, n);
    }, 1, 5);

    // Each element: read x[i] and write y[i] -> 2 floats moved per element.
    const std::size_t total_bytes = 2 * bytes;

    // Ceil-divide so the last partial block covers the tail when n is not a
    // multiple of kBlockSize; the `idx < size` check masks the extra threads.
    const int numBlocks = (n + kBlockSize - 1) / kBlockSize;

    // Fill d_y with 0xFF bytes (a NaN pattern) before each kernel, so an
    // element the kernel never writes can't pass by holding a correct value
    // left over from the previous kernel. NaN != anything, including itself.
    cudaMemset(d_y, 0xFF, bytes);

    BenchResult result_gpu = benchmark_gpu([&]() {
        vector_scale_kernel<<<numBlocks, kBlockSize>>>(d_x, d_y, kScale, n);
    });

    cudaMemcpy(y.data(), d_y, bytes, cudaMemcpyDeviceToHost);
    verify("Regular_parallel", y, y_ref);
    report("Regular_parallel", result_gpu, total_bytes);


    cudaMemset(d_y, 0xFF, bytes);

    BenchResult result_gpu_2 = benchmark_gpu([&]() {
        vector_scale_grid_stride<<<kGridStrideBlocks, kBlockSize>>>(d_x, d_y, kScale, n);
    });

    cudaMemcpy(y.data(), d_y, bytes, cudaMemcpyDeviceToHost);
    verify("Grid_Stride", y, y_ref);
    report("Grid_Stride", result_gpu_2, total_bytes);


    // No `bytes` argument on purpose: report() measures utilization against
    // the GPU's theoretical DRAM bandwidth, which is meaningless for the CPU.
    report("CPU", result_cpu);

    cudaFree(d_x);
    cudaFree(d_y);
}

void vector_scale() {
    // - 1, 100, 256: small sizes, where launch overhead dominates the time.
    // - 1, 100, 1000: not multiples of kBlockSize (256), so the tail check
    //   `idx < size` is actually exercised.
    // - 1e8: the bandwidth baseline. 1 << 20 is still only 4 MiB per array,
    //   small enough to sit in L2, so it doesn't measure DRAM bandwidth.
    const int sizes[] = {1, 100, 256, 1000, 1 << 20, 100000000};

    for (int n : sizes) {
        vector_scale_n(n);
    }
}
