//
// Created by jxmwa on 10/7/2026.
//
#include <cuda_runtime.h>
#include <iostream>

#include "timer.cuh"

#include <random>
#include <vector>

#define BLUR_SIZE 1

__global__ void blurKernel(unsigned char *in, unsigned char *out, int w, int h) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < w && row < h) {
        int pixVal = 0;
        int pixels = 0;

        // Average the surrounding pixels for blur effect
        for (int blurRow = -BLUR_SIZE; blurRow < BLUR_SIZE + 1; ++blurRow) {
            for (int blurCol = -BLUR_SIZE; blurCol < BLUR_SIZE + 1; ++blurCol) {
                int curRow = row + blurRow;
                int curCol = col + blurCol;

                // Check if within image bounds
                if (curRow > -1 && curRow < h && curCol > -1 && curCol < w) {
                    pixVal += in[curRow * w + curCol];
                    pixels++; // Keep track of number of pixels in the average
                }
            }
        }

        out[row * w + col] = static_cast<unsigned char>(pixVal / pixels);
    }
}

void blurCPU(const unsigned char* in, unsigned char* out, int w, int h) {
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            int pixVal = 0, pixels = 0;
            for (int dr = -BLUR_SIZE; dr <= BLUR_SIZE; ++dr) {
                for (int dc = -BLUR_SIZE; dc <= BLUR_SIZE; ++dc) {
                    int r = row + dr, c = col + dc;
                    if (r >= 0 && r < h && c >= 0 && c < w) {
                        pixVal += in[r * w + c];
                        ++pixels;
                    }
                }
            }
            out[row * w + col] = static_cast<unsigned char>(pixVal / pixels);
        }
    }
}

void imageBlur() {
    // 约 4K 分辨率，故意选非 16 的倍数测试边界
    constexpr int w = 16384, h = 8192;
    constexpr size_t num_pixels = static_cast<size_t>(w) * h;
    constexpr size_t bytes = num_pixels * sizeof(unsigned char);

    std::vector<unsigned char> h_in(num_pixels);
    std::vector<unsigned char> h_out(num_pixels);
    std::vector<unsigned char> h_ref(num_pixels);

    // 随机生成 0~255 的灰度图（固定种子方便复现）
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto& px : h_in) px = static_cast<unsigned char>(dist(rng));

    // CPU 算参考答案（也可以顺手用你的 timer 测一下 CPU 耗时）
    blurCPU(h_in.data(), h_ref.data(), w, h);

    unsigned char *d_in = nullptr, *d_out = nullptr;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);
    cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice);

    dim3 dimBlock(32, 8);
    dim3 dimGrid((w + dimBlock.x - 1) / dimBlock.x,
             (h + dimBlock.y - 1) / dimBlock.y);

    BenchResult result_gpu = benchmark_gpu([&]() {
        // 注意：Grid 在前，Block 在后
        blurKernel<<<dimGrid, dimBlock>>>(d_in, d_out, w, h);
    });

    // 有效带宽按“读一遍输入 + 写一遍输出”算（单位字节是 unsigned char）
    const size_t total_bytes = 2ULL * bytes;
    report("ImageBlur_4K", result_gpu, total_bytes);

    cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    // 校验结果（只打印前 5 个错误，防止刷屏）
    int errors = 0;
    for (size_t i = 0; i < num_pixels; ++i) {
        if (h_out[i] != h_ref[i]) {
            if (errors < 5) {
                std::cout << "Mismatch at " << i << ": expected "
                          << (int)h_ref[i] << ", got " << (int)h_out[i] << '\n';
            }
            ++errors;
        }
    }
    std::cout << (errors == 0 ? "PASS!" : "FAIL, total errors: " + std::to_string(errors)) << '\n';

    cudaFree(d_in);
    cudaFree(d_out);
}