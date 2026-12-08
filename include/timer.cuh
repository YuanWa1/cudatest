//
// Created by jxmwa on 10/7/2026.
//

#ifndef CUDAGPU_TIMER_CUH
#define CUDAGPU_TIMER_CUH
#include <algorithm>
#include <numeric>
#include <chrono>
#include <cstddef>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

struct GpuTimer
{
    cudaEvent_t start_event;
    cudaEvent_t stop_event;

    GpuTimer()
    {
        cudaEventCreate(&start_event);
        cudaEventCreate(&stop_event);
    }

    ~GpuTimer()
    {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    void start()
    {
        cudaEventRecord(start_event);
    }

    float stop_ms()
    {
        cudaEventRecord(stop_event);

        cudaEventSynchronize(stop_event);

        float ms = 0.0f;

        cudaEventElapsedTime(
            &ms,
            start_event,
            stop_event
        );

        return ms;
    }
};

struct BenchResult
{
    float min_ms;
    float median_ms;
    float mean_ms;
};


template <class F>
[[nodiscard]] BenchResult benchmark_gpu(F&& launch,
                          int warmup = 5,
                          int reps = 30)
{
    // Warmup
    for (int i = 0; i < warmup; ++i)
    {
        launch();
    }

    cudaDeviceSynchronize();

    // Actual benchmark
    std::vector<float> times;
    times.reserve(reps);

    GpuTimer timer;

    for (int i = 0; i < reps; ++i)
    {
        timer.start();

        launch();

        times.push_back(timer.stop_ms());
    }

    // Statistics
    std::sort(times.begin(), times.end());

    const float min_ms = times.front();

    const float median_ms =
        times[times.size() / 2];

    const float mean_ms =
        std::accumulate(times.begin(), times.end(), 0.0f)
        / static_cast<float>(times.size());

    return {
        min_ms,
        median_ms,
        mean_ms
    };
}

inline double bandwidth_GBps(std::size_t bytes, float ms)
{
    return static_cast<double>(bytes) / (ms * 1e-3) / 1e9;
}

// Theoretical peak DRAM bandwidth of the current device, in GB/s.
//
// The result is cached in a function-local static: the device attributes
// don't change during a run, and caching means the hardware info below is
// queried and printed only once, no matter how many kernels get reported.
// Caveat: the cache is tied to whichever device is current on the first
// call; switching devices with cudaSetDevice later won't refresh it.
inline double theoretical_bandwidth_GBps()
{
    static const double peak_GBps = []
    {
        int device = 0;
        cudaGetDevice(&device);

        int memory_clock_khz = 0;
        int memory_bus_width_bits = 0;

        cudaDeviceGetAttribute(
            &memory_clock_khz,
            cudaDevAttrMemoryClockRate,
            device
        );

        cudaDeviceGetAttribute(
            &memory_bus_width_bits,
            cudaDevAttrGlobalMemoryBusWidth,
            device
        );

        const double memory_clock_hz =
            static_cast<double>(memory_clock_khz) * 1e3;
        std::cout << "Memory Clock: " << memory_clock_hz << " Hz" << std::endl;

        const double bus_width_bytes =
            static_cast<double>(memory_bus_width_bits) / 8.0;
        std::cout << "Bus Width: " << bus_width_bytes << " bytes" << std::endl;

        std::cout << "Theoretical Bandwidth: ";
        std::cout << 2.0 * memory_clock_hz * bus_width_bytes / 1e9 << std::endl;

        return 2.0 * memory_clock_hz * bus_width_bytes / 1e9;
    }();

    return peak_GBps;
}

inline double bandwidth_utilization(double measured_GBps)
{
    return measured_GBps / theoretical_bandwidth_GBps() * 100.0;
}

// Print a benchmark result and, when `bytes` is non-zero, the achieved
// bandwidth and its share of the theoretical peak.
//
// - name:  label printed in the header line, e.g. "GPU1".
// - r:     result returned by benchmark_gpu / benchmark_cpu.
// - bytes: total bytes the measured code reads + writes per run. It is
//          kernel-specific (vector add moves 3 * N floats), so the caller
//          supplies it. Pass 0 (the default) to print timings only.
//
// Bandwidth is computed from the median, which is less sensitive to
// outlier runs than the mean and more representative than the min.
//
// Returns the achieved bandwidth in GB/s, or 0.0 when bytes == 0, so the
// caller can compare kernels afterwards; ignoring it is fine.
inline double report(const char* name, const BenchResult& r, std::size_t bytes = 0)
{
    std::cout << name << " Benchmark:\n";
    std::cout << "Min: " << r.min_ms << " ms, "
              << "Median: " << r.median_ms << " ms, "
              << "Mean: " << r.mean_ms << " ms\n";

    if (bytes == 0)
    {
        return 0.0;
    }

    const double bw = bandwidth_GBps(bytes, r.median_ms);

    // Compute utilization before starting the output line: the first call
    // to theoretical_bandwidth_GBps() prints hardware info, which would
    // otherwise land in the middle of the "Achieved Bandwidth" line.
    const double util = bandwidth_utilization(bw);

    std::cout << "Achieved Bandwidth: " << bw << " GB/s ("
              << util << "% of theoretical peak)\n";

    return bw;
}




/////////////////////////////////
/////////////////////////////////
/////////////////////////////////
//CPU
template <class F>
[[nodiscard]] BenchResult benchmark_cpu(F&& run,
                          int warmup = 5,
                          int reps = 30)
{
    // Warmup
    for (int i = 0; i < warmup; ++i)
    {
        run();
    }

    // Actual benchmark
    std::vector<float> times;
    times.reserve(reps);

    for (int i = 0; i < reps; ++i)
    {
        const auto start =
            std::chrono::steady_clock::now();

        run();

        const auto stop =
            std::chrono::steady_clock::now();

        const auto duration =
            std::chrono::duration<float, std::milli>(
                stop - start
            );

        times.push_back(duration.count());
    }

    // Statistics
    std::sort(times.begin(), times.end());

    const float min_ms = times.front();

    const float median_ms =
        times[times.size() / 2];

    const float mean_ms =
        std::accumulate(times.begin(), times.end(), 0.0f)
        / static_cast<float>(times.size());

    return {
        min_ms,
        median_ms,
        mean_ms
    };
}

#endif //CUDAGPU_TIMER_CUH