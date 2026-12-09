// tools/pcie_bandwidth_probe.cu - standalone per-device PCIe bandwidth and latency probe.
//
// Measures pinned host-to-device (H2D) and device-to-host (D2H) bandwidth (best and median GB/s after
// warm-up) and 64 KiB transfer latency (average microseconds) for every visible CUDA device.
// Leaves persistence mode, clocks, and other device state untouched and never calls cudaDeviceReset().
//
// Compile and run (B550, CUDA 12.4 / sm_86):
//   mkdir -p build && nvcc -O2 -std=c++17 -arch=sm_86 tools/pcie_bandwidth_probe.cu -o build/pcie_bandwidth_probe && ./build/pcie_bandwidth_probe
// Optional arguments:
//   ./build/pcie_bandwidth_probe --buffer-mib 256 --iterations 20

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int kDefaultBufferMiB = 256;
constexpr int kDefaultIterations = 20;
constexpr int kWarmupIterations = 2;
constexpr std::size_t kSmallBytes = 64ULL << 10;
constexpr int kSmallWarmupIterations = 16;
constexpr int kSmallIterations = 200;

struct Options {
    int buffer_mib = kDefaultBufferMiB;
    int iterations = kDefaultIterations;
};

struct DeviceResult {
    int device = 0;
    std::string name;
    std::string pci_bus_id;
    double h2d_best_gbps = 0.0;
    double h2d_median_gbps = 0.0;
    double d2h_best_gbps = 0.0;
    double d2h_median_gbps = 0.0;
    double small_us = 0.0;
};

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [--buffer-mib N] [--iterations N] [--help]\n"
        "  --buffer-mib N   Pinned transfer buffer size in MiB (default: %d)\n"
        "  --iterations N   Timed iterations per direction after warm-up (default: %d)\n",
        argv0, kDefaultBufferMiB, kDefaultIterations);
}

bool parse_positive_int(const char* text, const char* flag, int* out) {
    if (text == nullptr || *text == '\0') {
        std::fprintf(stderr, "error: missing value for %s\n", flag);
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || val <= 0 ||
        val > static_cast<long long>(std::numeric_limits<int>::max())) {
        std::fprintf(stderr, "error: invalid positive integer for %s: '%s'\n", flag, text);
        return false;
    }
    *out = static_cast<int>(val);
    return true;
}

bool parse_args(int argc, char** argv, Options* opts, bool* show_help) {
    *show_help = false;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
            *show_help = true;
            return true;
        }
        if (std::strcmp(arg, "--buffer-mib") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires an argument\n", arg);
                return false;
            }
            if (!parse_positive_int(argv[++i], "--buffer-mib", &opts->buffer_mib)) return false;
        } else if (std::strncmp(arg, "--buffer-mib=", 13) == 0) {
            if (!parse_positive_int(arg + 13, "--buffer-mib", &opts->buffer_mib)) return false;
        } else if (std::strcmp(arg, "--iterations") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires an argument\n", arg);
                return false;
            }
            if (!parse_positive_int(argv[++i], "--iterations", &opts->iterations)) return false;
        } else if (std::strncmp(arg, "--iterations=", 13) == 0) {
            if (!parse_positive_int(arg + 13, "--iterations", &opts->iterations)) return false;
        } else {
            std::fprintf(stderr, "error: unknown argument: '%s'\n", arg);
            return false;
        }
    }
    const std::size_t max_mib = std::numeric_limits<std::size_t>::max() / (1024ULL * 1024ULL);
    if (static_cast<std::size_t>(opts->buffer_mib) > max_mib) {
        std::fprintf(stderr, "error: --buffer-mib %d overflows size_t\n", opts->buffer_mib);
        return false;
    }
    return true;
}

std::string sanitize_name(const char* raw) {
    std::string out;
    if (raw == nullptr) return out;
    for (const char* p = raw; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == '"') {
            out.push_back('\'');
        } else if (c < 0x20 || c == 0x7f) {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

bool report_cuda_error(int dev, const char* stage, cudaError_t err) {
    if (err == cudaSuccess) return true;
    std::fprintf(stderr, "device=%d error stage=%s msg=\"%s\"\n", dev, stage, cudaGetErrorString(err));
    (void) cudaGetLastError();
    return false;
}

void compute_best_and_median(std::vector<double>& samples, double* best_out, double* median_out) {
    std::sort(samples.begin(), samples.end());
    *best_out = samples.back();
    const std::size_t n = samples.size();
    if (n % 2 == 1) {
        *median_out = samples[n / 2];
    } else {
        *median_out = 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    }
}

bool measure_bandwidth(int dev, void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                       cudaStream_t stream, int iterations, const char* label, double* best_gbps,
                       double* median_gbps) {
    using Clock = std::chrono::steady_clock;

    for (int w = 0; w < kWarmupIterations; ++w) {
        if (!report_cuda_error(dev, label, cudaMemcpyAsync(dst, src, bytes, kind, stream))) return false;
    }
    if (!report_cuda_error(dev, "cudaStreamSynchronize(warmup)", cudaStreamSynchronize(stream))) return false;

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const Clock::time_point t0 = Clock::now();
        if (!report_cuda_error(dev, label, cudaMemcpyAsync(dst, src, bytes, kind, stream))) return false;
        if (!report_cuda_error(dev, "cudaStreamSynchronize(iter)", cudaStreamSynchronize(stream))) return false;
        const Clock::time_point t1 = Clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double gbps = (static_cast<double>(bytes) / std::max(sec, 1e-12)) / 1e9;
        samples.push_back(gbps);
    }

    compute_best_and_median(samples, best_gbps, median_gbps);
    return true;
}

bool measure_small_latency_us(int dev, void* d_buf, const void* h_buf, cudaStream_t stream, double* small_us) {
    using Clock = std::chrono::steady_clock;

    for (int w = 0; w < kSmallWarmupIterations; ++w) {
        if (!report_cuda_error(dev, "cudaMemcpyAsync(small_warmup)",
                               cudaMemcpyAsync(d_buf, h_buf, kSmallBytes, cudaMemcpyHostToDevice, stream))) {
            return false;
        }
        if (!report_cuda_error(dev, "cudaStreamSynchronize(small_warmup)", cudaStreamSynchronize(stream))) {
            return false;
        }
    }

    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < kSmallIterations; ++i) {
        if (!report_cuda_error(dev, "cudaMemcpyAsync(small)",
                               cudaMemcpyAsync(d_buf, h_buf, kSmallBytes, cudaMemcpyHostToDevice, stream))) {
            return false;
        }
        if (!report_cuda_error(dev, "cudaStreamSynchronize(small)", cudaStreamSynchronize(stream))) {
            return false;
        }
    }
    const Clock::time_point t1 = Clock::now();
    const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    *small_us = total_us / static_cast<double>(kSmallIterations);
    return true;
}

bool probe_device(int dev, std::size_t buffer_bytes, int iterations, DeviceResult* out) {
    if (!report_cuda_error(dev, "cudaSetDevice", cudaSetDevice(dev))) return false;

    cudaDeviceProp prop{};
    if (!report_cuda_error(dev, "cudaGetDeviceProperties", cudaGetDeviceProperties(&prop, dev))) return false;

    void* h_buf = nullptr;
    void* d_buf = nullptr;
    cudaStream_t stream = nullptr;

    auto cleanup = [&]() -> bool {
        bool ok = true;
        if (stream != nullptr) {
            if (!report_cuda_error(dev, "cudaStreamDestroy", cudaStreamDestroy(stream))) ok = false;
            stream = nullptr;
        }
        if (d_buf != nullptr) {
            if (!report_cuda_error(dev, "cudaFree", cudaFree(d_buf))) ok = false;
            d_buf = nullptr;
        }
        if (h_buf != nullptr) {
            if (!report_cuda_error(dev, "cudaFreeHost", cudaFreeHost(h_buf))) ok = false;
            h_buf = nullptr;
        }
        return ok;
    };

    const std::size_t alloc_bytes = std::max(buffer_bytes, kSmallBytes);
    if (!report_cuda_error(dev, "cudaHostAlloc", cudaHostAlloc(&h_buf, alloc_bytes, cudaHostAllocDefault))) {
        (void) cleanup();
        return false;
    }
    std::memset(h_buf, 0x5A, alloc_bytes);

    if (!report_cuda_error(dev, "cudaMalloc", cudaMalloc(&d_buf, alloc_bytes))) {
        (void) cleanup();
        return false;
    }
    if (!report_cuda_error(dev, "cudaStreamCreate", cudaStreamCreate(&stream))) {
        (void) cleanup();
        return false;
    }
    if (!report_cuda_error(dev, "cudaMemsetAsync(init)", cudaMemsetAsync(d_buf, 0xA5, alloc_bytes, stream))) {
        (void) cleanup();
        return false;
    }
    if (!report_cuda_error(dev, "cudaStreamSynchronize(init)", cudaStreamSynchronize(stream))) {
        (void) cleanup();
        return false;
    }

    double h2d_best = 0.0;
    double h2d_median = 0.0;
    double d2h_best = 0.0;
    double d2h_median = 0.0;
    double small_us = 0.0;

    if (!measure_bandwidth(dev, d_buf, h_buf, buffer_bytes, cudaMemcpyHostToDevice, stream, iterations,
                           "cudaMemcpyAsync(H2D)", &h2d_best, &h2d_median)) {
        (void) cleanup();
        return false;
    }
    if (!measure_bandwidth(dev, h_buf, d_buf, buffer_bytes, cudaMemcpyDeviceToHost, stream, iterations,
                           "cudaMemcpyAsync(D2H)", &d2h_best, &d2h_median)) {
        (void) cleanup();
        return false;
    }
    if (!measure_small_latency_us(dev, d_buf, h_buf, stream, &small_us)) {
        (void) cleanup();
        return false;
    }

    if (!cleanup()) return false;

    char pci[32];
    std::snprintf(pci, sizeof(pci), "%04x:%02x:%02x.0", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);

    out->device = dev;
    out->name = sanitize_name(prop.name);
    out->pci_bus_id = pci;
    out->h2d_best_gbps = h2d_best;
    out->h2d_median_gbps = h2d_median;
    out->d2h_best_gbps = d2h_best;
    out->d2h_median_gbps = d2h_median;
    out->small_us = small_us;
    return true;
}

double safe_ratio(double fastest, double slowest) {
    if (slowest <= 0.0) return 0.0;
    return fastest / slowest;
}

}  // namespace

int main(int argc, char** argv) {
    Options opts;
    bool show_help = false;
    if (!parse_args(argc, argv, &opts, &show_help)) {
        print_usage(argv[0]);
        return 2;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    int device_count = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&device_count);
    if (count_err != cudaSuccess) {
        std::fprintf(stderr, "error stage=cudaGetDeviceCount msg=\"%s\"\n", cudaGetErrorString(count_err));
        return 1;
    }
    if (device_count <= 0) {
        std::fprintf(stderr, "error: no visible CUDA devices\n");
        return 1;
    }

    const std::size_t buffer_bytes = static_cast<std::size_t>(opts.buffer_mib) * (1024ULL * 1024ULL);
    std::vector<DeviceResult> results;
    results.reserve(static_cast<std::size_t>(device_count));

    for (int dev = 0; dev < device_count; ++dev) {
        DeviceResult res;
        if (probe_device(dev, buffer_bytes, opts.iterations, &res)) {
            std::printf(
                "device=%d name=\"%s\" pci=%s h2d_GBps=%.3f h2d_median_GBps=%.3f "
                "d2h_GBps=%.3f d2h_median_GBps=%.3f small_us=%.1f iterations=%d buffer_mib=%d\n",
                res.device, res.name.c_str(), res.pci_bus_id.c_str(), res.h2d_best_gbps, res.h2d_median_gbps,
                res.d2h_best_gbps, res.d2h_median_gbps, res.small_us, opts.iterations, opts.buffer_mib);
            results.push_back(res);
        }
    }

    if (results.empty()) {
        std::fprintf(stderr, "error: no CUDA device produced a measurement (devices_total=%d)\n", device_count);
        return 1;
    }

    const DeviceResult* h2d_fast = &results[0];
    const DeviceResult* h2d_slow = &results[0];
    const DeviceResult* d2h_fast = &results[0];
    const DeviceResult* d2h_slow = &results[0];
    for (const DeviceResult& r : results) {
        if (r.h2d_best_gbps > h2d_fast->h2d_best_gbps) h2d_fast = &r;
        if (r.h2d_best_gbps < h2d_slow->h2d_best_gbps) h2d_slow = &r;
        if (r.d2h_best_gbps > d2h_fast->d2h_best_gbps) d2h_fast = &r;
        if (r.d2h_best_gbps < d2h_slow->d2h_best_gbps) d2h_slow = &r;
    }

    std::printf(
        "summary devices_ok=%zu devices_total=%d h2d_fastest_dev=%d h2d_slowest_dev=%d h2d_ratio=%.3f "
        "h2d_median_ratio=%.3f d2h_fastest_dev=%d d2h_slowest_dev=%d d2h_ratio=%.3f d2h_median_ratio=%.3f\n",
        results.size(), device_count, h2d_fast->device, h2d_slow->device,
        safe_ratio(h2d_fast->h2d_best_gbps, h2d_slow->h2d_best_gbps),
        safe_ratio(h2d_fast->h2d_median_gbps, h2d_slow->h2d_median_gbps),
        d2h_fast->device, d2h_slow->device,
        safe_ratio(d2h_fast->d2h_best_gbps, d2h_slow->d2h_best_gbps),
        safe_ratio(d2h_fast->d2h_median_gbps, d2h_slow->d2h_median_gbps));

    return 0;
}
