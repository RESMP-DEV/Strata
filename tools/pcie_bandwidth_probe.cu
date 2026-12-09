// tools/pcie_bandwidth_probe.cu - standalone per-device PCIe, VRAM, and P2P/staged fabric probe.
//
// Measures pinned host-to-device (H2D), device-to-host (D2H), and on-device D2D VRAM bandwidth
// (best and median GB/s after warm-up), 64 KiB transfer latency (average microseconds) for every
// visible CUDA device, and ordered-pair P2P vs host-staged GPU-to-GPU transfers across devices.
// Leaves persistence mode, clocks, and other device state untouched and never calls cudaDeviceReset().
//
// Compile and run (B550, CUDA 12.4 / sm_86):
//   mkdir -p build && nvcc -O2 -std=c++17 -arch=sm_86 tools/pcie_bandwidth_probe.cu -o build/pcie_bandwidth_probe && ./build/pcie_bandwidth_probe
// Optional arguments:
//   ./build/pcie_bandwidth_probe --buffer-mib 256 --iterations 20
//   ./build/pcie_bandwidth_probe --buffer-mib 256 --iterations 20 --skip-p2p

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
    bool skip_p2p = false;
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
    double vram_best_gbps = 0.0;
    double vram_median_gbps = 0.0;
};

struct PairResult {
    int src = 0;
    int dst = 0;
    int p2p_can = 0;
    int p2p_rank = -1;
    int p2p_atomic = 0;
    bool p2p_enabled = false;
    bool p2p_measured = false;
    bool p2p_verified = false;
    std::string p2p_err;
    double p2p_best_gbps = 0.0;
    double p2p_median_gbps = 0.0;
    double p2p_small_us = 0.0;
    double staged_best_gbps = 0.0;
    double staged_median_gbps = 0.0;
    double bidir_staged_gbps = 0.0;
};

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [--buffer-mib N] [--iterations N] [--skip-p2p] [--help]\n"
        "  --buffer-mib N   Pinned transfer buffer size in MiB (default: %d)\n"
        "  --iterations N   Timed iterations per direction after warm-up (default: %d)\n"
        "  --skip-p2p       Skip ordered-pair P2P and cross-GPU host-staged measurements\n",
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
        } else if (std::strcmp(arg, "--skip-p2p") == 0) {
            opts->skip_p2p = true;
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
    void* d_buf2 = nullptr;
    cudaStream_t stream = nullptr;

    auto cleanup = [&]() -> bool {
        bool ok = true;
        if (stream != nullptr) {
            if (!report_cuda_error(dev, "cudaStreamDestroy", cudaStreamDestroy(stream))) ok = false;
            stream = nullptr;
        }
        if (d_buf2 != nullptr) {
            if (!report_cuda_error(dev, "cudaFree(d_buf2)", cudaFree(d_buf2))) ok = false;
            d_buf2 = nullptr;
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
    if (!report_cuda_error(dev, "cudaMalloc(d_buf2)", cudaMalloc(&d_buf2, alloc_bytes))) {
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
    if (!report_cuda_error(dev, "cudaMemsetAsync(init2)", cudaMemsetAsync(d_buf2, 0x3C, alloc_bytes, stream))) {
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
    double vram_best = 0.0;
    double vram_median = 0.0;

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
    if (!measure_bandwidth(dev, d_buf2, d_buf, buffer_bytes, cudaMemcpyDeviceToDevice, stream, iterations,
                           "cudaMemcpyAsync(D2D)", &vram_best, &vram_median)) {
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
    out->vram_best_gbps = vram_best;
    out->vram_median_gbps = vram_median;
    return true;
}

double safe_ratio(double fastest, double slowest) {
    if (slowest <= 0.0) return 0.0;
    return fastest / slowest;
}

bool probe_pair(int src, int dst, std::size_t buffer_bytes, int iterations, PairResult* out) {
    using Clock = std::chrono::steady_clock;

    *out = PairResult{};
    out->src = src;
    out->dst = dst;

    int can_access = 0;
    const cudaError_t can_err = cudaDeviceCanAccessPeer(&can_access, src, dst);
    if (can_err != cudaSuccess) {
        report_cuda_error(src, "cudaDeviceCanAccessPeer", can_err);
        can_access = 0;
    }
    out->p2p_can = can_access;

    int perf_rank = -1;
    if (cudaDeviceGetP2PAttribute(&perf_rank, cudaDevP2PAttrPerformanceRank, src, dst) != cudaSuccess) {
        (void) cudaGetLastError();
        perf_rank = -1;
    }
    out->p2p_rank = perf_rank;

    int native_atomic = 0;
    if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported, src, dst) != cudaSuccess) {
        (void) cudaGetLastError();
        native_atomic = 0;
    }
    out->p2p_atomic = native_atomic;

    const std::size_t alloc_bytes = std::max(buffer_bytes, kSmallBytes);
    bool peer_enabled_by_us = false;
    void* d_src_ab = nullptr;
    void* d_dst_ab = nullptr;
    void* d_src_ba = nullptr;
    void* d_dst_ba = nullptr;
    void* h_stage_ab = nullptr;
    void* h_stage_ba = nullptr;
    cudaStream_t stream_src_ab = nullptr;
    cudaStream_t stream_dst_ab = nullptr;
    cudaStream_t stream_dst_ba = nullptr;
    cudaStream_t stream_src_ba = nullptr;
    cudaEvent_t event_ab = nullptr;
    cudaEvent_t event_ba = nullptr;

    auto cleanup = [&]() -> bool {
        bool ok = true;
        if (peer_enabled_by_us) {
            if (report_cuda_error(src, "cudaSetDevice(p2p_cleanup)", cudaSetDevice(src))) {
                const cudaError_t dis_err = cudaDeviceDisablePeerAccess(dst);
                if (dis_err != cudaSuccess && dis_err != cudaErrorPeerAccessNotEnabled) {
                    report_cuda_error(src, "cudaDeviceDisablePeerAccess", dis_err);
                    ok = false;
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                ok = false;
            }
            peer_enabled_by_us = false;
        }
        if (cudaSetDevice(src) == cudaSuccess) {
            if (event_ab != nullptr) {
                if (!report_cuda_error(src, "cudaEventDestroy(event_ab)", cudaEventDestroy(event_ab))) ok = false;
                event_ab = nullptr;
            }
            if (stream_src_ab != nullptr) {
                if (!report_cuda_error(src, "cudaStreamDestroy(stream_src_ab)", cudaStreamDestroy(stream_src_ab))) {
                    ok = false;
                }
                stream_src_ab = nullptr;
            }
            if (stream_src_ba != nullptr) {
                if (!report_cuda_error(src, "cudaStreamDestroy(stream_src_ba)", cudaStreamDestroy(stream_src_ba))) {
                    ok = false;
                }
                stream_src_ba = nullptr;
            }
            if (d_src_ab != nullptr) {
                if (!report_cuda_error(src, "cudaFree(d_src_ab)", cudaFree(d_src_ab))) ok = false;
                d_src_ab = nullptr;
            }
            if (d_dst_ba != nullptr) {
                if (!report_cuda_error(src, "cudaFree(d_dst_ba)", cudaFree(d_dst_ba))) ok = false;
                d_dst_ba = nullptr;
            }
        } else {
            (void) cudaGetLastError();
            ok = false;
        }
        if (cudaSetDevice(dst) == cudaSuccess) {
            if (event_ba != nullptr) {
                if (!report_cuda_error(dst, "cudaEventDestroy(event_ba)", cudaEventDestroy(event_ba))) ok = false;
                event_ba = nullptr;
            }
            if (stream_dst_ab != nullptr) {
                if (!report_cuda_error(dst, "cudaStreamDestroy(stream_dst_ab)", cudaStreamDestroy(stream_dst_ab))) {
                    ok = false;
                }
                stream_dst_ab = nullptr;
            }
            if (stream_dst_ba != nullptr) {
                if (!report_cuda_error(dst, "cudaStreamDestroy(stream_dst_ba)", cudaStreamDestroy(stream_dst_ba))) {
                    ok = false;
                }
                stream_dst_ba = nullptr;
            }
            if (d_dst_ab != nullptr) {
                if (!report_cuda_error(dst, "cudaFree(d_dst_ab)", cudaFree(d_dst_ab))) ok = false;
                d_dst_ab = nullptr;
            }
            if (d_src_ba != nullptr) {
                if (!report_cuda_error(dst, "cudaFree(d_src_ba)", cudaFree(d_src_ba))) ok = false;
                d_src_ba = nullptr;
            }
        } else {
            (void) cudaGetLastError();
            ok = false;
        }
        if (h_stage_ab != nullptr) {
            if (!report_cuda_error(src, "cudaFreeHost(h_stage_ab)", cudaFreeHost(h_stage_ab))) ok = false;
            h_stage_ab = nullptr;
        }
        if (h_stage_ba != nullptr) {
            if (!report_cuda_error(dst, "cudaFreeHost(h_stage_ba)", cudaFreeHost(h_stage_ba))) ok = false;
            h_stage_ba = nullptr;
        }
        return ok;
    };

    if (!report_cuda_error(src, "cudaSetDevice(pair_src)", cudaSetDevice(src))) {
        (void) cleanup();
        return false;
    }
    if (!report_cuda_error(src, "cudaHostAlloc(h_stage_ab)",
                           cudaHostAlloc(&h_stage_ab, alloc_bytes, cudaHostAllocPortable)) ||
        !report_cuda_error(src, "cudaHostAlloc(h_stage_ba)",
                           cudaHostAlloc(&h_stage_ba, alloc_bytes, cudaHostAllocPortable)) ||
        !report_cuda_error(src, "cudaMalloc(d_src_ab)", cudaMalloc(&d_src_ab, alloc_bytes)) ||
        !report_cuda_error(src, "cudaMalloc(d_dst_ba)", cudaMalloc(&d_dst_ba, alloc_bytes)) ||
        !report_cuda_error(src, "cudaStreamCreate(stream_src_ab)", cudaStreamCreate(&stream_src_ab)) ||
        !report_cuda_error(src, "cudaStreamCreate(stream_src_ba)", cudaStreamCreate(&stream_src_ba)) ||
        !report_cuda_error(src, "cudaEventCreateWithFlags(event_ab)",
                           cudaEventCreateWithFlags(&event_ab, cudaEventDisableTiming))) {
        (void) cleanup();
        return false;
    }

    if (!report_cuda_error(dst, "cudaSetDevice(pair_dst)", cudaSetDevice(dst))) {
        (void) cleanup();
        return false;
    }
    if (!report_cuda_error(dst, "cudaMalloc(d_dst_ab)", cudaMalloc(&d_dst_ab, alloc_bytes)) ||
        !report_cuda_error(dst, "cudaMalloc(d_src_ba)", cudaMalloc(&d_src_ba, alloc_bytes)) ||
        !report_cuda_error(dst, "cudaStreamCreate(stream_dst_ab)", cudaStreamCreate(&stream_dst_ab)) ||
        !report_cuda_error(dst, "cudaStreamCreate(stream_dst_ba)", cudaStreamCreate(&stream_dst_ba)) ||
        !report_cuda_error(dst, "cudaEventCreateWithFlags(event_ba)",
                           cudaEventCreateWithFlags(&event_ba, cudaEventDisableTiming))) {
        (void) cleanup();
        return false;
    }

    unsigned char sig_head[64];
    unsigned char sig_tail[64];
    for (std::size_t k = 0; k < 64; ++k) {
        sig_head[k] = static_cast<unsigned char>(((k * 17u + 3u) & 0x7eu) | 0x02u);
        sig_tail[k] = static_cast<unsigned char>(((k * 29u + 7u) & 0x7eu) | 0x04u);
    }

    if (!report_cuda_error(src, "cudaSetDevice(init_src)", cudaSetDevice(src)) ||
        !report_cuda_error(src, "cudaMemsetAsync(d_src_ab)",
                           cudaMemsetAsync(d_src_ab, 0xA5, alloc_bytes, stream_src_ab)) ||
        !report_cuda_error(src, "cudaMemsetAsync(d_dst_ba)",
                           cudaMemsetAsync(d_dst_ba, 0x00, alloc_bytes, stream_src_ba))) {
        (void) cleanup();
        return false;
    }
    if (buffer_bytes >= 128) {
        std::memcpy(h_stage_ab, sig_head, 64);
        std::memcpy(static_cast<unsigned char*>(h_stage_ab) + 64, sig_tail, 64);
        if (!report_cuda_error(src, "cudaMemcpyAsync(sig_head)",
                               cudaMemcpyAsync(d_src_ab, h_stage_ab, 64, cudaMemcpyHostToDevice, stream_src_ab)) ||
            !report_cuda_error(src, "cudaMemcpyAsync(sig_tail)",
                               cudaMemcpyAsync(static_cast<unsigned char*>(d_src_ab) + buffer_bytes - 64,
                                               static_cast<const unsigned char*>(h_stage_ab) + 64, 64,
                                               cudaMemcpyHostToDevice, stream_src_ab))) {
            (void) cleanup();
            return false;
        }
    }
    if (!report_cuda_error(src, "cudaStreamSynchronize(init_src_ab)", cudaStreamSynchronize(stream_src_ab)) ||
        !report_cuda_error(src, "cudaStreamSynchronize(init_src_ba)", cudaStreamSynchronize(stream_src_ba))) {
        (void) cleanup();
        return false;
    }
    std::memset(h_stage_ab, 0x00, alloc_bytes);
    std::memset(h_stage_ba, 0x00, alloc_bytes);

    if (!report_cuda_error(dst, "cudaSetDevice(init_dst)", cudaSetDevice(dst)) ||
        !report_cuda_error(dst, "cudaMemsetAsync(d_dst_ab)",
                           cudaMemsetAsync(d_dst_ab, 0x00, alloc_bytes, stream_dst_ab)) ||
        !report_cuda_error(dst, "cudaMemsetAsync(d_src_ba)",
                           cudaMemsetAsync(d_src_ba, 0x5A, alloc_bytes, stream_dst_ba)) ||
        !report_cuda_error(dst, "cudaStreamSynchronize(init_dst_ab)", cudaStreamSynchronize(stream_dst_ab)) ||
        !report_cuda_error(dst, "cudaStreamSynchronize(init_dst_ba)", cudaStreamSynchronize(stream_dst_ba))) {
        (void) cleanup();
        return false;
    }

    if (!report_cuda_error(src, "cudaSetDevice(p2p_enable)", cudaSetDevice(src))) {
        (void) cleanup();
        return false;
    }
    const cudaError_t enable_err = cudaDeviceEnablePeerAccess(dst, 0);
    if (enable_err == cudaSuccess) {
        peer_enabled_by_us = true;
        out->p2p_enabled = true;
    } else if (enable_err == cudaErrorPeerAccessAlreadyEnabled) {
        (void) cudaGetLastError();
        out->p2p_enabled = true;
    } else {
        out->p2p_enabled = false;
        out->p2p_err = cudaGetErrorName(enable_err);
        (void) cudaGetLastError();
    }

    if (out->p2p_enabled) {
        cudaError_t p2p_err = cudaSuccess;
        for (int w = 0; w < kWarmupIterations && p2p_err == cudaSuccess; ++w) {
            p2p_err = cudaMemcpyPeerAsync(d_dst_ab, dst, d_src_ab, src, buffer_bytes, stream_src_ab);
        }
        if (p2p_err == cudaSuccess) {
            p2p_err = cudaStreamSynchronize(stream_src_ab);
        }

        std::vector<double> p2p_samples;
        p2p_samples.reserve(static_cast<std::size_t>(iterations));
        for (int i = 0; i < iterations && p2p_err == cudaSuccess; ++i) {
            const Clock::time_point t0 = Clock::now();
            p2p_err = cudaMemcpyPeerAsync(d_dst_ab, dst, d_src_ab, src, buffer_bytes, stream_src_ab);
            if (p2p_err == cudaSuccess) p2p_err = cudaStreamSynchronize(stream_src_ab);
            const Clock::time_point t1 = Clock::now();
            if (p2p_err == cudaSuccess) {
                const double sec = std::chrono::duration<double>(t1 - t0).count();
                p2p_samples.push_back((static_cast<double>(buffer_bytes) / std::max(sec, 1e-12)) / 1e9);
            }
        }

        double p2p_small_us = 0.0;
        if (p2p_err == cudaSuccess) {
            for (int w = 0; w < kSmallWarmupIterations && p2p_err == cudaSuccess; ++w) {
                p2p_err = cudaMemcpyPeerAsync(d_dst_ab, dst, d_src_ab, src, kSmallBytes, stream_src_ab);
                if (p2p_err == cudaSuccess) p2p_err = cudaStreamSynchronize(stream_src_ab);
            }
            if (p2p_err == cudaSuccess) {
                const Clock::time_point s0 = Clock::now();
                for (int i = 0; i < kSmallIterations && p2p_err == cudaSuccess; ++i) {
                    p2p_err = cudaMemcpyPeerAsync(d_dst_ab, dst, d_src_ab, src, kSmallBytes, stream_src_ab);
                    if (p2p_err == cudaSuccess) p2p_err = cudaStreamSynchronize(stream_src_ab);
                }
                const Clock::time_point s1 = Clock::now();
                if (p2p_err == cudaSuccess) {
                    p2p_small_us =
                        std::chrono::duration<double, std::micro>(s1 - s0).count() /
                        static_cast<double>(kSmallIterations);
                }
            }
        }

        if (p2p_err == cudaSuccess) {
            if (!report_cuda_error(dst, "cudaSetDevice(p2p_verify_zero)", cudaSetDevice(dst)) ||
                !report_cuda_error(dst, "cudaMemsetAsync(p2p_verify_zero)",
                                   cudaMemsetAsync(d_dst_ab, 0x00, buffer_bytes, stream_dst_ab)) ||
                !report_cuda_error(dst, "cudaStreamSynchronize(p2p_verify_zero)",
                                   cudaStreamSynchronize(stream_dst_ab)) ||
                !report_cuda_error(src, "cudaSetDevice(p2p_verify_copy)", cudaSetDevice(src))) {
                (void) cleanup();
                return false;
            }
            p2p_err = cudaMemcpyPeerAsync(d_dst_ab, dst, d_src_ab, src, buffer_bytes, stream_src_ab);
            if (p2p_err == cudaSuccess) p2p_err = cudaStreamSynchronize(stream_src_ab);
            if (p2p_err == cudaSuccess) {
                std::memset(h_stage_ab, 0x00, buffer_bytes);
                if (!report_cuda_error(dst, "cudaSetDevice(p2p_verify_readback)", cudaSetDevice(dst)) ||
                    !report_cuda_error(dst, "cudaMemcpyAsync(p2p_verify_D2H)",
                                       cudaMemcpyAsync(h_stage_ab, d_dst_ab, buffer_bytes, cudaMemcpyDeviceToHost,
                                                       stream_dst_ab)) ||
                    !report_cuda_error(dst, "cudaStreamSynchronize(p2p_verify_D2H)",
                                       cudaStreamSynchronize(stream_dst_ab))) {
                    (void) cleanup();
                    return false;
                }
                const unsigned char* got = static_cast<const unsigned char*>(h_stage_ab);
                bool match = true;
                if (buffer_bytes >= 128) {
                    if (std::memcmp(got, sig_head, 64) != 0) match = false;
                    if (std::memcmp(got + buffer_bytes - 64, sig_tail, 64) != 0) match = false;
                    for (std::size_t idx = 64; match && idx < buffer_bytes - 64; ++idx) {
                        if (got[idx] != 0xA5u) match = false;
                    }
                } else {
                    for (std::size_t idx = 0; match && idx < buffer_bytes; ++idx) {
                        if (got[idx] != 0xA5u) match = false;
                    }
                }
                out->p2p_verified = match;
                out->p2p_measured = true;
                out->p2p_small_us = p2p_small_us;
                compute_best_and_median(p2p_samples, &out->p2p_best_gbps, &out->p2p_median_gbps);
            }
        }
        if (p2p_err != cudaSuccess) {
            out->p2p_measured = false;
            out->p2p_err = cudaGetErrorName(p2p_err);
            (void) cudaGetLastError();
        }
    }

    auto run_staged_once = [&]() -> bool {
        if (!report_cuda_error(src, "cudaSetDevice(staged_src)", cudaSetDevice(src))) return false;
        if (!report_cuda_error(src, "cudaMemcpyAsync(staged_D2H)",
                               cudaMemcpyAsync(h_stage_ab, d_src_ab, buffer_bytes, cudaMemcpyDeviceToHost,
                                               stream_src_ab))) {
            return false;
        }
        if (!report_cuda_error(src, "cudaEventRecord(event_ab)", cudaEventRecord(event_ab, stream_src_ab))) {
            return false;
        }
        if (!report_cuda_error(dst, "cudaSetDevice(staged_dst)", cudaSetDevice(dst))) return false;
        if (!report_cuda_error(dst, "cudaStreamWaitEvent(staged_dst)",
                               cudaStreamWaitEvent(stream_dst_ab, event_ab, 0))) {
            return false;
        }
        if (!report_cuda_error(dst, "cudaMemcpyAsync(staged_H2D)",
                               cudaMemcpyAsync(d_dst_ab, h_stage_ab, buffer_bytes, cudaMemcpyHostToDevice,
                                               stream_dst_ab))) {
            return false;
        }
        if (!report_cuda_error(dst, "cudaStreamSynchronize(staged_dst)", cudaStreamSynchronize(stream_dst_ab))) {
            return false;
        }
        return true;
    };

    for (int w = 0; w < kWarmupIterations; ++w) {
        if (!run_staged_once()) {
            (void) cleanup();
            return false;
        }
    }
    std::vector<double> staged_samples;
    staged_samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const Clock::time_point t0 = Clock::now();
        if (!run_staged_once()) {
            (void) cleanup();
            return false;
        }
        const Clock::time_point t1 = Clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        staged_samples.push_back((static_cast<double>(buffer_bytes) / std::max(sec, 1e-12)) / 1e9);
    }
    compute_best_and_median(staged_samples, &out->staged_best_gbps, &out->staged_median_gbps);

    if (!report_cuda_error(src, "cudaSetDevice(bidir_prep_src)", cudaSetDevice(src)) ||
        !report_cuda_error(src, "cudaStreamSynchronize(bidir_prep_src)", cudaStreamSynchronize(stream_src_ab))) {
        (void) cleanup();
        return false;
    }

    auto run_bidir_staged_once = [&]() -> bool {
        if (!report_cuda_error(src, "cudaSetDevice(bidir_src_d2h)", cudaSetDevice(src))) return false;
        if (!report_cuda_error(src, "cudaMemcpyAsync(bidir_D2H_ab)",
                               cudaMemcpyAsync(h_stage_ab, d_src_ab, buffer_bytes, cudaMemcpyDeviceToHost,
                                               stream_src_ab))) {
            return false;
        }
        if (!report_cuda_error(src, "cudaEventRecord(bidir_event_ab)", cudaEventRecord(event_ab, stream_src_ab))) {
            return false;
        }

        if (!report_cuda_error(dst, "cudaSetDevice(bidir_dst_d2h)", cudaSetDevice(dst))) return false;
        if (!report_cuda_error(dst, "cudaMemcpyAsync(bidir_D2H_ba)",
                               cudaMemcpyAsync(h_stage_ba, d_src_ba, buffer_bytes, cudaMemcpyDeviceToHost,
                                               stream_dst_ba))) {
            return false;
        }
        if (!report_cuda_error(dst, "cudaEventRecord(bidir_event_ba)", cudaEventRecord(event_ba, stream_dst_ba))) {
            return false;
        }

        if (!report_cuda_error(dst, "cudaStreamWaitEvent(bidir_ab)",
                               cudaStreamWaitEvent(stream_dst_ab, event_ab, 0))) {
            return false;
        }
        if (!report_cuda_error(dst, "cudaMemcpyAsync(bidir_H2D_ab)",
                               cudaMemcpyAsync(d_dst_ab, h_stage_ab, buffer_bytes, cudaMemcpyHostToDevice,
                                               stream_dst_ab))) {
            return false;
        }

        if (!report_cuda_error(src, "cudaSetDevice(bidir_src_h2d)", cudaSetDevice(src))) return false;
        if (!report_cuda_error(src, "cudaStreamWaitEvent(bidir_ba)",
                               cudaStreamWaitEvent(stream_src_ba, event_ba, 0))) {
            return false;
        }
        if (!report_cuda_error(src, "cudaMemcpyAsync(bidir_H2D_ba)",
                               cudaMemcpyAsync(d_dst_ba, h_stage_ba, buffer_bytes, cudaMemcpyHostToDevice,
                                               stream_src_ba))) {
            return false;
        }

        if (!report_cuda_error(dst, "cudaSetDevice(bidir_sync_dst)", cudaSetDevice(dst))) return false;
        if (!report_cuda_error(dst, "cudaStreamSynchronize(stream_dst_ab)", cudaStreamSynchronize(stream_dst_ab))) {
            return false;
        }
        if (!report_cuda_error(src, "cudaSetDevice(bidir_sync_src)", cudaSetDevice(src))) return false;
        if (!report_cuda_error(src, "cudaStreamSynchronize(stream_src_ba)", cudaStreamSynchronize(stream_src_ba))) {
            return false;
        }
        return true;
    };

    for (int w = 0; w < kWarmupIterations; ++w) {
        if (!run_bidir_staged_once()) {
            (void) cleanup();
            return false;
        }
    }
    std::vector<double> bidir_samples;
    bidir_samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const Clock::time_point t0 = Clock::now();
        if (!run_bidir_staged_once()) {
            (void) cleanup();
            return false;
        }
        const Clock::time_point t1 = Clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        bidir_samples.push_back((2.0 * static_cast<double>(buffer_bytes) / std::max(sec, 1e-12)) / 1e9);
    }
    double bidir_median = 0.0;
    compute_best_and_median(bidir_samples, &out->bidir_staged_gbps, &bidir_median);

    if (!cleanup()) return false;
    return true;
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
                "d2h_GBps=%.3f d2h_median_GBps=%.3f small_us=%.1f iterations=%d buffer_mib=%d "
                "vram_GBps=%.3f vram_median_GBps=%.3f\n",
                res.device, res.name.c_str(), res.pci_bus_id.c_str(), res.h2d_best_gbps, res.h2d_median_gbps,
                res.d2h_best_gbps, res.d2h_median_gbps, res.small_us, opts.iterations, opts.buffer_mib,
                res.vram_best_gbps, res.vram_median_gbps);
            results.push_back(res);
        }
    }

    if (results.empty()) {
        std::fprintf(stderr, "error: no CUDA device produced a measurement (devices_total=%d)\n", device_count);
        return 1;
    }

    std::vector<PairResult> pair_results;
    bool pair_failed = false;
    if (!opts.skip_p2p && results.size() >= 2) {
        for (std::size_t i = 0; i < results.size(); ++i) {
            for (std::size_t j = 0; j < results.size(); ++j) {
                if (i == j) continue;
                PairResult pair;
                if (probe_pair(results[i].device, results[j].device, buffer_bytes, opts.iterations, &pair)) {
                    std::printf("pair=%d->%d p2p_can=%d p2p_rank=%d p2p_atomic=%d p2p_enable=%d",
                                pair.src, pair.dst, pair.p2p_can, pair.p2p_rank, pair.p2p_atomic,
                                pair.p2p_enabled ? 1 : 0);
                    if (pair.p2p_measured) {
                        std::printf(
                            " p2p_GBps=%.3f p2p_median_GBps=%.3f p2p_small_us=%.1f p2p_verify=%s",
                            pair.p2p_best_gbps, pair.p2p_median_gbps, pair.p2p_small_us,
                            pair.p2p_verified ? "ok" : "mismatch");
                    } else if (!pair.p2p_err.empty()) {
                        std::printf(" p2p_err=%s", pair.p2p_err.c_str());
                    }
                    std::printf(" staged_GBps=%.3f staged_median_GBps=%.3f bidir_staged_GBps=%.3f\n",
                                pair.staged_best_gbps, pair.staged_median_gbps, pair.bidir_staged_gbps);
                    pair_results.push_back(pair);
                } else {
                    pair_failed = true;
                }
            }
        }
    }

    const DeviceResult* h2d_fast = &results[0];
    const DeviceResult* h2d_slow = &results[0];
    const DeviceResult* d2h_fast = &results[0];
    const DeviceResult* d2h_slow = &results[0];
    const DeviceResult* vram_fast = &results[0];
    const DeviceResult* vram_slow = &results[0];
    for (const DeviceResult& r : results) {
        if (r.h2d_best_gbps > h2d_fast->h2d_best_gbps) h2d_fast = &r;
        if (r.h2d_best_gbps < h2d_slow->h2d_best_gbps) h2d_slow = &r;
        if (r.d2h_best_gbps > d2h_fast->d2h_best_gbps) d2h_fast = &r;
        if (r.d2h_best_gbps < d2h_slow->d2h_best_gbps) d2h_slow = &r;
        if (r.vram_best_gbps > vram_fast->vram_best_gbps) vram_fast = &r;
        if (r.vram_best_gbps < vram_slow->vram_best_gbps) vram_slow = &r;
    }

    double p2p_ratio_sum = 0.0;
    int p2p_ratio_count = 0;
    for (const PairResult& p : pair_results) {
        if (p.p2p_measured && p.p2p_verified && p.staged_best_gbps > 0.0) {
            p2p_ratio_sum += safe_ratio(p.p2p_best_gbps, p.staged_best_gbps);
            ++p2p_ratio_count;
        }
    }

    std::printf(
        "summary devices_ok=%zu devices_total=%d h2d_fastest_dev=%d h2d_slowest_dev=%d h2d_ratio=%.3f "
        "h2d_median_ratio=%.3f d2h_fastest_dev=%d d2h_slowest_dev=%d d2h_ratio=%.3f d2h_median_ratio=%.3f "
        "tier_h2d_ratio=%.3f tier_vram_ratio=%.3f",
        results.size(), device_count, h2d_fast->device, h2d_slow->device,
        safe_ratio(h2d_fast->h2d_best_gbps, h2d_slow->h2d_best_gbps),
        safe_ratio(h2d_fast->h2d_median_gbps, h2d_slow->h2d_median_gbps),
        d2h_fast->device, d2h_slow->device,
        safe_ratio(d2h_fast->d2h_best_gbps, d2h_slow->d2h_best_gbps),
        safe_ratio(d2h_fast->d2h_median_gbps, d2h_slow->d2h_median_gbps),
        safe_ratio(h2d_fast->h2d_best_gbps, h2d_slow->h2d_best_gbps),
        safe_ratio(vram_fast->vram_best_gbps, vram_slow->vram_best_gbps));
    if (p2p_ratio_count > 0) {
        std::printf(" p2p_over_staged_ratio=%.3f", p2p_ratio_sum / static_cast<double>(p2p_ratio_count));
    }
    std::printf("\n");

    return pair_failed ? 1 : 0;
}
