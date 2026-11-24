The `sycl/` tree is organized as a layered build that reuses the shared Strata core under an Intel Arc backend:
- `include/dpct/` (dpct_port_headers) provides CUDA-style API shims and math/BLAS/LAPACK/RNG helpers consumed by every downstream component.
- `include/strata/` (strata_runtime_headers) exposes the SYCL-side device abstractions — memory, graph capture/replay, doorbell handshakes, kernel entry points — that the core runtime and prefill engine both depend on.
- `src/core/` (core_runtime) implements the session/conversation/expert-graph execution pipeline in SYCL/CUDA dual-mode (`*.dp.cpp`) and links against the headers above.
- `src/prefill/` (prefill_engine) plugs SYCL GEMM/MMQ/MoE primitives into the prefill path, again compiled via `.dp.cpp` dual-mode sources.
- `src/kernels/cuda/` holds the actual SYCL implementations referenced from both core and prefill; parity/benchmark executables live at `src/kernels/*.cpp`.
- `probe/` runs standalone micro-benchmarks against the same SYCL runtime to measure launch cost, GEMM latency, FP64 penalty, and arena aliasing.
- `serve/` patches the upstream strata web server to route requests through the Intel Arc backend without modifying upstream code.
- `tools/` and `setup_intel.py` provide the CMake/Docker/build-script surface that ties all layers together for installation.
Cross-child wiring happens through the shared header contracts in `include/dpct/` and `include/strata/`, and through the dual-mode `.dp.cpp` compilation scheme that selects SYCL vs. CUDA backends at build time.