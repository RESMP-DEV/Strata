Each `.cpp` file is an independent `main()` executable (no shared library or header) targeted at a specific diagnostic:
- `launch_cost.cpp` — measures per-submit host latency on in-order queues with/without profiling and with event dependency chains.
- `gemm_launch.cpp`, `gemm_vary.cpp` — benchmark oneMKL vs. DPC++ `dpct::blas::gemm` across expert-sized shapes (gate/up vs. down), including repeated calls and skewed row-count distributions.
- `fp64_cost.cpp` — compares float vs. double performance for small reduction kernels (`l2norm`, `silu`, `sampler_tail`) that mirror engine paths.
- `arena_rw.cpp`, `alias_scan.cpp` — reproduce and detect Xe page-table aliasing in large device arenas via the `strata::arena_alias_check` helper from `strata/sycl_queue.hpp`.
Dependency direction: probes depend only on `<sycl/sycl.hpp>` plus optional `oneapi/mkl.hpp` and `dpct/*`; the two arena probes additionally include `strata/sycl_queue.hpp`. There are no cross-probe includes.