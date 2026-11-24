Each file is a standalone ctest target built under `build/`; invoke the binaries directly after building:
- `build/native_grouped_parity` — parity checks; add `--bench` to append timing of 48 calls simulating a window's layers.
- `build/s2_expert_grouped_parity` — parity checks; add `--bench` to compare previous vs new kernel timings on engine-like shapes.
- `build/native_multi_parity` — parity checks for the multi-token router and combine.
They require a functioning SYCL GPU device; exit code 1 signals any failure.