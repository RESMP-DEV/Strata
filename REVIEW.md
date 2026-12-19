<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/Strata

## What matters

- Strata runs Qwen3.8-Flash-Next and its Coder, Swift 1.5, and Unsloth variants on an ordinary PC with one supported graphics card plus system RAM; the engine is C++, CUDA, HIP, and SYCL in `src/`, `include/`, and `sycl/`, with a Python server and web app in `serve/`.
- `AGENTS.md` is the only instruction file and `CLAUDE.md` is a relative symlink to it; do not add another agent-specific instruction file.
- `README.md` owns compact product status and the entry point; `docs/architecture.md` owns architecture, ownership, open choices, and the append-only work log.
- Never expose the server beyond `127.0.0.1` without `--api-key`.
- A new feature is opt-in; the default install and default runtime path stay byte-identical unless a measured decision recorded in architecture changes them.
- Published claims use plain words, measured numbers, named hardware, and explicit limits; no unmeasured speed or support claim enters documentation.
- Never create GitHub Actions or author `.github/workflows/`; local commands and receipts are the verification path.
- Build every backend a file touches; a worker's green tests are never integration acceptance.

## Blocking

- A change that adds `.github/workflows/` or another agent-specific instruction file.
- A change that exposes the server beyond `127.0.0.1` without `--api-key`.
- A change that makes a new feature part of the default install or default runtime path.
- A change that edits engine source shared by CUDA and HIP without CUDA and HIP build evidence in the PR body.
- A change that adds an unmeasured speed or hardware-support claim to documentation.

## Accepted

- Do not flag the standalone `src/deepseek` CMake project having no backend or dependency; `CONTRIBUTING.md` requires that boundary.
- Do not flag a default path staying byte-identical when a new feature lands behind opt-in; `AGENTS.md` requires it.
- Do not flag historical `tools/` and `serve/` trees not being reformatted incidentally; `CONTRIBUTING.md` restricts `ruff.toml` mechanical style to maintained `scripts/`.

## Severity calibration

- **critical:** A server exposed without `--api-key`, or a credential or private data leak.
- **high:** The opt-in default, single-instruction-file, or build-every-touched-backend contract is broken.
- **medium:** A missing `just quality` receipt, a missing setup regression, or a missing same-day control for a performance claim.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `just quality` passes on a host without GPU toolchains and writes `build/reports/quality/receipt.json`.
- `python3 scripts/check_docs.py`, `python3 scripts/check_plugins.py`, `python3 scripts/check_deepseek_contracts.py`, and `python3 scripts/check_setup.py` pass for their changed areas.
- `uv run --python 3.12 --with numpy python -m unittest tools.test_moesq_pack` passes for MoESQ NVFP4 pack conversion changes.
- Every non-trivial state change leaves a receipt with command, exit, revision, dirty state, scope, platform, and non-claims.
