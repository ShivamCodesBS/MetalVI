# MetalVI native runtime

**Experimental native ARM64 runtime and Metal graphics research for Apple Silicon.**

This directory contains the Rust runtime, Metal backend, shader translation experiments, synthetic fixtures, and verification tools used by MetalVI. It supports bounded, independently authored workloads and selected translated graphics paths. Synthetic test results do not establish correctness for arbitrary games or scenes, and the project does not claim general compatibility.

## Build and verify

Use native Apple Silicon, an ARM64 Rust toolchain, and the Xcode/Metal tools specified in [`docs/progress.md`](docs/progress.md). Do not use Rosetta, Vulkan/MoltenVK, Wine, CrossOver, or OpenGL fallback rendering.

```sh
export CARGO_BUILD_JOBS=2
scripts/bootstrap.sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace
scripts/assemble-fixture.sh --check
scripts/test-gpu.sh
scripts/demo.sh
scripts/audit/native.sh
scripts/audit/claims.sh
scripts/audit/dependencies.sh
```

Run GPU checks on native Apple Silicon. Tests that return early without a Metal device do not count as GPU verification. See [`AGENTS.md`](AGENTS.md) for the full engineering and verification policy.

## Current limitations

The supported runtime and shader profiles are bounded. See [`docs/progress.md`](docs/progress.md), [`docs/interfaces.md`](docs/interfaces.md), and [`docs/testing/x9-acceptance.md`](docs/testing/x9-acceptance.md) for implementation evidence. Open engineering areas include broader shader coverage, translated texture sampling, persistent GPU texture residency, general resource/synchronization behavior, Wave64 and divergent execution, and reproducible scene-level validation. Visual completeness must not be claimed until the relevant render paths pass image-based tests.

## Performance

The benchmark harness is correctness-gated and measures supported synthetic workloads; it is not a game-FPS benchmark. Performance changes should include comparable before/after runs, the same workload/settings, host/toolchain metadata, repeated samples, and correctness results. Memory reports should distinguish Metal allocations from process and system memory.

## Attribution and legal scope

This subtree includes inherited runtime sources and documentation. Applicable project and third-party notices are retained. See the repository-level [`DERIVATION.md`](../../DERIVATION.md), [`LICENSE`](LICENSE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and [`docs/licenses.md`](docs/licenses.md). MetalVI does not claim sole authorship of inherited code. Use only materials you are authorized to use. This is not legal advice.
