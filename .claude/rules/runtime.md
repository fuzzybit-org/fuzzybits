---
paths:
  - "src/mc/**"
  - "src/runtime/**"
---
# Monte Carlo engine and runtime (`src/mc`, `src/runtime`)

- SYCL through AdaptiveCpp, USM only (no SYCL buffers), Philox counter-based RNG, bit-packed
  samples. `docs/architecture.md` is the engine overview; the headers it links hold the details.
- Results must be reproducible: same seed, same tallies on every backend. GPU behaviour is checked
  on self-hosted runners (`gpu.yml`, on pushes to `ci/**`, not on PRs) and in workspaces created
  with `ws.sh --gpus`; a CPU workspace cannot run GPU tests, so say which you ran in the PR's
  **Tests** section.
- Device selection: `ACPP_VISIBILITY_MASK` (`docs/build-variants.md`). Tests that run the engine take
  their backend from `fuzzybits::testing::backend()` (`src/runtime/tests/test_backend.h`):
  `FUZZYBITS_BACKEND`, else `omp`. The test presets and the GPU/Metal CI jobs set both. Never
  hard-code `"omp"` or `--backend omp` in an `mc` test unless the case is CPU-only by design.
- Some files here include SCRAM-derived headers and are on the allow-list in
  `scripts/ci/scram_provenance.json`. Do not add to that list.
