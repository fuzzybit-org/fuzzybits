---
paths:
  - "CMakeLists.txt"
  - "CMakePresets.json"
  - "cmake/**"
  - "toolchain.env"
  - "docker/**"
  - "Dockerfile*"
  - ".github/**"
  - "scripts/ci/**"
---
# Build, toolchain and CI

- Every toolchain pin is in `toolchain.env`. Library dependencies built with fuzzybits are not
  toolchain pins: pcfb is the submodule `extern/pcfb`. The image tag hashes `toolchain.env` and
  `docker/toolchain.Dockerfile` (`scripts/ci/toolchain-sha.sh`), so any edit to either means a
  toolchain rebuild. Docs: `docs/ci-toolchain.md`, `docs/build-variants.md`, `docs/cuda-builds.md`,
  `docs/images.md`.
- Presets in `CMakePresets.json` are the CMake entry points for CI builds and `ws.sh`. Add a variant
  there, not as ad-hoc flags. Wheels take the same cache values from `pyproject.toml`
  (`[tool.scikit-build.cmake.define]`) and `--config-settings` (`docker/pip-wheel.sh`,
  `scripts/ci/macos-wheel-build.sh`, `scripts/ci/windows-wheel-versions.ps1`): change both together.
- Workflows are linted with actionlint (`.github/actionlint.yaml`). Which GPU each device index
  selects, its lock and what shares it: `docs/ci-toolchain.md#gpu-hosts`, the one place for it (the
  data files it names must agree; `tests/python/test_hw_targets.py` checks them). Use nvidia-smi
  ordinals, never CUDA ordinals.
- GPU workflows never run on `pull_request`, `pull_request_target` or `workflow_run`. Pre-merge
  GPU coverage comes from a same-repo push to `ci/**` (see the header of
  `.github/workflows/gpu.yml`). The exception is `bench.yml`: its GPU A/B jobs run on same-repo,
  non-Dependabot pull requests, and fork and Dependabot PRs skip them.
- `ci.yml` uses the self-hosted `fuzzybits-ci` group for pushes and same-repo PRs, and falls back
  to GitHub-hosted `ubuntu-24.04` for fork and Dependabot PRs. Copy its `runs-on` expression for
  new jobs.
- C++ formatting is checked by `scripts/ci/clang-format.sh` (clang-format 20.1.8, `hygiene` job).
  Fix locally with `scripts/ci/clang-format.sh --fix`.
- Wheel jobs build the same wheels for every CPython in `scripts/ci/python-versions`: Linux
  (`python-generic` in `ci.yml` on PRs and `develop`; `linux-wheel` in `release.yml`), macOS arm64
  (`macos-wheel`) and Intel (`macos-wheel-intel`) and Windows (`windows-wheel`) on PRs, `develop`,
  `ci/**` and releases. Do not add release-only wheel jobs or version lists; change
  `scripts/ci/python-versions` instead.
- Windows jobs are named by backend (`windows-omp`, and `windows-<backend>` for any other) and
  share `.github/actions/windows-toolchain`. They are allowed to fail through job-level
  `continue-on-error` tied to `WINDOWS_CI_STRICT`; never hide a failure with step-level
  `continue-on-error`.
