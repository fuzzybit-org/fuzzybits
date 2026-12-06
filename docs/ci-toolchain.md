# CI toolchain images

Prebuilt compiler images for hosted-runner CI (#33). Building LLVM + AdaptiveCpp
from scratch is tens of minutes; CI of fuzzybits itself should start from these
images and finish the C++ build in under 10 minutes on a hosted-runner-sized
machine (`--cpus=4 -m 16g`).

Image: **`ghcr.io/fuzzybit-org/fuzzybits-toolchain`** (public, linked to this
repo via `org.opencontainers.image.source`). Anyone can pull it anonymously;
only this repository's workflows can push (`packages: write`).

Metal tarball cache is deferred; see [#30](https://github.com/fuzzybit-org/fuzzybits/issues/30).

## What is in the image

One image serves **both** Linux presets. AdaptiveCpp is built with
`ACPP_COMPILER_FEATURE_PROFILE=full`, which is SSCP (generic JIT) **and** clang
CUDA SMCP (`cuda:sm_70`). A `minimal` AdaptiveCpp cannot configure `generic`;
`full` can configure both, so the image is published under both tags rather
than building twice.

| layer | contents |
|---|---|
| base | `nvidia/cuda:12.8.1-devel-ubuntu24.04` (from `toolchain.env`) |
| build deps | cmake, ninja, git, python3-dev, libxml2-dev, libomp, tcmalloc/jemalloc headers |
| LLVM | clang/llvm/lld/libomp **20** from apt.llvm.org (not built from source) |
| ROCm | `ROCM_VERSION` (7.2.4) from repo.radeon.com: HIP runtime (CLR), HSA, comgr/hipRTC, device bitcode, `hip-dev` headers (unpacked without its `rocm-llvm`/`hipcc` deps) |
| AdaptiveCpp | `v25.10.0` (`ACPP_COMMIT`), CUDA + HIP + OpenMP backends, **no** OpenCL / Level Zero / oneAPI |
| Boost | 1.89.0 static+PIC, CMake package in `/usr/local` (same URL/SHA as `toolchain.env`) |

The HIP backend serves AMD GPUs only through the generic (SSCP) target:
`libllvm-to-amdgpu.so` links the JIT output with hipRTC → comgr, so no ROCm
clang or `hipcc` is needed at build or run time. AdaptiveCpp refuses a ROCm
whose LLVM major is older than `CLANG_VERSION` (ROCm 6.x ships LLVM 19; 7.2
ships LLVM 22). `libboost-all-dev` is deliberately not installed: on noble it
pulls OpenMPI and Ubuntu's ROCm 5.7, whose `libhsa-runtime64.so.1` has the same
SONAME as ROCm 7's.

`cmake --preset generic` and `cmake --preset cuda-sm70` both work. To verify the image by hand
(for development builds use [`scripts/dev/ws.sh`](../scripts/dev/README.md)):

```bash
docker run --rm --cpus=4 -m 16g \
  ghcr.io/fuzzybit-org/fuzzybits-toolchain:v25.10.0-generic \
  bash -c 'cmake --preset generic -DBUILD_TESTING=OFF && cmake --build --preset generic'
```

`include(CTest)` defaults `BUILD_TESTING=ON` (the #63 suite). The product C++
build (scram-cli, libmc, Python module, fzb) meets the < 10 min budget with
`-DBUILD_TESTING=OFF`. #34 should use that flag on the compiler job and run
the suite in a separate job.

## Verification (xerxes, 2026-11-18)

`docker --context xerxes` (48-CPU daemon). C++ builds used `--cpus=4 -m 16g`
as the hosted-runner proxy from #33. Image
`ghcr.io/fuzzybit-org/fuzzybits-toolchain` is **12.5 GB**. One image ID is
tagged as both `-generic` and `-cuda12.8`. `acpp-info -l` reports OpenMP +
CUDA only; `plugin-with-sscp-compiler=true`; no oneAPI / Level Zero / ROCm
packages.

| step | wall |
|---|---|
| toolchain image, LLVM+AdaptiveCpp cache hit, Boost 1.89 compile | 70–109 s |
| LABEL-only rebuild (`FUZZYBITS_REVISION` / `TOOLCHAIN_SHA` change) | 4 s |
| `cmake --preset generic -DBUILD_TESTING=OFF && cmake --build` | **452 s (7.5 min)** |
| `cmake --preset cuda-sm70 -DBUILD_TESTING=OFF && cmake --build` | **486 s (8.1 min)** |
| same presets, default `BUILD_TESTING=ON` (#63 tests + Catch2) | 850 s / 833 s |

LLVM is installed from apt.llvm.org (not built from source), so a cold
GitHub-hosted `ubuntu-24.04` image job is tens of minutes (AdaptiveCpp + Boost
on 2 cores), not the 6 h limit. If a future pin requires compiling LLVM from
source, keep this workflow on GitHub-hosted only if it still fits; otherwise
propose a `push`/`workflow_dispatch` self-hosted builder (never `pull_request`).

Local helper: `docker/verify-toolchain.sh` (does not push).

CI copies the fuzzybits source into a thin overlay (`docker/toolchain-verify.Dockerfile`)
or bind-mounts it. The toolchain image itself does **not** contain fuzzybits.

Inspect backends (`plugin-with-sscp-compiler: true`; OpenMP always, HIP when
an AMD GPU is passed in, CUDA under `--gpus`):

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --entrypoint bash IMG -lc \
  'ACPP_VISIBILITY_MASK=hip acpp-info -l; cat /usr/local/etc/AdaptiveCpp/acpp-core.json'
```

## Tags

Pins come from [`toolchain.env`](../toolchain.env). Let `ACPP_REF` be the
AdaptiveCpp ref (currently `v25.10.0`) and `TOOLCHAIN_SHA` the first 12 hex
chars of sha256 over `toolchain.env` + `docker/toolchain.Dockerfile`
([`scripts/ci/toolchain-sha.sh`](../scripts/ci/toolchain-sha.sh), the only
place it is computed).

| tag | mutability | meaning |
|---|---|---|
| `<ACPP_REF>-generic` | moves when the image is rebuilt | SSCP + CUDA SMCP toolchain |
| `<ACPP_REF>-cuda12.8` | moves | **same image** as `-generic` (clang CUDA SMCP for `cuda-sm70`) |
| `<ACPP_REF>-generic-<sha12>` | immutable | content-addressed by `toolchain.env` |
| `<ACPP_REF>-cuda12.8-<sha12>` | immutable | same digest as the generic hash tag |
| `buildcache-generic` | cache | BuildKit registry cache (`mode=max`) |

Labels (also set by the workflow):

| label | value |
|---|---|
| `org.opencontainers.image.source` | `https://github.com/fuzzybit-org/fuzzybits` |
| `org.opencontainers.image.revision` | fuzzybits git commit that built the image |
| `org.opencontainers.image.version` | `ACPP_REF` |
| `dev.fuzzybits.acpp.commit` | `ACPP_COMMIT` from `toolchain.env` |
| `dev.fuzzybits.toolchain.sha` | `TOOLCHAIN_SHA` |
| `dev.fuzzybits.acpp.profile` | `full` |

## How images are built

Workflow: [`.github/workflows/toolchain.yml`](../.github/workflows/toolchain.yml).

Triggers (self-hosted `fuzzybits-ci`; never `pull_request`):

- `push` to `develop` or `ci/**` when `toolchain.env`,
  `docker/toolchain.Dockerfile`, `scripts/ci/toolchain-sha.sh`, or the
  workflow file change
- `workflow_dispatch`

Both refs publish the immutable `-<TOOLCHAIN_SHA>` tags; only `develop` moves
`<ACPP_REF>-generic` / `-cuda12.8`. A successful push build dispatches
`images.yml` for the same ref, which deferred while the tag was missing.

The job reads `toolchain.env` into `--build-arg`s (single source of truth),
logs into GHCR with `GITHUB_TOKEN`, and builds

```text
docker/toolchain.Dockerfile --target toolchain
```

with BuildKit registry cache
`ghcr.io/fuzzybit-org/fuzzybits-toolchain:buildcache-generic`.

Top-level `permissions: contents: read`. The publish job adds `packages: write`.
`actions/checkout` uses `persist-credentials: false`. Third-party actions are
pinned to full commit SHAs.

Disk: the job deletes unused hosted-image trees before building (dotnet,
Android SDK, GHC, CodeQL, extra hostedtoolcache languages, JVMs, Miniconda,
PowerShell, Swift). LLVM is **not** built from source (apt.llvm.org), so the
job stays well under the 6 h limit; AdaptiveCpp + Boost compile on 2 cores is
tens of minutes.

Local (xerxes):

```bash
set -a && . ./toolchain.env && set +a
TOOLCHAIN_SHA=$(scripts/ci/toolchain-sha.sh)
docker --context xerxes build -f docker/toolchain.Dockerfile --target toolchain \
  --build-arg ACPP_REF --build-arg ACPP_REPO --build-arg ACPP_COMMIT \
  --build-arg CLANG_VERSION --build-arg CUDA_DEVEL_IMAGE --build-arg ROCM_VERSION \
  --build-arg ACPP_COMPILER_FEATURE_PROFILE \
  --build-arg BOOST_URL --build-arg BOOST_SHA256 --build-arg BOOST_VERSION \
  --build-arg FUZZYBITS_REVISION="$(git rev-parse HEAD)" \
  --build-arg TOOLCHAIN_SHA \
  -t ghcr.io/fuzzybit-org/fuzzybits-toolchain:${ACPP_REF}-generic \
  -t ghcr.io/fuzzybit-org/fuzzybits-toolchain:${ACPP_REF}-cuda12.8 \
  .
```

Do not `docker push` from a laptop; publishing is the workflow after merge.

## How CI consumes them

Workflows [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)
(self-hosted `fuzzybits-ci`; hosted for fork/Dependabot PRs) and
[`.github/workflows/gpu.yml`](../.github/workflows/gpu.yml) (self-hosted GPUs):

1. Pull the immutable tag
   `ghcr.io/fuzzybit-org/fuzzybits-toolchain:${ACPP_REF}-generic-${TOOLCHAIN_SHA}`
   (public; `ci.yml` still logs in with `GITHUB_TOKEN` to avoid anonymous
   rate limits). If it is not published yet — a PR that changes the toolchain
   before a `ci/**` push built it — `scripts/ci/docker-toolchain-run.sh` falls
   back to develop's moving tag with a `::warning::`. `images.yml` and the
   bench head build never fall back: they fail or defer instead.
2. Bind-mount the source at `/src` and run
   `cmake --preset <variant>` with `CMAKE_C/CXX_COMPILER_LAUNCHER=ccache`.
   AdaptiveCpp's `syclcc-launcher` keeps that launcher in front of `acpp`, so
   SYCL TUs go through ccache as `ccache acpp …`.

`cmake/FindBoost.cmake` uses a CMake-package Boost at **exactly**
`FUZZYBITS_PIN_BOOST_VERSION` (currently 1.89.0) when present (the toolchain
image) and FetchContent of that same tarball otherwise. A newer system Boost
is not accepted.

macOS does not use the toolchain image: hosted `macos-26` / `macos-15-intel`
jobs in [macos.yml](../.github/workflows/macos.yml) build AdaptiveCpp through
`scripts/ci/macos-*.sh` and cache the prefix with `actions/cache`. The same
scripts back the local harness (`scripts/dev/macos-dev.sh`; see
[build-variants.md](build-variants.md#macos-local-development)). The Metal
device-code audit is tracked on [#30](https://github.com/fuzzybit-org/fuzzybits/issues/30).

## Self-hosted runner job guard

The self-hosted runners run as an account that can read the private submodules and holds licence secrets, so only
the maintainer's jobs may run on them. Workflow files cannot enforce this. A fork pull request runs its own copy of
the workflows, so it can rewrite `runs-on`, and anyone with write access can push a branch that does the same. The
`runs-on` expressions that send fork and Dependabot PRs to `ubuntu-24.04` are routing only.

[`scripts/ci/runner-job-started.sh`](../scripts/ci/runner-job-started.sh) is a runner
[job-started hook](https://docs.github.com/en/actions/hosting-your-own-runners/managing-self-hosted-runners/running-scripts-before-or-after-a-job).
It runs on the host before the first step and fails the job unless all of these hold:

- the actor and the triggering actor (who re-ran it) are in `FZB_RUNNER_ALLOWED_ACTORS`;
- the repository matches `FZB_RUNNER_ALLOWED_REPOS`;
- the event is not `pull_request_target` or `workflow_run`;
- a pull request's head is the base repository.

It fails closed when the allowlist is missing.

Install it on every self-hosted runner host:

1. Copy the script outside the runner directories, owned by root, with mode 0755.
2. Append these lines to each runner's `.env`:

   ```text
   ACTIONS_RUNNER_HOOK_JOB_STARTED=<path to the copy>
   FZB_RUNNER_ALLOWED_ACTORS=<maintainer login>
   FZB_RUNNER_ALLOWED_REPOS=fuzzybit-org/*
   ```

3. Make each `.env` root-owned, mode 0644, so a job cannot remove the hook.
4. Restart the runner services (`sudo systemctl restart actions.runner.<org>.<runner>.service`).

A rejected job fails in "Set up runner" with `runner job guard: job rejected …`. Once a host is configured, the
`hygiene` step `Private submodules stay out of CI` fails on any self-hosted runner that lacks the hook.

## GPU hosts

This section is the one place that says which GPU each device index selects, which lock file guards it and what else
runs on it. Other docs and comments link here instead of repeating it. Code reads the same facts as data:

- [`.github/hardware.json`](../.github/hardware.json), for CI: `docker_gpus` and `gpu_name`;
- `TARGETS` in [`benchmarks/harness/cli.py`](../benchmarks/harness/cli.py), for the benchmarks: `gpus`, `device`,
  `lock_path` and `runner`;
- the jobs' `env` in [`bench-history.yml`](../.github/workflows/bench-history.yml), which repeats the harness's.

`tests/python/test_hw_targets.py` fails when this table and those three disagree, and when any other file ties a
device index or lock to a GPU model. At run time, the GPU mapping probe of `gpu.yml` and `images.yml`, and the
harness's `guards.require_device`, fail when an index selects another GPU. When a host's GPUs change (added, removed
or moved between slots, which renumbers them), update the table and the three files together.

Device indices are `nvidia-smi` / NVML ordinals, which follow PCI bus order; `docker --gpus device=N` takes them.
Never derive them from CUDA's default FASTEST_FIRST ordering, which differs. Runners do not isolate
`CUDA_VISIBLE_DEVICES` or `NVIDIA_VISIBLE_DEVICES`: a job names its device with `--gpus`. CI's GPU jobs
(`gpu.yml`, the smoke jobs of `images.yml`, `bench.yml` and `bench-history.yml`) run in the `public-ci` runner group,
which has one runner per GPU, so that runner serialises them. The lock file `/tmp/gpu-lock-<host>-N` on the host
guards device N: the benchmark harness holds it, in `bench.yml` and when run by hand, and `bench-history.yml` holds
it around its run. `gpu.yml` and `images.yml` do not take it, so they can share the GPU with a run by hand that holds
the lock. To hold a GPU by hand, run `flock /tmp/gpu-lock-<host>-N <command>` on its host.

| Host | `--gpus` | GPU (`nvidia-smi` name) | Lock | CI target (runner) | Bench targets | Shared with |
| --- | --- | --- | --- | --- | --- | --- |
| xerxes | `device=0` | NVIDIA GeForce RTX 3070 (`sm_86`, 8 GB, PCI 06:00.0) | `/tmp/gpu-lock-xerxes-0` | `sm86` (`fzb-xerxes-3`) | `rtx3070`, `rtx3070-isolated` | the live and dev fuzzybits-server |
| xerxes | `device=1` | Tesla V100S-PCIE-32GB (`sm_70`, PCI 42:00.0) | `/tmp/gpu-lock-xerxes-1` | `sm70` (`fzb-xerxes-5`) | `v100s` | a resident llama-server |
| xerxes | `device=2` | Tesla V100S-PCIE-32GB (`sm_70`, PCI 43:00.0) | — | — | — | the same llama-server |
| shelly | `device=0` | NVIDIA GeForce RTX 5060 Ti (`sm_120`, 8 GB) | `/tmp/gpu-lock-shelly-0` | `sm120` (`shelly-1`) | `rtx5060ti` | VLLM and an owner Python service, which leave about 0.5 GiB free |
| bubs | none: `scripts/ci/amd-docker-args.sh` | Radeon Pro 5500M (`gfx1012`, 8 GB, HIP) | `/tmp/gpu-lock-bubs-amd-0` | `gfx1012` (`mbp-1`) | `gfx1012` | the host's desktop, which keeps about 4 GiB |

Each `gpu.yml` job tests the generic (SSCP) build; `sm70` also tests the `cuda-sm70` (SMCP) build on the same GPU
(`gpu_test_smcp`). `public-ci` holds exactly one runner per physical device (xerxes-5, xerxes-3, shelly-1, mbp-1),
so the runner serialises jobs on its GPU. The `gpu.yml` and `images.yml` GPU jobs have no job-level concurrency
groups, as a group keeps only one pending job and cancels the rest; the bench jobs' groups are in
[benchmarks.md](benchmarks.md#pr-gate-ci). `gpu-runners` (xerxes-1/2/4) also carries `sm_70`/`v100s` labels for other repositories; every
job here pins `group: public-ci`, and `gpu-runners` must keep "Allow public repositories" off. The registry's `sm75`
target (`fzb-xerxes-4`, GTX 1660 Super) is in `gpu-runners`, so only `gpu-diagnostics.yml` runs it, and tolerates
its failure (`diagnostics_optional`).

## Hardware targets and `SKIP_*` variables

[`.github/hardware.json`](../.github/hardware.json) lists every
hardware-accelerated target (runner group and labels, Docker device, image
variant). Setting the repository variable named by its `skip_var` to `true`
disables every job or step that executes on that device, on every branch,
without a commit:

```bash
gh variable set SKIP_SM120 --body true    # disable
gh variable delete SKIP_SM120             # re-enable
```

| Variable | Device | Skips |
| --- | --- | --- |
| `SKIP_SM70` | V100S (xerxes) | `gpu.yml` sm70, `images.yml` smoke-sm70, `bench-perf-v100s`, `measure-v100s`, diagnostics |
| `SKIP_SM75` | GTX 1660 Super (xerxes-4) | `gpu-diagnostics.yml` only |
| `SKIP_SM86` | RTX 3070 (xerxes) | `gpu.yml` sm86, smoke-sm86, `bench-perf-rtx3070` (and so `bench-perf-isolated`), `measure-rtx3070`, diagnostics |
| `SKIP_SM120` | RTX 5060 Ti (shelly) | `gpu.yml` sm120, smoke-sm120, `bench-perf-rtx5060ti`, `measure-rtx5060ti`, diagnostics |
| `SKIP_GFX1012` | Radeon Pro 5500M (bubs, mbp-1) | `smoke-amd-gfx1012`, `bench-perf-gfx1012` |
| `SKIP_METAL_ARM` | hosted `macos-26` Metal GPU | Metal ctest in `macos-metal`, Metal run in the arm64 wheel smoke |
| `SKIP_METAL_INTEL` | hosted `macos-15-intel` GPU | Metal run in the Intel wheel smoke (none today: those wheels are OpenMP-only) |

Builds that only *target* a device (runtime images, wheels, the
`linux-cuda-sm70-build` check) still run, so releases are unaffected. Skipped
jobs report success, so required checks (`macos-metal`) and dependent jobs
(`bench-summary`, bench-history `publish`) proceed; the bench comment marks the
job "hardware disabled". Matrix jobs (`gpu.yml`, the `images.yml` GPU smoke,
`gpu-diagnostics.yml`) take their rows from the reusable
[`hw-targets.yml`](../.github/workflows/hw-targets.yml); other jobs test
`vars.SKIP_<TARGET> != 'true'` directly. A new target needs a registry entry, a
line in `hw-targets.yml`'s `env`, and its variable in
`.github/actionlint.yaml`.

A target's `docker_gpus` is `docker --gpus` syntax over the host's `nvidia-smi`
indices, and every target with it names its GPU in `gpu_name`, as
`nvidia-smi --query-gpu=name` prints it (`hw_targets.py check` refuses a target
without it). Which GPU each index is, and how that is kept true: [GPU hosts](#gpu-hosts).

## How to bump pins

1. Edit [`toolchain.env`](../toolchain.env) only. Do not fork versions into
   Dockerfiles or the workflow YAML.
2. `ACPP_REF` / `ACPP_COMMIT` together. After changing the AdaptiveCpp tag,
   set `ACPP_COMMIT` to `git rev-parse` of that tag.
3. `CLANG_VERSION` must stay on a release AdaptiveCpp supports and that the
   CUDA devel image's headers accept (clang 20 ↔ CUDA 12.8).
4. `CUDA_DEVEL_IMAGE` / `CUDA_RUNTIME_IMAGE` are the `FROM` lines.
   `ROCM_VERSION` selects `repo.radeon.com/rocm/apt/<ver>`; its LLVM major
   must be ≥ `CLANG_VERSION`, and the KFD on AMD runners must support it.
5. `BOOST_URL` / `BOOST_SHA256` / `BOOST_VERSION` must stay ≥ `BOOST_MIN_VERSION`
   (1.87/1.88 break AdaptiveCpp CUDA SMCP).
6. Merge to `develop`. The toolchain workflow rebuilds and retags
   `<ACPP_REF>-generic` / `-cuda12.8`. Previous immutable
   `<ACPP_REF>-*-<oldsha>` tags remain.
7. If you add a Boost library to `CMakeLists.txt` `BOOST_INCLUDE_LIBRARIES`,
   add it to the `BOOST_INCLUDE_LIBRARIES` ARG in `docker/toolchain.Dockerfile`
   as well (or CI will CONFIG-find Boost and then fail linking the new
   component).

## Runtime images

Published runtime images (`ghcr.io/fuzzybit-org/fuzzybits-runtime`) are a
separate workflow: [`.github/workflows/images.yml`](../.github/workflows/images.yml),
documented in [`docs/images.md`](images.md). Its publish jobs (self-hosted
`fuzzybits-ci`) build `docker/runtime.Dockerfile` on this toolchain's
immutable tag so LLVM/AdaptiveCpp are not rebuilt. Both packages are public.
