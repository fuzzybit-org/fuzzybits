# Build variants

Supported compile-time variants of fuzzybits (formerly mcSCRAM). Toolchain
versions live in [`toolchain.env`](../toolchain.env); CMake entry points are
the presets in [`CMakePresets.json`](../CMakePresets.json).

```bash
cmake --preset <variant> && cmake --build --preset <variant>
ctest --preset <variant>
```

These commands need the pinned toolchain on the host. For development, run them through
[`scripts/dev/ws.sh`](../scripts/dev/README.md) instead (the `generic` preset inside the CI
toolchain image). macOS Metal is the exception: see
[macOS local development](#macos-local-development).

Presets (schema version 6) and `CMakeLists.txt` require CMake ≥ 3.25.

| variant | platform | AdaptiveCpp flow | runtime backends | notes |
|---|---|---|---|---|
| **`generic`** (default) | Linux x86_64 | `generic` (SSCP JIT) | CUDA, HIP (AMD), OpenMP CPU | covers sm_86 / sm_120 via runtime JIT |
| **`windows-generic`** | Windows x86_64 | `generic` (SSCP JIT) | CUDA, OpenMP CPU | GitHub-hosted `windows-2025` ([#76](https://github.com/fuzzybit-org/fuzzybits/issues/76)). AdaptiveCpp linked into LLVM. CUDA execution is untested: no CI runner has Windows and an NVIDIA GPU. |
| **`cuda-sm70`** | Linux x86_64 | `cuda:sm_70` (SMCP, clang CUDA), SASS + PTX | CUDA | Volta-specialised AOT |
| **`cuda-sm86`** | Linux x86_64 | `cuda:sm_86` (SMCP, clang CUDA), SASS + PTX | CUDA | Ampere consumer AOT (RTX 30xx, A10, A40) |
| **`cuda-sm120`** | Linux x86_64 | `cuda:sm_120` (SMCP, clang CUDA), SASS + PTX | CUDA | Blackwell consumer AOT (RTX 50xx); needs CUDA ≥ 12.8 |
| **`metal`** | macOS 26, Apple Silicon | `generic` + Metal backend (experimental) | Metal, OpenMP CPU | hosted `macos-metal` + `macos-wheel` in [macos.yml](../.github/workflows/macos.yml). Device-code gaps: [#30](https://github.com/fuzzybit-org/fuzzybits/issues/30) |

`cuda-sm70`, `cuda-sm86` and `cuda-sm120` are AOT alternatives to `generic`;
all four are published as runtime images ([images.md](images.md#tags)).
Per-architecture kernel measurements:
[cuda-builds.md](cuda-builds.md#backend-per-architecture).

There is also a `debug` preset: generic SSCP, `CMAKE_BUILD_TYPE=Debug`,
`-march=native`, `ACPP_DEBUG_LEVEL=4`.

## CMake presets

Hidden base `base` is inherited by every configure preset. It is not
invoked directly.

| preset | `ACPP_TARGETS` | `MALLOC_TYPE` | `CMAKE_BUILD_TYPE` | `BUILD_PYTHON_BINDINGS` | other cache |
|---|---|---|---|---|---|
| `generic` | `generic` | `malloc` | Release | ON | `OPTIMIZE_FOR_NATIVE=OFF` |
| `windows-generic` | `generic` | `malloc` | Release | ON | Windows-only; clang targeting the MSVC ABI; same cache as `generic` |
| `windows-generic-debuginfo` | `generic` | `malloc` | Release | ON | `windows-generic` plus CodeView line tables and PDBs (`-gline-tables-only -gcodeview`, `/DEBUG`); what `windows-omp` builds and tests |
| `cuda-sm70` | `cuda:sm_70` | `malloc` | Release | ON | `ACPP_USE_ACCELERATED_CPU=off`, `ACPP_STDPAR=off`, `ACPP_EXTRA_COMPILE_OPTIONS=--cuda-include-ptx=sm_70`; Linux-only |
| `cuda-sm86` | `cuda:sm_86` | `malloc` | Release | ON | same as `cuda-sm70` with `sm_86` |
| `cuda-sm120` | `cuda:sm_120` | `malloc` | Release | ON | same as `cuda-sm70` with `sm_120` |
| `metal` | `generic` | `malloc` | Release | ON | Darwin-only (Apple Silicon required at run time) |
| `metal-cpu` | (test preset) | | | | `ctest --preset metal-cpu`: same metal build, `ACPP_VISIBILITY_MASK=omp` |
| `metal-local` | `generic` | `malloc` | Release | OFF | `metal` against the `.cache/` prefixes that `scripts/dev/macos-dev.sh` builds: `CMAKE_OSX_SYSROOT=$env{SDKROOT}`, `/usr/bin/clang{,++}`, ccache, `OPTIMIZE_FOR_NATIVE=ON` ([macOS local development](#macos-local-development)) |
| `metal-local-cpu` | (test preset) | | | | `ctest --preset metal-local-cpu`: same metal-local build, `ACPP_VISIBILITY_MASK=omp` |
| `debug` | `generic` | `malloc` | Debug | ON | `OPTIMIZE_FOR_NATIVE=ON`, `ACPP_DEBUG_LEVEL=4` |

Option names (from `CMakeLists.txt` / `cmake/Find_adaptivecpp.cmake`):

| CMake option | role |
|---|---|
| `ACPP_TARGETS` | AdaptiveCpp compilation target (`generic`, `cuda:sm_70`, …) |
| `MALLOC_TYPE` | `malloc` (default), `tcmalloc`, `jemalloc` |
| `BUILD_PYTHON_BINDINGS` | native `fuzzybits._native_generic` / `_native_cuda_smNN` extension (`NN` from `ACPP_TARGETS=cuda:sm_NN`) |
| `BUILD_TESTING` | test suite (`include(CTest)`, default ON); `BUILD_TESTS` is a deprecated alias, which the Dockerfiles pass |
| `WITH_PROFILE` | `-pg` instrumentation |
| `WITH_COVERAGE` | coverage instrumentation |
| `OPTIMIZE_FOR_NATIVE` | `-march=native` (ON in CMakeLists, **OFF** in portable presets) |

Test presets set `CTEST_NO_TESTS_ACTION=ignore`; CI passes `--no-tests=error`
(`scripts/ci/inner-build.sh`).

## Pinned toolchains

[`toolchain.env`](../toolchain.env) is the single source of truth: it holds the
values and the reasons for them. This table names each key and what reads it.

| pin | consumer |
|---|---|
| `ACPP_REPO` / `ACPP_REF` / `ACPP_COMMIT` | AdaptiveCpp clone; Docker `ARG ACPP_REPO` / `ACPP_REF`; `ACPP_COMMIT` labels the images |
| `ACPP_REF_WINDOWS` / `LLVM_REF_WINDOWS` | AdaptiveCpp commit and llvm-project tag of the hosted Windows LLVM-in-tree build ([#76](https://github.com/fuzzybit-org/fuzzybits/issues/76)) |
| `NINJA_VERSION_WINDOWS` / `NINJA_SHA256_WINDOWS` | Ninja download in [`.github/actions/windows-toolchain`](../.github/actions/windows-toolchain/action.yml) |
| `CLANG_VERSION` / `LLVM_VERSION` | `llvm.sh`, `clang-<CLANG_VERSION>`, Docker `ARG CLANG_VERSION`; macOS and Windows cache keys |
| `CUDA_VERSION` | Windows CUDA toolkit; runtime image label `dev.fuzzybits.cuda.version` |
| `CUDA_DEVEL_IMAGE` / `CUDA_RUNTIME_IMAGE` | Docker `ARG`s |
| `ROCM_VERSION` | ROCm apt repository in `docker/toolchain.Dockerfile` |
| `ACPP_COMPILER_FEATURE_PROFILE` | AdaptiveCpp feature profile of the toolchain image |
| `BOOST_VERSION` / `BOOST_URL` / `BOOST_SHA256` | `cmake/FindBoost.cmake` (exact version of a CMake-package Boost); the Boost built into the toolchain image and the macOS prefix |
| `BOOST_MIN_VERSION` | nothing enforces it (CMake prints it): the floor for a Boost bump ([How to bump pins](ci-toolchain.md#how-to-bump-pins)) |
| `METAL_CPP_VERSION` / `ACPP_REF_METAL` | macOS AdaptiveCpp with the Metal backend (`WITH_METAL_BACKEND`) and its metal-cpp headers ([#30](https://github.com/fuzzybit-org/fuzzybits/issues/30)) |

CMake loads the file via `cmake/ToolchainPins.cmake` (`FUZZYBITS_PIN_<KEY>`).
Shell: `set -a && . ./toolchain.env && set +a`. Docker/CI: pass matching keys
as `--build-arg` (see [#26](https://github.com/fuzzybit-org/fuzzybits/issues/26)).

## `MALLOC_TYPE=malloc`

`CMakeLists.txt` defaults `MALLOC_TYPE` to `malloc`. That is required for
library and Python-module builds: tcmalloc (and typical jemalloc
`LD_PRELOAD` setups) must be loaded **before the process starts**. A
pip-installed extension is `dlopen`'d by an already-running `python`, so
`LD_PRELOAD` cannot apply.

CLI container images may use tcmalloc by configuring
`-DMALLOC_TYPE=tcmalloc` **and** setting `LD_PRELOAD` on the image
`ENTRYPOINT` (`Dockerfile.cuda12.8` `scramruntime` does this). Do not ship
that combination in wheels.

CMake warns if `BUILD_PYTHON_BINDINGS=ON` and `MALLOC_TYPE=tcmalloc`.

## AdaptiveCpp configure recipe per variant

These are for **building AdaptiveCpp**, not fuzzybits. fuzzybits then uses
`cmake --preset <variant>` against that install. The recipes are the files
linked below; this section keeps the constraints behind them.

### `generic`

CI builds it in the `adaptivecpp-clang` stage of
[`docker/toolchain.Dockerfile`](../docker/toolchain.Dockerfile) (`full`
profile; CUDA, HIP and OpenMP; `minimal` cannot compile `generic`).

### `cuda-sm70`, `cuda-sm86`, `cuda-sm120`

clang CUDA SMCP (integrated-multipass) AOT, one architecture per preset. CI
builds them on the same toolchain image as `generic`. `Dockerfile.cuda12.8`
builds the same targets against a slimmer `minimal`-profile AdaptiveCpp
([cuda-builds.md](cuda-builds.md)); `minimal` compiles SMCP but not `generic`.
Each preset forwards `--cuda-include-ptx=sm_NN`, so the fatbin carries SASS and
PTX ([`CUDA_EMBED_PTX`](cuda-builds.md#cuda_embed_ptx)).

### `metal`

macOS 26, Apple Silicon only.
[`scripts/ci/macos-acpp-build.sh`](../scripts/ci/macos-acpp-build.sh) builds
AdaptiveCpp at `ACPP_REF_METAL`, a development commit with the Metal backend,
with `WITH_METAL_BACKEND=ON` and the `full` profile;
[`scripts/ci/macos-metal-cpp-fetch.sh`](../scripts/ci/macos-metal-cpp-fetch.sh)
supplies the metal-cpp headers at `METAL_CPP_VERSION`. AppleClang is the
AdaptiveCpp *host* compiler and Homebrew `llvm@20` is `CLANG_EXECUTABLE_PATH`
(as in upstream's `macos-metal.yml`); `ACPP_LLD_PATH` is Homebrew's
`ld64.lld` and OpenMP is Homebrew `libomp`. AdaptiveCpp's docs recommend a
2-stage LLVM build for a fully working generic SSCP compiler; Homebrew
`llvm@20` is enough for the hosted jobs. Hosted CI lives in
[`.github/workflows/macos.yml`](../.github/workflows/macos.yml) (`macos-26`
arm64): `macos-metal` (native ctest) and `macos-wheel` (`macosx_*_arm64` wheels
for every CPython in `scripts/ci/python-versions`). Device-code gaps (no
`double`, emulated 64-bit atomics) stay on
[#30](https://github.com/fuzzybit-org/fuzzybits/issues/30). The wheel job is not
a required check; release.yml publishes its wheels ([releasing.md](releasing.md)).

fuzzybits: `ACPP_TARGETS=generic` (Metal is an SSCP runtime backend, not an
AOT `--acpp-targets` value).

CPU tests on a metal build: `ctest --preset metal-cpu` (`ACPP_VISIBILITY_MASK=omp`).
Metal device tests: `ctest --preset metal` (or `ctest -L mc` with
`ACPP_VISIBILITY_MASK=metal`).

### macOS local development

Prerequisites: Command Line Tools (`xcode-select --install`) and Homebrew.
Xcode and Apple's Metal Toolchain component are **not** needed: AdaptiveCpp's
`llvm-to-metal` emits MSL source, which the runtime compiles in-process with
`MTLDevice::newLibrary` (MSL 4.0, so Metal kernels need macOS 26+).

```bash
scripts/dev/macos-dev.sh            # bootstrap: idempotent, rebuilds on pin changes
source .cache/macos-dev.env         # PATH, DYLD_LIBRARY_PATH, *_PREFIX
cmake --workflow --preset metal-local   # configure + build + metal-local-cpu tests (OpenMP)
ctest --preset metal-local              # the same tests on the Metal device
PYTHON_VERSIONS=3.12 scripts/ci/macos-wheel-versions.sh all   # wheel + smoke
scripts/dev/macos-dev.sh doctor     # read-only state report
```

On a macOS 27 host, Homebrew's `llvm@20`, `lld@20` and `libomp` bottles
target macOS 27, so `delocate` rejects the default 26.0 wheel target; set
`MACOSX_DEPLOYMENT_TARGET=27.2` for a local wheel (it then installs only on
27.2+). Hosted `macos-26` runners are unaffected.

The test presets set `ACPP_VISIBILITY_MASK` themselves (`omp` for
`metal-local-cpu`, `metal` for `metal-local`), so a value exported in the
shell does not move `cmake --workflow` onto the GPU; pick the test preset.

`bootstrap` runs the same `scripts/ci/macos-{brew-deps,metal-cpp-fetch,boost-build,acpp-build}.sh`
as [macos.yml](../.github/workflows/macos.yml), installs Homebrew `llvm@20`,
`lld@20`, `libomp`, `ninja`, `ccache`, `coreutils`, `cmake` (plus `uv` if
absent), initialises submodules, and builds into `.cache/`
(`acpp-prefix`, `boost-prefix`, `metal-cpp`; gitignored). Each prefix carries
a `.fuzzybits-pin` stamp of the `toolchain.env` pins (AdaptiveCpp: ref, Metal
on/off, metal-cpp tag, LLVM and SDK versions), so a pin bump triggers a rebuild instead
of silently reusing a stale prefix. `lld@20` is required, not just any `lld`:
`cmake/bundle_acpp.py` ships its `liblld*.dylib` alongside LLVM 20 in wheels.

**SDK:** builds must use a macOS 26 SDK, which `bootstrap` selects and writes
to `macos-dev.env` as `SDKROOT` (override: `FUZZYBITS_MACOS_SDK`). The macOS
27 SDK's `math.h` includes `<float.h>` under `__need_infinity_nan` whenever
`__has_feature(modules)` is true, and Homebrew clang 20 reports that in C++20+
modes. LLVM 20's libc++ `<float.h>` include guard then hides `FLT_*` from every
later `<cfloat>`, so SYCL TUs (compiled by clang 20 via `acpp`) fail in
Boost.Math's `<boost/cstdfloat.hpp>`. Homebrew clang ignores `SDKROOT` (its
`etc/clang/*.cfg` pins `-isysroot`), so the `-isysroot` that CMake emits from
`CMAKE_OSX_SYSROOT` is what makes this work. The `metal-local` preset sets that
from `$env{SDKROOT}`. Command Line Tools for macOS 27 also ship
`MacOSX26.sdk`; `doctor` fails if no 26.x SDK is available. `bootstrap` also
exports `MACOSX_DEPLOYMENT_TARGET=26.0` unless it is already set, on arm64 and
x86_64 alike, so prebuilt Boost/AdaptiveCpp objects match local wheels; the
hosted Intel wheel job uses 15.0.

The `metal-local` presets point at `${sourceDir}/.cache` directly and pin the
compilers to `/usr/bin/clang{,++}`: with `llvm@20` on `PATH`, a bare `clang` is
Homebrew clang 20, which is AdaptiveCpp's `CLANG_EXECUTABLE_PATH`, not the
host compiler. `BUILD_PYTHON_BINDINGS=OFF` matches the hosted `macos-metal`
job; Python builds go through the wheel scripts. On Intel Macs `bootstrap`
builds AdaptiveCpp with `WITH_METAL_BACKEND=OFF`.

### macOS arm64 wheel

`macos-wheel` in [macos.yml](../.github/workflows/macos.yml) builds
`cp3XX-macosx_*_arm64` wheels with scikit-build-core against the same cached
AdaptiveCpp prefix as `macos-metal`. Every run (PR, `develop`, `ci/**` and
`release.yml`) builds every CPython in
[`scripts/ci/python-versions`](../scripts/ci/python-versions) with uv-managed
interpreters; set `PYTHON_VERSIONS` to build fewer locally.
`cmake/bundle_acpp.py` copies
`libacpp-rt.dylib` / `libacpp-common.dylib`, `hipSYCL/librt-backend-{metal,omp}.dylib`,
`llvm-to-{backend,host,metal}` plus the SSCP redistributable
(`hipSYCL/ext/llvm/bin/{opt,llc,ld.lld,ld64.lld}`, `libLLVM.dylib`, Homebrew
`lld@20` `liblld*.dylib`, `libomp.dylib`). `relocate_wheel_rpath.py` rewrites
install names to `@loader_path`; `delocate-wheel --lib-sdir lib
--no-sanitize-rpaths` copies leftover non-system deps next to `libacpp-rt`
without flattening `hipSYCL/`. There is no `libmc.dylib`. Artifact names:
`fuzzybits-cp3XX-macosx_arm64`. The job only uploads artifacts; release.yml
publishes them.

Smoke (clean venv on the hosted runner): `import fuzzybits`;
`list_devices()` shows the paravirtual Metal GPU and the OpenMP host;
`fuzzybits.run(..., backend="omp")` on `input/Aralia/chinese.xml` at
`trials=2**20` is within 4σ of `1.17058e-3`, and so is `backend="metal"`.
On the paravirtual GPU the Metal run must complete, but its accuracy is
reported, not gated
([#172](https://github.com/fuzzybit-org/fuzzybits/issues/172)). The macos-metal
job likewise runs `mc.cli.*` and `mc.tally_kernel` report-only there. CPU
pytest: `pytest tests/python -m "not gpu"`.

### macOS x86_64 wheel

`macos-wheel-intel` (every macOS run, like `macos-wheel`; GitHub-hosted
`macos-15-intel`, deployment target 15.0) builds AdaptiveCpp from `ACPP_REF_METAL` with
`WITH_METAL_BACKEND=OFF`, OpenMP, and the generic SSCP host JIT
(`libllvm-to-host`). Homebrew is Intel-prefix `/usr/local/opt/{llvm@20,libomp,lld@20}`.
`bundle_acpp.py` requires `librt-backend-metal.dylib` only on arm64; on
x86_64 it requires `librt-backend-omp.dylib` and `libllvm-to-host.dylib`.
`MACOSX_DEPLOYMENT_TARGET=15.0`, so pip on an Intel Mac running macOS 26
accepts `macosx_15_0_x86_64`. Smoke is OpenMP-only (no Metal). Artifact
names: `fuzzybits-cp3XX-macosx_x86_64`. Metal remains Apple Silicon only.

### `windows-generic`

Windows x86_64, clang targeting the MSVC ABI. AdaptiveCpp's plugin-based
install (the Linux path) does **not** provide a working generic SSCP compiler
on Windows; AdaptiveCpp must be built *into* LLVM
(`-DLLVM_ADAPTIVECPP_LINK_INTO_TOOLS=ON`, LLVM ≥ 18). pcfb's POSIX `mmap`
I/O is rewritten to `MapViewOfFile` on WIN32 only
(`cmake/patches/pcfb_windows_mmap.cmake`), applied to a copy of the sources in the build tree, never to the
`extern/pcfb` submodule; Linux/macOS keep upstream `io.cpp`.
Pins: `ACPP_REF_WINDOWS`, `LLVM_REF_WINDOWS` and `CUDA_VERSION`. Hosted CI lives in
[`.github/workflows/windows.yml`](../.github/workflows/windows.yml)
(`windows-2025`), in two jobs that mirror Linux and macOS: `windows-omp`
builds this preset and runs ctest on the OpenMP backend, and `windows-wheel`
builds, repairs and smoke-tests a wheel for every CPython in
[`scripts/ci/python-versions`](../scripts/ci/python-versions). Both share the
toolchain setup in
[`.github/actions/windows-toolchain`](../.github/actions/windows-toolchain/action.yml),
and both are allowed to fail (visible, not gating) unless the repository
variable `WINDOWS_CI_STRICT` is `true`. `release.yml` builds only the Windows
wheels, and only when `RELEASE_INCLUDE_WINDOWS` is `true`
([releasing.md](releasing.md)); a failure then fails the release. GPU
execution is untested: GitHub-hosted runners have no NVIDIA device. CUDA
kernels need an NVIDIA driver at run time (`nvcuda.dll`
is **not** bundled). Hosted `windows-2025` images flap between MSVC 14.51
and 14.52; LLVM 20 clang-cl + the 14.52 STL hits `STL1000` (Clang 22
required), and even with the hatch below, AdaptiveCpp's `std::filesystem` configure check fails. The hatch is `-D_ALLOW_COMPILER_VERSION_MISMATCH` **appended**
(never replacing CMake's `-DWIN32` INIT) via `CMAKE_USER_MAKE_RULES_OVERRIDE`,
`CMAKE_PROJECT_INCLUDE`, `CFLAGS`/`CXXFLAGS`, and a
`CMAKE_<LANG>_COMPILER_LAUNCHER` that inserts the define in front of Boost
FetchContent TUs. CI therefore picks the newest of toolset 14.51 or 14.4x (VS 2022, Clang 19+)
that vswhere lists, and falls back to the default toolset plus the hatch only
when neither is installed. The AdaptiveCpp+LLVM install cache is keyed on that
toolset and on the local AdaptiveCpp patches in
[`.github/actions/windows-toolchain/patches`](../.github/actions/windows-toolchain/patches),
which the action applies to `ACPP_REF_WINDOWS` in name order before the build.
`0001-kernel-library-per-process.patch` stops two processes that share a
working directory, whose kernel cache AdaptiveCpp places under
`current_path()/.acpp` on Windows, from terminating on each other's OpenMP
kernel libraries (#108). Each patch says when to drop it.
Test failures fail `windows-omp` visibly instead of being hidden by a
step-level `continue-on-error`. Open Windows problems are tracked in #108.

`windows-omp` builds `windows-generic-debuginfo`: the same `-O3` code with
CodeView line tables, so crash stacks have function names and source lines.
Full debug info (`-g`) crashes AdaptiveCpp's `TargetSeparationPass` while it
writes the device module of `targets/python/bindings.cpp` (also on Linux, with
the same AdaptiveCpp), so the preset emits line tables only. `/DEBUG` makes the linker
keep unreferenced functions, so its binaries are larger than the wheels'. Both
jobs turn on Windows Error Reporting local dumps before their tests
([`scripts/ci/windows-crash-dumps.ps1`](../scripts/ci/windows-crash-dumps.ps1)).
When a job fails, its *Crash diagnostics* step:

- prints the exception and faulting stack of every dump with `cdb`;
- in `windows-omp`, re-runs each failed ctest test under `cdb` with child
  processes debugged (`-o`), so crashes in `scram-cli` or `fzb` spawned through
  `std::system` are caught even when WER writes no dump for them.

- in `windows-wheel`, re-runs `test_api.py` and then
  `test_cli.py::test_fzb_compile_inspect_run_chinese` with the first smoke
  venv, from the checkout and with the smoke's pytest environment: once as is,
  then under `cdb -o`, which follows the `fzb` console script's child processes.

The dumps are uploaded as an artifact with `windows-omp`'s PDBs and binaries.
Wheel modules carry no PDBs, so `windows-wheel` stacks show fuzzybits frames as
export plus offset.

[`.github/actions/windows-toolchain`](../.github/actions/windows-toolchain/action.yml)
builds the AdaptiveCpp+LLVM install: llvm-project at `LLVM_REF_WINDOWS` (X86
and NVPTX targets; clang, openmp and lld) with AdaptiveCpp at
`ACPP_REF_WINDOWS` as an external project linked into its tools, the `full`
profile and the CUDA backend. The constraints behind its flags:

- the host compiler is LLVM 20 `clang-cl`: AdaptiveCpp needs GNU `__atomic_*`
  builtins, which MSVC `cl.exe` lacks, and LLVM 19 `clang-cl` cannot parse the
  `windows-2025` (VS 2025) STL;
- `ACPP_HOST_FORCE_MCPU_TARGET=x86-64`, because `clang-cl` rejects
  `-mcpu=native`;
- the product compiler is the AdaptiveCpp-linked `clang.exe` from that install.

fuzzybits: `cmake --preset windows-generic` then `cmake --build --preset windows-generic`.
CPU tests: `ctest --preset windows-generic` (`ACPP_VISIBILITY_MASK=omp`).
Python wheel: `pip wheel .` with `ACPP_TARGETS=generic`, repaired with
`delvewheel` (`--ignore-in-wheel`, exclude `nvcuda.dll`). The AdaptiveCpp
runtime + `hipSYCL` plugins + SSCP tools (`opt`/`llc`/`llvm-to-*-tool`) sit
under `fuzzybits/lib/` in the layout AdaptiveCpp expects next to `acpp-rt.dll`.
OpenMP (`libomp.dll`) and `libxml2.dll` are bundled; the NVIDIA **driver** is
not. CUDA GPU execution of that wheel needs a machine with an NVIDIA driver
and has not been run in CI.

## `ACPP_VISIBILITY_MASK` / device selection

`omp` is always loaded (AdaptiveCpp requires a CPU backend). An empty mask
exposes every compiled-in backend.

| variant | default mask | device selection | notes |
|---|---|---|---|
| `generic` | `omp` in the test preset; `cuda;hip` in runtime images; `fuzzybits.init()` sets the selected backend | `CUDA_VISIBLE_DEVICES` for the NVIDIA device; OpenMP host is always present | without a GPU, `acpp-info -l` lists only the OpenMP host device — that is expected |
| `windows-generic` | `omp` on hosted CI | same; `nvcuda.dll` from the NVIDIA driver | GitHub-hosted `windows-2025` has no GPU. The CUDA backend DLL is in the wheel and should skip cleanly if the driver is absent |
| `cuda-sm70` | `cuda` | `CUDA_VISIBLE_DEVICES`; binary only contains sm_70 SASS (+ embedded PTX) | PTX driver-JIT can run the image on newer archs; sm_70 SASS will not |
| `metal` | `metal` (device) / `omp` (`metal-cpu` preset) | AdaptiveCpp auto-detects the Apple GPU; `omp` remains the CPU fallback | `metal` is accepted by AdaptiveCpp's backend loader, although upstream `env_variables.md` does not list it. GitHub-hosted `macos-26` exposes a paravirtual GPU (`Mac2`/`Common3`), not `Apple7`. Unset the mask to let auto-detect pick Metal |

Other runtime defaults used by the test presets: `ACPP_DEBUG_LEVEL=0` (3 in
`debug`), `ACPP_PERSISTENT_RUNTIME=1`. Runtime images, docker-compose and the
benchmark harness set `ACPP_ADAPTIVITY_LEVEL=1`; images and `fuzzybits.init()`
default `ACPP_PERSISTENT_RUNTIME=0`. Measurements:
[benchmarks.md](benchmarks.md#ab-mode-what-the-pr-gate-uses).
