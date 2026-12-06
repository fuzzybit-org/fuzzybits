# Documentation

These pages state what CI or a reproducible command proves, and each fact has one home that other pages link to
([CONTRIBUTING.md](../CONTRIBUTING.md#changes-docs-and-licensing)). Plans live in [ROADMAP.md](../ROADMAP.md) and in
issues. How to contribute: [CONTRIBUTING.md](../CONTRIBUTING.md). How work is planned, scoped and checked:
[planning.md](planning.md).

## Using fuzzybits

| Page | Covers |
|---|---|
| [../README.md](../README.md) | What fuzzybits is, install, command line, accuracy, limits and status |
| [python.md](python.md) | Python package, `fzb` on the wheel, API, progress logs, building wheels; where code lives (C++ engine, thin Python) |
| [ftp-input.md](ftp-input.md) | CAFTA FTP projects through `fzb compile`: inputs, grammar, options, query kinds, metadata, diagnostics |
| [nombrilo.md](nombrilo.md) | nombrilo circuit files ↔ `.pcfb` |
| [images.md](images.md) | Runtime container images: tags, pulling, running |
| [../tools/server/README.md](../tools/server/README.md) | `fuzzybits-server`: running it, flags, environment, image, HTTP API |
| [../tools/server/webui/README.md](../tools/server/webui/README.md) | The server's web UI: building and developing it |
| [benchmarks.md](benchmarks.md) | Benchmark dataset, harness, PR gate, A/A noise, CPU timing hosts, published history |
| [reference-estimators.md](reference-estimators.md) | Engine-independent reference estimators and the FTP conformance fixtures |

## Internals

| Page | Covers |
|---|---|
| [architecture.md](architecture.md) | Monte Carlo engine: how a pass runs, which header owns each mechanism, the execution plan |
| [IR-PRA-REQUIREMENTS.md](IR-PRA-REQUIREMENTS.md) | Contract for `ir::pra`, the PRA domain model, its projection and the lowering to `ir::pc` |
| [IR-PC-REQUIREMENTS.md](IR-PC-REQUIREMENTS.md) | Contract for `ir::pc`, the probabilistic circuit IR |
| [ir-pc-passes.md](ir-pc-passes.md) | `ir::pc` passes and compilation levels |
| [pc-pcfb.md](pc-pcfb.md) | `ir::pc` ↔ `.pcfb` writer and reader, and their diagnostics |
| [rfc/README.md](rfc/README.md) | RFC lifecycle (proposed, accepted, implemented) and index |
| [rfc/monotone-hull-queries.md](rfc/monotone-hull-queries.md) | RFC (proposed): monotone-hull probability queries |
| [../scripts/analysis/README.md](../scripts/analysis/README.md) | Offline analyses: module census, terminal capture, exact FTP references |

## Planning

| Page | Covers |
|---|---|
| [planning.md](planning.md) | Goals, milestones, triage, PR scope rules, the lab, drift detection, agent rules |
| [../ROADMAP.md](../ROADMAP.md) | Milestones in rank order, their exits and issues |
| [../lab/README.md](../lab/README.md) | Lab experiments: charter, time box, graduation, and the experiments |

## Building, CI and releases

| Page | Covers |
|---|---|
| [../scripts/dev/README.md](../scripts/dev/README.md) | `ws.sh` remote build workspaces: the preferred way to build and test |
| [build-variants.md](build-variants.md) | CMake presets, toolchain pins, per-variant recipes, macOS local development |
| [ci-toolchain.md](ci-toolchain.md) | CI toolchain image and tags, the runner job guard, GPU hosts, hardware targets and `SKIP_*` variables, pin bumps |
| [cuda-builds.md](cuda-builds.md) | Local CUDA SMCP and Nsight profiler images, build args, per-architecture measurements |
| [releasing.md](releasing.md) | Publishing `fuzzybits` and `fuzzybits-server` to PyPI |
| [../CHANGELOG.md](../CHANGELOG.md) | User-visible changes per release |
