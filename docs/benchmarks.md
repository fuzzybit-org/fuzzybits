# Benchmarks

Frozen accuracy and performance measurements for the Monte Carlo engine
([#4](https://github.com/fuzzybit-org/fuzzybits/issues/4)). This is the
dataset ([#120](https://github.com/fuzzybit-org/fuzzybits/issues/120)) and
harness ([#121](https://github.com/fuzzybit-org/fuzzybits/issues/121)). The PR
gate that calls the harness is [#122](https://github.com/fuzzybit-org/fuzzybits/issues/122);
published history is [#123](https://github.com/fuzzybit-org/fuzzybits/issues/123).

Legacy scripts under `benchmarks/` (`bench_scram.py`, `benchmark_compiler.py`,
…) are from the mcSCRAM era. They stay in the tree; the harness does not use
them.

## Dataset versioning

`benchmarks/datasets/v1/` is **frozen**. A dataset version never changes once
used: the harness, the PR gate and the published history pin a dataset id.
Edits to membership, references, trial counts, tags or the schema are a new
version (`v2`, …).

Regenerate only when cutting a new version:

```bash
python -m benchmarks.datasets.freeze
```

## Dataset v1

| set | files | role |
|---|---|---|
| Aralia (`input/Aralia`, 43 XML) | accuracy (all 43) and a `perf` subset | exact top-event probabilities |
| generic-pwr-model (`input/generic-pwr-model`, 95 OpenPSA event-tree-group XML, CC0, submodule `ce2ef006…`) | `pwr`: compile / PDAG size / throughput | the exporter's MCS references are **not** used for accuracy |
| `synthetic-models` | out of scope | no license declared |

Each model records: path, sha256 of the XML, submodule commit (PWR only), the
query (top event / gate id), the reference probability and its source, tags
(`accuracy`, `perf`, `hard`, `pwr`), trial counts, and a time budget.

### Accuracy references

42 Aralia models use the exact BDD values in
`tools/server/src/fuzzybits_server/model_oracle_p.json` (`source: bdd`).

`nus9601` is not in that file. The v1 reference is **P = 9.94453321e-06**,
computed with nombrilo ([nombrilo.md](nombrilo.md)) by Kirill Shumilov
(`@kshumilov`), recorded as an **exact** reference. `fzb inspect --exact`
refuses 1,567 SAMPLE events (cap 30). `scram-cli --bdd` / `--zbdd` runs out of
memory on this model; do not retry that path.

The compiled query for every Aralia model is gate `r1` (the first
`define-gate`, which is the fault-tree top).

### Trial counts and power rule

Accuracy runs target **n·p ≥ 1000** so a 4-sigma check is meaningful, then
round up to a multiple of 2^20 (the harness's trial quantum; the device pass
size depends on model and device) and cap at `fzb --trials 1e8` = 96·2^20 =
100,663,296.

The harness judges **expected hits = n·p_ref first**, then z. Thresholds live
in `manifest.defaults` (`accuracy_infeasible_hits`, `accuracy_low_power_hits`):

| expected hits n·p_ref | verdict | counts as an accuracy pass? |
|---|---|---|
| < `accuracy_infeasible_hits` (**16**) or p_ref < 2^-32 (~2.33e-10; kept for v1: its reason, [#17](https://github.com/fuzzybit-org/fuzzybits/issues/17), is fixed; retirement is [#270](https://github.com/fuzzybit-org/fuzzybits/issues/270)) | **`infeasible`** | no |
| 16 ≤ n·p_ref < `accuracy_low_power_hits` (**1000**) and \|z\| ≤ 4 | **`pass (low power)`** | yes, annotated |
| n·p_ref ≥ 1000 and \|z\| ≤ 4 | **`pass`** | yes |
| n·p_ref ≥ 16 and \|z\| > 4 | **`block`** | no |

16 is the vacuous-pass bound: 0 hits gives \|z\| = √(n p_ref) < 4, so the test
has no power. `isp9607` at n·p ≈ 96 is `pass (low power)`, not infeasible. When
hits = 0 the table omits z; the power rule has already classified the row.

Rare-event work is [#6](https://github.com/fuzzybit-org/fuzzybits/issues/6)
(importance sampling).
GPUs help by a few orders of magnitude but do not reach n·p ≈ 1000 for
these models. Do not enlarge the CI budget to chase them.

| model | p | accuracy n | expected hits | verdict category |
|---|---|---|---|---|
| most Aralia | ≳ 1e-3 | 2^20 | > 1000 | `pass` |
| baobab1, baobab2 | 1.0e-4, 7.1e-4 | 10·2^20, 2·2^20 | ~1070, ~1500 | `pass` |
| isp9605 | 1.37e-5 | 70·2^20 | ~1000 | `pass` |
| **nus9601** | 9.94453321e-06 | **96·2^20 (1e8)** | **~1001** | `pass` (CPU budget **180 s**) |
| isp9607 | 9.50e-7 | 1e8 cap | ~96 | `pass (low power)` |
| das9205 | 1.38e-8 | 1e8 cap | ~1.4 | `infeasible` (n·p ≪ 16) |
| das9204, das9209, edf9206 | ≲ 2e-11 | 1e8 cap | ≪ 1 | `infeasible` (n·p ≪ 16 **and** p < 2^-32, #17) |

z, when shown: |z| ≤ 4 with σ̂² = p̂(1−p̂)/n + σ_ref² (σ_ref = 0 for exact
references). If p̂ ∈ {0,1} on a **gated** row, the null variance
p_ref(1−p_ref)/n is used so the arithmetic is defined; those rows should
already have been classified infeasible.

### Performance subset

Chosen for coverage of the engine's cost profile at v1 freeze (kernel
breakdowns from [PR #91](https://github.com/fuzzybit-org/fuzzybits/pull/91) and
[#20](https://github.com/fuzzybit-org/fuzzybits/issues/20)):

| model | reason |
|---|---|
| `das9201` | Sampler-dominated: on V100S at 1e8, `basic_event` is ~89% of GPU kernel time (37.6 of 42.1 ms). |
| `das9701` | Largest Aralia gate counts; fused-kernel prototype's best case in #20 (3.11×). |
| `nus9601` | 1,567 basic events; fused BE tile does not fit in shared memory (#20). |
| `edf9203` | Known fused-path regressor in #20 (2.2× slower than unfused). |
| `chinese` | Small model; launch / JIT / host overhead baseline (~9–13 ms kernels). |

The PR gate's GPU A/B uses `das9201`, `das9701`, `nus9601` and `edf9203`
(`GPU_PERF_IDS` in `bench.yml`); `chinese` stays in the CPU set and in
published history. These four are small: a realistic large-model set needs
manifest v2 (#158) and whole-model compile (#92, #153).

The PR gate times GPU A/B with **`--metric sample`**: in-process
`fuzzybits.run` wall time (`sample_s`) after AdaptiveCpp init and a 2^20
warm-up, with the trial count sized per model so one timed run lasts
`--seconds` (see [PR gate](#pr-gate-ci)). The 2^20 warm-up is at least one
device pass for das9701 (pass 2^20) and nus9601 (2^19) on the RTX 3070, so it
compiles the timed launch shape; across fresh containers sharing the JIT
volume, the first timed call matched a second one within 0.5–1.4%.

`--metric kernel` (the default outside the gate) keeps per-kernel times
(`basic_event`, gate kernels, tally) from the target's profiler (`profiler` in
[`TARGETS`](../benchmarks/harness/cli.py): nvprof on V100S, nsys on RTX 3070)
at 1e8 trials; a target without one falls back to `sample_s`. CPU perf trial
counts were sized at v1 freeze for ~2–5 s of in-process sampling
(`trials.cpu_perf` in the manifest). Warm and cold AdaptiveCpp cache times are
reported separately; comparisons use **warm** numbers. The `basic_event`
bucket holds the sampling kernels by name (`benchmarks/harness/profile.py`):
`kernel::basic_event` in builds before the per-form kernels of
`src/mc/kernel/sampler/`, `kernel::sampler::strided`, `::lockstep` and
`::chunked` after.

With `--metric kernel`, the **metric is `gpu_total_ms`** (all compute kernels; memcpy
excluded), not `basic_event` alone. At v1 freeze
([#121](https://github.com/fuzzybit-org/fuzzybits/issues/121); V100S, 1e8
trials), das9701's `basic_event` was 81.5 ms of 218 ms total GPU kernel time
(~37%). A kernel-only gate would miss regressions in gates/tally/other, and on
such a model a 10% `basic_event` regression is only ~3.7% of total — right on
the 3% threshold. The harness therefore **dual-gates**:
it blocks if *either* `gpu_total_ms` or `gpu_kernel_ms` (`basic_event`) has
`ci_lo > 1.03`. `gpu_kernel_ms` is skipped when `basic_event` is missing, not
treated as zero.

### generic-pwr-model

v1 records compile time, PDAG size (`fzb inspect --json`: tensors, operators,
samples) and sampling throughput. Accuracy is deferred: the exporter's MCS
values are mostly 1e-10 to 1e-6, and only the first fault-tree top event is
compiled ([#92](https://github.com/fuzzybit-org/fuzzybits/issues/92)). Revisit
with #92 and #6. The OpenPSA export is not self-contained MEF; the harness
compiles a rewritten copy ([compatibility shim](#generic-pwr-model-compatibility-shim)).

A fresh clone needs:

```bash
git submodule update --init input/generic-pwr-model
```

## Loader

```bash
python -m benchmarks validate
```

Checks: JSON structure, tags, references in (0, 1), files exist, sha256
matches, PWR submodule pin. This is the CI test (`tests/python/test_benchmark_dataset.py`);
it is CPU-only and does not import the native engine.

## Harness

```text
python -m benchmarks validate
python -m benchmarks run  --target TARGET --mode accuracy|perf|compile|run \
    --image IMG --out /tmp/results.json [--md /tmp/summary.md] [--ids chinese das9201]
python -m benchmarks ab   --target TARGET --base-image IMG --head-image IMG --rounds 6 \
    --out /tmp/ab.json [--md /tmp/ab.md]
python -m benchmarks ab   --target v100s --base-image IMG --head-image IMG \
    --ids chinese --inject-regression scale:1.10 --out /tmp/aa.json
python -m benchmarks summarize /tmp/results.json
```

`TARGET` is a key of `TARGETS` in
[`benchmarks/harness/cli.py`](../benchmarks/harness/cli.py); `--help` lists the
rest. `run` and `ab` execute `fzb compile` / `inspect` / `run` **inside** a runtime
image. Models are mounted from the docker host (`/tmp/fuzzybits-bench/input` by
default). Results are versioned JSON (`benchmarks/schemas/results.v1.json`)
plus a Markdown table suitable for a PR comment.

### A/B mode (what the PR gate uses)

Numbers only compare at the few-percent level when **both commits are built
with the same recipe and timed alternately on the same host** (evidence:
[PR #91 comment](https://github.com/fuzzybit-org/fuzzybits/pull/91#issuecomment-7019747119)).

1. `bench-images` builds head once (`docker/runtime.Dockerfile --target runtime`
   on the immutable toolchain tag `<ACPP_REF>-generic-<TOOLCHAIN_SHA>`,
   [ci-toolchain.md#tags](ci-toolchain.md#tags)) and both images are pinned by
   registry digest; `ab` takes `--base-image` / `--head-image`. Registry tags
   are resolved once (`docker buildx imagetools inspect`) and run as
   `name@sha256:…`; a mutable tag can resolve to different images on different
   hosts. Results record the full digest.
2. Warm both AdaptiveCpp JIT caches (`ACPP_APPDB_DIR` on a per-side volume)
   at the timed trial count. Containers run with `ACPP_ADAPTIVITY_LEVEL=1`
   and `ACPP_PERSISTENT_RUNTIME=0` (`container_env` in
   [`execute.py`](../benchmarks/harness/execute.py); also the image defaults).
   Level 2 keeps re-specialising kernels: steady-state 64 Mi-trial das9201
   runs took 0.63–0.93 s at 2 vs 0.15 s at 1 on gfx1012; 0 fails with CU:701
   on das9701 (#18). A persistent runtime added ~0.5 s to the first run of
   each launch shape; without it the three runs were 0.153/0.152/0.152 s.
   Results record both values in `context`.
3. Alternate base/head for N rounds (default 6), swapping
   the order every round (A-B, B-A, …) so slow drift does not always land on
   one side. Profiled runs drop the first round; `--metric sample` keeps all
   rounds because each container warms up before timing. GPU rounds record
   the device's other compute processes and utilisation (`round_load`).
4. CPU: `OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores`,
   `docker --cpuset-cpus 0-7`, `ACPP_VISIBILITY_MASK=omp`. The metric is
   **in-process `fuzzybits.run(..., trials=head_trials)` time after AdaptiveCpp
   init and a 2^20 JIT warmup** (`cpu_sample_s`). Extra `--inject-regression
   scale:F` trials are that `head_trials` argument, not the warmup and not a
   second untimed call. Do not use container wall time: container start and
   JIT dominate it (its A/A half-width was 13%,
   [A/A noise](#aa-noise-nightly-generic-identical-images)), and sampling
   chinese at 1e8 takes only ~1.3 s once init is excluded, hence the ~2–5 s
   CPU perf trial counts ([Performance subset](#performance-subset)). GPU:
   `ACPP_VISIBILITY_MASK` is the target's backend (`cuda`, or `hip` on
   gfx1012); `--metric kernel` runs the target's profiler (`profiler`,
   `profiler_bin` and `profiler_volume` in
   [`TARGETS`](../benchmarks/harness/cli.py)).
5. Report the paired ratio: the geometric mean of the per-round
   `head / base` ratios with a 95% Student t interval on the mean log ratio,
   plus `t` = mean / standard error. Pairing within a round cancels load that
   hits both sides of that round; the t interval (not a bootstrap) stays
   honest at 6–12 rounds.
6. Verdict:
   - **block** only when the CI *lower bound* exceeds the threshold: GPU
     `sample_s` (or, with `--metric kernel`, `gpu_total_ms` **or**
     `gpu_kernel_ms`) `ci_lo > 1.03`. CPU sample
     `ci_lo > 1.05` is computed the same way but is **report-only**
     (`CPU_GATE_BLOCKS = False`, [#124](https://github.com/fuzzybit-org/fuzzybits/issues/124)).
     A CI that contains 1 is **pass**, whatever the point estimate. Accuracy
     |z| > 4 always blocks.
   - **warn** when 1 < `ci_lo` ≤ the threshold; a measured block on CPU or on
     a report-only target is shown as warn.
   - **error** if a gated timing is missing or ≤ 0 (never a crash, never
     `block` / `pass`), or a compile or run fails out of memory. A JIT or PTX
     compilation failure is **unsupported** (not a gate failure); any other
     compile or run failure is **block** (`classify_run_failure` in
     [`verdict.py`](../benchmarks/harness/verdict.py)).
   - **pass** otherwise.
   - **inconclusive** if a guard fails (lock, idle/load, or the device check
     `guards.require_device`), or another compute process appears on an
     exclusive target during the rounds, rather than reporting noise as a
     regression.
   - Report-only targets keep the measured verdict in `measured_verdict` and
     report at most **warn**.
7. `--attempts 2` repeats the models flagged `block`, `error`, `timeout` or
   `inconclusive` once; the JSON records `attempts`, `flagged` and
   `flagged_ids`, and each retried row keeps its `first_attempt`.

### PR gate (CI)

`.github/workflows/bench.yml` runs on `pull_request` and `workflow_dispatch`
(#122). Same-repo, non-Dependabot PRs:

| job | runner | what | merge? |
|---|---|---|---|
| `bench-accuracy` | `fuzzybits-ci` | head image, every `accuracy` model | blocks on \|z\| > 4 (and harness `block`/`error`) |
| `bench-perf-rtx3070` | `public-ci` RTX 3070 (`sm_86,rtx_3070`) | screen: A/B vs develop runtime image, `sample_s`, 6 rounds × 1.5 s, `--attempts 2` | **report-only**; a model flagged in both attempts requires `bench-perf-isolated` |
| `bench-perf-isolated` | same runner, environment `gpu-isolated` | A/B, `sample_s`, 12 rounds × 1.0 s, exclusive (`rtx3070-isolated`) | runs only after a double flag and a manual approval; blocks when `ci_lo > 1.03` |
| `bench-perf-v100s` | `public-ci` V100S (`sm_70,v100s`) | A/B, `sample_s`, 6 rounds × 1.5 s | **report-only**; shared GPU |
| `bench-perf-rtx5060ti` | `public-ci` RTX 5060 Ti (`sm_120,rtx_5060ti_8gb`) | same as V100S | **report-only**; shared GPU with little free memory |
| `bench-perf-gfx1012` | `public-ci` `amd-gpu` (mbp-1 on bubs) | A/B on the Radeon Pro 5500M via HIP, `sample_s`, 6 rounds × 1.5 s; skipped while either image predates the HIP backend | **report-only**, `continue-on-error` |
| `bench-perf-cpu` | `fuzzybits-bench` (gateway) | A/B, `cpu_sample_s` | **report-only** (#124) |
| `bench-summary` | hosted | sticky PR comment + overall verdict | the one required check |

Which device each GPU job uses, its lock, what else runs on it and how to hold
a GPU by hand: [GPU hosts](ci-toolchain.md#gpu-hosts).

A GPU job skipped by its `SKIP_*` variable
([ci-toolchain.md](ci-toolchain.md#hardware-targets-and-skip_-variables)) shows
as "hardware disabled" in the comment, and the verdict ignores it.

Each GPU A/B spends at most `BUDGET_S` seconds timing samples per attempt
(90 s for the screen and the report-only jobs, 110 s for the isolated run):
`--seconds` shrinks if `2 × (rounds + 1) × models × seconds` would exceed it.
Container start-up, sizing and warm-up runs come on top.

**When the screen flags twice.** The PR comment says so, and
`bench-perf-isolated` waits for approval in the `gpu-isolated` environment.
Clear the RTX 3070 first (stop every other process on it;
[GPU hosts](ci-toolchain.md#gpu-hosts) lists what runs there), then approve.
The isolated target refuses to start while
any other compute process is on the device (`inconclusive`, so the check
fails), and marks a model `inconclusive` if one appears during its rounds.
Rerun the job after clearing the GPU. `bench-summary` waits for the isolated
job, so the PR stays blocked until it passes. If the screen job itself
fails before writing its JSON, the isolated run is required too.

Fork and Dependabot PRs skip the self-hosted jobs with a notice (push a
`ci/**` branch for numbers). A PR that touches no product or harness path
([`bench_filter.py`](../scripts/ci/bench_filter.py)) skips accuracy and perf,
and `bench-summary` still reports a green check so required status does not
hang.

Base image is `ghcr.io/fuzzybit-org/fuzzybits-runtime:sha-<develop12>-generic`
when that tag exists, else `nightly-generic`. Head is rebuilt with
`docker/runtime.Dockerfile --target runtime` only when a product path changes
(`bench_filter.py`); otherwise head is the same digest as base (true A/A).
Jobs use `--docker-context default` and `flock` their GPU's lock file locally;
the kernel drops the lock when the holder exits, so a cancelled job cannot
leave it held.
V100S / RTX 3070 / RTX 5060 Ti jobs also take GitHub `concurrency` groups
`gpu-xerxes-v100s` / `gpu-xerxes-3070` / `gpu-shelly-5060ti`
(`cancel-in-progress: false`), which `bench-history.yml` shares; the
isolated job shares `gpu-xerxes-3070`. Every GPU target except
`rtx3070-isolated` is `shared_device` ([`TARGETS`](../benchmarks/harness/cli.py)):
the idle guard records foreign GPU processes (name, MiB, utilisation) and
never refuses because of them, and the PR comment flags the result
(`shared GPU, …, foreign load: …`). The lock still keeps our benches from
overlapping each other.

`rtx5060ti` is **report-only**: other services hold most of its memory
([GPU hosts](ci-toolchain.md#gpu-hosts)), and there is no Nsight Systems on
shelly, so A/B uses fzb `sample_s` / wall instead of `gpu_total_ms` from nsys.
Leave `bench-perf-rtx5060ti` optional.

`gfx1012` is **report-only** and the only HIP target. The `fuzzybits-ci`
runners share its host's CPU, which feeds the host side of each pass
([Hosts](#hosts)). Occupancy comes from sysfs, not NVML: KFD lists
every process holding `/dev/kfd` under `/sys/class/kfd/kfd/proc/<pid>` (with
per-GPU `vram_*` bytes) and amdgpu exposes `gpu_busy_percent` /
`mem_info_vram_*` on the render node. Desktop compositing does not open KFD,
so it shows up as VRAM and utilisation, not as a compute process. There is
no profiler; A/B uses `sample_s`. The job has no `concurrency` group because
mbp-1 is the only `amd-gpu` runner.

`workflow_dispatch` accepts `inject_regression` (`scale:1.10`, `scale:1.05`,
`repeat`) to confirm the screen flags twice and the isolated run blocks
([Injected regression](#injected-regression-acceptance)).

Require **`bench-summary`** only. It fails when accuracy fails, when images
fail, or when the screen flagged twice and `bench-perf-isolated` did not
pass. Requiring the GPU jobs themselves would block on report-only noise.

### A/A noise (nightly-generic, identical images)

Base and head ran the same `nightly-generic` image. The first two rows time
metrics the gate does not use; they are the evidence for the 3% GPU threshold
([#121](https://github.com/fuzzybit-org/fuzzybits/issues/121)) and for timing
CPU in-process ([#124](https://github.com/fuzzybit-org/fuzzybits/issues/124)).

| target | model | metric | rounds kept | ratio | 95% CI | half-width | IQR | verdict |
|---|---|---|---|---|---|---|---|---|
| V100S | chinese | gpu_kernel_ms (`--metric kernel`) | 5 | 1.004 | [0.991, 1.013] | 1.1% | 0.47% | pass |
| CPU (container wall, chinese 1e8) | chinese | cpu_wall_s | 5 | 1.089 | [0.887, 1.148] | 13% | 17% | pass (unusable) |
| CPU | chinese | cpu_sample_s | 9 | 0.999 | [0.963, 1.027] | 3.2% | 4.6% | pass (report-only) |
| CPU | das9201 | cpu_sample_s | 9 | 1.011 | [0.977, 1.035] | 2.9% | 2.8% | pass (report-only) |
| CPU | das9701 | cpu_sample_s | 9 | 1.040 | [0.964, 1.097] | 6.6% | 8.9% | pass (report-only) |
| RTX 5060 Ti (shared, no nsys) | chinese | gpu_total_ms (`sample_s`) | 5 | 1.010 | [0.988, 1.039] | 2.6% | 1.7% | pass (report-only) |

Sampling times were in band (chinese ~2.9 s at 225·2^20, das9201 ~3.2 s at
80·2^20, das9701 ~3.5 s at 16·2^20) with `OMP_NUM_THREADS=8`,
`--cpuset-cpus 0-7`. CPU half-widths are **2.9–6.6%**, not ≤2% (gateway
loadavg up to 10), so the CPU gate is report-only
([#124](https://github.com/fuzzybit-org/fuzzybits/issues/124)).

The RTX 5060 Ti A/A ran beside the GPU's co-tenants
([GPU hosts](ci-toolchain.md#gpu-hosts)) with ~0.5 GiB free and 0%
utilisation; chinese at 1e8 fit. Its `gpu_total_ms` is fzb `sample_s`
(~400 ms for chinese at 1e8, not the ~10 ms kernel). The 95% CI reaches 1.039,
so a 3% `ci_lo` gate would be unusable there; the job is report-only.

Pinned-image A/A (registry digest
`sha256:97e5ffe141ce4f1a969f9a520264f940b0e5c256b9cf7780dfd6e2a9831d7803`)
and calibrated `scale:F` (nightly
`sha256:4a0e01b84c4b5f96836f89eaa02d709bcd28136d3c16b954aa7c7c6eedc2b4ef`,
pass_size=`32·2^20` from `Session.sample_shape`):

| target | model | inject | metric | ratio | 95% CI | half-width | verdict |
|---|---|---|---|---|---|---|---|
| V100S | chinese | A/A | gpu_total_ms | 1.002 | [0.990, 1.007] | 0.87% | **pass** |
| V100S | chinese | A/A | gpu_kernel_ms | 1.001 | [0.989, 1.008] | 0.97% | pass (dual-gate) |
| V100S | chinese | scale:1.10 (10 vs 11 passes) | gpu_total_ms | 1.098 | [1.094, 1.103] | 0.44% | **block** |
| V100S | chinese | scale:1.10 | gpu_kernel_ms | 1.098 | [1.094, 1.104] | 0.52% | block (dual-gate) |
| V100S | chinese | scale:1.05 (20 vs 21 passes) | gpu_total_ms | 1.050 | [1.048, 1.051] | 0.17% | **block** |
| V100S | chinese | scale:1.05 | gpu_kernel_ms | 1.049 | [1.048, 1.051] | 0.17% | block (dual-gate) |
| CPU | chinese | A/A | cpu_sample_s | 0.993 | [0.977, 1.029] | 2.6% | pass (report-only) |
| CPU | chinese | scale:1.10 (225·2^20 vs 248·2^20 trials) | cpu_sample_s | 1.020 | [0.861, 1.171] | 15.5% | pass (report-only; CI includes 1; gateway loadavg ~6) |

### Timeouts

Every `fzb compile` / `inspect` / `run` is bounded by the model's
`time_budget_s` (manifest). A shell run is wrapped in GNU
`timeout --signal=TERM --kill-after=5`; an in-process run (CPU, or
`--metric sample`) uses `SIGALRM`. The container, named `fzb-bench-*`, gets
the budget plus 90 s before a host-side wall-clock expiry `docker stop`s it.
In A/B, `--seconds` raises the budget to at least 10 × `--seconds` + 60 s,
and `scale:F` multiplies it by head passes / configured passes
([`execute.py`](../benchmarks/harness/execute.py),
[`cli.py`](../benchmarks/harness/cli.py)).
A timeout is recorded as **`status: timeout`** with elapsed time and
whatever trials/estimate were produced — it is **not a z-test failure**
and rows are not dropped. Overall `timeout` is visible and is not an
accuracy pass. In A/B, **head timeout / base ok is a regression
(`block`)**; both sides timing out is `timeout`.

### Hosts

Each GPU target's host, device index, lock and co-tenants:
[GPU hosts](ci-toolchain.md#gpu-hosts). Do not time GPU work without the lock.

CPU timing hosts:

| target | host (docker context) | CPU | time? |
|---|---|---|---|
| `cpu` | gateway | i7-9700, 8 cores | yes |
| — | xerxes | noisy (Tdarr/Plex) | **no** |
| — | shelly, bubs | CI (`fuzzybits-ci`) | **no** |

### Injected regression (acceptance)

`--inject-regression scale:F` calibrates **both** sides to integer device
passes so the extra work is actually ≈F, not a 2^20/pass round-up:

1. Probe pass size: `Session(pcfb, num_trials=configured).sample_shape["trials_per_pass"]`.
   Do not use `fzb run --trials 1 --json` (`n=64` is one bitpack).
2. N_base is the smallest multiple of b that is ≥ ceil(configured_trials /
   pass_size), where F ≈ a/b (b ≤ 100, within 1%), and N_head = N_base·a/b;
   failing that, the smallest N with round(N·F)/N within 1% of F
   (`choose_pass_counts` in [`inject.py`](../benchmarks/harness/inject.py)).
   Examples: F=1.10 → 10 vs 11; F=1.05 → 20 vs 21; CPU chinese at 225·2^20
   with a 2^20 pass → 230 vs 253 (exactly 1.10×).
3. Base runs N_base passes; head runs N_head.

Acceptance: with `scale:1.10`, every GPU target's measured verdict must be
block (`measured_verdict` on report-only targets), and through
`workflow_dispatch` the screen must flag twice and `bench-perf-isolated` must
block ([PR gate](#pr-gate-ci)). The V100S rows of the pinned-image table
([A/A noise](#aa-noise-nightly-generic-identical-images)) also block at
`scale:1.05` with `--metric kernel`. `--inject-regression repeat` runs head's
timed call twice (≈2×; under one profiler session with `--metric kernel`).
`--inject-regression sleep:MS` sleeps on head *outside* the timed region, so it
does not move the measured metric.

### generic-pwr-model compatibility shim

The exporter leaves some definitions of the converted OpenPSA XMLs in sibling
files, so [`generic_pwr.py`](../benchmarks/datasets/compat/generic_pwr.py) (its
docstring says how) rewrites a cached copy of each `source: pwr` model, never
the submodule; each `run` result records the changes in `compat`.
`EQK-BIN4/Grp-6`: known `validity_error` (`compile.reason` in the manifest);
removal: [#125](https://github.com/fuzzybit-org/fuzzybits/issues/125).

## Reference estimators and FTP conformance fixtures

The independent reference estimators (`benchmarks/reference/`,
[#179](https://github.com/fuzzybit-org/fuzzybits/issues/179)) and the FTP
conformance fixtures (`input/ftp/conformance/`) are described in
[reference-estimators.md](reference-estimators.md).

## Published history and the Benchmarks tab

[#123](https://github.com/fuzzybit-org/fuzzybits/issues/123) publishes
single-build accuracy and performance for every `v*` tag and a nightly
`develop` point. Results are **never committed to `develop`**. They live on
the `bench-results` orphan branch and on GitHub Pages at

```
https://fuzzybit-org.github.io/fuzzybits/bench/v1/index.json
```

The web UI **Benchmarks** tab (`/benchmarks`, next to `/playground`) reads
that JSON. Configure the URL at build time (`VITE_BENCH_DATA_URL`) or at run
time (`window.__FUZZYBITS_BENCH_DATA_URL__`, `FUZZYBITS_BENCH_DATA_URL` on
`fuzzybits-server`). The server may serve a cached copy from
`FUZZYBITS_BENCH_CACHE_DIR` (a `bench-results` checkout, or a directory
containing `index.json`) at `/api/v1/bench/v1/index.json`. If the data
cannot be reached, the tab shows an offline message; the playground is
unaffected.

### How to read the tab

- **Latest release vs develop** per target: ratios are develop / release on
  the same runner and recipe. GPU colouring applies the gate's thresholds to
  the point estimate (single builds have no interval): **block** (madder)
  above 3% slower, **warn** (ochre) when slower by less. The tab treats CPU
  (#124) and RTX 5060 Ti as **report-only**: any slowdown is warn, never
  block; gateway CPU noise is about ±3–7%. Accuracy `|z| > 4` is a block.
  Verdicts include `infeasible`, `pass (low power)`, and `timeout`.
- **Charts** for the selected model and target: GPU `gpu_total_ms` (all
  compute kernels) and `gpu_kernel_ms` (`basic_event`), CPU `cpu_sample_s`,
  accuracy z. A starred point changed image digest, driver, recipe, or
  runner versus the previous point on that target.
- Absolute numbers are comparable only on the same runner and recipe. CPU
  history is indicative.

### Backfill a version

Images: `ghcr.io/fuzzybit-org/fuzzybits-runtime:<tag>-generic` (and
`:nightly-generic` for develop), pinned by registry digest. A dispatched run
uses the harness of the branch it runs on, not the tag's source (`v0.17.0`
has no harness).

```bash
# Actions → Bench history → Run workflow
#   version: v0.17.0 | v0.17.1 | develop
gh workflow run bench-history.yml --repo fuzzybit-org/fuzzybits \
  -f version=v0.17.1 -f deploy_pages=false
```

Or the same recipe locally (take the GPU locks; time CPU only where
[Hosts](#hosts) allows):

```bash
python3 -m benchmarks run --target v100s --mode accuracy \
  --image ghcr.io/fuzzybit-org/fuzzybits-runtime:v0.17.1-generic \
  --out /tmp/acc.json
python3 -m benchmarks run --target v100s --mode perf \
  --image ghcr.io/fuzzybit-org/fuzzybits-runtime:v0.17.1-generic \
  --out /tmp/perf.json
python3 -m benchmarks.history merge --accuracy /tmp/acc.json --perf /tmp/perf.json \
  --version v0.17.1 --out /tmp/merged.json
python3 -m benchmarks.history publish --results /tmp/merged.json --dest /path/to/bench-results
```

Older entries are never rewritten; a rerun adds a timestamped file
(`…Z-2.json`). The workflow's GPU jobs share the PR gate's concurrency groups
([PR gate](#pr-gate-ci)) and hold each target's lock.

To serve a local copy, point `FUZZYBITS_BENCH_CACHE_DIR` at a `bench-results`
checkout:

```bash
export FUZZYBITS_BENCH_CACHE_DIR=/path/to/bench-results
fuzzybits-server --data-dir ./input
```
