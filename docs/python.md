# Python package (`fuzzybits`)

The Monte Carlo engine is installable as **`fuzzybits`** (import name and
distribution name). Wheels are self-contained:

- **Linux x86_64** (`manylinux_*`): AdaptiveCpp runtime (`libacpp-rt`,
  `libacpp-common`, CUDA/HIP/OpenMP backend plugins) and, for the `generic`
  variant, the SSCP JIT pieces (`llvm-to-backend` incl. `libllvm-to-amdgpu`,
  `libLLVM`, `libdevice.10.bc`, the ROCm `amdgcn` device bitcode,
  `opt`/`llc`). NVIDIA **driver** libraries (`libcuda.so*`) are not bundled; a
  CUDA ≥ 12.8 driver is required for NVIDIA runs. ROCm is not bundled either:
  AMD runs need the ROCm 7 user space (`hip-runtime-amd`: `libamdhip64.so.7`,
  its unversioned `libamdhip64.so` link, `libhiprtc.so.7`, `libamd_comgr.so.3`)
  on the loader path, plus read/write `/dev/kfd` and a `/dev/dri/renderD*`
  node (`render` group). No ROCm clang/hipcc: the JIT links through hipRTC.
- **macOS Apple Silicon** (`macosx_*_arm64`): AdaptiveCpp `ACPP_REF_METAL`
  runtime with Metal + OpenMP backends and SSCP JIT (`libllvm-to-metal`,
  `opt`/`llc`/`ld64.lld`, `libLLVM`, Homebrew `liblld`/`libomp`), `delocate`-repaired
  with `@loader_path` rpaths. There is no separate `libmc.dylib` (INTERFACE
  `mc` → `libscram`).
- **macOS Intel** (`macosx_*_x86_64`): AdaptiveCpp OpenMP + generic
  SSCP host JIT, **no Metal** (Metal is Apple Silicon only).

Wheels are built with `MALLOC_TYPE=malloc` — no `LD_PRELOAD`.

Install: `pip install fuzzybits` (Python versions and platforms: [releasing.md](releasing.md#limits)).

## Where code lives

Every behaviour of fuzzybits has one implementation, in C++. The native `fzb`, the `fuzzybits` package, the
`fzb` console script on the wheel and `fuzzybits-server` are front ends over it. Two implementations of one
behaviour drift apart: the Python and native `fzb` then accept different inputs, or compute different numbers,
from the same arguments, and nothing reports it. This section is the rule for `python/`, `targets/python/` and
`tools/server/`.

**The C++ side owns:**

- **Formats.** Reading and writing every format (OpenPSA MEF, CAFTA FTP, nombrilo, AIGER, `.pcfb`), and deciding
  which format an input is.
- **Compiling.** Lowering and passes, target and name resolution, and the default of every option.
- **Evaluation.** Monte Carlo, exact evaluation, estimates and intervals, stopping and convergence rules,
  frequency groups and exposure probabilities.
- **Options.** The meaning of every option: parsing values (numbers, durations, `NAME=0|1`, `@FILE` lists),
  validating them, and deciding which options apply to which input.
- **Outputs.** Diagnostics (ids, messages, severities), summaries such as `fzb inspect` and compile reports, and
  their JSON.

Each of these must be a function of a C++ library under `src/`, called by both the native CLI (`targets/fzb`)
and the bindings (`targets/python/bindings.cpp`). Neither of those two implements one itself. The bindings are
C++, but they follow the same rule as Python: they convert arguments and results and make the call. They hold no
second pipeline beside the one `fzb` uses: no second compile path, no second `.pcfb` summary, no second name
lookup.

**Python may only:**

- **Marshal.** Convert Python arguments into the native call, and native results into Python types
  (dataclasses, exceptions, warnings), one to one. A Python default is the native default. Python checks types,
  not values.
- **Bootstrap.** Choose and import the native extension, and set AdaptiveCpp's environment before it
  initialises (`python/fuzzybits/_runtime.py`). This is the only Python that may probe hardware. It chooses an
  extension and a visibility mask, and nothing that changes a result.
- **Enter the process.** The wheel's `fzb` hands its arguments to the native CLI entry point. A subcommand
  written in Python exists only to start another Python package (`fzb serve`).
- **Serve.** In `fuzzybits-server`: HTTP routing, request and response schemas, worker and process
  supervision, configuration, files and caches, and the web UI. Every number it reports was computed by the
  engine.

**Python must not:**

- **Read file formats.** It must not parse a model or file format, or read the content of `.pcfb`, MEF XML, FTP
  or safetensors bytes.
- **Compute.** It must not compute a statistic or a domain value, not even as a fallback: no interval, standard
  error, stopping decision, group frequency or exposure probability.
- **Handle options.** It must not parse or validate an option value, choose a default that differs from the
  native one, or decide which options apply to which input.
- **Resolve names.** It must not resolve names, choose targets, or split names. Element names are byte
  strings, so a list of names is a list, never a comma-separated string.
- **Expose engine internals.** PDAG node indices and SCRAM graph or execution-plan shapes are not API, so that
  the engine can change ([#146](https://github.com/fuzzybit-org/fuzzybits/issues/146)) without breaking Python callers.

**When Python needs something the engine lacks.** Add it to the C++ library and bind it.

- An exception is listed here, with its issue.
- A test in `tests/python` checks that the exception agrees with the native path on the cases it covers.

**Checking.**

- **What the existing test covers.** `tests/python/test_cli.py` checks that the wheel's `fzb` takes the same
  option names as the native one, for `fzb compile` only; run, inspect and export are not compared. It does not
  compare how values are parsed or what is printed, and the differences in
  [#301](https://github.com/fuzzybit-org/fuzzybits/issues/301) are of that kind.
- **What a change adds.** Until the console script hands its arguments to the native entry point, a change to
  an option adds a test that runs both binaries on the same arguments, malformed values included, and compares
  their output and exit status.
- **Review.** A change under `python/`, `targets/python/` or `tools/server/` is reviewed against this section.

Existing code that does not meet this section is listed in
[#301](https://github.com/fuzzybit-org/fuzzybits/issues/301).

## Install a locally built wheel

```bash
pip install dist/fuzzybits-*.whl
python -c "import fuzzybits; print(fuzzybits.__version__, fuzzybits.list_devices())"
fzb --help
```

No `PYTHONPATH` or `LD_PRELOAD`. The wheel installs an `fzb` console script
with the native CLI's compile / inspect / run flag surface, so scripts
can use either binary. Docker images keep the native `/usr/local/bin/fzb`
(the pip script is overwritten after install). The console script parses and checks its arguments in Python
(`python/fuzzybits/_cli.py`), which does not meet [Where code lives](#where-code-lives); the inputs on which it
and the native `fzb` differ are listed in [#301](https://github.com/fuzzybit-org/fuzzybits/issues/301).

Variants follow [#29](https://github.com/fuzzybit-org/fuzzybits/issues/29):

| wheel | native module | AdaptiveCpp flow | when to use |
|---|---|---|---|
| `generic` (default) | `fuzzybits._native_generic` | SSCP JIT | any NVIDIA GPU, AMD GPU (ROCm 7, e.g. gfx1012), CPU |
| `cuda-sm70` | `fuzzybits._native_cuda_sm70` | clang CUDA SMCP AOT + embedded PTX | Volta (V100) |
| `cuda-sm86` | `fuzzybits._native_cuda_sm86` | clang CUDA SMCP AOT + embedded PTX | Ampere consumer (RTX 30xx) |
| `cuda-sm120` | `fuzzybits._native_cuda_sm120` | clang CUDA SMCP AOT + embedded PTX | Blackwell consumer (RTX 50xx) |

The macOS arm64 wheel includes the Metal backend (`backend="metal"`); open Metal issues:
[#30](https://github.com/fuzzybit-org/fuzzybits/issues/30),
[#171](https://github.com/fuzzybit-org/fuzzybits/issues/171),
[#172](https://github.com/fuzzybit-org/fuzzybits/issues/172).

Import selection (override with `fuzzybits.init(variant=...)` or
`FUZZYBITS_VARIANT`): a **cuda-smNN** extension if it is installed *and* a
device of that compute capability is visible (`fuzzybits.cuda_sm_versions()`),
otherwise **generic**. Only the runtime images ship the `cuda-smNN`
extensions; PyPI carries the generic wheel.

Each wheel carries one variant under the distribution name `fuzzybits`, so
installing one replaces another. When several native extensions are present in
the package, import selection applies as above.

## API

```python
import fuzzybits

fuzzybits.init(backend="auto")          # "cuda" | "hip" | "omp" | "metal" | "auto"; also FUZZYBITS_BACKEND
print(fuzzybits.__version__)
print(fuzzybits.list_devices())

result = fuzzybits.probability(
    "model.xml",
    trials=1e7,
    pdag_c=2,
    no_kn=True,
    policy="wald",
)
print(result.estimate, result.ci, result.std_err)

pcfb = fuzzybits.compile("model.xml", pdag_c=2, no_kn=True)   # -> bytes
summary = fuzzybits.inspect(pcfb)  # fzb inspect --json keys + diagnostics
print(summary["queries"], summary["diagnostics"])

rows = fuzzybits.run(pcfb, trials=1e6, backend="auto")        # list[QueryResult]
print(rows[0].name, rows[0].estimate, rows[0].hits, rows[0].n)

with fuzzybits.Session(pcfb, backend="auto") as session:
    print(session.sample_shape)
    graph = session.graph()              # reconstructed PDAG, same keys as Pdag.to_graph()
    plan = session.execution_plan()      # same keys as Pdag.to_execution_plan()
    for obs in session.passes(max_passes=8):
        tally = obs.nodes[obs.target_index]
        print(obs.pass_index, tally.num_one_bits, tally.total_bits)
        if tally.total_bits >= 1_000_000:
            break                        # early stop; Session.close() on __exit__
    obs = session.step(passes=16)        # 16 passes, one wait and one tally read
```

`compile` / `compile_file` lower OpenPSA/MEF, nombrilo.circuit
(safetensors, detected from the header) **or** CAFTA FTP projects to a pcfb
buffer (the same host path as `fzb compile`). FTP input takes `target=`,
`overrides=`, `duplicate_import=`, `kind=` (a string or a list), `hull_literals=`, `hull_max_initiators=`,
`initiator_values=` and `config=`, and `report=True`
returns `(blob, report)`; see [`ftp-input.md`](ftp-input.md). MEF input expands
common-cause groups unless `ccf=False` (`fzb compile --no-ccf`; an error with FTP input); `target=` and
`watch=` take a name or a sequence of names (MEF and nombrilo input take one target). `nombrilo_to_pcfb` / `pcfb_to_nombrilo` are the
explicit converters; see [`nombrilo.md`](nombrilo.md). `inspect` always runs `pcfb::validate` and
returns its diagnostics (empty iff the circuit is core-1.1 conforming).
`run` is the one-shot `fzb run` equivalent: `list[QueryResult(name, estimate,
ci_low, ci_high, n, hits)]`, as a `RunResults` list whose `groups` attribute holds one
`GroupResult(name, unit, terms, estimate, ci_low, ci_high, exposure)` per query group of the file,
such as an FTP target's initiating-event frequency; `exposure="1y"` adds the probability of at
least one occurrence over the period (checked before sampling). `exact_groups(pcfb, exposure=None)`
is the exact counterpart for small models, as `fzb inspect --exact`
([initiating-event frequencies](ftp-input.md#initiating-event-frequencies)). `Session` reconstructs the PDAG and streams
raw per-pass popcounts (`num_one_bits` / `total_bits`, pass index, trials
per pass). Estimates, intervals and stopping decisions over those counts belong in the C++ controller
([#224](https://github.com/fuzzybit-org/fuzzybits/issues/224)), not in the caller
([Where code lives](#where-code-lives)). The PDAG indices in `PassResult.nodes` and the shapes returned by
`graph()`, `kernel_graph()` and `execution_plan()` are the engine's internal ones and change with
[#146](https://github.com/fuzzybit-org/fuzzybits/issues/146).

The other public names are listed in `python/fuzzybits/__init__.py`. `exact(pcfb, query_index=0)` is
`fzb inspect --exact` for one query. `read_project(paths)` reads a CAFTA FTP project without compiling it and
returns the content of `fzb inspect --json`; a project with errors raises `FtpProjectError`. `active_backend()`,
`active_device()` and `active_variant()` report what `init()` chose; `init(device=...)`, or `FUZZYBITS_DEVICE`,
sets `CUDA_VISIBLE_DEVICES`, or `HIP_VISIBLE_DEVICES` for the HIP backend. `has_cuda_device()`, `has_hip_device()`,
`has_sm70_device()`, `cuda_sm_versions()` and `amdgpu_gfx_targets()` probe the hardware without initialising
AdaptiveCpp. `native()` returns the native module, for bindings the API does not wrap. `run` and `compile` take
`progress=`: the native progress line on stderr follows the automatic policy with `None` (the default), and
`True` or `False` forces it on or off.

The native extension carries the compiler and the runtime. The wheel holds no
native `fzb` or `scram-cli` binary; its `fzb` is the Python console script.

Results are deterministic for a given model and trial count (Philox
counters). `seed=` raises `NotImplementedError` on `probability`, `compile`,
`run`, and `Session` ([#65](https://github.com/fuzzybit-org/fuzzybits/issues/65)).

### Progress callbacks

`run` and `compile` take `on_progress=`, called with a `ProgressSnapshot` — the
engine's typed, schema-v1 progress record, decoupled from any rendering.
Snapshots are coalesced at the source to at most ~10 per second; the first and
the last are always delivered. No snapshot is built when no callback is
attached, so results are bit-identical either way.

```python
import fuzzybits

def show(snapshot):
    if snapshot.phase != "sampling":
        return
    print(
        f"{snapshot.trials_done}/{snapshot.trials_total} trials"
        f"  {snapshot.trials_per_second:.3g}/s"
        f"  ETA {snapshot.eta_seconds:.0f}s"
    )
    for query in snapshot.queries:
        print(f"  {query.name}  {query.estimate:.4g}  ±{query.rel_half_width:.1%}")

rows = fuzzybits.run("model.pcfb", trials=1e9, on_progress=show)
fuzzybits.compile("model.xml", on_progress=show)   # phases parse/lower/passes/write
```

`ProgressSnapshot` fields: `schema`, `phase` (`"compile"`, `"sampling"`,
`"checking"`, `"done"`), `step` (the compile sub-stage, else `""`),
`trials_done` / `trials_total`, `passes_done` / `passes_total` (0 means
unknown), `elapsed_seconds`, `trials_per_second`, `frac_done`, `eta_seconds`,
and `queries`. Each `QueryState` carries `name`, `hits`, `trials`, `estimate`,
`ci_low`, `ci_high`, `rel_half_width`, `target_rel_half_width` (NaN without a
convergence target) and `converged`. Values are typed; nothing needs string
parsing. Raising from the callback stops the run cleanly and re-raises the same
exception.

`native().run_probability(..., on_progress)`, which `probability` wraps, calls
its callback with a dict per convergence update (the engine's key-value progress
record) instead.

`init()` must run before AdaptiveCpp initialises. The first call to
`list_devices` / `probability` / `compile` / `run` / `Session` performs a
lazy `init()` with its defaults. The JIT kernel cache (`ACPP_APPDB_DIR`)
defaults to `~/Library/Caches/fuzzybits/acpp` on macOS,
`%LOCALAPPDATA%\fuzzybits\acpp` on Windows, and elsewhere
`$XDG_CACHE_HOME/fuzzybits/acpp` (`~/.cache/fuzzybits/acpp` when
`XDG_CACHE_HOME` is unset); set `ACPP_APPDB_DIR` yourself to override.

## CLI (`fzb` on the wheel)

`fzb <command> --help` lists the options of `compile`, `export`, `inspect`, `run` and `serve`. For example:

```bash
fzb compile model.xml -o model.pcfb
fzb run model.pcfb --trials 1e8 --json
fzb serve --data-dir ./models --open
```

`fzb serve` exists only on the wheel. It needs `fuzzybits-server`
(`pip install 'fuzzybits[server]'`), passes its arguments unchanged to that
server's entry point, and so takes exactly the `fuzzybits-server` flags
(`fzb serve --help`); usage errors exit 2, as `fuzzybits-server`'s do. Without
the package it exits 1 with the install command; if the installed server's
version differs from `fuzzybits`, it warns and starts anyway. The native `fzb`
lists `serve` in its usage and refuses it with the same install hint. See
[tools/server/README.md](../tools/server/README.md).

`--json` keys match the native `fzb inspect --json` / `fzb run --json`
payloads. `--seed` is rejected unless it is `372` (the scram-cli default),
same as native ([#65](https://github.com/fuzzybit-org/fuzzybits/issues/65)).

### Progress log (`--progress-log FILE`, `progress_log=`)

`fzb run` and `fzb compile` accept `--progress-log FILE`; `fuzzybits.run` and
`fuzzybits.compile` accept `progress_log=` (a `str` or path-like). The format
comes from the extension: `.jsonl` and `.ndjson` are JSON Lines, `.csv` is CSV;
anything else is an error raised before any work starts. The log is written
whether or not a terminal display is active (`--json`, redirected output and a
disabled display do not affect it), and no file is ever created unless it is
asked for. The `scram-cli` file `<input>_<timestamp>_convergence.csv` is a
different log.

```bash
fzb run model.pcfb --trials 1e9 --progress-log run.jsonl
fzb compile model.xml -o model.pcfb --progress-log compile.csv
```

```python
rows = fuzzybits.run(pcfb, trials=1 << 24, progress_log="run.csv")
blob = fuzzybits.compile(["model.xml"], progress_log=Path("compile.jsonl"))
```

There is one record per coalesced snapshot (about 10 per second plus the first
and the last) and exactly one *finish* record, written last, whose per-query
values equal the run's result. Records are flushed individually, so a killed run
leaves a readable file whose final record is missing.

JSON Lines fields (one object per line; `null` for values that were not
computed, never `NaN`):

| field | meaning |
| --- | --- |
| `record` | 0-based record index in the file |
| `event` | `"snapshot"` or `"finish"` |
| `interrupted` | `true` on the finish record of a failed or cancelled run |
| `schema` | snapshot schema version (`1`) |
| `phase` | `compile`, `sampling`, `checking`, or `done` |
| `step` | compile sub-stage (`parse`, `lower`, `passes`, `write`); empty otherwise |
| `trials_done`, `trials_total` | Bernoulli trials; `trials_total` is `0` when unknown |
| `passes_done`, `passes_total` | device passes; `passes_total` is `0` when unknown |
| `elapsed_seconds` | wall time since the run started |
| `trials_per_second` | rate over a sliding window |
| `queries` | array, in query order, of the per-query objects below |

Per query: `name`, `hits`, `trials`, `estimate`, `ci_low`, `ci_high`,
`rel_half_width` (`(ci_high - ci_low) / (2 estimate)`, `null` when the estimate
is 0), `target_rel_half_width` (`null` without a convergence target), and
`converged`.

CSV is long format: the header is

```
record,event,interrupted,schema,phase,step,trials_done,trials_total,passes_done,passes_total,
elapsed_seconds,trials_per_second,query_index,query_name,hits,trials,estimate,ci_low,ci_high,
rel_half_width,target_rel_half_width,converged
```

(written on one line) with one row per (record, query): the snapshot scalars
repeat and `query_index` / `query_name` identify the query. Names are quoted per
RFC 4180 when they contain a comma, a quote, a newline, or leading/trailing
blanks, and embedded quotes are doubled. A missing double is an empty cell. A
record without queries (compile stages) keeps one row with the query columns
empty, so no record is lost. Doubles use shortest round-trip formatting in both
formats, so a reader recovers the exact value the snapshot carried.

## Build wheels from source

Requires the pinned toolchain in [`toolchain.env`](../toolchain.env). CMake is
driven by **scikit-build-core** using the same cache variables as
[`CMakePresets.json`](../CMakePresets.json) (`generic` by default).

```bash
pip install . --config-settings=cmake.define.ACPP_TARGETS=generic
# or the Volta AOT variant:
pip install . --config-settings=cmake.define.ACPP_TARGETS=cuda:sm_70 \
              --config-settings=cmake.define.ACPP_USE_ACCELERATED_CPU=off \
              --config-settings=cmake.define.ACPP_STDPAR=off \
              --config-settings=cmake.define.ACPP_EXTRA_COMPILE_OPTIONS=--cuda-include-ptx=sm_70
```

CI builds the Linux wheels inside the pinned toolchain image, one per CPython
in [`scripts/ci/python-versions`](../scripts/ci/python-versions), and repairs
them with `auditwheel` (`docker/auditwheel-repair.sh`, which leaves the NVIDIA
driver and ROCm libraries out):

```bash
scripts/ci/docker-toolchain-run.sh -- scripts/ci/inner-build.sh generic wheel
```

The platform tags the wheels get are in [releasing.md](releasing.md#limits).
Variants and their CMake settings: [build-variants.md](build-variants.md).
macOS wheels: [macOS arm64 wheel](build-variants.md#macos-arm64-wheel),
[macOS x86_64 wheel](build-variants.md#macos-x86_64-wheel) and, for a local
build, [macOS local development](build-variants.md#macos-local-development).

## Tests

`tests/python` runs against an installed wheel. CI
([`scripts/ci/python-pytest.sh`](../scripts/ci/python-pytest.sh)) installs it in
a clean venv and runs:

```bash
pip install "$WHEEL" pytest numpy pyte wcwidth   # WHEEL: the wheel in dist/ for this Python
ACPP_VISIBILITY_MASK=omp FUZZYBITS_BACKEND=omp pytest tests/python -q -m 'not gpu' -o pythonpath=
```

`-o pythonpath=` drops the `pythonpath = ["python"]` of `pyproject.toml`, so the
tests import the installed package and not `python/`, which has no native
extension. The CUDA bit-identity test runs in an interpreter of its own:

```bash
pytest tests/python/test_pcfb_gpu.py -q -o pythonpath=
```
