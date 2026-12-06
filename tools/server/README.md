<!--
SPDX-FileCopyrightText: 2026 fuzzybit-org
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# tools/server

AGPL-3.0-or-later. Compiles OpenPSA/MEF **fault trees** to `.pcfb` (once per
source SHA-256s and compile options) and samples the **top event** through
`fuzzybits.Session`. Wald / GBAS stopping. Event-tree sequences and
end states are not compiled or sampled ([#92](https://github.com/fuzzybit-org/fuzzybits/issues/92)).
`FUZZYBITS_SERVER_ENGINE` and `MCSCRAM_CONVERGENCE_ENGINE` select the other
compile and sampling paths ([Env](#env)).

## Boundary with the engine

The server is Python for what Python is for:

- HTTP routes and request/response schemas;
- worker and process supervision;
- configuration, files and the compile cache;
- the web UI.

Everything it computes or decides about a model is the engine's, through the `fuzzybits` native module:

- reading MEF, FTP, nombrilo and `.pcfb` content;
- choosing targets and resolving names;
- estimates, intervals, stopping rules and progress statistics.

That is the rule in [Where code lives](../../docs/python.md#where-code-lives), and it applies here as it does to
the `fuzzybits` package. A server feature that needs a new computation adds it to the engine first. Server code
that does not meet the rule is listed in [#301](https://github.com/fuzzybit-org/fuzzybits/issues/301).

## Run

```bash
cd tools/server
uv sync --extra dev --no-install-package fuzzybits
uv run --no-sync fuzzybits-server --data-dir ../../input/Aralia
uv run --no-sync fuzzybits-server --no-ui          # headless API; GET / is a JSON pointer to /api/v1
```

CLI defaults to `127.0.0.1:8000`. Flags: `--host`, `--port`, `--data-dir`,
`--cache-dir` (platformdirs), `--backend auto|cuda|hip|omp|metal`,
`--engine pcfb|legacy`, `--no-ui`, `--open`.

`fzb serve`, in the `fuzzybits` wheel, starts this server with the same flags
([python.md](../../docs/python.md#cli-fzb-on-the-wheel)).

Compile / sampling endpoints need the native module. The `fuzzybits-server`
wheel depends on `fuzzybits==0.18.7`. `uv.lock` resolves `fuzzybits` from this
checkout; CI and the image skip installing it
(`uv sync --no-install-package fuzzybits`), so the engine comes from the
runtime image or a wheel built from this checkout:

```bash
uv pip install ../../dist/fuzzybits-*.whl
python -c "import fuzzybits; print(fuzzybits.__file__, fuzzybits.list_devices())"
```

Without the engine, the process starts, and `/api/v1/healthz` and the model
listing work; compile requests return an error that names the missing engine
instead of aborting the interpreter.

### PyPI wheel

```bash
pip install 'fuzzybits[server]'     # fuzzybits + fuzzybits-server of the same version
fzb serve --data-dir ./models       # or: fuzzybits-server --data-dir ./models
```

The `server` extra of `fuzzybits` pins `fuzzybits-server==<version>`, and
`fuzzybits-server` pins `fuzzybits==<version>`; pip and uv resolve the cycle.
`scripts/release.sh` moves both pins with the version, and
`scripts/ci/release-version.sh check` fails if either disagrees. For `uv lock`,
the root `pyproject.toml` resolves `fuzzybits-server` from `tools/server`, as
this project resolves `fuzzybits` from the root.

The wheel is `py3-none-any` and bundles the CSR playground. Build contract
(from a clean checkout, after the UI is built):

```bash
export COPYFILE_DISABLE=1   # macOS: keep AppleDouble files out of archives
(cd tools/server/webui && npm ci && npm run build) &&   (cd tools/server && uv build --wheel --out-dir ../../dist-server)
# -> dist-server/fuzzybits_server-0.18.7-py3-none-any.whl
```

An sdist is optional; if produced, it includes `webui/dist` so building a
wheel from the sdist does not need Node.

## Test

The pytest suite is pure Python (BernoulliSampler, numpy, scipy)
plus config/cache helpers. It does not import `fuzzybits` unless a
test is marked `@pytest.mark.native`.

```bash
cd tools/server
uv sync --frozen --extra dev --no-install-package fuzzybits
uv run --no-sync pytest -m "not native"
```

Mark tests that need the engine `@pytest.mark.native`. `tests/conftest.py`
skips them when `fuzzybits` or its native extension is missing.


## UI

CSR build in `webui/`, served by FastAPI at `/` (SPA fallback, hashed
`/assets/*` with long cache). Same-origin `/api/v1` and `/api/v1/ws`. No Node
at runtime. What the UI shows, and the npm commands that build it:
[webui/README.md](webui/README.md).

| Variable | Role | Default |
| --- | --- | --- |
| `FUZZYBITS_SERVER_UI` | `1` serve UI, `0`/`--no-ui` disable | `1` |
| `FUZZYBITS_SERVER_UI_DIR` | Directory with `index.html` + `assets/` | packaged `fuzzybits_server/webui`, else `tools/server/webui/dist` |

With the UI disabled, `GET /` returns `{"service":"fuzzybits-server","api":"/api/v1","ui":false}`.
When `FUZZYBITS_SERVER_UI_DIR` is unset the server uses the copy bundled in
the wheel (`importlib.resources`), then `tools/server/webui/dist` for a
source checkout or the Docker image.

## Models

Public OpenPSA/Aralia models live in this repo at `input/Aralia/*.xml`.
Point the server at a model directory with `--data-dir` or
`FUZZYBITS_SERVER_DATA_DIR`:

```bash
export FUZZYBITS_SERVER_DATA_DIR=/path/to/models
# docker: mount this repo's models
#   -v $PWD/input/Aralia:/data/Aralia
#   -e FUZZYBITS_SERVER_DATA_DIR=/data
```

| Path under `$FUZZYBITS_SERVER_DATA_DIR` | Used for |
| --- | --- |
| `*.xml`, `*.pcfb`, `*.safetensors` under the root, `Aralia/`, `input/`, `input/Aralia/` | Model catalog (`GET /api/v1/model/xml-inputs`) |
| `SmallTree.xml`, `input/SmallTree.xml` or `input/SmallTree/SmallTree.xml` | Default `MCSCRAM_INPUT_FILES` when that env is unset |

The catalog is recursive and lists three formats, each entry tagged with
`format`:

- OpenPSA MEF `*.xml` (`openpsa-xml`), compiled to `.pcfb` with the request's
  compile options. Model id: relative path without `.xml`, e.g. `chinese`.
- Compiled `*.pcfb` (`pcfb`), run as is; compile options don't apply. Model id
  keeps the suffix, e.g. `chinese.pcfb`.
- nombrilo circuits, `*.safetensors` files whose header says
  `format=nombrilo.circuit` (`nombrilo`), translated once into the pcfb cache.
  Variant files such as `baobab1.f3.safetensors` take their probabilities from
  the sibling `baobab1.safetensors`. Model id keeps the suffix.

The fault-tree and source-DAG views need MEF source, so they are empty for
`.pcfb` and nombrilo models; the compiled-DAG, kernel and sampling views work
for all three.

The catalog searches these roots in order: `MCSCRAM_ARALIA_INPUT_DIR`; the data
directory and its `Aralia/`, `input/` and `input/Aralia/`; `/app/input` and
`/app/input/Aralia`; and, when the server runs from a fuzzybits checkout, that
checkout's `input/Aralia`. Missing roots are skipped, and a model id found under
two roots is listed from the first. Listing needs no engine; with no root
present the catalog is empty and the server stays up.

## Env

| Variable | Role |
| --- | --- |
| `FUZZYBITS_SERVER_DATA_DIR` | Model directory (catalog root); `--data-dir` sets it |
| `FUZZYBITS_SERVER_ENGINE` | `pcfb` (default) or `legacy`, the in-memory `run_compile` path; `--engine` sets it |
| `FUZZYBITS_SERVER_CACHE_DIR` | Directory for compiled / uploaded `.pcfb` files; `--cache-dir` sets it |
| `FUZZYBITS_SERVER_UI`, `FUZZYBITS_SERVER_UI_DIR` | Web UI on or off, and its files ([UI](#ui)) |
| `FUZZYBITS_BACKEND`, `FUZZYBITS_DEVICE`, `FUZZYBITS_VARIANT` | Backend, device and variant, read by `fuzzybits.init()` in the server's processes ([python.md](../../docs/python.md#api)); `--backend` other than `auto` sets `FUZZYBITS_BACKEND` |
| `FUZZYBITS_BENCH_DATA_URL`, `FUZZYBITS_BENCH_CACHE_DIR` | Data of the Benchmarks tab ([benchmarks.md](../../docs/benchmarks.md#published-history-and-the-benchmarks-tab)) |
| `MCSCRAM_ARALIA_INPUT_DIR` | Model search root, searched first ([Models](#models)) |
| `MCSCRAM_INPUT_FILES` | Explicit model path(s), comma/colon separated |
| `MCSCRAM_WATCH` | Boolean watch-mode **or** comma-separated MEF names / PDAG indices to tally |
| `MCSCRAM_WATCH_NODES` | Extra comma-separated watch names (same identification as `MCSCRAM_WATCH`) |
| `MCSCRAM_CCF` | Common-cause group expansion. On by default (as in `fzb compile`); set `false` to compile without it |
| `MCSCRAM_AUTOSTART` | Start sampling on boot (default false) |
| `MCSCRAM_CONVERGENCE_ENGINE` | `python` (default): the server runs the convergence loop over the engine's per-pass counts; `native`: the engine's own loop (`run_probability`) |
| `FUZZYBITS_PASSES_PER_STEP` | Device passes run before the host reads tallies and checks convergence (default 1). Higher values keep the GPU busier on fast passes; convergence is checked less often. Applies to both the Python and the native (`MCSCRAM_CONVERGENCE_ENGINE=native`) loops. |
| `MCSCRAM_OPTIONS_JSON` | JSON object of run options, merged last over the other `MCSCRAM_*` options |
| `MCSCRAM_NATIVE_TIMEOUT_SEC` | Seconds a compile request may take in the native compile worker (default 600) |
| `MCSCRAM_LOG_EVENTS` | Print calculation events to stdout as JSON lines (default false) |
| `HOST` / `PORT` | Image entrypoint only; the CLI uses `--host` / `--port` |
| `LOG_LEVEL` | uvicorn log level (default `info`) |

The other run options come from the `MCSCRAM_*` variables that
`options_from_env` in `src/fuzzybits_server/config.py` reads: numbers
(`MCSCRAM_NUM_TRIALS`, `MCSCRAM_DELTA`, `MCSCRAM_CONFIDENCE`, `MCSCRAM_SEED`,
…), booleans (`1`, `true`, `yes` or `on`; `MCSCRAM_EARLY_STOP`,
`MCSCRAM_NO_KN`, …) and `MCSCRAM_POLICY`. The fields of a start request
override them.

## `.pcfb` upload

`POST /api/v1/model/pcfb` accepts a raw `.pcfb` body (`Content-Type:
application/octet-stream`). The server validates with `fuzzybits.inspect`
(`pcfb::validate` diagnostics). Invalid circuits return HTTP 400:

```json
{"detail": {"error": "...", "diagnostics": [...], "inspect": {...}}}
```

Success:

```json
{"id": "<sha256>", "pcfb_id": "<sha256>", "path": "...", "inspect": {...}}
```

Start a run on the uploaded circuit:

```bash
curl -sS -X POST "$HOST/api/v1/model/pcfb" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @model.pcfb
curl -sS -X POST "$HOST/api/v1/start" \
  -H "Content-Type: application/json" \
  -d '{"pcfb_id":"<sha256>","watch":["g1"]}'
```

`GET /api/v1/model/{dag,kernel-dag,sample-shape,execution-plan,dag-bundle}`
accept `?pcfb_id=<sha256>` to serve those views from the stored circuit
instead of compiling MEF.

## Image

`ghcr.io/fuzzybit-org/fuzzybits-server` is `FROM` the slim runtime image
(`ghcr.io/fuzzybit-org/fuzzybits-runtime:nightly-generic` by default;
`scram-cli`, `fzb`, AdaptiveCpp, pip-installed `fuzzybits`). uv installs
this package into a venv with `--system-site-packages` so the engine is not
rebuilt. It is published in the runtime's variants and tags:
[images.md](../../docs/images.md#tags).

The image runs as non-root `coder`. Default env:

| Variable | Image default |
| --- | --- |
| `FUZZYBITS_SERVER_DATA_DIR` | `/data` |
| `FUZZYBITS_SERVER_CACHE_DIR` | `/home/coder/.cache/fuzzybits/server` |
| `ACPP_APPDB_DIR` | `/home/coder/.cache/fuzzybits/acpp` |
| `ACPP_VISIBILITY_MASK` | `omp` (CLI tools only; see below) |
| `HOST` / `PORT` | `0.0.0.0` / `8000` |

The server's backend is `FUZZYBITS_BACKEND` / `--backend`
(`auto|cuda|hip|omp|metal`). Under `auto` (the default) `fuzzybits.init()`
picks CUDA if an NVIDIA device is visible, else HIP if `/dev/kfd` and an AMD
render node are passed in, else OpenMP, and **replaces** `ACPP_VISIBILITY_MASK`
with that choice — the image's `omp` mask does not pin the server to CPU. Set
`FUZZYBITS_BACKEND=omp` to keep a GPU-attached container on the CPU.

Volumes: `/data` (models) and `/home/coder/.cache/fuzzybits` (JIT + `.pcfb` cache).
`HEALTHCHECK` hits `/api/v1/healthz`.

### `docker run`

```bash
IMG=ghcr.io/fuzzybit-org/fuzzybits-server:nightly-generic

# CPU (OpenMP)
docker run --rm -p 127.0.0.1:8000:8000 \
  -e FUZZYBITS_BACKEND=omp \
  -v "$PWD/input/Aralia:/data/Aralia:ro" \
  -v fuzzybits-cache:/home/coder/.cache/fuzzybits \
  "$IMG"

# GPU (NVIDIA): device=N is the GPU's nvidia-smi index. Use the cuda12.8-smNN
# tag for your GPU (sm70, sm86, sm120); generic covers any NVIDIA GPU.
docker run --rm --gpus device=N -p 127.0.0.1:8000:8000 \
  -e FUZZYBITS_BACKEND=cuda \
  -v "$PWD/input/Aralia:/data/Aralia:ro" \
  -v fuzzybits-cache:/home/coder/.cache/fuzzybits \
  ghcr.io/fuzzybit-org/fuzzybits-server:nightly-cuda12.8-smNN

# AMD GPU (generic only; ROCm 7 user space ships in the image, the host needs
# only the amdgpu driver). amd-docker-args.sh prints --device /dev/kfd, the
# GPU's render node and --group-add <render gid>. The HIP plugin must be in the
# mask AdaptiveCpp reads before main(), hence cuda;hip.
docker run --rm $(scripts/ci/amd-docker-args.sh) -p 127.0.0.1:8000:8000 \
  -e FUZZYBITS_BACKEND=hip -e ACPP_VISIBILITY_MASK='cuda;hip' \
  -v "$PWD/input/Aralia:/data/Aralia:ro" \
  -v fuzzybits-cache:/home/coder/.cache/fuzzybits \
  "$IMG"
```

Which index is which GPU on the CI hosts: [GPU hosts](../../docs/ci-toolchain.md#gpu-hosts). CI smokes the server on
CPU only.

```bash
curl -sS http://127.0.0.1:8000/api/v1/healthz
curl -sS http://127.0.0.1:8000/api/v1/model/xml-inputs
curl -sS -X POST http://127.0.0.1:8000/api/v1/start \
  -H "Content-Type: application/json" \
  -d '{"model_id":"chinese","num_trials":1e7,"early_stop":false}'
```

E2E helper (compile chinese + das9201, check \|z\|≤4 vs BDD refs, POST a
`fzb compile` `.pcfb`):

```bash
tools/server/scripts/e2e-smoke.sh "$IMG"

# on an AMD host
SMOKE_DOCKER_ARGS="$(scripts/ci/amd-docker-args.sh | tr '\n' ' ')" \
  ACPP_VISIBILITY_MASK='cuda;hip' FUZZYBITS_BACKEND=hip \
  tools/server/scripts/e2e-smoke.sh "$IMG"
```

### Compose

[`docker-compose.yml`](../../docker-compose.yml) runs this image with the
checkout's `input/` mounted at `/data`, and
[`docker-compose.gpu.yml`](../../docker-compose.gpu.yml) adds an NVIDIA GPU;
each file's header gives its commands.
