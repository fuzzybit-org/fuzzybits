<!--
SPDX-FileCopyrightText: 2026 fuzzybit-org
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# tools/server

AGPL-3.0-or-later. Imported from `fuzzybit-org/fuzzybits-bench` (`src/server`)
with history. Compiles OpenPSA/MEF **fault trees** to `.pcfb` (once per
source SHA-256s and compile options) and samples the **top event** through
`fuzzybits.Session`. Wald / GBAS stopping. Event-tree sequences and
end states are not compiled or sampled ([#92](https://github.com/fuzzybit-org/fuzzybits/issues/92)).
Set `FUZZYBITS_SERVER_ENGINE=legacy` for the in-memory `run_compile` path.
The `MCSCRAM_CONVERGENCE_ENGINE=native` `run_probability` fallback is unchanged.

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
that does not meet the rule yet is listed in [#301](https://github.com/fuzzybit-org/fuzzybits/issues/301).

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

`fzb serve` (the `fzb` of the `fuzzybits` wheel) starts the same server with
the same flags: it passes its arguments unchanged to
`fuzzybits_server.app.main(argv, prog="fzb serve")`, so the parser in
`fuzzybits_server.config` is the only one. Without this package it exits 1 and
names the install command, and it warns when the installed `fuzzybits-server`
version differs from `fuzzybits`. The native `fzb` has no `serve`.

Compile / sampling endpoints need the native module. The published
`fuzzybits-server` wheel depends on `fuzzybits==0.18.7`. Until that engine
wheel is on PyPI ([#36](https://github.com/fuzzybit-org/fuzzybits/issues/36)),
`uv.lock` resolves it from this checkout's static metadata and CI/Docker skip
installing it (`uv sync --no-install-package fuzzybits`) so the runtime image
or a locally built wheel can supply the engine:

```bash
uv pip install ../../dist/fuzzybits-*.whl
python -c "import fuzzybits; print(fuzzybits.__file__, fuzzybits.list_devices())"
```

Without the wheel the process still starts: `/api/v1/healthz` works, model
listing is empty, and native compile returns an install error instead of
aborting the interpreter.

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

The imported pytest suite is pure Python (BernoulliSampler, numpy, scipy)
plus config/cache helpers. It does not import `fuzzybits` unless a
test is marked `@pytest.mark.native`.

```bash
cd tools/server
uv sync --frozen --extra dev --no-install-package fuzzybits
uv run --no-sync pytest -m "not native"
```

Mark future engine tests `@pytest.mark.native`. `tests/conftest.py` skips
them when the wheel is absent.


## UI

CSR build in `webui/`, served by FastAPI at `/` (SPA fallback, hashed
`/assets/*` with long cache). Same-origin `/api/v1` and `/api/v1/ws`. No Node
at runtime. The UI catalogs XML, draws the first `define-fault-tree`, compiled
PDAG, and kernel DAG, and streams the top-event estimate.

```bash
cd tools/server/webui
npm ci
npm run typecheck
npm run build            # CSR assets → dist/
npm run dev              # Vite + proxy to FUZZYBITS_SERVER_URL (default :8000)
```

| Variable | Role | Default |
| --- | --- | --- |
| `FUZZYBITS_SERVER_UI` | `1` serve UI, `0`/`--no-ui` disable | `1` |
| `FUZZYBITS_SERVER_UI_DIR` | Directory with `index.html` + `assets/` | packaged `fuzzybits_server/webui`, else `tools/server/webui/dist` |

With the UI disabled, `GET /` returns `{"service":"fuzzybits-server","api":"/api/v1","ui":false}`.
When `FUZZYBITS_SERVER_UI_DIR` is unset the server uses the copy bundled in
the wheel (`importlib.resources`), then `tools/server/webui/dist` for a
source checkout or the Docker image.

## Data (Aralia XML + optional bench CSVs)

Public OpenPSA/Aralia models live in this repo at `input/Aralia/*.xml`.
Historical `compiler.csv` / `convergence.csv` stay in fuzzybits-bench
(CC BY-SA 4.0) and are optional. Point the server at a data root:

```bash
export FUZZYBITS_SERVER_DATA_DIR=/path/to/data
# docker: mount this repo's models (CSVs optional)
#   -v $PWD/input/Aralia:/data/Aralia
#   -e FUZZYBITS_SERVER_DATA_DIR=/data
```

| Path under `$FUZZYBITS_SERVER_DATA_DIR` | Used for |
| --- | --- |
| `compiler.csv`, `convergence.csv` | Optional run tables (`optional_table_path`) |
| `*.xml`, `*.pcfb`, `*.safetensors` under the root, `Aralia/`, `input/`, `input/Aralia/` | Model catalog (`GET /api/v1/model/xml-inputs`) |
| `SmallTree.xml` or `input/SmallTree/SmallTree.xml` | Default `MCSCRAM_INPUT_FILES` when that env is unset |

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

`MCSCRAM_ARALIA_INPUT_DIR` still overrides the search. If neither env is set
and `/app/input` is missing, the catalog is empty and the server stays up.

## Env

| Variable | Role |
| --- | --- |
| `FUZZYBITS_SERVER_DATA_DIR` | Bench data mount (CSVs + XML) |
| `FUZZYBITS_SERVER_ENGINE` | `pcfb` (default) or `legacy` in-memory PDAG |
| `FUZZYBITS_SERVER_CACHE_DIR` | Directory for compiled / uploaded `.pcfb` files |
| `MCSCRAM_ARALIA_INPUT_DIR` | Extra XML search root |
| `MCSCRAM_INPUT_FILES` | Explicit model path(s), comma/colon separated |
| `MCSCRAM_WATCH` | Boolean watch-mode **or** comma-separated MEF names / PDAG indices to tally |
| `MCSCRAM_WATCH_NODES` | Extra comma-separated watch names (same identification as `MCSCRAM_WATCH`) |
| `MCSCRAM_CCF` | Common-cause group expansion. On by default (as in `fzb compile`); set `false` to compile without it |
| `MCSCRAM_AUTOSTART` | Start sampling on boot (default false) |
| `FUZZYBITS_PASSES_PER_STEP` | Device passes run before the host reads tallies and checks convergence (default 1). Higher values keep the GPU busier on fast passes; convergence is checked less often. Applies to both the Python and the native (`MCSCRAM_CONVERGENCE_ENGINE=native`) loops. |
| `HOST` / `PORT` / `LOG_LEVEL` | uvicorn |

Sampling knobs (`MCSCRAM_NUM_TRIALS`, `MCSCRAM_POLICY`, …) are unchanged.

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
rebuilt. Variants match the runtime: `generic` (default) and `cuda12.8-sm70`.

Tags (same scheme as `fuzzybits-runtime`): `ci-<sha12>-<variant>` on `ci/**`,
`nightly-<variant>` + `sha-<sha12>-<variant>` on `develop`, `vX.Y.Z-<variant>`
on release tags.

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
docker run --rm -p 8000:8000 \
  -e FUZZYBITS_BACKEND=omp \
  -v "$PWD/input/Aralia:/data/Aralia:ro" \
  -v fuzzybits-cache:/home/coder/.cache/fuzzybits \
  "$IMG"

# GPU (NVIDIA device N; on xerxes, device=1 is a V100S). Use the cuda12.8-sm70
# tag on Volta (sm_70); generic SSCP covers other NVIDIA GPUs.
docker run --rm --gpus device=1 -p 8000:8000 \
  -e FUZZYBITS_BACKEND=cuda \
  -v "$PWD/input/Aralia:/data/Aralia:ro" \
  -v fuzzybits-cache:/home/coder/.cache/fuzzybits \
  ghcr.io/fuzzybit-org/fuzzybits-server:nightly-cuda12.8-sm70

# AMD GPU (generic only; ROCm 7 user space ships in the image, the host needs
# only the amdgpu driver). amd-docker-args.sh prints --device /dev/kfd, the
# GPU's render node and --group-add <render gid>. The HIP plugin must be in the
# mask AdaptiveCpp reads before main(), hence cuda;hip.
docker run --rm $(scripts/ci/amd-docker-args.sh) -p 8000:8000 \
  -e FUZZYBITS_BACKEND=hip -e ACPP_VISIBILITY_MASK='cuda;hip' \
  -v "$PWD/input/Aralia:/data/Aralia:ro" \
  -v fuzzybits-cache:/home/coder/.cache/fuzzybits \
  "$IMG"
```

xerxes mapping (`.github/hardware.json`): `--gpus device=0` is the RTX 3070, `device=1` and `device=2` are Tesla
V100S.
bubs (mbp-1): Radeon Pro 5500M 8 GB, `gfx1012`. CI smokes the server on CPU only.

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

```yaml
services:
  server:
    image: ghcr.io/fuzzybit-org/fuzzybits-server:nightly-generic
    ports: ["8000:8000"]
    environment:
      FUZZYBITS_BACKEND: omp             # cuda / hip on GPU hosts (hip: ACPP_VISIBILITY_MASK: "cuda;hip")
      HOST: "0.0.0.0"
      PORT: "8000"
    volumes:
      - ../../input/Aralia:/data/Aralia:ro
      - fuzzybits-cache:/home/coder/.cache/fuzzybits
    # gpus: ["device=0"]                 # NVIDIA
    # devices: [/dev/kfd, /dev/dri/renderD128]   # AMD; group_add: [<render gid>]
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/healthz')"]
      interval: 15s
      timeout: 5s
      retries: 3

volumes:
  fuzzybits-cache:
```
