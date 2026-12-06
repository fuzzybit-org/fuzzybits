# Remote build workspaces (`scripts/dev/ws.sh`)

`ws.sh` builds and tests a checkout inside the pinned toolchain image on a Docker host. Each
*workspace* is one long-lived container; the checkout's files are copied into its `/src`, and
commands run there with the same toolchain as CI. It is meant for people and for coding agents
working on separate branches in parallel, with the same commands and the same output conventions.

The Docker daemon is usually remote, so nothing is bind-mounted: `ws.sh` copies the tracked and
untracked (not ignored) files of the checkout with `tar` before each command.

## Requirements

- A Docker client and a Docker context for the build host, for example
  `docker context create build-host --docker host=ssh://USER@HOST`. The host needs CPU cores, disk
  for the build trees, and access to `ghcr.io/fuzzybit-org/fuzzybits-toolchain`.
- The checkout: any clone or `git worktree` of this repository.

The build host is chosen at run time and never written into the repository:

1. `--context NAME` (first argument), else
2. `FZB_WS_CONTEXT=NAME`, else
3. `DOCKER_HOST` / `DOCKER_CONTEXT`, else
4. the current Docker context.

## Quick start

```bash
export FZB_WS_CONTEXT=build-host            # or pass --context build-host
scripts/dev/ws.sh doctor                     # client/server versions, image, ccache volume
scripts/dev/ws.sh configure my-branch --tail 3
scripts/dev/ws.sh build my-branch fuzzybits_ir_pra_tests --tail 3
scripts/dev/ws.sh test my-branch 'fuzzybits_ir_pra' --tail 20
scripts/dev/ws.sh run my-branch --tail 40 -- 'ctest --test-dir build/generic -R pcfb --output-on-failure'
scripts/dev/ws.sh down my-branch
```

Run the script from the checkout you want to build (it defaults to the checkout it lives in), or
pass `--worktree DIR`.

## Commands

| Command | Does |
|---|---|
| `up NAME` | create and start the container `fzb-ws-NAME` |
| `sync NAME` | copy the checkout into `/src` |
| `run NAME -- CMD` | sync, then `bash -c CMD` in `/src` |
| `configure NAME [PRESET]` | sync, then `scripts/ci/inner-build.sh PRESET configure` |
| `build NAME [TARGET...]` | sync, then `cmake --build --preset PRESET [--target T ...]` |
| `test NAME [REGEX] [-- ARGS]` | sync, then `ctest --test-dir build/PRESET [-R REGEX] --output-on-failure ARGS` |
| `shell NAME` | interactive shell in `/src` |
| `status [NAME]` | list workspaces (name, state, checkout, owner, GPUs, image) |
| `down NAME` | remove the container (the shared ccache volume stays) |
| `prune` | remove every workspace container owned by `$USER` |
| `doctor` | check the context, the image and the ccache volume |

Options for `sync`, `run`, `configure`, `build`, `test`:

| Option | Use |
|---|---|
| `--worktree DIR` | the checkout to copy |
| `--no-sync` | run without copying (the files in `/src` are as last synced) |
| `--clean` | delete `/src` except `build/` and `.cache/` first: after deleting or renaming files, or a rebase |
| `--fresh` | delete all of `/src`, including `build/`, first: after toolchain or CMake cache changes |
| `--private[=DIR]` | copy private fixtures (see below) |
| `--env KEY=VALUE` | extra environment for the command (repeatable) |
| `--tail N` | print only the last N lines; the full output is in the log |

`up`, `shell` and the commands above also take `--gpus SPEC` (see GPUs below).

## GPUs

A workspace has no GPU unless it is created with `--gpus SPEC`, which `ws.sh` passes to `docker create --gpus` on an
NVIDIA host: `all`, `device=1`, or `'"device=1,2"'` for several. The device numbers are the host's `nvidia-smi`
indices.

```shell
scripts/dev/ws.sh up feat-x-gpu --gpus device=1        # or on the first configure/build/test
scripts/dev/ws.sh configure feat-x-gpu --tail 3
scripts/dev/ws.sh test feat-x-gpu 'mc\.' --tail 40     # runs on CUDA
```

- **Its commands run on CUDA.** A GPU workspace sets `ACPP_VISIBILITY_MASK=cuda` and `FUZZYBITS_BACKEND=cuda`, as CI's
  GPU jobs do (`scripts/ci/inner-build.sh ctest-mc`). `--env ACPP_VISIBILITY_MASK=omp` runs one command on the CPU.
- **Fixed at creation.** GPUs belong to the container. Run `down`, then create the workspace again with other
  `--gpus`. Commands without `--gpus` use the workspace as it is.
- **No GPU by default.** The toolchain image sets `NVIDIA_VISIBLE_DEVICES=all`. Where `nvidia` is Docker's default
  runtime, that would give every container every GPU, so a workspace without `--gpus` sets it to `void`.
- **Locks are yours to take.** `ws.sh` does not take the GPU host's lock files, which CI and the benchmark harness hold
  while they use a GPU.

## Conventions

- **One workspace per branch or task**, named after it (`[a-z0-9][a-z0-9_.-]*`). Workspaces are
  independent; they share only the ccache volume.
- **Copying never deletes.** A file deleted locally stays in `/src` until `--clean`.
- **Commands are serialised per workspace** (a lock inside the container), so a background build and
  a second command cannot interleave. Use separate workspaces for parallel work.
- **Logs:** every command's full output goes to
  `${FZB_WS_LOG_DIR:-${XDG_STATE_HOME:-~/.local/state}/fzb-ws}/NAME/`, and the last line on stderr
  names the file and the exit status. With `--tail N` only the last N lines are printed, which keeps
  agent transcripts short; read or grep the log for details instead of re-running.
- **Exit status** is the command's, so `ws.sh test ... && next-step` works.
- **Clean up** with `down` when the branch is merged; `prune` removes all of yours.

## Private fixtures

`--private=DIR` (or `--private` with `FUZZYBITS_PRIVATE_FIXTURES_DIR` set) copies DIR into the
container's `/private` (mode 700) and sets `FUZZYBITS_PRIVATE_FIXTURES_DIR=/private` for that command,
so private tests and cards run (#38). The copy is replaced on every such command and removed with the
container. Never print, commit or paste private identifiers or values; report aggregates only.

- **What the sync copies.** The `/src` sync leaves out every submodule with `update = none` in `.gitmodules`.
  These are the private repositories, so a populated `extern/private-fixtures` reaches a workspace
  only through `--private=extern/private-fixtures`.
- **What `--private` copies.** It never copies a `.git` directory or file.

## Python

The toolchain image has Python 3.12 with `venv` and pip, `patchelf`, and uv and uvx (`UV_VERSION` in
`toolchain.env`), so a workspace runs CI's Python steps with CI's scripts and commands:

```bash
# tests that need no wheel (the harness, registry and docs checks)
scripts/dev/ws.sh run <ws> --tail 40 -- 'uv run --no-project --with pytest --with pyyaml python -m pytest -q tests/python/test_hw_targets.py'
# all of tests/python with the python-generic job's scripts: the wheels, then the tests against the cp312 wheel
scripts/dev/ws.sh run <ws> --tail 20 -- 'scripts/ci/inner-build.sh generic wheel'
scripts/dev/ws.sh run <ws> --tail 40 -- 'bash scripts/ci/python-pytest.sh'
# the server's tests without the engine, with server.yml's commands
scripts/dev/ws.sh run <ws> --tail 40 -- 'cd tools/server && uv sync --frozen --extra dev --no-install-package fuzzybits && uv run --no-sync pytest -m "not native" -q'
```

The containers differ from CI's:

- CI runs `python-pytest.sh` in a clean `ubuntu:24.04` container, which proves the wheel bundles its libraries.
  A workspace runs it in the toolchain image, where AdaptiveCpp's libraries (`/usr/local/lib`) and ROCm's
  (`/etc/ld.so.conf.d/rocm.conf`) are on the loader path: a wheel that fails to bundle one of them passes here and
  fails in CI. The script's `apt-get` also changes the workspace.
- `server.yml` runs the server's tests on a uv-managed Python 3.12 (`uv python install 3.12`); the command above uses
  the image's system Python 3.12 unless you install that first.

`/src` is a copy without git metadata, so `scripts/ci/clang-format.sh` refuses to run there: check formatting
on the host ([CONTRIBUTING.md](../../CONTRIBUTING.md#changes-docs-and-licensing)).

## Images

The image is the immutable toolchain tag CI publishes for the checkout's toolchain
([tags](../../docs/ci-toolchain.md#tags)). Until CI has published it, as after a toolchain change, `ws.sh`
pulls the moving tag `${ACPP_REF}-generic` and uses it, with a note (library dependencies such as pcfb are
not part of the image: pcfb is the `extern/pcfb` submodule, which `sync` copies with the checkout when it
is initialised).
`TOOLCHAIN_IMAGE=...` overrides both. An existing workspace keeps the image it was created with; run
`down` and start again to pick up a new one.

## Settings

| Variable | Default |
|---|---|
| `FZB_WS_CONTEXT` | current Docker context |
| `FZB_WS_PRESET` | `generic` |
| `FZB_WS_CPUS` | `12` (container CPUs and build parallelism; ctest uses half) |
| `FZB_WS_CCACHE_VOLUME` | `fzb-agent-ccache` |
| `FZB_WS_LOG_DIR` | `${XDG_STATE_HOME:-~/.local/state}/fzb-ws` |
| `TOOLCHAIN_IMAGE` | pinned tag, else the moving tag |

## Troubleshooting

- *`cannot pull ...`*: log in to GHCR on the build host, or set `TOOLCHAIN_IMAGE`.
- *A test sees an old file*: `--clean` (deleted or renamed files linger).
- *CMake complains about a changed source or toolchain*: `--fresh`.
- *A command waits*: another command holds the workspace lock; see `status` and the logs.
- *macOS `._*` files in the container*: `ws.sh` sets `COPYFILE_DISABLE=1` and strips macOS metadata;
  remove stray ones with `--clean`.

Coding agents get these conventions from [`CLAUDE.md`](../../CLAUDE.md) and
[`CONTRIBUTING.md`](../../CONTRIBUTING.md); nothing needs to be pasted into a task.
