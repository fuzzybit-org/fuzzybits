---
paths:
  - "python/**"
  - "targets/python/**"
  - "tools/server/**"
  - "tests/python/**"
  - "pyproject.toml"
---
# Python package and server

- The import name is `fuzzybits`. The wheel also installs `fzb`, which must match the native CLI
  (`docs/python.md`). `fuzzybits-server` is pinned to the same version (`docs/releasing.md`).
- Engine logic lives in C++; Python stays a thin layer (`docs/python.md`, "Where code lives").
- `tests/python` runs against an installed wheel, not the source tree: the commands are in
  `docs/python.md` ("Tests"), as `scripts/ci/python-pytest.sh` runs them. Run them with
  `scripts/dev/ws.sh run <ws> --tail 40 -- '<command>'`, or let CI do it. Mark GPU tests `gpu`.
- Server docs: `tools/server/README.md`. Its web UI is built with npm in `tools/server/webui`.
