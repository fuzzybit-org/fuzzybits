<!--
SPDX-FileCopyrightText: 2026 fuzzybit-org
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# tools/server/webui

CSR Vite/React UI served by `fuzzybits-server` at `/`.

```bash
npm ci
npm run typecheck
npm run build     # dist/ — FastAPI serves this
npm run dev       # Vite on :5173, proxies /api/v1 to FUZZYBITS_SERVER_URL (default :8000)
```

What it does: the Playground (`/playground`) lists the server's models
(OpenPSA/MEF XML, compiled `.pcfb` and nombrilo circuits), draws the first
`define-fault-tree` of an XML model and its source DAG, compiles the model and
draws the compiled PDAG, the kernel DAG and the execution plan, samples it and
plots p̂ and the interval. The Benchmarks tab (`/benchmarks`) plots the
published benchmark history ([benchmarks.md](../../../docs/benchmarks.md#published-history-and-the-benchmarks-tab)).
Event-tree sequences and end states are not compiled or sampled ([#92](https://github.com/fuzzybit-org/fuzzybits/issues/92)).
