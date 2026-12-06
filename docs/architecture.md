# Monte Carlo engine

`fzb run` reads a `.pcfb`, rebuilds it as a PDAG ([`src/runtime/pdag_from_pcfb.cc`](../src/runtime/pdag_from_pcfb.cc)),
orders it in topological layers ([`src/mc/executor/compat.h`](../src/mc/executor/compat.h)) and runs the sampling,
gate and tally kernels on one in-order SYCL queue ([`src/mc/executor/layer_manager.h`](../src/mc/executor/layer_manager.h)).
Python's `Session` takes the same path. The engine is SYCL through AdaptiveCpp, with USM only (no SYCL buffers),
Philox4x32-10 random numbers and 64 trials per 64-bit bitpack. Each header linked below owns its mechanism; its
comment is the reference.

## Mechanisms

- **Arena.** Every node's bitpacks for one pass live in one device allocation: slot s holds bitpacks
  [s·B, (s + 1)·B), with B the bitpacks per node per pass ([`src/mc/event/node.h`](../src/mc/event/node.h)). The
  kernels' records are in shared USM and hold no pointers: a gate names its inputs by arena slot, through its block's
  input table ([`src/mc/event/gate.h`](../src/mc/event/gate.h)).
- **Tallies.** A tally names the arena slot of the node it counts. Its kernel adds each pass's true trials to a 64-bit
  count, and the host derives the number of trials and the estimate
  ([`src/mc/event/tally.h`](../src/mc/event/tally.h), [`src/mc/kernel/tally.h`](../src/mc/kernel/tally.h)).
- **Random streams.** Bitpack b of a node, its index among all of the node's bitpacks in the run, comes from
  Philox4x32-10 with the seed as the key and a counter made of the node's PDAG index, the device's index in the run,
  b and the generation. Its bits therefore do not depend on the node's block or arena slot, the pass size, the sampler
  form or the backend ([`src/mc/prng/stream.h`](../src/mc/prng/stream.h)). Every entry point keys Philox with the
  default seed, 372 ([README.md](../README.md#limits)).
- **Bernoulli sampling.** Trial j of a bitpack is true iff the 64-bit uniform read from bit j of the bitpack's random
  words is below T = floor(p · 2^64). The comparison runs on all 64 trials at once, most significant bit first
  ([`src/mc/prng/bernoulli/sample.h`](../src/mc/prng/bernoulli/sample.h)). The host picks a sampler form per device
  type, and every form writes the same bitpacks ([`src/mc/kernel/sampler/sampler.h`](../src/mc/kernel/sampler/sampler.h)).
- **Constants.** A basic event of p = 1, or of p below 2^-64 (threshold 0), has the same bitpacks in every pass: they
  are written once, when its arena slot is allocated, and no kernel is built for it
  ([`src/mc/kernel/sampler/sampler.h`](../src/mc/kernel/sampler/sampler.h),
  [`src/mc/executor/builder/basic_event.h`](../src/mc/executor/builder/basic_event.h)). A constant gate (`ones`,
  `zeros`) is written the same way. For FTP input, `fzb compile` at level C1, the default, first folds events of
  literal p = 0 or p = 1 into constants, under the conditions in [ir-pc-passes.md](ir-pc-passes.md#levels)
  (`fold_zero_probability`, `fold_unit_probability`); MEF and nombrilo input reach the engine with such events
  unfolded.
- **Gate kernels.** A layer's gates take one kernel per op code, and its counting gates one per op code, form and slot
  count ([`src/mc/executor/builder/gate.h`](../src/mc/executor/builder/gate.h)). A work-item evaluates one bitpack of
  one gate on GPUs and a vector of consecutive bitpacks on CPUs ([`src/mc/kernel/gate_lanes.h`](../src/mc/kernel/gate_lanes.h)).
  The Boolean gates fold their inputs ([`src/mc/kernel/gate.h`](../src/mc/kernel/gate.h)); the counting gates count
  them bit-sliced ([`src/mc/kernel/cardinality.h`](../src/mc/kernel/cardinality.h)).
- **Op codes.** The kernels compute nodes by `kernel::op_code`, which keeps `ir::pc::op_code`'s values and adds
  execution-only codes ([`src/mc/kernel/op_code.h`](../src/mc/kernel/op_code.h)). The PDAG yields AND, OR, XOR, NAND,
  NOR, NOT, NULL and at-least gates only, and constant gates as `ones` or `zeros`
  ([`src/mc/executor/builder/compat.h`](../src/mc/executor/builder/compat.h)). The `.pcfb` reconstruction rewrites
  XNOR, at-most and exactly gates into these; the kernels of those op codes, and of `cardinality`, run only in tests.
- **Sample shaper.** It sets B from the device's allocation limit, the node count, the trial count and the requested
  trials per pass, and the number of passes from B ([`src/mc/executor/sample_shaper.h`](../src/mc/executor/sample_shaper.h)).

`mc.bitpack_identity` pins the sampling kernels' bitpacks with a checksum and checks that they do not depend on the
block, the slot or the pass size. `mc.layer_manager_stream` checks the stream through the layer manager, pass by pass,
and the constant events. `mc.gate_kernel` and `mc.cardinality_gate` check every form of the gate kernels against a host
evaluation, and `mc.tally_kernel` checks the tally kernel's counts.

## Execution plan

The layer manager reports a pass as an execution plan (schema `fuzzybits.execution_plan.v1`,
[`src/mc/executor/descriptor/`](../src/mc/executor/descriptor/)): the device, the sample shaper's choices, one
partition per kernel in submission order with its launch and the partitions it reads, and the partition that computes
each node. Python returns it from `Pdag.to_execution_plan()`, `LayerManager.execution_plan` and
`Session.execution_plan()`, and the server from `GET /api/v1/model/execution-plan`; its shape is not API
([python.md](python.md#where-code-lives)).

## See also

- [README.md](../README.md#install): installing the Python package and the server.
- [python.md](python.md): the Python package.
- [scripts/dev/README.md](../scripts/dev/README.md): building and testing in the CI toolchain image.
- [build-variants.md](build-variants.md): presets, toolchains and device selection
  ([`ACPP_VISIBILITY_MASK`](build-variants.md#acpp_visibility_mask--device-selection)); the pins are in
  [`toolchain.env`](../toolchain.env).
- [images.md](images.md): the runtime images.
- Licence: [NOTICE](../NOTICE) and [LICENSE](../LICENSE).
