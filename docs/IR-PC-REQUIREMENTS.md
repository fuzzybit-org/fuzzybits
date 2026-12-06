# `fuzzybits::ir::pc` Requirements

Status: design contract for the probabilistic circuit IR
Scope: `src/ir/pc`, plus the public role contracts and backend boundaries that reference it
Audience: contributors designing IR ingestion, compiler/solver lowering, PC transforms, and PC serialization

This document defines the lock-in-safe requirements for `fuzzybits::ir::pc`. The PC IR is the canonical semantic
representation of probabilistic Boolean circuits in the target architecture, but it is not a promise that one physical
layout, one serializer, or one solver schedule is the IR.

The design intentionally separates:

1. Semantic commitments: what the circuit means.
2. Physical views: how consumers traverse it efficiently.
3. Transform reports: how derived circuits preserve identity and projection.
4. Serializer mappings: how files import/export the semantic circuit.
5. Backend lowerings: how solvers and compilers schedule execution.

## 1) Boundary Decision

`pc::circuit` is a public IR storage and view type owned by `src/ir/pc`, but it is not the public orchestration protocol.

The cross-layer protocol is:

- `ir::handle` for ownership and type erasure across pipeline, compiler, and solver boundaries;
- `ir::descriptor` for provider, endpoint, storage type, form, name, and coarse capabilities;
- `pc::shape_summary` for structured PC shape metadata used by compatibility planning;
- `api::diagnostic_list` and `api::result<T>` for unsupported or lossy conversions;
- backend-private lowering code for solver/compiler execution details.

The concrete `pc::circuit` type may be used by backend implementations that explicitly opt into PC consumption. Public compiler and solver headers must not expose PC implementation details unless the architecture contract is deliberately revised in the same change. This keeps `pc` available as the high-performance canonical IR while preserving the public
dependency rule.

Allowed:

- an IR builder constructs `pc::circuit` and wraps it in `ir::handle` through `pc::circuit::to_handle()`;
- a compiler or solver backend checks the handle descriptor and storage type, then extracts a `pc::circuit` through `pc::circuit_from()` in private implementation code;
- pipeline planning reasons over endpoint descriptors, `api::capability_set`, `api::form_id`, and diagnostics.

Not allowed:

- public solver/compiler APIs that require users to include backend-private headers;
- direct dependencies on provider-private headers from `src/ir/pc`;
- treating `ir::view` as the high-performance PC traversal contract;
- exposing solver execution scratch state as PC semantic nodes.

## 2) Semantic Core

The v1 PC semantic core is a flat probabilistic Boolean DAG.

The initial core must support:

- dense node identifiers scoped to one circuit;
- explicit edge polarity;
- acyclic Boolean dependencies;
- basic events with probability sources;
- constants;
- Boolean connectives with direct probabilistic Boolean semantics;
- cardinality gates as a single semantic operator;
- multiple target observables.

Node ids are storage-local (§3).

R1 intentionally fixes node, target, probability-source, and edge-indexing columns to 32-bit unsigned storage instead of templating `pc::circuit` on an index type. This is an R1 semantic-core limit, not a statement that all future physical views must be 32-bit. The reasons are:

- the public `pc::circuit` type should remain a single concrete IR storage type behind `ir::handle`;
- templating the circuit would immediately leak representation width into every compiler, solver, descriptor, serializer, smoke test, and handle-extraction path;
- the R1 target scale is millions of nodes, where 32-bit dense ids and offsets keep hot columns compact;
- larger layouts should be introduced as explicit R2+ physical storage/view variants with structured shape metadata and compatibility diagnostics.

Builders must diagnose attempts to exceed the representable R1 id or offset range (`pc::builder` does not check yet: #297). Consumers that need larger graphs must request a later large-graph view or storage implementation rather than relying on a public template instantiation.

The target table models observables only:

```cpp
struct target_view final {
    target_id id;
    bool_node_id node;
    observable_role role = observable_role::primary;
};
```

`observable_role` classifies why a node is observable. The roles are `primary`, `watch`, and `projection_anchor`. Targets must not encode requested result kinds, convergence tracking, solver policies, or report-only domain payloads.

Domain-specific structures stay outside the Boolean/probability core:

- fault trees;
- event trees;
- sequences;
- end states;
- initiating events;
- report layout metadata.

Those structures belong in role-specific domain wrappers, typed projection data, or transform provenance. If a projection has to survive into result serialization, it must be modeled as typed data or provenance, not as an opaque blob inside the PC core.

## 3) Identifiers And Edge Encoding

Storage-local ids use the strongly typed `pc::id<tag_type>` template:

```cpp
using bool_node_id = id<id_tags::bool_node>;
using probability_source_id = id<id_tags::probability_source>;
using target_id = id<id_tags::target>;
```

Each id stores a `std::uint32_t`, uses `std::numeric_limits<std::uint32_t>::max()` as its invalid value, and exposes `valid()` plus `raw()` accessors. These ids are storage-local, not stable semantic identity. Transforms that reorder, compact, expand, or decompose nodes must return identity/provenance maps whenever diagnostics, target projection, CCF projection, or result attribution can be affected, rather than promise global id stability.

The semantic edge API is explicit:

```cpp
struct edge_ref final {
    bool_node_id source;
    bool complement = false;
};
```

The semantic contract must not encode complement by negating signed node ids.

Packed edge representations are allowed only as physical views. A packed representation must specify:

- unsigned storage width;
- reserved invalid value;
- maximum representable source id;
- whether id zero is valid;
- behavior at the width limit;
- conversion to and from explicit `edge_ref`;
- conversion to and from external format input/polarity encodings;
- diagnostics for unrepresentable ids.

This avoids signed-id hazards such as negative sentinel collisions, `INT_MIN`, `abs()` ambiguity, and ABI leakage from provider-specific id types.

## 4) Boolean Opcode Scope

The v1 Boolean opcode set must be limited to operators with direct probabilistic Boolean semantics.

Leaves:

- `op_code::basic_event`;
- `op_code::constant`;
- `op_code::house_event`, only if house-event identity must survive ingestion after resolution. If not required for diagnostics/projection, it should lower to `op_code::constant`.

Boolean gates:

- `op_code::and_gate`;
- `op_code::or_gate`;
- `op_code::xor_gate`;
- `op_code::not_gate`;
- `op_code::nand_gate`;
- `op_code::nor_gate`;
- `op_code::xnor_gate`.

Cardinality gates use one semantic form:

```cpp
op_code::cardinality
```

with payload columns `cardinality_low()` and `cardinality_high()`, satisfying `1 <= fanin` and `0 <= low <= high <= fanin`. `atleast(k)`, `atmost(k)`, and `exactly(k)` are views or builder conveniences over this semantic form, not separate irreversible payload conventions.

Forbidden from canonical PC v1:

- execution helpers such as `sample` and `tally`;
- tensor/signal operators such as `conv_*`, `fft_*`, `adder`, `comparator`, `muxed`, and `demux`;
- backend-specific compiled artifact operations.

Such operations may appear in compatibility layers, derived views, or compiled artifacts, but they are not part of the fuzzybits probabilistic Boolean interoperability layer unless a later RFC proves their semantics belong here.

Op code values are pinned (`src/ir/pc/op_code.h`), as the pcfb schema pins its opcodes: a value is never renumbered or reused, and a new code takes the next free value below `first_extension_op_code` (64). Values from `first_extension_op_code` up belong to representations outside the IR; the executor's are in `src/mc/kernel/op_code.h`.

## 5) Probability Sources

The v1 semantic core needs probability sources sufficient for probability ingestion without freezing a full expression DAG.

Probability source kinds:

```cpp
enum class probability_source_kind : std::uint8_t {
    literal,
    parameter,
    unsupported,
};
```

Payload:

```cpp
struct probability_source final {
    probability_source_kind kind = probability_source_kind::unsupported;
    double literal = 0.0;
    std::string parameter_name;
    std::string diagnostic;
};
```

Factory helpers are:

- `probability_source::literal_probability(double)`;
- `probability_source::parameter_probability(std::string)`;
- `probability_source::unsupported_probability(std::string)`.

Builder helpers are:

- `builder::add_literal_probability(double)`;
- `builder::add_parameter_probability(std::string_view)`;
- `builder::add_unsupported_probability(std::string)`.

Each `op_code::basic_event` refers to one probability source through `probability_source_refs()`. A solver may consume only the source kinds it declares in its descriptor. If a source cannot be evaluated under the current request, planning or lowering must produce diagnostics before execution.

The probability-source table must define:

- domain validation rules;
- finite-value requirements;
- parameter identity;
- stable diagnostic identity for unsupported imports;
- whether the source is deterministic or requires an expression evaluator.

The full expression DAG is deferred until the evaluator semantics in [§10](#10-expression-dag-rfc-gate) are complete.

## 6) Construction And Finalization

API: [`src/ir/pc/builder.h`](../src/ir/pc/builder.h).

`pc::circuit` is immutable after finalization. Mutation is confined to `pc::builder` or transform-local construction
state. `std::move(builder).seal()` returns a `finalize_result`: every diagnostic found, and a circuit that is valid only
when none of them is an error.

Finalization must:

- validate acyclicity or produce diagnostics;
- validate edge endpoints and polarity;
- validate cardinality bounds;
- validate probability-source domains that are checkable without a solver;
- compact builder scratch storage into read-only storage;
- compute or invalidate shape metadata;
- not impose mandatory kind partitioning;
- not require topological node ids unless explicitly requested by a derived view.

Sealing reports these errors:

| Diagnostic id | Condition |
|---|---|
| `pc.empty-circuit` | the circuit has no node; no other check runs |
| `pc.leaf-operands` | a basic event, constant or house event has operands |
| `pc.invalid-probability-source` | a basic event's probability source id is invalid or out of range |
| `pc.invalid-arity` | a NOT gate without exactly one operand, or an AND, OR, XOR, NAND, NOR or XNOR gate without operands |
| `pc.invalid-cardinality` | a cardinality node without operands, or with bounds outside `low <= high <= fanin` |
| `pc.invalid-edge` | an operand's node id is invalid or out of range |
| `pc.invalid-literal-probability` | a literal probability source that is not finite or lies outside [0, 1] |
| `pc.invalid-parameter-probability` | a parameter probability source without a name |
| `pc.invalid-target` | a target's node id is invalid or out of range |
| `pc.cycle` | the operands form a cycle; checked only when every operand's node id is valid |

Sealing does not check op codes against the set of §4, or ids and offsets against the 32-bit range of §2 (#297).

Finalized circuits expose read-only spans for high-volume traversal. They must not expose mutable node access, per-node owning objects, or virtual dispatch in the hot traversal path.

`builder::from(circuit)`, if added, must be a clone-into-mutable operation. It must not imply that sealed circuits are mutable or that transforms can edit a shared circuit in place.

R1 storage uses `std::vector` for owned columns and summary lists. This is a deliberate storage choice, not a semantic commitment that the IR is a dynamically resizable runtime graph:

- finalized circuits expose borrowed spans; consumers do not mutate the vectors;
- vector columns give compact contiguous storage, stable iteration order, and direct compatibility with CSR-style views;
- insertion happens only during builder/finalization, outside solver hot paths;
- uniqueness constraints are enforced by construction/validation when needed, not by exposing tree/hash set containers in
  the public representation;
- small descriptor lists such as `op_codes_present` are deterministic insertion-ordered enumerations, not lookup-heavy
  sets.

`std::set` would encode uniqueness in the container, but it would also impose node allocations, pointer chasing, comparator policy, and non-columnar layout. For the PC IR, uniqueness is an invariant and vectors are the storage mechanism.

## 7) Circuit Accessors And Handle Extraction

API: [`src/ir/pc/circuit.h`](../src/ir/pc/circuit.h) (the accessors, `to_handle()`, `pc::is_pc()` and
`pc::circuit_from()`) and [`src/ir/pc/descriptor.h`](../src/ir/pc/descriptor.h) (the ids and `pc::make_descriptor()`).

Private backend implementations may use `pc::is_pc()` and `pc::circuit_from()` only after descriptor and capability checks. Generic orchestration must not downcast arbitrary handles speculatively.

## 8) Physical Views

Physical layout is not semantic identity. A valid `pc::circuit` is not required to be kind-partitioned, topologically ordered, or serialized in any external format order.

The base storage exposes CSR-like edge columns through `operand_offsets()`, `operand_counts()`, and `edges()`. Additional physical views are R2+ derived or cached views:

### 8.1 CSR Edge View

`csr_edge_view` presents:

- node count;
- edge offsets;
- edge counts or sentinel offsets;
- explicit or packed edge payloads;
- payload accessors for cardinality and probability-source references.

The CSR view is the primary no-pointer-chasing traversal shape for generic consumers.

### 8.2 Topological View

`topological_view` presents a permutation satisfying dependency order. It may be:

- a canonical node-id layout, if the circuit was constructed that way;
- a side permutation over base node ids;
- a lowered schedule for a specific consumer.

Consumers that require dependency order must request this view or require a capability saying the base layout already satisfies it.

### 8.3 Kind Bucket View

`kind_bucket_view` groups nodes by opcode. It may use:

- contiguous ranges if the underlying storage already has that layout;
- index lists if not;
- a generated permutation for a specific backend.

Kind buckets are not canonical circuit identity. They must not invalidate topological semantics.

### 8.4 Solver Schedule View

`solver_schedule_view` is backend-specific lowering metadata. Monte Carlo, BDD, exact enumeration, and compiler backends may require different schedules. These schedules belong to derived views or compiled artifacts, not to the semantic circuit itself.

## 9) Shape And Capability Metadata

PC compatibility requires both coarse capabilities and structured shape metadata.

`pc::shape_summary` and `pc::make_descriptor()` are in [`src/ir/pc/descriptor.h`](../src/ir/pc/descriptor.h). `ir.pc`
is the endpoint id and `ir.pc.circuit` the storage type id. The descriptor's form is the builder's form
(`ir.probabilistic_boolean_dag` unless set, as the AIGER reader sets `ir.aig`); `ir.probabilistic_boolean_dag` is always
in `satisfied_forms`.

R2+ shape metadata should add, as needed:

- node id width;
- maximum representable node id for each physical view;
- target count;
- whether an expression evaluator is required;
- CCF declaration and expansion state;
- available physical views beyond CSR-like columns;
- whether any import losses or unsupported placeholders are present;
- approximate memory shape.

Feature strings should be reserved for coarse properties such as:

- acyclic;
- has topological view;
- has CSR edge view;
- has kind bucket view;
- has literal probability sources;
- has parameter probability sources;
- has unsupported probability sources;
- has CCF declarations;
- CCF fully expanded.

Parameterized constraints must live in structured descriptors, not in string-like capability names.

## 10) Expression DAG RFC Gate

`ir::pc` gets an expression DAG only after an accepted RFC specifies the evaluator semantics that
[IR-PRA](IR-PRA-REQUIREMENTS.md#probability-and-expression-evaluation) lists. Until then, an `op_code::basic_event`
refers to a `probability_source` (§5), never to an expression.

## 11) CCF RFC Gate

`ir::pc` holds no CCF groups: they belong to `ir::pra`, whose
[CCF requirements](IR-PRA-REQUIREMENTS.md#common-cause-failure-support) include provenance. Expanding them is a
transform that returns a report (§12); it must not merely toggle a property bit.

## 12) Transform API

Transforms must carry reports and account for large graphs.

The transform result shape should be:

```cpp
struct transform_result {
    circuit output;
    transform_report report;
};
```

`transform_report` should include:

- transform id and version;
- checked preconditions;
- produced postconditions;
- diagnostics;
- old-to-new node maps where available;
- generated-node provenance;
- generated-target provenance when applicable;
- invalidated physical views;
- memory amplification estimate or measurement;
- whether the transform was semantics-preserving, normalizing, lossy, or projection-affecting.

For probability targets, "semantics-preserving" must separate function-preserving from distribution-preserving transforms and name the query kinds a distribution-preserving transform preserves ([`rfc/monotone-hull-queries.md`](rfc/monotone-hull-queries.md#75-transform-compatibility); the kinds each pass preserves: [`ir-pc-passes.md`](ir-pc-passes.md#passes)).

The passes ([`ir-pc-passes.md`](ir-pc-passes.md#reports)) implement part of this shape: id and version, semantic class
and preserved query kinds, node and target maps, sizes, `scratch_bytes` and diagnostics. They do not record pre- or
postconditions, generated-node provenance or invalidated views.

Transforms that may materially alter graph identity include:

- constant propagation;
- null/pass-through elimination;
- negation normalization;
- cardinality decomposition;
- XOR decomposition;
- common subexpression elimination;
- topological scheduling;
- compaction;
- CCF expansion.

For 10M-node inputs, the implementation must support move-aware, fused, or builder-backed transforms where safe.
Immutability is the consumption contract for sealed circuits, not a requirement that every transform allocate a complete
copy for every phase.

## 13) External Risk-Model Ingestion Requirements

PRA model formats reach `ir::pc` through `ir::pra` and the lowering, which defines the supported subset and its
diagnostics ([IR-PRA](IR-PRA-REQUIREMENTS.md#pra-to-pc-lowering)). On the PC side, a probability the conversion cannot
evaluate either stops it with a diagnostic or becomes an `unsupported` probability source, which sets
`shape_summary::has_unsupported_probability_sources`. Consumers that need evaluable probabilities must reject such
sources before execution (§5).

## 14) Serialization And External Format Mapping

Serialization is not the IR contract.

External formats are:

- compatibility backends;
- candidate wire formats;
- possible sources of zero-copy physical views after separate layout RFCs.

External formats are not:

- the canonical semantic identity of `pc`;
- proof that `pc` is lossless-isomorphic to any particular file schema;
- the required in-memory layout for `pc::circuit`.

Each format mapping spec must classify every feature as:

- lossless import/export;
- lossless with index or layout translation;
- lossy but diagnosable;
- unsupported.

Known mapping hazards that must be addressed:

- operators outside the PC Boolean opcode set;
- input polarity order and role preservation;
- multi-output or structural operators;
- execution order versus PC semantic ids;
- expression/probability side tables;
- CCF declarations and expansion provenance;
- target and projection metadata.

Zero-copy mmap construction is a physical-view optimization. It requires a separate contract for lifetime, alignment, endianness, edge encoding, string storage, and unsupported schema features.

## 15) Subcircuits And Modules

Subcircuits/modules are deferred until instance semantics are specified.

The module RFC must define:

- whether ids are global or per subcircuit;
- whether a subcircuit is a definition, an instance, a partition, or an external-format compatibility shape;
- input and output port binding;
- edge polarity across ports;
- multi-output semantics;
- target references across module boundaries;
- CCF references across module boundaries;
- flattening semantics;
- flattening provenance maps;
- view/schedule generation for module-aware and flattened consumers.

R1 must remain a flat DAG with multi-target observables. Module detection and module lowering are transforms after the above semantics exist.

## 16) Roadmap Gates

The roadmap gates are requirements gates, not permission to add placeholders that look stable. Each gate states its
requirements, then its status.

- **R0: Architecture boundary.** `pc::circuit` is public `src/ir/pc` storage; public orchestration uses `ir::handle`;
  compiler and solver public headers stay dependency-light; backend implementations may opt into `fuzzybits_ir_pc`;
  architecture docs record this boundary (§1). Met: readers and writers exchange `ir::handle`.
- **R1: Semantic core.** Flat DAG semantics, explicit `edge_ref`, the narrow Boolean opcode set, target observables,
  literal and parameter probability sources, builder and finalization, read-only consumption. Met, except two checks
  at sealing (#297): ids and offsets beyond 32 bits (§2), and op codes outside §4.
- **R2: Physical views.** CSR, topological, kind-bucket and schedule views, kept derived or cached, none of them
  canonical identity (§8). Not started (#146); the base storage's columns are CSR-like.
- **R3: External risk-model ingestion.** Convert the supported external risk-model subset; emit diagnostics and
  unsupported placeholders for deferred semantics (§13). Partly met: CAFTA FTP reaches `ir::pc` through `ir::pra` and
  the lowering (#180, #181), which takes literal probabilities only and stops with an error on parameter and
  unsupported expressions. OpenPSA MEF input goes through SCRAM's PDAG, not `ir::pc` (#148).
- **R4: Expression RFC.** Freeze evaluator context, domains, units and random-variable identity; add the expression DAG
  only after the RFC (§10). Not started (#153).
- **R5: CCF RFC.** Add CCF declarations, the expansion transform, provenance and projection semantics (§11). Not
  started (#153).
- **R6: Transform API.** Add transform reports and memory budgets; replace ad hoc preprocessing only after semantic
  parity and projection behavior are proven (§12). Partly met: the passes return part of the §12 report and run as
  levels C0 and C1 ([`ir-pc-passes.md`](ir-pc-passes.md)); no memory budget exists. C2 and C3 are #147; MEF input goes
  through SCRAM's preprocessing.
- **R7: Serialization.** Specify external serializers as mappings; add import and export after the semantic PC is
  stable (§14). Partly met: `.pcfb` ([`pc-pcfb.md`](pc-pcfb.md)) and AIGER (`src/io/aiger`) read and write `ir::pc`;
  nombrilo converts to and from `.pcfb` without `ir::pc` (#146).
- **R8: Modules.** Add subcircuits and modules only after instance semantics, port binding, id scope, CCF, targets and
  flattening are fixed (§15). Not started; not tracked.

## 17) Explicit Non-Commitments

The PC v1 requirements do not commit to:

- signed negative ids for complement edges;
- mandatory kind partitioning;
- any file format as the canonical on-disk format;
- zero-copy mmap PC construction;
- expression DAG opcode closure;
- CCF expansion as a boolean property;
- subcircuits/modules in R1;
- execution `sample` or `tally` as PC opcodes;
- solver convergence flags inside IR targets;
- pure-copy transform implementations for large graphs.

Any of these may become valid implementation choices later, but none may become v1 ABI without a semantic RFC and compatibility story.
