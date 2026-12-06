# `fuzzybits::ir::pra` Requirements

Status: value model, builder and validation of the fault-tree subset (#175); CAFTA FTP project reader (#180); fault-tree
lowering to `ir::pc` (#181, `src/compile/pra_to_pc`). Other readers, event trees, CCF and expression evaluation are not
implemented.  
Scope: `src/ir/pra`, PRA IO adapters, PRA-to-PC lowering, projection, and PRA-domain result serialization

## Boundary

`ir::pra::model` is the canonical in-memory PRA domain model. It is not an OpenPSA MEF object model, a SAPHIRE MAR-D
object model, a KUREAS editor state, or a PC graph with names attached. External schema details either normalize into
typed PRA semantics or remain source-provenance/attribute records.

The PRA IR must not parse files, evaluate probability expressions, expand CCF groups, run solvers, or serialize reports.
Those actions belong to IO, compiler, solver, pipeline, and writer endpoints.

## Coverage Targets

The public model must be able to name and relate these information classes:

1. Project metadata, source artifacts, schema/tool versions, stable names, labels, descriptions, and external attributes.
2. Hazards, hazard groups, initiating events, initiator frequencies, and event-tree linkage.
3. Event trees, functional events, branch states, branch conditions, sequence paths, end states, transfers, and path
   frequencies.
4. Fault trees, gates, basic events, house events, gate inputs, transfers, top events, and component/failure-mode links.
5. Systems analysis concepts such as systems, components, functions, FMEA-style failure modes, and criteria formulas.
6. Parameters and expressions for probabilities, frequencies, rates, mission-time conversion, distributions, deviates,
   and unsupported external functions.
7. Unexpanded common-cause groups, members, factors, expansion state, and generated-event provenance anchors.
8. Post-processing rules including substitutions, recovery/deletion/addition rules, alignments, phases, cut-set filters,
   truncation settings, roll-ups, and imported product caches.
9. Domain targets and sparse projection bindings to lowered PC targets/events.

The fault-tree subset covers item 1 without schema or tool versions or descriptions, the initiating events and initiator
frequencies of item 2, item 4 without transfers or component and failure-mode links, item 6 as stored literal, parameter
and unsupported expressions of a probability or a frequency, and item 9 without sequence and end-state targets. The rest
is not implemented (#148, #153).

## Non-Commitments

The `ir::pra` contract does not commit to:

- an evaluator for all probability/expression nodes;
- a total OpenPSA or SAPHIRE round-trip guarantee;
- a mandatory CCF expansion algorithm;
- a node-for-node PRA-to-PC map ([Projection Requirement](#projection-requirement));
- canonical imported cut sets as solver truth;
- UI/report layout semantics as core PRA math.

When a reader encounters unsupported or ambiguous semantics, it should preserve the source identity and produce explicit
unsupported expression/formula/rule records plus diagnostics.

## Projection Requirement

PRA-to-PC lowering must produce sparse anchors, not a full reconciliation map. Required anchors are requested domain
targets, domain basic events needed for products/importance, generated CCF events, and aggregation bindings for
sequences/end states/hazard or system roll-ups. Intermediate PC nodes remain compiler artifacts unless they are needed
for projection, diagnostics, or provenance.

Without these bindings a writer either drops domain results or infers domain entities from local `ir::pc` ids.
`ir::pra::pc_projection` holds the bindings of the fault-tree subset ([Projection](#projection)).

## Implemented: Fault-Tree Subset (#175)

`src/ir/pra` (CMake target `fuzzybits_ir_pra`, umbrella header `ir/pra/pra.h`) implements the fault-tree subset of the
value contract, a builder and structural validation. It does not parse files, evaluate expressions, lower to PC or
expand CCF.

### Storage

- **Ids:** dense, 32-bit, strongly typed per table (`element_id`, `source_file_id`, `expression_id`, `basic_event_id`,
  `house_event_id`, `initiating_event_id`, `gate_id`, `fault_tree_id`, `domain_target_id`), assigned in insertion
  order. `domain_ref` is a typed reference (`element_kind` plus row) to any element table.
- **Tables:** one `std::vector` of trivially copyable rows per entity kind. Per-entity lists (gate operands, attributes,
  source locations, fault-tree gates and top gates) are `table_range` slices of shared columns. Strings live in one text
  pool and rows hold `text_ref` slices, so there are no per-entity heap objects.
- **Sealed model:** `pra::model` is immutable, shares its storage between copies and exposes spans. Lookup by stable
  name within a kind (`find`, `find_gate`, ...) uses an open-addressing index built at seal time (expected O(1)).
  `topological_gates()` lists every gate after the gates among its operands. `summary()` records gate and operand
  counts, complemented operands, operands marked `literal`, gate depth, and the gate and expression kinds present.
- **Handle:** `to_handle()` wraps the model in `ir::handle` with storage type and form `ir.pra.model` (endpoint
  `ir.pra`); the form profile also satisfies `ir.probabilistic_risk_model`. `pra::is_pra(handle)` and
  `pra::model_from(handle)` extract it.

### Entities

| Entity | Fields | Notes |
|---|---|---|
| `element_metadata` | owner, `stable_name`, `qualified_name`, `label`, attributes, sources | one row per entity of every kind below |
| `source_file` | `path`, `sha256`, `format` | |
| `source_location` | file, line | line 0 means unknown; an entity may have several locations |
| `attribute` | name, value | source hints that are not model semantics (FTP `LIMIT`, header lines, unknown flags) |
| `project_metadata` | name, label, attributes | |
| `expression` | kind (`literal`, `parameter`, `unsupported`), quantity (`probability`, `frequency`), value, parameter name, diagnostic id, detail | stored, never evaluated; basic events may share one |
| `basic_event` | element, expression | |
| `house_event` | element, value | |
| `initiating_event` | element, basic event | the basic event carries the value, which may be a frequency |
| `gate` | element, kind, operands, cardinality bounds, owning fault tree | kinds `and`, `or`, `cardinality(low, high)`, `not`, `xor` (odd parity), `nand`, `nor`, `xnor` (even parity); operands reference a basic event, house event or gate, each with a complement flag and a `literal` marker (see below) |
| `fault_tree` | element, gates, top gates | gates are those whose owner is the tree; top gates must be owned by the tree |
| `domain_target` | element, kind, role (`primary`, `watch`), subject | kinds `fault_tree_top` (subject: a fault tree with exactly one top gate), `gate`, `basic_event`; `sequence` and `end_state` are reserved |

At-least-k over n operands is `cardinality(k, n)`.

**Literal marker.** `operand_spec::literal` (stored as `gate_operand::literal`) says that a complemented basic-event
operand is an atomic literal of that event as the source wrote it. It is Boolean-neutral: the operand still means the
complement of the event, and `ir::pra` neither interprets the marker nor infers it. Consumers that distinguish atomic
literals from negations (for example hull queries, where a marked operand is its own droppable atom and an unmarked
complement is a delete term) read it from the operand. The builder accepts it only on a complemented operand that
resolves to a basic event. Only readers whose source format defines such literals set it (the FTP reader does). A
model without marked operands is read as if no source convention applied.

### Construction

`pra::builder` returns ids as entities are added and resolves references when it seals. A reference is an id or a
stable name, so a gate may name a gate, event or target subject that is added later or comes from another source file
of the same project. An unqualified name resolves against the kinds the use site admits (gate operands: gates, basic
events, house events) and must match exactly one; `reference::named(kind, name)` restricts it to one kind. Stable names
are compared exactly and may be any non-empty byte string (`1A`, `X/Y`, `A--B`). Attributes and source locations can be
attached when an entity is added or later.

`std::move(builder).seal()` returns `finalize_result { model output; api::diagnostic_list diagnostics; }`. Every error
found is reported; the model is returned only when there are none.

### Validation

Hard IR validity errors, all with severity `error`:

| Diagnostic id | Condition |
|---|---|
| `ir.pra.missing-name` | an entity has an empty stable name |
| `ir.pra.duplicate-name` | a stable name is used twice within one entity kind; the message lists the source locations |
| `ir.pra.dangling-reference` | a name or id resolves to nothing: gate operands, the basic event of an initiating event, fault-tree top gates and owners, target subjects, expression ids, source files of locations, owners of late attributes and locations |
| `ir.pra.ambiguous-reference` | an unqualified name matches several admissible kinds |
| `ir.pra.invalid-reference` | a reference resolves to a kind the use site does not admit |
| `ir.pra.cycle` | gates depend on themselves; one diagnostic per cycle found, naming its gates |
| `ir.pra.empty-gate` | an `and`, `or`, `xor`, `nand`, `nor`, `xnor` or `cardinality` gate without operands |
| `ir.pra.invalid-arity` | a `not` gate without exactly one operand |
| `ir.pra.invalid-cardinality` | bounds outside `0 <= low <= high <= n` |
| `ir.pra.invalid-literal` | a non-finite literal, a probability outside [0, 1] or a negative frequency |
| `ir.pra.invalid-literal-operand` | an operand marked `literal` that is not complemented or does not reference a basic event |
| `ir.pra.invalid-expression` | a parameter expression without a name or an unsupported expression without a diagnostic id |
| `ir.pra.invalid-fault-tree-top` | a top gate not owned by its fault tree, or listed twice |
| `ir.pra.invalid-target` | a `fault_tree_top` target on a fault tree without exactly one top gate |
| `ir.pra.unsupported-target-kind` | a `sequence` or `end_state` target |
| `ir.pra.capacity-exceeded` | a table or the text pool exceeds the 32-bit range |

Endpoint-specific rules stay in the endpoints: for example the FTP reader's duplicate-import policy, its `k = 0`
diagnostic and its handling of out-of-range initiator values (#180), and the lowering's probability policy (#181).

Every pass is linear, or expected linear for name lookups, and iterative: Kahn's algorithm orders gates and an
iterative walk over the gates it cannot order extracts the cycles. Nothing recurses on graph depth.
`src/ir/pra/tests/scale_tests.cc` builds and seals a 100,001-gate DAG of depth 251 in under 1 s of CPU in Release, and
orders a 100,000-gate chain or reports its cycle.

### Projection

`ir::pra::pc_projection` ([`src/ir/pra/projection.h`](../src/ir/pra/projection.h), included by `ir/pra/pra.h`) holds
the bindings between a model and the circuit lowered from it. `ir::pra` defines it; the lowering (#181) fills it.

- **Target bindings:** one binding, and one PC target, per query: a target that asks for both query kinds has two.
  Binding `i` observes `pc::target_id(i)`. A binding names its domain target (invalid for a target placed directly on
  a gate or basic event), its subject, its query kind and, for a monotone-hull query, its `hull_query`
  ([RFC §7.1](rfc/monotone-hull-queries.md#71-irpra-quantification-config-181)). It records the subject's node and the
  node it observes: the same node, or under the initiator rule the subject's conjunction with the complement of the
  delete term. When initiating-event values are frequencies, it also records the initiating event it is conditioned on.
- **Event bindings:** the PC node of a gate, basic event or house event, or of the constant that a config override
  put in its place.
- **Override bindings:** each override of the config, in config order, with its constant node, which is invalid when
  the element is outside every target's cone.
- **Generated bindings:** PC nodes with no domain element, each created for one target: the initiator rule's delete
  term and its conjunction with the subject.

Each target binding has two slices of shared columns, in ascending basic-event id: `initiators`, the basic events of
the initiating events in its cone, and `literal_events`, the basic events that a gate in its cone references through
an operand marked `literal`. An element that a config override replaced is in neither. Target bindings are sorted by PC
target id, event and generated bindings by PC node id, and every lookup, by PC id or by domain id, is a binary search.

### Extension Points Left Open

- `expression_kind` grows with rates, mission-time conversion and deviates once the evaluator gate below is met.
- `domain_target_kind` reserves `sequence` and `end_state`; `element_kind` grows with event-tree entities.
- Nested formulas (OpenPSA gates with formula children, event-tree branch conditions) need a formula arena; gates of
  the fault-tree subset hold one connective over event operands, and constants are house events.
- Parameter definitions are not entities; a `parameter` expression names its parameter.

## Deferred Implementation Gates

The fault-tree subset implements the value model, builder, validation and lowering. Each section below states what is
implemented and which issue, if any, tracks the rest. Its gate states what must hold before the rest is implemented,
so that no schema-specific behavior is baked into `ir::pra`.

### Model Construction And Validation

Implemented for the fault-tree subset: dense ids, `table_range` slices, reference resolution and the diagnostics listed
above. Not implemented (#153): formula arenas, event-tree entities, parameters and CCF declarations, with their
validation and the invariant checks for malformed formula and expression operands.

Implementation gate:

- extend the builder only with the entity kinds a reader or compiler endpoint needs;
- keep hard IR validity requirements (the `ir.pra.*` errors) separate from endpoint-specific compatibility constraints;
- define diagnostics ids for structural errors before adding silent normalization or repair behavior.

### External Readers

Implemented: the CAFTA FTP project reader (#180, `src/io/ftp`, endpoint `io.fuzzybits.ftp.project_reader`). Its
feature mapping is [ftp-input.md](ftp-input.md#supported-features).

Not implemented: OpenPSA MEF (#148), SAPHIRE MAR-D (#154), KUREAS and native SAPHIRE databases (#54).

Implementation gate:

- each reader must have a feature mapping table classifying fields as lossless core semantics, preserved extension
  attributes, diagnosable loss, or unsupported;
- parser-native structures must stay private to the IO backend;
- unsupported or ambiguous source constructs must produce diagnostics and explicit unsupported records, not guessed
  formulas or probabilities;
- at least one corpus-backed smoke/round-trip expectation must exist for every source format introduced.

### External Writers

Not implemented; not tracked.

Implementation gate:

- implement only after the reader-side mapping table identifies which fields are round-trippable and which are
  extension-only;
- writers must reject raw PC handles when PRA domain data is required;
- writers must distinguish model serialization from result/report serialization;
- lossy export must be declared through diagnostics, not hidden by synthetic defaults.

### Probability And Expression Evaluation

Not implemented (#153). The lowering takes literal probabilities only: a parameter or unsupported expression in a
target's cone is an error (`compile.pra_to_pc.parameter-probability`, `compile.pra_to_pc.unsupported-probability`).

Implementation gate:

- implement only after these are specified: the quantity each expression yields (probability, frequency, rate,
  duration, time-dependent probability, distribution, deviate or symbolic parameter), units, domains and validation
  rules (probability intervals, non-negative rates, positive scales, finite arithmetic, invalid operations),
  random-variable identity and correlation (shared, independent and correlated deviates), expression identity for
  shared subexpressions and diagnostics, external-function policy, and serialization and round-trip rules;
- the evaluation context names mission time, phase or alignment, units, parameter bindings, epistemic sample index, RNG
  stream identity, external-function policy and backend options;
- the lowering declares its policy from expressions to PC literal, parameter or unsupported probability sources;
- solvers must declare which expression classes they can consume directly or through lowering;
- any expression that cannot be evaluated under a request must remain visible through diagnostics and unsupported PC/PRA
  placeholders.

### PRA-To-PC Lowering

Implemented (#181): [`src/compile/pra_to_pc`](../src/compile/pra_to_pc) lowers the requested targets' cones into one
`ir::pc::circuit` plus `ir::pra::pc_projection` ([Projection](#projection)). A quantification config picks targets,
query kinds and hull parameters, overrides and the initiator reading ([ftp-input.md](ftp-input.md)). Not implemented:
formulas and event-tree, sequence and end-state targets with their aggregation bindings (#153); transfers and
post-processing rules (not tracked).

Implementation gate:

- implement only after the supported formula/operator subset is enumerated and mapped to PC opcodes (met for the
  fault-tree subset);
- define lowering options for house-event preservation, transfer flattening, generated target creation, unsupported
  probability handling, and CCF expansion policy;
- every requested domain target must either receive a binding to PC target(s) or a diagnostic explaining why it cannot be
  lowered (met for the fault-tree subset);
- every transform that changes observable identity must update projection bindings or explicitly invalidate them through
  a transform report.

### Event-Tree Semantics And Projection

Not implemented (#153).

Implementation gate:

- implement only after branch states (success, failure, transfer, bypass, split), SAPHIRE ETL logic-grid encodings and
  OpenPSA fork/path semantics are normalized to the same path model;
- define whether branch split fractions are probabilities, frequencies, weights, or conditional modifiers in each
  context;
- aggregation rules must state whether they are exact disjoint sums, rare-event approximations, weighted sums, or
  format-specific report roll-ups.

### Common-Cause Failure Support

Not implemented (#153).

Implementation gate:

- implement only after these are specified: unexpanded group declarations and their parameterization (beta-factor,
  alpha-factor, MGL, phi-factor, shock, custom), member and original basic-event identity, adjusted independent
  probabilities, common-shock and other generated event semantics, expansion state (none, partial, complete),
  serialization, and diagnostics for unsupported or lossy CCF models;
- expansion must be a compiler transform with a transform report, never a boolean flag on the model; the report maps
  original events to generated events and nodes, and back;
- result projection must define roll-up behavior to CCF groups, original member events, generated events, or combinations
  of those views.

### Post-Processing Rules

Not implemented; not tracked.

Implementation gate:

- implement only after each rule kind (substitutions, recovery/deletion/addition rules, alignments, phases,
  truncation/filter settings, cut-set-processing directives, consequence collection rules) has a declared subject,
  evaluation phase, ordering rule, and effect on targets, formulas, products, or projections, and is classified as
  model semantics, a solver/compiler option, or report-only metadata;
- rules that alter Boolean/probability semantics must produce transform reports and provenance;
- report-only rules must remain attributes or extension records unless a writer explicitly consumes them.

### Imported Product/Cut-Set Caches

Not implemented; not tracked.

Implementation gate:

- implement only after the result/product identity model can distinguish solver-produced products from imported caches;
- cached products must carry source provenance, truncation/filter settings, and target identity;
- compatibility rules must state when cached products are trusted, recomputed, filtered, or rejected;
- no solver may treat imported products as canonical truth unless its descriptor declares that behavior and validates the
  cache against the requested model/options.

### Result Projection

Partly implemented: `pcfb_write_options` (`src/compile/pra_to_pc/descriptor.h`) names each `.pcfb` query after its
domain target or element, and groups the conditioned queries of a frequency target into one query group. Not
implemented: PRA-domain result records keyed by `domain_target_id` or `domain_ref` (#153).

Implementation gate:

- implement only after solver results preserve PC target/event identity without lossy stringification;
- `pc_projection` must be carried alongside the PC artifact through pipeline planning and execution;
- projection must be deterministic for one-to-one bindings and explicitly declare aggregation semantics for many-to-one
  or one-to-many bindings;
- solver outputs that cannot be projected, because bindings are missing or invalidated, must produce diagnostics.

### Domain-Specific Extension Growth

Not implemented; not tracked.

Implementation gate:

- promote a field only when at least two endpoints or one solver/compiler workflow need typed access;
- maintain source provenance for promoted fields if external round-trip or diagnostics depend on it;
- test each promotion against the existing readers, writers, and projection consumers;
- avoid adding schema-specific columns for UI/report layout unless they affect PRA semantics or a stable writer contract.
