# Reference estimators and FTP conformance fixtures

[#159](https://github.com/fuzzybit-org/fuzzybits/issues/159) requires every
reference value to come from a method other than the tool being scored.
`benchmarks/reference/` ([#179](https://github.com/fuzzybit-org/fuzzybits/issues/179))
provides those methods for CAFTA `.ftp` projects. Consumers: the FTP
reader (#180), the lowering (#181), the monotone-hull work (#174, #178, #183)
and the private large-model card (#185).

## Independence

The package needs only NumPy. It imports nothing from `fuzzybits`, `src/`,
`python/` or the harness (`benchmarks/__init__.py` loads the manifest loader
lazily for this reason); `test_independence_from_fuzzybits` enforces both
the loaded modules and the import statements. It has its own minimal FTP
parser, [`benchmarks/reference/ftp.py`](../benchmarks/reference/ftp.py), whose
docstring lists its line rules. That parser is **reference-only, not the
product reader**: it follows the FTP grammar
([FTP input: Grammar](ftp-input.md#grammar)) and reports diagnostics instead
of guessing.

## FTP grammar checks

Vendor tools were run on small models to settle what the grammar
requires ([#191](https://github.com/fuzzybit-org/fuzzybits/issues/191)). Where
both reject a file, or skip lines and give the events those lines would define
p = 1, the reference parser reports an error, so a misread file never produces
a value. The rule behind each code is in the parser's docstring; the product
reader reports the same codes as `io.ftp.*`
([FTP input: Diagnostics](ftp-input.md#diagnostics)).

| diagnostic | severity | Vendor tools |
|---|---|---|
| `missing-endtree` | error | reject the file |
| `import-without-header` | error | skip the record (the event gets p = 1); after `PROCESS`, reject the file |
| `undefined-reference` | error | p = 1, with a warning from a vendor tool |
| `misplaced-gate` | error | skip the gate line (second tree section) or reject the file (tree after `IMPORT`) |
| `undefined-process-target` | error | reject the file |
| `missing-process` | warning | pick the root, with a warning from a vendor tool |
| `duplicate-import` | warning (`last`, `first`), error (`error`) | the last value, with a warning; the `I` tag is kept |

Where an `IMPORT` section ends and where header lines may appear:
[FTP input: Grammar](ftp-input.md#grammar). Skipped lines define nothing, so
`import-without-header` and `misplaced-gate` are usually followed by
`undefined-reference` for the names they would have defined. Vendor tools read
one file; a multi-file project is a convention of this parser and #180, and its
files are not equivalent to their concatenation (the second tree section would
not be read). Vendor outputs are not committed.

## Semantics

- **Boolean:** $P(g)$ of the literal logic. Events at p = 0 and p = 1 are
  constants.
- **Hull** (#174, #190, #199; [RFC](rfc/monotone-hull-queries.md) §3): the
  plain monotone hull $\uparrow f(x) = \exists\, y \le x : f(y)$ of the
  target, with a literal mode for the events referenced with a direct
  complement (`-NAME` on an event) in the target's cone. These tools read
  only FTP, so they apply the FTP reader's convention: every `-EVENT` is a
  marked literal (the FTP reader always marks it), every `-GATE` a
  negation. Models from sources without such literals get the plain hull.
  - `--literals split` (default, the FTP convention;
    `fzb compile --hull-literals split`), the *atom-split hull*: every such
    `-NAME` is an atom of its own, valued not x and dropped independently of
    `NAME`; the hull is taken over all atoms on the coupled sample, and cut
    sets list the atom as `-NAME` (a cut set with both `NAME` and `-NAME` has
    probability 0 and is not listed).
  - `--literals omega`: those events are *fixed* (a witness keeps their value):
    Rauzy's $\omega_L g$ (`fzb compile --hull-literals fixed`).
  - `--literals positive`: every event droppable, the plain hull of the literal
    target (`fzb compile --hull-literals plain`).

  A complemented gate, also a single-input one, is a delete term in every mode.
  `split` and `omega` agree wherever no directly complemented event also
  occurs under a complemented gate; elsewhere the tools report a warning
  `complement-under-negation` (they can differ there, and `split` can exceed
  the plain hull). `positive` drops the complements and differs whenever one
  matters (`process_multi_target` T2). Droppable variables at p = 1 are not
  constants; variables at p = 0 are constants. The atom `-NAME` of an event at
  p = 0 is a droppable variable at p = 1, not TRUE.
- **Initiator rule** (#190; `fzb compile --hull-max-initiators N`, hull
  queries only): `--max-initiators-per-cutset N` conjoins
  $\neg\,\mathrm{atleast}(N+1;\ I)$, with $I$ the `I`-tagged events in the
  target's cone (p = 1 initiator flags count). Under the hull this deletes the
  minimal cut sets with more than N initiators (the vendor tools use N = 1);
  under Boolean semantics it is the literal conjunction.
- **Overrides** `NAME=0|1` replace a gate or an event by a constant *in the
  function*. They are not probabilities: under the hull, an event overridden
  to 1 is a constant TRUE, while an imported p = 1 event stays droppable.
- **Duplicate imports:** `--duplicate-import error|first|last`, default
  `last` with a warning, as vendor tools do; `first` also warns, `error`
  refuses evaluation. An `I` tag on any of the records keeps the event an
  initiator.

## Methods

| command | method | scope |
|---|---|---|
| `exact --semantics boolean\|hull` | enumeration of every variable in the cone (≤ 22: events, and for `split` the complement atoms), weights include p = 0 and p = 1 (for `split`, an atom and its event take opposite values); the hull is the subset-OR (zeta) transform over the droppable axes. No folding or polarity reasoning, so it checks the estimators independently. `--cut-sets` (hull only) lists the minimal cut sets with `-NAME` for complement atoms (`split`) or negative literals (`omega`: $\operatorname{MC}_L(g)$, the prime implicants of $\omega_L g$). | small models |
| `estimate --semantics boolean` | bit-parallel Monte Carlo, PCG64 seeded, 64 lanes per word; Binomial-position draws for p < 1/32, uniforms otherwise. The circuit is folded first (constants, aliases, structural hashing); a target that folds to a constant is reported exactly (`method: constant-folding`). | any size |
| `estimate --semantics hull` | two-stage estimator below | any size |

Hull estimator, per pass:

1. Sample the events (for `split`, an atom and its event are drawn once and
   complement each other) and evaluate $g$ and the coherent bound together:
   complemented gate inputs, and event literals that are not kept, replaced by
   TRUE (atoms and fixed literals are kept). Lanes with $g = 1$ are in the
   hull, lanes with coherent bound 0 are not.
2. Redraw the pass (saved generator state), gather the candidate lanes and run
   a Kleene (three-valued) evaluation in dual rail. Variables false in the lane
   are 0 and fixed events keep their value; true droppable variables reachable
   from the target only through an even number of complements are fixed to 1,
   only through an odd number to 0 (optimal for satisfiability, which drops
   p = 1 flags under a complement); true binate droppable events are free.
3. Lanes still undetermined (up to `--max-checks`) get an exact check on the
   residual circuit of undetermined nodes: repeated pure-literal fixing, then
   a truth table (≤ 16 free events), a BDD with a node budget
   (`--bdd-budget`), or a complete branching search.

With $N$ trials, $n_T$ lanes decided true, $n_C$ undetermined lanes of which
$m$ were checked and $h$ were in the hull, the estimate
$\hat P = (n_T + n_C h / m) / N$ is unbiased, and with $\pi_T = n_T/N$,
$\pi_C = n_C/N$, $f = h/m$,

$$\widehat{\mathrm{Var}}(\hat P) = \frac{\pi_T + f^2 \pi_C - \hat P^2}{N} + \frac{\pi_C^2 f (1 - f)}{m},$$

which is $\hat P(1-\hat P)/N$ when every undetermined lane is checked. The
result reports `literals`, `complemented_events`,
`complement_under_negation`, `max_initiators_per_cutset`, `estimate`, `se`,
`ci95`, the per-run bounds $\hat P(g) \le \hat P \le$ coherent bound, lane counts per stage, the
checked fraction, `lanes_per_second` of the exact check, residual sizes and
which decision procedure was used.

Results are deterministic for a given seed, trial count and `--memory-mib`
(which fixes the pass size). Trials are rounded up to a multiple of 64.

## CLI

```bash
python -m benchmarks.reference structure input/ftp/conformance/multi_file_project
python -m benchmarks.reference exact --semantics hull input/ftp/conformance/delete_term_flags
python -m benchmarks.reference exact --semantics boolean --override DEL=0 \
    input/ftp/conformance/delete_term_flags
python -m benchmarks.reference estimate --semantics hull --trials 1e6 --seed 1 \
    --max-checks 2000 --target SEQ-3 --json input/ftp/conformance/success_branch_delete_term
python -m benchmarks.reference exact --semantics hull --cut-sets \
    --target T2 input/ftp/conformance/process_multi_target          # {-B, C}, {-B, D}
python -m benchmarks.reference exact --semantics hull --literals positive \
    --target T2 input/ftp/conformance/process_multi_target          # plain hull
python -m benchmarks.reference exact --semantics hull --literals omega --cut-sets \
    input/ftp/conformance/complement_under_negation                 # warns; differs from split
python -m benchmarks.reference exact --semantics hull --max-initiators-per-cutset 1 \
    --cut-sets input/ftp/conformance/initiator_rule
```

`FILES` are `.ftp` files or directories (all `*.ftp`, sorted) read as one
model, in order; order matters for `first`/`last`. Without `--target`, the
targets are the defined `PROCESS` targets, else the roots. Exit status 1
means error diagnostics (printed to stderr; `--json` puts them in the document).

## Conformance fixtures (`input/ftp/conformance/`)

One directory per fixture, ≤ 20 events each, with `expected.json`
(`schema_version` 2): hand-written `description`, `covers`, `files` (project
order), optional `targets` and `variants` (`policy`, `overrides`,
`max_initiators_per_cutset`); computed `default_targets`, `structure`
(policy-independent counts; an event counts as I-tagged or at a value when
any of its import lines is), and per duplicate-import policy the expected
diagnostics (`severity`, `code`, `name`, `locations`) and, per target, the
exact `boolean`, `hull` (atom-split, the default), `hull_omega` and
`hull_positive` probabilities, `complemented_events` and
`complement_under_negation` (`results` is `null` when the policy is an error).
The expected values are in each fixture's `expected.json`. `hull` and
`hull_omega` are equal on every fixture except `complement_under_negation`.

| fixture | covers |
|---|---|
| `multi_file_project` | three files, cross-file gate references, separate IMPORT file |
| `process_multi_target` | PROCESS with three targets over two lines, non-target root, complemented event |
| `no_process` | no PROCESS, two roots, no header lines |
| `imports_tags_duplicates` | I tags, values 0 and 1, duplicated import |
| `initiator_rule` | two initiators in one cut set, p = 1 initiator flag; variant `max_initiators_per_cutset: 1` |
| `header_limit` | `**CHAR32`, `**DBNAME:`, `**FTITLE:`, `*XEQ`, LIMIT, no PROCESS |
| `success_branch_delete_term` | complemented gate references, SEQ = F ∧ ¬(S ∨ DEL) |
| `delete_term_flags` | DEL = two p = 1 flags; variants `DEL=0`, `FLAG-A=0` |
| `k_of_n_continuation` | k = 1, k = n, 1 < k < n, single-input gates, 564-character continuation line |
| `names_special` | names starting with digits, containing `/` or `--`, complemented event |
| `dialect_names_case` | `%`, `~` and other punctuation in names, names in another letter case, keywords and `I` flag in any case, CRLF |
| `dialect_values_layout` | value `-1` as 1, values `.5`, `5.E-1`, `1.0D-01`, `;` comments, unindented continuation, `MAXSIZE`, tokens after `ENDTREE` |
| `complement_under_negation` | an event complemented directly and under a negated gate (P1), an event complemented inside a negated gate (P4), a direct complement outside any negated gate (P3): the targets where `split`, `omega` and the plain hull differ |

The vendor tools list exactly the minimal
cut sets of `exact --semantics hull --cut-sets --duplicate-import last` above
each fixture's `LIMIT`, with `--max-initiators-per-cutset 1` (the tools apply
that rule) and, with the `I` tags removed, without it, as checked for #190
([RFC](rfc/monotone-hull-queries.md) §8.8–§8.11), including
`complement_under_negation`, where omega and the plain hull do not match them.
For that check
`multi_file_project` must be merged into one tree section: the tools stop
reading a concatenation at the first `ENDTREE`/`*XEQ` and treat the gates of
later files as undefined events. Check or regenerate the computed fields:

```bash
python -m benchmarks.reference.fixtures                   # check
python -m benchmarks.reference.fixtures --write [NAME...] # after editing fixtures
```

Fixtures named `invalid_*` are diagnostic-only: every policy has errors, so
`expected.json` records the diagnostics per policy (results `null`) and no
`default_targets` or `structure`. Vendor tools reject or misread each of
them as described in its `description`.

| fixture | input |
|---|---|
| `invalid_no_endtree` | gate lines followed by `PROCESS` |
| `invalid_import_without_header` | `header_limit` without the `IMPORT` line |
| `invalid_import_section_end` | records after a header line and after `LIMIT` |
| `invalid_undefined_event` | an event referenced but not imported |
| `invalid_second_tree_section` | gate lines after `ENDTREE` |

`tests/python/test_reference_estimators.py` checks the fixtures (the
diagnostics of the `invalid_*` fixtures are also written out by hand in the
test), closed-form values and minimal cut sets for several of them, the
initiator rule on every fixture, Boolean and hull estimates (all three literal
modes) within 4 standard errors, the per-lane hull check against the exact
closure (truth table, BDD and search paths), brute force on random projects
(exact values, cut sets, per-lane check and estimates for all three modes,
with complements inside and outside negated gates) and random circuits
(per-lane check and bounds for every kind of significant literal), the atom
sampler's coupling, the `complement-under-negation` warning, the parser rules
and their diagnostics, seed determinism and the CLI.

## Private models

When `FUZZYBITS_PRIVATE_FIXTURES_DIR` is set, the `private` tests check every
`ftp/<MODEL>/` directory that has `<MODEL>.card.json`: the card's structure
counts, and each variant (`semantics`, `overrides`, `policy`, `expected`)
within 4 combined standard errors (Boolean: `FUZZYBITS_PRIVATE_TRIALS`,
default 2^22; hull: 2^18 trials, at most 400 checked lanes, default literal
mode). A variant's initiator rule is its `max_initiators_per_cutset`; a
variant that states a rule only otherwise (`extra_delete_term`) is skipped, as
is one that needs a file edit. A policy may carry a comment after its keyword
(`last (...)`). Variants with only an observed value are reported, not
asserted. Output is pass/fail and aggregates only: no
identifiers, per-event values or card values (#38).
`scripts/dev/ws.sh --private` copies the directory to `/private` in the
workspace, and `scripts/ci/docker-toolchain-run.sh` mounts it read-only there;
both pass `FUZZYBITS_PRIVATE_FIXTURES_DIR=/private`.

```bash
scripts/dev/ws.sh run <ws> --private=extern/private-fixtures --tail 40 -- \
  'pytest tests/python/test_reference_estimators.py -m private -s'
```

The fixtures are the private submodule `extern/private-fixtures` (see CONTRIBUTING.md, "Private fixtures"). CI
never fetches it.
