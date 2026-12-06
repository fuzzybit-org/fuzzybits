fuzzybits
=========

fuzzybits estimates the probability of a fault-tree top event in an
OpenPSA MEF model by Monte Carlo. It compiles the model's logic once
into a Boolean circuit, packs 64 independent trials into each 64-bit
word, evaluates the gates with bitwise instructions on a CPU, an
NVIDIA or AMD GPU, or an Apple Silicon GPU, and reports the estimate with a
95% confidence interval.
No cut sets are generated and nothing is truncated or bounded. The
cost is that, for a fixed relative error, the number of trials grows
as 1/p.

Status: alpha (0.18.7). An OpenPSA MEF compile writes one target query
(the top gate of the first fault tree, or the gate named with
--target) and one query per --watch name under it; a CAFTA FTP compile
writes queries per target, query kind and initiating event (see
docs/ftp-input.md). Event-tree sequences and end states are not
compiled ([#92](https://github.com/fuzzybit-org/fuzzybits/issues/92)).


When to use it, and when not
----------------------------

If a BDD, or a cut-set tool with an upper bound, finishes on your
model, use it: the answer is exact or bounded, and on most published
fault trees it is fast. fuzzybits is for models where those methods
run out of memory or time, or where you want the only error in the
answer to be a stated sampling error rather than an unreported
truncation error.

Example: nus9601 from the Aralia set (1,567 basic events; exact
p = $9.94 \times 10^{-6}$, the dataset's reference: docs/benchmarks.md). SCRAM's
BDD and ZBDD run out of memory on it. fuzzybits estimates it to ±6%
(95%) with $10^8$ trials: in the published benchmark of release v0.18.6
on a Tesla V100S, 100,663,296 trials gave 991 hits
($9.84 \times 10^{-6}$) in 0.58 s of GPU kernel time (metric
gpu_total_ms; the published results are linked under Accuracy).

It is not the right tool for very rare events. For a fixed
relative error the number of trials grows as 1/p (see How many
trials): p = $10^{-8}$ to ±10% needs about $4 \times 10^{10}$ trials, and four Aralia
models with p between $1.4 \times 10^{-8}$ and $1.1 \times 10^{-13}$ are infeasible at the
$10^8$-trial cap (see Accuracy). Exact module collapse
([#21](https://github.com/fuzzybit-org/fuzzybits/issues/21)) is not
implemented, and importance sampling
([#6](https://github.com/fuzzybit-org/fuzzybits/issues/6)) is not
scheduled.


Install
-------

    pip install fuzzybits

Python versions and platforms: docs/releasing.md (Limits). What each
wheel bundles, and what a GPU needs: docs/python.md. On Linux, an
NVIDIA GPU needs only the driver. AMD GPUs run through HIP and need the
ROCm 7 user space, from 0.18.7 on.
On Apple Silicon, the GPU is supported through Metal.
Running more than one pass per step on Metal (fuzzybits-server's
FUZZYBITS_PASSES_PER_STEP above 1) can return wrong counts
([#171](https://github.com/fuzzybit-org/fuzzybits/issues/171)).
On Intel Macs, sampling runs on the CPU.
There is no Windows wheel on PyPI
([#101](https://github.com/fuzzybit-org/fuzzybits/issues/101)).


Command line
------------

Compile the model once, then sample it:

    fzb compile model.xml -o model.pcfb
    fzb run model.pcfb --trials 1e8

The result is one line per query: name, estimate, 95% confidence
interval, number of trials and number of hits. For
input/Aralia/chinese.xml from this repository the line looks like
this (illustrative digits):

    r1  1.17652615e-03  [1.16982950e-03, 1.18322280e-03]  n=100663296  hits=118433

The exact top-event probability of this model, from a BDD, is
$1.17058 \times 10^{-3}$. The trial count is rounded up to whole sampling passes.
A release prints the same line for the same model and trial count; the
digits change when a release changes the random stream (CHANGELOG.md).

CAFTA FTP projects compile the same way, from files or a directory:

    fzb compile project_dir/ -o model.pcfb

Every FTP target is a probability query, which `fzb run` samples. `--kind hull` asks for the
monotone hull instead, which `fzb run` refuses (`pcfb.unsupported-query-kind`); see docs/ftp-input.md.

fzb compile expands common-cause failure groups by default; add --no-ccf
to leave them out. --target and --watch repeat, and --target @FILE reads
one name per line (OpenPSA/MEF and nombrilo input take one target). Add
--backend cuda, --backend hip or --backend metal to fzb run to use an
NVIDIA, AMD or Apple Silicon GPU (--backend omp for the CPU), or --json for machine-readable
output. fzb <command> --help lists the options of a command.


Web UI
------

Put your .xml models in a folder, install the server and start it:

    pip install 'fuzzybits[server]'
    fzb serve --data-dir ./models --open

--open opens http://localhost:8000 in your browser; pick a model and
start sampling. fzb serve is described in docs/python.md, and the
server in tools/server/README.md.
The Benchmarks tab (http://localhost:8000/benchmarks) plots published
release-vs-develop history; see docs/benchmarks.md.

Or run the same server with Docker, no Python needed:

    docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/models:/data:ro" \
        ghcr.io/fuzzybit-org/fuzzybits-server:v0.18.7

For an NVIDIA GPU, add --gpus all (this needs the NVIDIA Container
Toolkit); the server then picks CUDA, and -e FUZZYBITS_BACKEND=cuda
forces it.

To try the example models that come with this repository:

    git clone https://github.com/fuzzybit-org/fuzzybits.git
    cd fuzzybits
    docker compose up -d

docker-compose.yml publishes port 8000 on all network interfaces, not
only on 127.0.0.1 as the docker run line above does, and the server
has no authentication.


How it works
------------

<img src="docs/assets/pra.png" width="600" alt="An event tree with functional events X, Y and Z and five end states, above the three fault trees that define X, Y and Z from basic events A to F">

A small PRA model: an initiating event I, an event tree with
functional events X, Y and Z, and the three fault trees that define
them from six basic events A to F:

    X = (A or not B) and (not A or (B and not C))
    Y = C and not (D or E)
    Z = at least 2 of {A and C, D and E, not F}

A primed letter (X') means that event did not occur, so the five
sequences are X·Y·Z, X·Y·Z', X·Y', X'·Z and X'·Z'. Basic events are
shared between fault trees, and the branches where an event does not
occur put negations into the sequence logic.

<img src="docs/assets/pc.png" width="800" alt="The same model as a layered circuit: samplers for A to F, gate layers, one AND per sequence, and a tally per sequence">

The same model compiled into one circuit. The first layer samples the
basic events: a counter-based generator (Philox-4x32-10) and each
event's probability fill one 64-bit word with 64 independent trials.
Each later layer applies one operation per word: & and | for AND and
OR gates, ~ on negated (dotted) inputs, and for the 2-of-3 gate Z a
count of true inputs at each bit position, compared with 2. The last
layer forms each sequence as an AND of X, Y, Z or their complements,
and the tallies count set bits. Each shaded box is one kernel launch.
Every basic event is sampled once per trial and every gate is
evaluated once, however many places use it.

Eight of the 64 trials in a word, for X1 = A or not B:

    A          1 0 0 1 0 0 0 1      (1 = failed in that trial)
    B          0 1 0 1 1 0 0 0
    A | ~B     1 0 1 1 0 1 1 1

The initiating event is not sampled. The tallies estimate the
conditional probabilities P(sequence | I), and a sequence frequency is
Fr(I) · P(sequence | I). fzb does not compile the event-tree part
([#92](https://github.com/fuzzybit-org/fuzzybits/issues/92)): one
compile takes one fault-tree top, such as X, Y or Z here, as its
target, and --watch adds gates under it.

After n trials, a node that was true in h of them has the estimate
p = h/n, and fzb prints the interval $p \pm 1.96\sqrt{p(1 - p)/n}$.


How many trials
---------------

To estimate a probability p to within ±d·p at 95% confidence takes
about $n = 1.96^2 \cdot (1 - p) / (d^2 \cdot p)$ trials:

| p         | ±10%               | ±1%                |
|-----------|--------------------|--------------------|
| $10^{-2}$ | $3.8 \times 10^4$  | $3.8 \times 10^6$  |
| $10^{-4}$ | $3.8 \times 10^6$  | $3.8 \times 10^8$  |
| $10^{-6}$ | $3.8 \times 10^8$  | $3.8 \times 10^{10}$ |
| $10^{-8}$ | $3.8 \times 10^{10}$ | $3.8 \times 10^{12}$ |

The time per trial depends on the model and the device. In the
published benchmark of release v0.18.6 on a Tesla V100S, das9701 (267
basic events, 2,226 gates) ran 100,663,296 trials in 0.20 s of GPU
kernel time (gpu_total_ms), about $5 \times 10^8$ trials/s. At that
rate p = $10^{-6}$ to ±10% takes about 0.8 s, and p = $10^{-8}$ to ±1%
about 2 hours. The sampling times of the benchmark's performance
models, per release and device, are in the published results (see
Accuracy; method in docs/benchmarks.md).


Accuracy
--------

Each release, and each pull request in this repository that changes
the engine, runs all 43 Aralia fault trees and compares every estimate
with the exact top-event probability (from a BDD; for nus9601, the
dataset's recorded reference). The pass rule, and how models too rare for the
$10^8$-trial cap are reported, are in docs/benchmarks.md (Trial counts
and power rule).

Published release runs on CPU, V100S and RTX 3070, from 0.17.1 to
0.18.6, have 38 passes, one low-power pass (isp9607) and four
infeasible models (das9204, das9205, das9209, edf9206). Every run,
including failed ones:
https://fuzzybit-org.github.io/fuzzybits/bench/v1/index.json


Limits
------

- Basic-event probabilities are point values (the mean, where the
  model gives a distribution). The interval covers Monte Carlo
  sampling error only; it is not an uncertainty interval on the
  model's parameters.
- The interval is the normal approximation. With few hits it is too
  narrow, and with no hits it is [0, 0], so check the hit count.
- Probabilities are sampled through 64-bit thresholds $\lfloor p \cdot 2^{64} \rfloor$:
  each is rounded down by less than $2^{-64}$, and every $p \ge 2^{-64}$ is sampled at a
  nonzero rate ([#17](https://github.com/fuzzybit-org/fuzzybits/issues/17)).
- Results are deterministic for a given model and trial count.
  --seed takes only its default, 372
  ([#65](https://github.com/fuzzybit-org/fuzzybits/issues/65)), so
  repeated runs are not independent replications.
- Basic events are sampled independently. Dependence comes only from
  events shared in the logic and from common-cause groups expanded
  unless --no-ccf is given.


Status
------

| Feature                                                         | State     |
|-----------------------------------------------------------------|-----------|
| Fault-tree top event, or any gate with --target                 | yes       |
| k-of-n and XOR gates without expansion                          | yes; --no-kn, --no-xor expand them |
| Common-cause groups: beta-factor, MGL, alpha-factor, phi-factor | yes, expanded by default; --no-ccf disables |
| CPU (OpenMP), NVIDIA GPU (CUDA) and Apple Silicon GPU (Metal)   | yes; Metal with several passes per step: [#171](https://github.com/fuzzybit-org/fuzzybits/issues/171) |
| AMD GPU (HIP, ROCm 7)                                           | yes, from 0.18.7 |
| Probabilities below $2^{-32}$, down to $2^{-64}$                | yes ([#17](https://github.com/fuzzybit-org/fuzzybits/issues/17)) |
| Event-tree sequences and end states in one pass                 | not yet ([#92](https://github.com/fuzzybit-org/fuzzybits/issues/92)) |
| Probabilities of named gates, with --watch                      | yes       |
| Probabilities of every gate at once                             | not yet ([#96](https://github.com/fuzzybit-org/fuzzybits/issues/96)) |
| Importance measures (Birnbaum, Fussell–Vesely, RAW, RRW)        | not yet   |
| Importance sampling for rare events                             | not scheduled ([#6](https://github.com/fuzzybit-org/fuzzybits/issues/6)) |
| User-set random seed                                            | not yet ([#65](https://github.com/fuzzybit-org/fuzzybits/issues/65)) |


Background
----------

fuzzybits is a fork of SCRAM by Olzhas Rakhimov
(https://github.com/rakhimov/scram) and uses its OpenPSA MEF reader,
preprocessor and common-cause expansion. Monte Carlo evaluation of
fault trees and bit-parallel logic simulation, with many input
patterns in one machine word, are long-established techniques.
fuzzybits combines them with k-of-n gates evaluated by per-bit
counters instead of expansion into AND/OR, preprocessing that keeps
k-of-n and XOR gates intact instead of producing the normal forms that
BDD and cut-set algorithms need, and SYCL kernels (AdaptiveCpp) that
run the same code on CPUs and GPUs.

Here "PDAG" and "probabilistic circuit" mean a Boolean circuit whose
inputs are independent Bernoulli variables. In the tractable-inference
literature, a probabilistic circuit also has properties such as
decomposability and determinism that make exact inference cheap.
fuzzybits does not need them, because it samples instead of computing
probabilities exactly.

The method, its estimators and the original benchmarks are described
in A. Earthperson, "A Data-Parallel, Hardware-Accelerated Monte Carlo
Framework for Quantifying Risk using Probabilistic Circuits", PhD
dissertation, North Carolina State University, 2025.


More
----

- Documentation index: docs/README.md
- Contributing, building and testing: CONTRIBUTING.md
- Converting nombrilo circuit files to and from .pcfb: docs/nombrilo.md
- Benchmark dataset, harness and CI gates: docs/benchmarks.md
- Questions and bug reports: https://github.com/fuzzybit-org/fuzzybits/issues
- License: AGPL-3.0 (see LICENSE). fuzzybits is derived from SCRAM by
  Olzhas Rakhimov (https://github.com/rakhimov/scram).
