# The ANARCII method

immunum can number a sequence in two ways, chosen per annotator with `method`:

- `alignment` (the default): the sequence is aligned to immunum's own consensus profiles, as
  [Confidence](../concepts.md#confidence) describes.
- The `anarcii_*` methods: a port of an ANARCII model numbers it, with ANARCII's own rules
  applied after the model, so it refuses a sequence exactly when the ANARCII package does.
  ANARCII, from the Oxford Protein Informatics Group, is a small transformer that reads a
  sequence and writes an IMGT position for every residue. immunum runs its models with the same
  weights as the Python package, on the CPU, through the [Burn](https://burn.dev) library.
- The `burn_*` methods: the same models, used only to align the sequence. immunum then applies
  its numbering rules and its `min_confidence`, as it does after its own alignment.
- The `nat` method: immunum's own single-pass model, trained on the corpus in `data/` from the
  ANARCII teachers' labelings. One encoder pass labels every residue and two tail slots at
  once — the chain it numbers as, and the species it saw — and the numbering is read off with a
  Viterbi that forbids the IMGT numbers from decreasing, so a numbering can never step
  backwards. The chains the annotator was built with are infilled into the chain call: the
  model can only call one of them, so it cannot disagree with the annotator's chain
  configuration.

The models come in antibody, TCR and VNAR (``shark'') variants, each in ANARCII's
"accuracy" and "speed" modes where it ships one (there is no VNAR speed model):

| Method | Model | Chains |
|---|---|---|
| `anarcii_antibody`, `burn_antibody` | antibody "accuracy" | IGH, IGK, IGL |
| `anarcii_antibody_speed`, `burn_antibody_speed` | antibody "speed" | IGH, IGK, IGL |
| `anarcii_tcr`, `burn_tcr` | TCR "accuracy" | TRA, TRB, TRG, TRD |
| `anarcii_tcr_speed`, `burn_tcr_speed` | TCR "speed" | TRA, TRB, TRG, TRD |
| `anarcii_vnar`, `burn_vnar` | VNAR ("shark") | IGH |
| `nat` | the single-pass model | IGH, IGK, IGL, TRA, TRB, TRG, TRD |

`anarcii`, `anarcii_legacy` and `burn` are aliases of `anarcii_antibody`,
`anarcii_antibody` and `burn_antibody`.

All of them produce IMGT positions, and the other schemes are derived from them the same way,
so `scheme`, segmentation and the region boundaries work as before whichever method you choose.

## Enabling it

| Interface | How |
|---|---|
| Rust | `cargo add immunum --features anarcii`. The feature is off by default. It needs Rust 1.95 or newer, where the rest of immunum needs 1.89 |
| Python | Nothing to install: the package on PyPI is built with the feature. Pass `method="anarcii_antibody"` |
| Polars | The same package, so `method="anarcii_antibody"` on an expression, or an `Annotator` built with it |
| Command line | `--method anarcii_antibody`. `pip install immunum` installs a command that has it; from source, build with `cargo install immunum --features anarcii` |

In a build without the feature, asking for the method is a setup mistake with the kind
`method_unavailable`.

**Unoptimised builds on ARM64.** The model runs on Burn's `flex` backend, which uses a
matrix-multiplication crate that compiles ARM half-precision instructions. In an unoptimised
build on a processor without half-precision arithmetic, the assembler rejects them. immunum's
own `Cargo.toml` compiles that crate optimised in debug builds, which avoids it. A project that
depends on immunum needs the same lines in its own `Cargo.toml` to build unoptimised on such a
machine:

```toml
[profile.dev.package.gemm-f16]
opt-level = 3
```

Optimised builds are not affected, and the Python package and the `immunum` command it installs
are built optimised.

## Using it

```python
from immunum import Annotator

heavy = "QVTLKESGPTLVKPTQTLTLTCTFSGFSLRTSRVGVSWIRQPPGKALEWLAHIYWDDDKRYNPSLKSRLTISKDTSKNQVVLTMTNMDPVDTATYYCARRGFYGRKYEVNHFDYWGQGTTVTVSS"

annotator = Annotator(chains=["ig"], scheme="imgt", method="anarcii_antibody")
result = annotator.number(heavy)
assert result.chain == "H"
print(result.numbering["111A"], result.numbering["112A"])  # R E

# Residues around the chain are left out, as with alignment
padded = annotator.number("MMMM" + heavy + "KKKK")
assert (padded.chain, padded.query_start, padded.query_end) == ("H", 4, 128)
```

```rust
use immunum::{Annotator, Chain, Method, Scheme};

let chains = [Chain::IGH, Chain::IGK, Chain::IGL];
let annotator = Annotator::with_method(&chains, Scheme::Kabat, None, Method::AnarciiAntibody)?;
let result = annotator.number(sequence)?;
```

```bash
immunum number --method anarcii_antibody sequences.fasta
```

```python
import polars as pl
import immunum.polars as imp

heavy = "QVTLKESGPTLVKPTQTLTLTCTFSGFSLRTSRVGVSWIRQPPGKALEWLAHIYWDDDKRYNPSLKSRLTISKDTSKNQVVLTMTNMDPVDTATYYCARRGFYGRKYEVNHFDYWGQGTTVTVSS"
df = pl.DataFrame({"sequence": [heavy]}).select(
    imp.number("sequence", chains=["ig"], scheme="imgt", method="anarcii_antibody").alias("numbered")
)
assert df["numbered"].struct.field("chain")[0] == "H"
```

The method name is case-insensitive everywhere.

## How it differs from alignment

**Only its checkpoint's chains.** The antibody models number heavy, kappa and lambda chains,
the TCR models the TRA, TRB, TRG and TRD chains, and the VNAR model heavy chains. An annotator
that combines a method with a chain outside its set is a setup mistake with the kind
`unsupported_method_chain`.

**At most 200 residues.** The model reads a sequence of up to 200 residues. A longer sequence
is not numbered and gets `sequence_too_long`; alignment has no such limit within its 10,000
residues. This also applies to each part the domain search looks at, so a construct longer than
200 residues gets `sequence_too_long` from `number_domains` and `segment_domains` too, where
alignment would find its domains one by one.

**The chain is the model's call.** The model says which chain a sequence is (heavy, kappa or
lambda for an antibody model; alpha, beta, gamma or delta for a TCR model; heavy for the VNAR
model). If that chain is not among the annotator's `chains`, the sequence gets `chain_mismatch`
instead of being numbered as another chain.

**Confidence means something else.** With these methods it is the model's own score divided by
30, and no higher than 1. The score is the mean of the model's top logit over the residues it
numbered, so it says how sure the model was, not how typical the sequence is. Most antibody
chains score above 30 and get a confidence of 1.0.

With the `burn_*` methods, `min_confidence` applies to that confidence as it does to alignment.
A sequence the model is unsure about is refused when its confidence is below it, and numbered
when it is not:

```python
from immunum import Annotator

gfp = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNFNSHNV"

strict = Annotator(chains=["ig"], scheme="imgt", method="burn_antibody")
print(strict.number(gfp).error_kind)  # low_confidence

lenient = Annotator(chains=["ig"], scheme="imgt", min_confidence=0.0, method="burn_antibody")
print(round(lenient.number(gfp).confidence, 3))  # 0.414
```

The `anarcii_*` methods keep ANARCII's own rule instead. Each refuses every sequence whose
score is below its model's cut-off — 15 for the antibody models (a confidence of 0.5), 25 for
the TCR models (0.833) and 24 for the VNAR model (0.8) — whatever `min_confidence` is, and its
`error` carries the model's reason and score:

```python
from immunum import Annotator

gfp = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNFNSHNV"

legacy = Annotator(chains=["ig"], scheme="imgt", min_confidence=0.0, method="anarcii_legacy")
result = legacy.number(gfp)  # "anarcii_legacy" is an alias of "anarcii_antibody"
print(result.error_kind)  # low_confidence
print(result.error)  # the anarcii model did not number the sequence: Score less than cut off. (score 12.42)
```

**Lower case and unusual letters.** The model reads the 20 standard amino acids and `X`. Any
other letter is read as `X`, as it is by alignment.

## Threads

One numbering always runs on one thread. Burn's own threading is switched off in immunum's
build, and the annotator starts no threads, whether it is called from Rust, from Python or
from the command line. To number many sequences in parallel, use the Polars expressions:
Polars runs one numbering per worker thread of its own thread pool, and nothing else decides
the parallelism.

## On the GPU

Add `:gpu` to the name of an `anarcii_*` or `burn_*` method (`"anarcii_antibody:gpu"`, `"burn_vnar:gpu"`) to run its
model on the GPU: the first of CUDA, Metal, ROCm and Vulkan that the build has (the Python package is built with
Metal). It is never chosen automatically; without the suffix the models run on the CPU. Without a GPU backend or a GPU
the `Annotator` raises `immunum.Error` with kind `device_unavailable` when it is built, before any sequence is
numbered. A Polars expression raises the same error for a `:gpu` method: its rows already run in parallel on the
cores, where a GPU does not help.

A GPU is slow for one sequence at a time (every decoding step launches many small kernels) and fast for many together,
so number a list with `Annotator.number_many`, which exists only for the `:gpu` methods:

```python
annotator = Annotator(chains=["ig"], scheme="imgt", method="anarcii_antibody:gpu")
results = annotator.number_many(sequences)
```

`number_many` sorts the sequences by length, pads each batch (up to 256) to its longest
sequence and hides the padding from the attention, so every sequence gets the numbering it gets alone. The confidence
can differ in the last digits, as the GPU adds floats in another order.

Measured on an Apple GPU (Metal), `anarcii_antibody`, one heavy chain at a time versus a list: 110 ms per sequence
with `number` on the GPU, 9 ms in a list of 16, 5 ms in 64 and 3.5 ms in 256, against 12 ms per sequence for `number` on
the CPU. Timings on a shared machine are noisy.

There is no `number_many` on the CPU: any other method raises `immunum.Error` (kind `number_many_needs_gpu`) before
numbering anything. For one sequence use `number`; for many sequences on the CPU use the Polars expression
(`immunum.polars.number`), which runs the rows in parallel on every core.

### The `nat` model

Plain `nat` (and its synonym `nat:cpu`) always runs on the CPU, even in a build with a GPU backend. `"nat:gpu"` is the
explicit GPU method: the same rules apply (an error when there is no GPU, refused by a Polars expression even when
there is one). `Annotator.number_many` of `nat:gpu` batches the `nat` model: the sequences are sorted by length and
padded with `<PAD>` to one width in batches of up to 256 (the width rounded up to a multiple of 8 and the rows to a
power of two), the padded keys are masked in the encoder's self-attention, and each row keeps its two
slot tokens (chain, species) right after its own `<EOS>`. One forward pass and one read-back of the logits serve a
whole batch; every row then goes through the same chain and species calls, Viterbi and post-processing it does alone.

## Speed

On one core of an ARM64 machine (6 cores available to the process for the Polars rows), in an
optimised build, numbering 200 sequences per family one at a time through Python
(`task benchmark-models-speed`):

| Method | Native, ms/sequence | Through Polars, ms/sequence |
|---|---|---|
| Alignment (antibody reads) | 0.30 | |
| `burn_antibody` | 10.2 | 2.6 |
| `burn_antibody_speed` | 5.2 | 1.3 |
| `burn_tcr` | 9.6 | 2.7 |
| `burn_tcr_speed` | 5.0 | 1.3 |
| `burn_vnar` | 12.9 | 3.4 |

The speed models have one transformer layer where the accuracy models have two, and take about
half the time. The VNAR sequences are longer (about 140 residues), so its per-sequence time is
higher. The `anarcii_*` methods take the same time as their `burn_*` counterparts; the only
difference is the score check after the model. A model's first call also loads it into memory,
which took between 12 and 20 ms.

Against the ANARCII Python package on one core, per sequence
(`task benchmark-models-package`; the package side numbered 5 sequences one at a time, and
200 in batches of 32):

| Checkpoint | Package, one at a time | Package, batches of 32 | immunum, one at a time |
|---|---|---|---|
| Antibody accuracy | 148 ms | 29 ms | 10.5 ms |
| Antibody speed | 81 ms | 15 ms | 5.5 ms |
| TCR accuracy | 156 ms | 27 ms | 10.4 ms |
| TCR speed | 86 ms | 13 ms | 5.5 ms |
| VNAR | 216 ms | 40 ms | 13.9 ms |

Numbering one sequence at a time, as immunum does, it is roughly 13 to 16 times faster than
the package doing the same — the package loads its model again on every `number` call — and
about 2.4 to 2.9 times faster than the package numbering in batches of 32, which is the
comparison against its intended use. The model methods are roughly 20 to 35 times slower than
alignment per sequence.

These figures are from one shared machine and are indicative only. `task benchmark-anarcii`
measures the antibody methods against each other with Criterion, `task
benchmark-anarcii-comparison` sets the antibody accuracy methods against the ANARCII package,
and `task benchmark-models-speed` and `task benchmark-models-package` repeat the tables above.

## Accuracy

Alignment and the model methods were measured against the reference numberings in
`fixtures/validation`, under IMGT, with the comparison immunum's own validation uses: a residue
is right when it gets the position the reference gives it, and a sequence is numbered exactly
when every one of its residues is right. The model side uses the `burn_*` methods at
`min_confidence=0`, so that every sequence the model numbers is compared.

Antibodies:

| Chain | Sequences | Residues with the right position: alignment | Residues with the right position: model | Sequences numbered exactly: alignment | Sequences numbered exactly: model |
|---|---|---|---|---|---|
| Heavy | 2,452 | 99.9986% | 99.9976% | 99.88% | 99.96% |
| Kappa | 1,485 | 99.9901% | 99.9988% | 99.73% | 99.87% |
| Lambda | 371 | 99.9901% | 100% | 99.46% | 100% |
| All | 4,308 | 99.9952% | 99.9982% | 99.79% | 99.93% |

The antibody speed model gets 99.9833% of residues right and numbers 99.68% of sequences
exactly. Alignment and the accuracy model number 4,299 of the 4,308 sequences identically.
Where they differ, the model matches the reference on 7 sequences (three with the difference in
FR1, three in FR3 and one in FR4), alignment matches it on 1 (in CDR2), and neither matches it
on 1 (in FR1).

TCR chains (the reference numberings are `tcr_{A,B,G,D}_imgt.csv`; alignment at its default
`min_confidence` returns an error for 111 of these sequences, which counts against it here):

| Chain | Sequences | Residues right: alignment | Residues right: accuracy model | Residues right: speed model | Exactly: alignment | Exactly: accuracy model | Exactly: speed model |
|---|---|---|---|---|---|---|---|
| Alpha | 865 | 91.04% | 99.17% | 98.96% | 86.59% | 89.25% | 84.62% |
| Beta | 934 | 96.20% | 99.55% | 97.70% | 95.50% | 97.86% | 95.93% |
| Gamma | 25 | 99.93% | 97.43% | 92.18% | 96.00% | 28.00% | 24.00% |
| Delta | 23 | 100% | 92.91% | 92.91% | 100% | 0.00% | 0.00% |
| All | 1,847 | 93.90% | 99.26% | 98.15% | 91.39% | 91.66% | 88.47% |

For gamma and delta chains the model numbers most residues as the reference does but differs
somewhere in most sequences; that is the ANARCII package's own numbering — immunum's TCR models
were verified to give the package's numbering on every gamma and delta validation sequence —
whereas alignment agrees with this reference almost completely. For alpha chains the accuracy
model is ahead of alignment on residues right (99.17% against 91.04%) and on sequences numbered
exactly (89.25% against 86.59%).

VNAR has no independent reference numbering. Against ANARCII's own expected output for its 22
`shark_check` sequences (`fixtures/validation/vnar_imgt.csv`), the VNAR model matches every
residue of every sequence. Alignment refuses 20 of the 22 at its default `min_confidence`.

The antibody reference is the numbering that ANARCI and antpack agree on, and immunum's alignment
was developed and checked against it, which works in alignment's favour. Only IMGT was measured.
`task benchmark-anarcii-accuracy` repeats the measurements.

## Agreement with ANARCII

The ports are checked against the ANARCII Python package: chain, every IMGT position including
insertion letters, the residues that belong to the chain, and the score within 0.01. On all
4,308 antibody sequences the two give the same chain, positions and residues, and the 17,232
residues at the conserved positions 23, 41, 104 and 118 are the same. For the TCR and VNAR
models and the speed variants, `fixtures/anarcii_tcr_golden.jsonl`,
`fixtures/anarcii_vnar_golden.jsonl`, `fixtures/anarcii_antibody_speed_golden.jsonl` and
`fixtures/anarcii_tcr_speed_golden.jsonl` hold what the package produced for a small set
including truncated and padded chains, and `scripts/anarcii_golden.py --model <name>` writes
them. `task test-anarcii` runs the comparisons on those sets, and its ignored `full_scale`
test on every antibody in the validation data once the script has written them with `--full`.

## Weights and licence

The models' weights are those ANARCII publishes, taken from its repository at commit `785a131`,
and immunum redistributes them under ANARCII's BSD-3-Clause licence. They are embedded in the
binary: nothing is downloaded at run time. The notice is in `resources/anarcii/LICENSE-ANARCII`
in the source distribution, and `scripts/export_anarcii_weights.py` converts the checkpoint.

## Timings against the ANARCII package

10,000 reads (`fixtures/SRR_HKL_10k.fasta`), best of two runs (one for the slowest rows). Polars rows use all cores;
`number()` loop rows call `Annotator.number` once per sequence; `number_many` exists for the explicit `:gpu` methods
only. Measured with the weights above (`min_confidence=0`). The cpu and Metal rows ran on an Apple M5 (10 cores); the
CUDA rows ran on a different machine, an NVIDIA RTX PRO 4500 Blackwell with 8 CPU cores.
CUDA rows with a larger batch were measured once, in a separate sweep, on the all-chains reads only; 8,192 is the
largest power of two that ran for nat and the port (one batch of all 10,000 reads fails), and 2,048 the largest tried for
the original package.

Speed improvement is the time of the original ANARCII package at its default batch of 32 on the same kind of hardware (CPU
or GPU) divided by the row's time; CPU rows are compared with the package on the CPU and CUDA rows with the package on
CUDA. Metal rows have no baseline (the package was not run on Metal) and show n/a.

All 7 chains' reads (the port numbers antibody chains):

| Engine | Model | Hardware | Time | Sequences per second | Speed improvement |
|---|---|---|---|---|---|
| polars | anarcii port | cpu | 19.38 s | 516 | 5.1x |
| python (`number()` loop) | anarcii port | cpu | 87.71 s | 114 | 1.1x |
| python (`number_many`) | anarcii port | gpu (Metal) | 14.25 s | 702 | n/a |
| python (`number_many`, batch 256, the default) | anarcii port | gpu (CUDA) | 6.35 s | 1,574 | 12.4x |
| python (`number_many`, batch 8,192) | anarcii port | gpu (CUDA) | 3.27 s | 3,058 | 24.1x |
| python, original package (batch 32) | anarcii original | cpu | 97.94 s | 102 | 1.0x (baseline) |
| python, original package (batch 32) | anarcii original | gpu (CUDA) | 78.93 s | 127 | 1.0x (baseline) |
| python, original package (batch 128) | anarcii original | gpu (CUDA) | 21.98 s | 455 | 3.6x |
| python, original package (batch 2,048) | anarcii original | gpu (CUDA) | 8.29 s | 1,206 | 9.5x |

IGH only (the 4,878 heavy reads tiled to 10,000):

| Engine | Model | Hardware | Time | Sequences per second | Speed improvement |
|---|---|---|---|---|---|
| polars | anarcii port | cpu | 23.39 s | 428 | 5.1x |
| python (`number()` loop) | anarcii port | cpu | 104.07 s | 96 | 1.2x |
| python (`number_many`) | anarcii port | gpu (Metal) | 17.02 s | 588 | n/a |
| python (`number_many`, batch 256, the default) | anarcii port | gpu (CUDA) | 6.09 s | 1,642 | 13.6x |
| python, original package (batch 32) | anarcii original | cpu | 120.27 s | 83 | 1.0x (baseline) |
| python, original package (batch 32) | anarcii original | gpu (CUDA) | 82.84 s | 121 | 1.0x (baseline) |
| python, original package (batch 128) | anarcii original | gpu (CUDA) | 22.98 s | 435 | 3.6x |
