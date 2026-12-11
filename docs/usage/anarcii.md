# The ANARCII method

immunum can number a sequence in two ways, chosen per annotator with `method`:

- `alignment` (the default): the sequence is aligned to immunum's own consensus profiles, as
  [Confidence](../concepts.md#confidence) describes.
- `anarcii`: a port of the ANARCII model numbers it. ANARCII, from the Oxford Protein
  Informatics Group, is a small transformer that reads a sequence and writes an IMGT position
  for every residue. immunum runs the antibody model of its "accuracy" mode with the same weights
  as the Python package, on the CPU, through the [Burn](https://burn.dev) library.
- `anarcii_legacy`: the same model, with ANARCII's own rules applied after it, so that it
  refuses a sequence exactly when the ANARCII package refuses it.

Both produce IMGT positions, and the other schemes are derived from them the same way, so
`scheme`, segmentation and the region boundaries work as before whichever method you choose.
With `anarcii`, the model only aligns the sequence: immunum then applies its numbering rules
and its `min_confidence`, as it does after its own alignment.

## Enabling it

| Interface | How |
|---|---|
| Rust | `cargo add immunum --features anarcii`. The feature is off by default. It needs Rust 1.95 or newer, where the rest of immunum needs 1.89 |
| Python | Nothing to install: the package on PyPI is built with the feature. Pass `method="anarcii"` |
| Polars | The same package, so `method="anarcii"` on an expression, or an `Annotator` built with it |
| Command line | `--method anarcii`. `pip install immunum` installs a command that has it; from source, build with `cargo install immunum --features anarcii` |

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

annotator = Annotator(chains=["ig"], scheme="imgt", method="anarcii")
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
let annotator = Annotator::with_method(&chains, Scheme::Kabat, None, Method::Anarcii)?;
let result = annotator.number(sequence)?;
```

```bash
immunum number --method anarcii sequences.fasta
```

```python
import polars as pl
import immunum.polars as imp

heavy = "QVTLKESGPTLVKPTQTLTLTCTFSGFSLRTSRVGVSWIRQPPGKALEWLAHIYWDDDKRYNPSLKSRLTISKDTSKNQVVLTMTNMDPVDTATYYCARRGFYGRKYEVNHFDYWGQGTTVTVSS"
df = pl.DataFrame({"sequence": [heavy]}).select(
    imp.number("sequence", chains=["ig"], scheme="imgt", method="anarcii").alias("numbered")
)
assert df["numbered"].struct.field("chain")[0] == "H"
```

The method name is case-insensitive everywhere.

## How it differs from alignment

**Antibody chains only.** The model numbers heavy, kappa and lambda chains. An annotator that
combines it with a TCR chain is a setup mistake with the kind `unsupported_method_chain`.

**At most 200 residues.** The model reads a sequence of up to 200 residues. A longer sequence
is not numbered and gets `sequence_too_long`; alignment has no such limit within its 10,000
residues. This also applies to each part the domain search looks at, so a construct longer than
200 residues gets `sequence_too_long` from `number_domains` and `segment_domains` too, where
alignment would find its domains one by one.

**The chain is the model's call.** The model says whether a sequence is a heavy, kappa or lambda
chain. If that chain is not among the annotator's `chains`, the sequence gets `chain_mismatch`
instead of being numbered as another chain.

**Confidence means something else.** With these methods it is the model's own score divided by
30, and no higher than 1. The score is the mean of the model's top logit over the residues it
numbered, so it says how sure the model was, not how typical the sequence is. Most antibody
chains score above 30 and get a confidence of 1.0.

With `anarcii`, `min_confidence` applies to that confidence as it does to alignment. A
sequence the model is unsure about is refused when its confidence is below it, and numbered
when it is not:

```python
from immunum import Annotator

gfp = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNFNSHNV"

strict = Annotator(chains=["ig"], scheme="imgt", method="anarcii")
print(strict.number(gfp).error_kind)  # low_confidence

lenient = Annotator(chains=["ig"], scheme="imgt", min_confidence=0.0, method="anarcii")
print(round(lenient.number(gfp).confidence, 3))  # 0.414
```

`anarcii_legacy` keeps ANARCII's own rule instead. It refuses every sequence whose score is
below 15, which is a confidence of 0.5, whatever `min_confidence` is, and its `error` carries
the model's reason and score:

```python
from immunum import Annotator

gfp = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNFNSHNV"

legacy = Annotator(chains=["ig"], scheme="imgt", min_confidence=0.0, method="anarcii_legacy")
result = legacy.number(gfp)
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

## Speed

On one core of an ARM64 machine, in an optimised build, with the sequences of
`fixtures/SRR_HKL_10k.fasta`:

| | Alignment | Model in immunum | ANARCII package, one at a time | ANARCII package, in batches of 32 |
|---|---|---|---|---|
| One heavy chain (125 residues) | 0.33 ms | 11 ms | 268 ms | |
| One kappa chain (113 residues) | 0.29 ms | 10 ms | 231 ms | |
| One lambda chain (110 residues) | 0.29 ms | 9.7 ms | 229 ms | |
| 200 sequencing reads | 64 ms | 2.0 s | about 45 s | 9.1 s |

The model is about 35 times slower than alignment. Numbering one sequence at a time, as
immunum does, it is roughly 15 to 25 times faster than the ANARCII package doing the same,
and about 4.5 times faster than the package numbering in batches of 32. The first call also
loads the model into memory, which took about 24 ms.

These figures are from one shared machine and are indicative only. Between runs there, the
times of immunum's two methods moved by a few percent, and the package's by up to about a
third (36 to 53 seconds for the 200 reads one at a time), which is why the ratio against the
package is a range. `task benchmark-anarcii-comparison` runs the comparison again, and `task
benchmark-anarcii` measures the two methods of immunum against each other.

## Accuracy

Alignment and `anarcii` were measured against the reference numberings in
`fixtures/validation`, under IMGT, with the comparison immunum's own validation uses: a residue is right when it gets the
position the reference gives it, and a sequence is numbered exactly when every one of its
residues is right.

| Chain | Sequences | Residues with the right position: alignment | Residues with the right position: model | Sequences numbered exactly: alignment | Sequences numbered exactly: model |
|---|---|---|---|---|---|
| Heavy | 2,452 | 99.9986% | 99.9976% | 99.88% | 99.96% |
| Kappa | 1,485 | 99.990% | 99.999% | 99.73% | 99.87% |
| Lambda | 371 | 99.988% | 100% | 99.46% | 100% |
| All | 4,308 | 99.995% | 99.998% | 99.79% | 99.93% |

The two methods number 4,299 of the 4,308 sequences identically. Where they differ, the model
matches the reference on 8 sequences (four with the difference in FR1, three in FR3 and one in
FR4) and alignment matches it on 1 (in CDR2).

The reference is the numbering that ANARCI and antpack agree on, and immunum's alignment was
developed and checked against it, which works in alignment's favour. Only IMGT was measured.
`task benchmark-anarcii-accuracy` repeats the measurement.

## Agreement with ANARCII

The port is checked against the ANARCII Python package on the antibody sequences of the
validation data: chain, every IMGT position including insertion letters, the residues that
belong to the chain, and the score within 0.01. On all 4,308 sequences the two give the same
chain, positions and residues, and the 17,232 residues at the conserved positions 23, 41, 104
and 118 are the same. `fixtures/anarcii_golden.jsonl` holds what the
package produced for a small set including truncated and padded chains, and
`scripts/anarcii_golden.py` writes it. `task test-anarcii` runs the comparison on that set, and
its ignored `full_scale` test on every antibody in the validation data once the script has
written them with `--full`.

## Weights and licence

The model's weights are those ANARCII publishes, taken from its repository at commit `785a131`,
and immunum redistributes them under ANARCII's BSD-3-Clause licence. They are embedded in the
binary: nothing is downloaded at run time. The notice is in `resources/anarcii/LICENSE-ANARCII`
in the source distribution, and `scripts/export_anarcii_weights.py` converts the checkpoint.
