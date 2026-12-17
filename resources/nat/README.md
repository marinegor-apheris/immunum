# NAT weights (`nat_4_4_128_512`)

The single-pass numbering model (NAT) that `method="nat"` runs: a 4-layer encoder (hidden 128, 4 heads, feed-forward
512, 882,452 parameters) that labels every residue with one of 148 labels, plus two tail slots for the chain and the
species. The Rust side reads the labels with a Viterbi over `transitions.json`. Files:

| file | content |
|------|---------|
| `nat_4_4_128_512.f32`, `.json` | the weights (raw f32 blob) and its manifest; embedded by the Rust build |
| `transitions.json` | per-chain transition table the Viterbi scores steps with (counted from the training labels, not learned) |
| `nat_4_2_128_512.*` | the older 2-layer checkpoint, kept as the export-format stub the training script checks against |
| `metrics.json` | held-out metrics of the last run |

## How these weights were trained

Script: `scripts/train_nat.py` (PyTorch, one NVIDIA GPU; export to the `.f32` blob at the end of every epoch). The
weights are the end of three consecutive runs, each warm-started from the previous one's final checkpoint, 100 epochs of
about 1M rows in total. All three use the same data and loss; each run has its own warmup and cosine schedule (to 10% of
the peak learning rate) and the peak rates are the script's defaults (encoder 3e-4, head 1e-3, batch size 256, AdamW).

| run | epochs (cumulative) | start | what changed |
|-----|---------------------|-------|--------------|
| 6 | 1-10 | scratch | path-level segment loss, no insertions inside frameworks, 500-step warmup |
| 7 | 11-30 | run 6 | `--boost vnar\|shark=4,tcg\|human=4`, 200-step warmup |
| 8 | 31-100 | run 7 | same boost; rows with letters other than the 20 amino acids and `X` removed from the teacher corpus (72 VNAR rows with `B`) |

```
# run 6
train_nat.py --teacher-parquet teacher_numbering.parquet --segment-parquet genairr_v2.parquet \
  --segment-share 0.5 --segment-weight 1.0 --segment-loss path --epochs 10 --epoch-offset 0 --warmup-steps 500 \
  --epoch-rows 1000000 --min-per-group 1000 --compile-crf --compile-mode default
# run 7: ... --init run6_final.pt --epochs 20 --epoch-offset 10 --warmup-steps 200 --boost 'vnar|shark=4,tcg|human=4'
# run 8: ... --init run7_final.pt --epochs 70 --epoch-offset 30 --warmup-steps 200 --boost 'vnar|shark=4,tcg|human=4'
```

### Data

- **Teacher corpus** (`teacher_numbering.parquet`, 12.7M rows, 22 chain|species groups, at most 1M per group): real
  sequences from OAS (unpaired antibodies of human, mouse, rabbit, rat, rhesus and camel), VHHCorpus (alpaca VHH), OTS
  (human TCR alpha, beta, gamma and delta; the gamma and delta groups are small, 467 and 440 rows) and NCBI and
  PLAbDab-nano (VNAR, 941 rows). Each sequence is numbered (IMGT) by the ANARCII models, the teacher, and those labels
  are the training targets. There is no PDB-derived data. Only rows made of the 20 amino acids and `X` are kept. A
  seeded random split holds out 8,600 validation rows, at most 500 per group.
- **Segment corpus** (`genairr_v2.parquet`, 9.8M rows, 98 species x chain populations): synthetic receptors from
  GenAIRR (including bovine ultralong and VHH profiles), labelled by region only (prefix, FR1, CDR1, FR2, CDR2, FR3, CDR3, FR4, postfix), with constant-region tails.
  Half of every epoch is drawn from it (`--segment-share 0.5`). There are no synthetic VNARs; GenAIRR cannot make them.
- Every epoch draws 1M rows, balanced across groups (at least 1,000 per group), with `--boost` upsampling VNAR and
  human TRG.
- **Augmentations:** truncations at either end, flanking residues, constant-region tail stubs (the first constant
  residue is labelled 128 for IGH, TRA and TRG as ANARCII does), a second domain joined as a neighbour (rate 0.3, up to 4
  chained, chain rate 0.6) and `X` masking (10% of rows). Rows are at most 512 residues.

### Loss

Per-position cross entropy on the teacher's labels, plus the negative log-likelihood of the whole labelling under the
Viterbi's own lattice (a CRF, computed with a scan over blocks of 32 steps and `torch.compile`). Segment rows have no
per-residue numbering, so they use a path loss: `logZ(all paths) - logZ(paths whose labels agree with each residue's
segment)`. Insertions are allowed in CDR segments only. Rows with no agreeing path are skipped and counted.

## Results

Held-out validation (Viterbi decode), at the end of epoch 100: position accuracy 0.9968, full-row agreement 0.953,
chain 0.9999, species 0.980, segment residue accuracy 0.9985.

Benchmarks of the Rust decode with these weights (`min_confidence=0` where noted):

| fixtures (residue % / exact %) | NAT | alignment |
|---|---|---|
| heavy | 99.94 / 98.2 | 100.00 / 99.9 |
| kappa | 99.93 / 96.2 | 99.99 / 99.7 |
| lambda | 99.77 / 95.1 | 99.99 / 99.5 |
| TCR alpha | 99.53 / 88.6 | 99.37 / 86.6 |
| TCR beta | 99.94 / 98.9 | 99.81 / 97.5 |
| TCR gamma | 99.46 / 60.0 | 99.93 / 96.0 |
| TCR delta | 99.85 / 91.3 | 100.00 / 100.0 |
| VNAR (`min_confidence=0`) | 81.44 / 9.1 | |

On the 146 failure-CSV sequences NAT numbers 141 and agrees with ANARCII at 0.941 (alignment: 146 and 0.831).

## Timings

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

All 7 chains (the ANARCII port covers antibody chains only):

| Engine | Model | Hardware | Time | Sequences per second | Speed improvement |
|---|---|---|---|---|---|
| polars | alignment | cpu | 0.72 s | 13,967 | 136.0x |
| python (`number()` loop) | alignment | cpu | 5.99 s | 1,670 | 16.4x |
| polars | nat | cpu | 5.36 s | 1,866 | 18.3x |
| python (`number()` loop) | nat | cpu | 29.51 s | 339 | 3.3x |
| python (`number_many`) | nat | gpu (Metal) | 4.31 s | 2,320 | n/a |
| python (`number_many`, batch 256, the default) | nat | gpu (CUDA) | 2.28 s | 4,386 | 34.6x |
| python (`number_many`, batch 8,192) | nat | gpu (CUDA) | 3.27 s | 3,061 | 24.1x |
| polars | anarcii port | cpu | 19.38 s | 516 | 5.1x |
| python (`number()` loop) | anarcii port | cpu | 87.71 s | 114 | 1.1x |
| python (`number_many`) | anarcii port | gpu (Metal) | 14.25 s | 702 | n/a |
| python (`number_many`, batch 256, the default) | anarcii port | gpu (CUDA) | 6.35 s | 1,574 | 12.4x |
| python (`number_many`, batch 8,192) | anarcii port | gpu (CUDA) | 3.27 s | 3,058 | 24.1x |
| python, original package (batch 32) | anarcii original | cpu | 97.94 s | 102 | 1.0x (baseline) |
| python, original package (batch 32) | anarcii original | gpu (CUDA) | 78.93 s | 127 | 1.0x (baseline) |
| python, original package (batch 128) | anarcii original | gpu (CUDA) | 21.98 s | 455 | 3.6x |
| python, original package (batch 2,048) | anarcii original | gpu (CUDA) | 8.29 s | 1,206 | 9.5x |

One chain (IGH only; the 4,878 heavy reads tiled to 10,000):

| Engine | Model | Hardware | Time | Sequences per second | Speed improvement |
|---|---|---|---|---|---|
| polars | alignment | cpu | 0.13 s | 75,268 | 925.2x |
| python (`number()` loop) | alignment | cpu | 1.09 s | 9,162 | 110.3x |
| polars | nat | cpu | 6.44 s | 1,552 | 18.7x |
| python (`number()` loop) | nat | cpu | 36.36 s | 275 | 3.3x |
| python (`number_many`) | nat | gpu (Metal) | 4.94 s | 2,025 | n/a |
| python (`number_many`, batch 256, the default) | nat | gpu (CUDA) | 2.48 s | 4,035 | 33.4x |
| polars | anarcii port | cpu | 23.39 s | 428 | 5.1x |
| python (`number()` loop) | anarcii port | cpu | 104.07 s | 96 | 1.2x |
| python (`number_many`) | anarcii port | gpu (Metal) | 17.02 s | 588 | n/a |
| python (`number_many`, batch 256, the default) | anarcii port | gpu (CUDA) | 6.09 s | 1,642 | 13.6x |
| python, original package (batch 32) | anarcii original | cpu | 120.27 s | 83 | 1.0x (baseline) |
| python, original package (batch 32) | anarcii original | gpu (CUDA) | 82.84 s | 121 | 1.0x (baseline) |
| python, original package (batch 128) | anarcii original | gpu (CUDA) | 22.98 s | 435 | 3.6x |

## Decoding

A sequence of up to 256 residues goes through the model in one pass. A longer one is read in windows of 128, 192 and 256
residues, each size starting every 32 residues; a domain counts only when one window held it whole. Overlapping readings
are chosen by the model's own score (mean top logit) times the residues numbered, and immunum's confidence is applied
to the readings kept.

## Known limitations

- **VNAR needs `min_confidence=0`.** NAT's confidence is the numbering scored against the chain's consensus matrix,
  which a VNAR does not resemble, so a VNAR gets confidence 0 and is refused at the default threshold. The numbering
  itself is mostly right (domain span within 3 residues for 295 of 300 teacher VNARs).
- Ultralong bovine domains: in sequences of more than 256 residues the domain's end is right for about 0.7 of them.
- Multi-domain VNAR constructs and TCR gamma are weak spots; a few fixtures swing between checkpoints.
- The training log is not part of the repository; the numbers above are from the runs listed.
