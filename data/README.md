# data/ — antigen receptor sample corpus

Training/evaluation sample corpus for the immunum ANARCII port. All data was
accessed on **2026-12-11**; access methods and per-source details below.

## Contents

| file | rows | description |
|------|------|-------------|
| `antigen_receptors_sample.parquet` | 122,732 | unified table: sequence, chain, species, source |
| `sources/ncbi_ignar_vnar_proteins.fasta` | 1,489 | raw NCBI protein fetch (VNAR/IgNAR) |
| `sources/plabdab-nano_all_sequences.csv.gz` | 4,914 | raw PLAbDab-nano download (VHH + VNAR) |

### Coverage in the unified parquet

| chain | species | rows | source |
|-------|---------|------|--------|
| igh | human | 10,000 | OAS (Briney 2019 + Jaffe 2022) |
| igh | mouse | 10,000 | OAS (Greiff et al. 2017) |
| igh | rabbit | 10,000 | OAS (Banerjee et al. 2017) |
| igh | rat | 10,000 | OAS (VanDuijn et al. 2017) |
| igh | rhesus | 10,000 | OAS (Sundling 2014 + Corcoran 2016) |
| igh | camel | 10,000 | OAS (Li et al. 2017) |
| igk | human / mouse / rhesus | 10,000 each | OAS |
| igl | human 10,000; mouse 1,723; rhesus 76 | OAS (kappa/lambda split by v_call) |
| tca / tcb | human | 10,000 each | OTS paired TCRs (6 studies) |
| vnar | shark | 933 | NCBI + PLAbDab-nano |

## Sources and access

Accessed 2026-12-11 (UTC):

1. **ConvergeBio/oas-unpaired** (HuggingFace) — remote DuckDB `httpfs` reads of
   parquet shards; columns used: `sequence_alignment_aa` (IMGT gaps stripped),
   `v_call` (kappa/lambda split), `meta_Species`. Sampled up to 10k per
   species x chain from studies: Briney 2019, Jaffe 2022, Greiff 2017,
   Fisher 2017, Rettig 2018, Ota 2010, Corcoran 2016, Li 2017, Sundling 2014,
   VanDuijn 2017, Banerjee 2017. License: CC-BY-4.0 (per dataset card).
2. **OTS-NGSDB** (observed TCR space, OPIG) — paired alpha/beta TCRs, 6 studies
   (`SRR*_1_Paired_All.csv.gz` raw kept under `.cache/antigen_receptors/ots/`
   on the build machine). `sequence_alignment_aa_alpha/beta`.
3. **Zenodo 7989561 (removed 2026-12-14)** (Song, Tan, Prinz 2023; "Human gamma-delta T cell
   identification...") — `hd_rna_abtcr_gdtcr_SONG.zip`, `gd_tcr_*_contig_annotations.csv`
   per donor (hd1-hd4), TRG/TRD contigs with `high_confidence=True` and
   `productive=True`. No license stated on the record.
4. **NCBI protein** — esearch `IgNAR OR VNAR`, efetch FASTA (2,244 records
   fetched, 1,489 kept after length >= 60 filter). Public domain.
5. **PLAbDab-nano** (OPIG) — 456 curated VNAR rows from `all_sequences.csv.gz`.

## Processing notes

- Sequences: full V-region AA (OAS/OTS) or CDR3-only (Zenodo contigs); IMGT
  alignment gaps stripped; uppercased.
- Dedup: per (chain, sequence) across the merged table.
- Species: per-row `meta_Species` normalized (`mouse_C57BL/6`/`mouse_BALB/c`
  -> `mouse`); OTS rows are human per the OTS file headers.
- The 10,000 alpaca IGH rows (`vhhcorpus`, with the pelB signal peptide attached) were removed 2026-12-14;
  the full COGNANO/VHHCorpus-2M corpus replaces them in the rebuilt corpus, with the signal peptide stripped.
- Known gaps: there are no `tcg` / `tcd` rows. The only source, the Zenodo contigs, held CDR3 only (8-26
  residues, 147 TRG and 1,135 TRD), which no numbering tool can number, so those rows were removed.
  `igl mouse` (1,723) and `igl rhesus` (76) reflect true scarcity in OAS
  light-chain studies.
- Large raw sources (OAS parquet shards, OTS csv.gz, VDJdb dump) were NOT
  copied here; they are re-downloadable from the sources above.

## Full corpus build (2026-12-14, built on a GPU machine; not stored in git)

The sample above is the seed. The full corpus is built by the scripts in `scripts/`; the outputs are large parquet
files and are not committed. Cap: 1,000,000 de-duplicated rows per (species, chain) pair.

| step | script | output |
|------|--------|--------|
| OAS unpaired (all studies, evenly spread over shards, merged per pair by hash order) | `scripts/fetch_oas.py` | `oas_sample.parquet` |
| OTS-NGSDB paired TCRs (alpha/beta and gamma/delta; file list from the search form) | `scripts/fetch_ots.py` | `ots_sample.parquet` |
| NCBI IgNAR/VNAR (>= 60 aa) + PLAbDab-nano VNAR | `scripts/fetch_vnar.py` | `vnar_sample.parquet` |
| Alpaca VHH: COGNANO/VHHCorpus-2M, pelB leader stripped (see below) | (SQL, in the build log) | `alpaca_vhhcorpus.parquet` |
| Teacher numbering (IMGT) | `scripts/teacher_numbering.py`, `scripts/assemble_teacher.py` | `teacher_numbering.parquet` |
| Flank augmentation for training | `scripts/flank_augment.py` | (applied at load time) |

Final size: 12,705,775 rows.

| chain | species and rows |
|-------|------------------|
| igh | human, mouse, rabbit, rat, camel, alpaca 1,000,000 each; rhesus 843,977 |
| igk | human 1,000,000; rhesus 981,507; mouse 357,213; camel 353; rat 9 |
| igl | human 1,000,000; mouse 308,779; rhesus 162,829 |
| tca | human 1,000,000; mouse 23,793 |
| tcb | human 1,000,000; mouse 25,467 |
| tcg / tcd | human 467 / 440 (OTS gamma/delta) |
| vnar | shark 941 |

Skipped OAS studies: those whose species is not in the species map (Kymouse / Richardson 2022; Galson 2016a, blank
species). Rows with CDR3 only (< 50 aa) are not numbered by either tool and get `teacher=none`.

### Alpaca (VHHCorpus-2M)

Source: https://huggingface.co/datasets/COGNANO/VHHCorpus-2M, **CC BY-NC 4.0 (non-commercial)**. Sequences carry the pelB
signal peptide, which is stripped: `regexp_replace(s, '^MKYLL.{0,26}?([QEDA]V[QKR]L)', '\1')`, or a fixed 22-residue
cut when residues 15-20 are `LAAQPA`. 880 sequences with broken leaders were dropped. The result has mean length 122.9 and
none start with `MKYL`.

### Teacher numbering (IMGT)

- Naive immunum (Polars plugin, all chains auto-detected, no label hint) for most rows.
- ANARCII 2.0.8, accuracy mode, with the model of the chain family (`antibody`, `tcr`, `shark`; ANARCII has no species
  argument) for: camel/alpaca IGH, all TRA, all VNAR, and any row immunum fails on or numbers below confidence 0.5.
  Do not use `seq_type="vhh"`: ANARCII aliases it to the shark model.
- Why TRA goes to ANARCII: immunum is weakest there (88% exact) and called 160 of 300 sampled OTS human TRA sequences TRD.
- Output per row: `positions` (space-separated IMGT position per residue, `.` = unnumbered), `teacher`, `reason`,
  `ok`, the teacher's chain call/score/span, and `label_chain_match`. About 0.18% of rows have `ok=false`
  (mostly < 50 aa).
- ANARCII ran batch 512 on an A10G with CUDA MPS. Re-numbering 6,814 rows with defaults (batch 32, no MPS) gave 0
  differences. Scores differ by up to ~6e-4 on CPU vs GPU; the numberings are identical.
- immunum's `--lazy` mode runs as a single streaming Polars query. It does not keep row order.

### Flank augmentation

`FlankAugmenter` (`scripts/flank_augment.py`): 25% each of no flank / front / rear / both. A flank is 1-15 residues,
the length uniform, residues uniform over the 20 amino acids; flank positions get the pad label and are masked.
