# Scripts

Python helper scripts. All commands should be run with `uv run` from the project root.

## generate_consensus.py

Builds the consensus CSVs in `resources/consensus/`, which `build.rs` compiles into the scoring matrices, from
the IMGT/GENE-DB germline reference sequences. It downloads the IMGT data into `.cache/imgt/`, numbers every V-J
germline combination per species and chain on the IMGT numbering, and writes per-position amino acid frequencies,
occupancy and region labels, plus `germlines.tsv` with the alleles used. The method and IMGT citations are in
[`resources/consensus/README.md`](../resources/consensus/README.md).

```bash
uv run --no-sync python -m scripts.generate_consensus
```

## train_nat.py

Trains NAT v1, the single-pass successor of the ANARCII port (section 9, M6, of the
implementation brief): one encoder pass labels every residue position plus chain and
species tail slots, and the Rust side decodes with a hardcoded monotonic Viterbi. The
teachers are the shipped ANARCII checkpoints rebuilt in torch from their exported
weights; the script self-checks both teachers against the golden fixtures and aborts
on a mismatch, then trains on the teacher's labels plus corpus metadata and exports
`nat_4_2_128_512.json`/`.f32` in the NAT blob format the Rust side embeds (plus
`nat_4_2_128_512.pt` and `metrics.json` for later sweeps).

Always run it with `--no-project`: without it uv would sync the project environment
and trigger a maturin build of the Rust extension. The script is PEP 723 and pins
torch to the CPU wheel.

```bash
# smoke (into /tmp, leaves the stub in resources/nat alone)
uv run --no-project scripts/train_nat.py --epochs 1 --max-sequences 256 \
    --batch-size 64 --out-dir /tmp/opencode/nat-smoke

# the real 2-epoch pass (writes resources/nat/nat_4_2_128_512.{json,f32,pt})
uv run --no-project scripts/train_nat.py
```

Flags: `--data` (corpus parquet, HF cache directory from `sample_hf_corpus.py`, or a
directory holding either, default `<repo>/data`),
`--max-sequences` (stratified subsample, default 20000, 0 = all), `--no-augment`
(debugging), `--label-cache` (parquet cache of the teacher labels, guarded by a header
row storing the teacher stems and the row count), `--epochs` (2), `--batch-size`
(256), `--lr-encoder` (3e-4), `--lr-head` (1e-3), `--seed` (0), `--init` (a previous
run's `nat_*.pt` to warm-start the weights from), `--checkpoint-every` (export an
intermediate checkpoint into `out-dir/epoch-XX` every N epochs, 0 = final only),
`--out-dir` (default
`resources/nat`), `--dump-val` (write the validation split with its teacher labels as
JSONL and stop, the input of `examples/nat_agreement.rs`; pass the same seed,
subsample and label-cache flags as the training run whose validation set is wanted).

### Scoring end-to-end agreement

The trainer's metrics are raw-argmax; the honest quality check runs the shipping Rust
path (`Annotator::number`, the Viterbi decode plus postprocess) against the teacher:

```bash
uvx modal volume get nat-data /data/.nat_labels_cache.parquet /tmp/nat_labels_cache.parquet
uv run --no-project scripts/train_nat.py --dump-val /tmp/nat_val.jsonl \
    --label-cache /tmp/nat_labels_cache.parquet --max-sequences 0 --seed 0
cargo run --release --features anarcii --example nat_agreement -- /tmp/nat_val.jsonl
```

It scores the infill mode (the annotator told the corpus chain) and the accept-all
mode (the model also calls the chain) on position, span, chain and full agreement.

The model keeps the `src/anarcii/model.rs` encoder layer structure; every parameter
trains, including each layer's feed-forward layer norm. The export follows the
checkpoint stub's manifest exactly: 28 tensors, 445,972 parameters, and within each
layer the two norms first (self-attention, then feed-forward), then the attention
projections, then the feed-forward linears. The export asserts its tensor list against
the stub when the stub is present, so a layout drift fails in Python and not on the
Rust side.

## Training on Modal

`train_nat_modal.py` runs the same training on a Modal T4 (the cheapest GPU that
fits, `cpu=4`, a `python:3.12-slim-bookworm` image with torch/polars/numpy plus
duckdb/huggingface_hub for the sampler). One Modal volume, `nat-data`, holds
everything: the seed corpus and label cache under `/data/`, the sampled corpus
cache under `/data/cache/`, and one directory per run under `/runs/`.

The corpus cache is one parquet per (chain, species) cell — the same
sequence/chain/species scheme as `data/antigen_receptors_sample.parquet` — written
by `scripts/sample_hf_corpus.py` on the FIRST run: it samples every cell from
HuggingFace (`ConvergeBio/oas-unpaired`, read remotely shard by shard, revision
pinned in `cache/manifest.json`; cells with no HF source come from the seed
parquet). Later runs find the manifest and train from the cache alone, no
HuggingFace access. So a plain run is also the caching run:

```bash
# one-time: create the volume and upload the seed corpus
uvx modal volume create nat-data
uvx modal volume put nat-data data/antigen_receptors_sample.parquet /data/antigen_receptors_sample.parquet

# the first run: caches the HF corpus, then trains (add --max-sequences 0 for the whole cache)
uvx modal run scripts/train_nat_modal.py --epochs 1 --max-sequences 200000 --per-cell 50000

# everyday runs: cache hit, no HuggingFace
uvx modal run scripts/train_nat_modal.py --epochs 30

# warm-start from a previous run's checkpoint, saving one every epoch
uvx modal run scripts/train_nat_modal.py --epochs 30 --checkpoint-every 1 \
    --init /vol/runs/<id>/nat_4_2_128_512.pt

# fetch a run's checkpoint out of the volume
uvx modal volume get nat-data /runs/<id> ./nat-<id>
```

The function invokes `scripts/train_nat.py --device cuda`: the NAT trains on the
GPU while the teachers keep labeling on the function's CPUs (their batched
greedy decode is CPU-sized work, and the label cache on the volume makes it a
one-off anyway). The run's `metrics.json` lands next to the checkpoint.

The `marinegor` profile in `~/.modal.toml` pins `image_builder_version` to
`2025.06`: the client no longer builds with the workspace's old default.
