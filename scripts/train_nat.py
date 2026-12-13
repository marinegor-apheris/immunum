# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.6", "polars>=1.30", "numpy>=1.26"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# ///

"""Train NAT v1, the single-pass successor of the ANARCII port, and export its weights.

Usage:
    uv run --no-project scripts/train_nat.py [flags]

The --no-project flag matters: without it uv syncs the repo's project environment and
triggers a maturin build of the Rust extension. The script is self-contained (PEP 723)
and pins torch to the CPU wheel, whose default pulls a multi-gigabyte CUDA stack.

The NAT replaces the seq2seq decoding of the ANARCII port with one encoder pass that
labels every residue position and two tail slots (chain, species); the Rust side
decodes with a hardcoded monotonic Viterbi over the per-position label table, where
IMGT numbers may never decrease. The encoder reuses the architecture of
src/anarcii/model.rs verbatim (post-norm, 4 heads, hidden 128, FF 512); only the input
vocabulary grows from 25 to 27 tokens for the two slot tokens, and the output
projection labels all 148 unified vocabulary ids at every position.

The pipeline: load and clean the corpus, subsample it stratified by chain, split off a
seeded random 2% validation set, label every sequence with the ported ANARCII teachers
(greedy, batched, optionally cached), train on the teacher's labels plus corpus
metadata, evaluate after every epoch, and export the weights in the NAT blob format
that the Rust side embeds.

Before anything trains, the teachers are rebuilt in torch from their exported .f32
blobs and manifests and must reproduce the first golden fixture of the antibody and
TCR models (the chain call and the score, within 0.1): a mismatch means the teacher
port is wrong, and the script aborts rather than train on garbage.

The export contract is the checkpoint stub's manifest
(resources/nat/nat_4_2_128_512.json): 28 tensors, 445,972 parameters, and within each
encoder layer the blob order is the two layer norms first (self-attention, then
feed-forward), then the packed attention projections, then the feed-forward linears.
Every parameter trains, the feed-forward norm included. The module declares its
submodules in that order, and the export asserts its tensor list against the stub when
the stub is present, so a layout drift fails in Python and not on the Rust side.

The validation split is a seeded random 2% of the corpus, so near-duplicate sequences
can straddle it; a cluster-aware split is future work.

Flags:
    --data PATH        corpus parquet; a cache directory of per-(chain, species)
                       parquets written by scripts/sample_hf_corpus.py (its
                       manifest.json marks it); or a directory holding either
                       (default <repo>/data)
    --max-sequences N  stratified subsample size, 0 for the whole corpus (default 20000)
    --no-augment       skip the flank and truncation augmentation, for debugging
    --label-cache PATH parquet cache of the teacher labels, guarded by a header row
                       storing the teacher stems and the row count
    --epochs N         training epochs (default 2)
    --batch-size N     training batch size (default 256)
    --lr-encoder X     peak learning rate of the encoder's parameters (default 3e-4)
    --lr-head X        peak learning rate of the head's parameters (default 1e-3)
    --seed N           the run's seed: subsampling, split, augmentation and init (default 0)
    --insertion-weight X   loss weight of the true-insertion rows (default 1.0)
    --flank-skip-weight X  loss weight of flank SKIP rows (default 1.0)
    --internal-skip-weight X  loss weight of SKIP rows followed by a position (default 1.0)
    --max-flank N      the flank augmentation's largest junk run per end (default 40)
    --truncation-3p-rate X  the 3'-end truncation rate (default 0.15)
    --extra-flank-rate X  chance of 5-20 extra random residues at each end (default 0.3)
    --out-dir PATH     where the checkpoint lands (default <repo>/resources/nat)
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
TEACHER_DIR = REPO_ROOT / "resources" / "anarcii"
FIXTURE_DIR = REPO_ROOT / "fixtures"
NAT_STEM = "nat_4_2_128_512"
CORPUS_FILE = "antigen_receptors_sample.parquet"

# The unified vocabularies: the tokenizer's specials and residues, the slot tokens the
# NAT input appends, and the 148 labels the head writes at every position.
PAD, SOS, EOS, SKIP = 0, 1, 2, 3
INPUT_RESIDUES = "ACDEFGHIKLMNPQRSTVWXY"
INPUT_X = 23
CHAIN_SLOT, SPECIES_SLOT = 25, 26
INPUT_VOCAB = 27
INSERTION = 132
OUTPUT_VOCAB = 148
POSITION_MIN, POSITION_MAX = 4, 131  # IMGT positions 1..=128
CHAIN_CALL_MIN, CHAIN_CALL_MAX = 133, 139

# The chain and species slot labels, from the corpus metadata. A species the corpus does
# not name lands on `unknown`; a chain it should not name is a data error and fails.
NAT_CHAIN_IDS = {
    "igh": 133, "vnar": 133, "igk": 135, "igl": 134,
    "tca": 136, "tcb": 137, "tcg": 138, "tcd": 139,
}
NAT_SPECIES_IDS = {
    "unknown": 140, "human": 141, "mouse": 142, "rabbit": 143,
    "rat": 144, "rhesus": 145, "camel": 146, "shark": 147,
}

# The teachers: one checkpoint per corpus chain, and the chain letters each output
# vocabulary writes at ids 133 on.
TEACHER_STEMS = {
    "igh": "antibody_4_2_128_512",
    "igk": "antibody_4_2_128_512",
    "igl": "antibody_4_2_128_512",
    "vnar": "shark_4_2_128_512",
    "tca": "tcr_4_2_128_512",
    "tcb": "tcr_4_2_128_512",
    "tcg": "tcr_4_2_128_512",
    "tcd": "tcr_4_2_128_512",
}
TEACHER_CHAIN_NAMES = {133: "H", 134: "L", 135: "K"}
TEACHER_CHAIN_NAMES_TCR = {133: "A", 134: "B", 135: "G", 136: "D"}

# The checkpoints' shape, shared with src/anarcii/model.rs.
HIDDEN, HEADS, FF, MAX_LENGTH = 128, 4, 512, 210
HEAD_DIM = HIDDEN // HEADS
LAYERS = 2
MAX_RESIDUES = 200  # the model's context cap, and the corpus's length filter

# The training recipe.
WARMUP_STEPS = 1000
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
LABEL_SMOOTHING = 0.05
LR_FLOOR = 0.1
TEACHER_BATCH = 128
VALIDATION_FRACTION = 0.02
AUGMENT_FLANK = 40  # up to this many random residues at each end, always
AUGMENT_TRUNCATION_RATE = 0.15  # per end: cut up to 10 residues from the core
AUGMENT_TRUNCATION = 10
AUGMENT_EXTRA_FLANK_RATE = 0.3  # chance of extra random residues at each end, on top of the flanks
AUGMENT_EXTRA_FLANK_MIN = 5
AUGMENT_EXTRA_FLANK_MAX = 20
STANDARD_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"  # what the flanks draw from: no X

CACHE_SENTINEL = "__nat_label_cache_header__"


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


class Row(NamedTuple):
    """One corpus row: the cleaned sequence, its metadata, and the teacher's labels."""

    sequence: str
    chain: str
    species: str
    labels: list[int] | None


def residue_id(letter: str) -> int:
    """The input id of an upper-cased letter: its place in the vocabulary, or X's."""
    index = INPUT_RESIDUES.find(letter)
    return INPUT_X if index < 0 else index + 4


def input_ids(sequence: str) -> list[int]:
    """[SOS] + residue ids + [EOS], the 25-token input vocabulary every model reads."""
    return [SOS] + [residue_id(letter) for letter in sequence] + [EOS]


# ### The teachers: the seq2seq ANARCII models, rebuilt in torch from the exported blobs


class PositionwiseFeedforward(nn.Module):
    """`fc_2(relu(fc_1(x)))`, the reference's two linear layers."""

    def __init__(self) -> None:
        super().__init__()
        self.fc_1 = nn.Linear(HIDDEN, FF)
        self.fc_2 = nn.Linear(FF, HIDDEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_2(F.relu(self.fc_1(x)))


class PackedProjections(nn.Module):
    """The reference's attention: the packed query/key/value projection, then out_proj.

    The packed weight stacks the three projections as rows of [3 * HIDDEN, HIDDEN]
    under the reference's `in_proj_weight` name; the init is what nn.Linear would draw,
    so the teacher's random values are overwritten and the NAT's are PyTorch's defaults.
    """

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.empty(3 * HIDDEN, HIDDEN))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * HIDDEN))
        self.out_proj = nn.Linear(HIDDEN, HIDDEN)
        packed = nn.Linear(HIDDEN, 3 * HIDDEN)
        with torch.no_grad():
            self.in_proj_weight.copy_(packed.weight)
            self.in_proj_bias.copy_(packed.bias)

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        query, key, value = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        # [batch, length, HIDDEN] -> [batch, HEADS, length, HEAD_DIM], per head
        return tuple(
            part.view(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
            for part in (query, key, value)
        )


def attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pad_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """softmax(q kᵀ / sqrt(HEAD_DIM)) v over the keys, per head, then back to HIDDEN."""
    scores = query @ key.transpose(-2, -1) / math.sqrt(HEAD_DIM)
    if pad_mask is not None:
        # Hide padded keys: a training row must compute what a single sequence would.
        scores = scores.masked_fill(pad_mask[:, None, None, :], -torch.inf)
    attended = torch.softmax(scores, dim=-1) @ value
    batch, _, length, _ = attended.shape
    return attended.transpose(1, 2).reshape(batch, length, HIDDEN)


class SelfAttention(nn.Module):
    """Self-attention under the reference's names, with an optional KV cache."""

    def __init__(self) -> None:
        super().__init__()
        self.multihead_attn = PackedProjections()

    def forward(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """The projected output, and the keys and values up to and including this call."""
        query, key, value = self.multihead_attn.split(x)
        if cache is not None:
            key = torch.cat([cache[0], key], dim=2)
            value = torch.cat([cache[1], value], dim=2)
        attended = attend(query, key, value, pad_mask)
        return self.multihead_attn.out_proj(attended), (key, value)

    def project_keys_values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The keys and values of `x`, for cross-attention to read repeatedly."""
        _, key, value = self.multihead_attn.split(x)
        return key, value

    def attend_cached(
        self, x: torch.Tensor, keys_values: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Query `x` against keys and values projected elsewhere (cross-attention)."""
        query, _, _ = self.multihead_attn.split(x)
        return self.multihead_attn.out_proj(attend(query, *keys_values))


class TeacherEncoderLayer(nn.Module):
    """One encoder layer, in the reference's state-dict order."""

    def __init__(self) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(HIDDEN, eps=1e-5)
        self.ff_layer_norm = nn.LayerNorm(HIDDEN, eps=1e-5)
        self.self_attention = SelfAttention()
        self.positionwise_feedforward = PositionwiseFeedforward()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.self_attention(x)
        x = self.self_attn_layer_norm(x + attended)
        return self.ff_layer_norm(x + self.positionwise_feedforward(x))


class TeacherDecoderLayer(nn.Module):
    """One decoder layer: self-attention over what is written, cross-attention, FF."""

    def __init__(self) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(HIDDEN, eps=1e-5)
        self.enc_attn_layer_norm = nn.LayerNorm(HIDDEN, eps=1e-5)
        self.ff_layer_norm = nn.LayerNorm(HIDDEN, eps=1e-5)
        self.self_attention = SelfAttention()
        self.encoder_attention = SelfAttention()
        self.positionwise_feedforward = PositionwiseFeedforward()

    def forward(
        self,
        x: torch.Tensor,
        enc_keys_values: tuple[torch.Tensor, torch.Tensor],
        cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attended, cache = self.self_attention(x, cache)
        x = self.self_attn_layer_norm(x + attended)
        cross = self.encoder_attention.attend_cached(x, enc_keys_values)
        x = self.enc_attn_layer_norm(x + cross)
        return self.ff_layer_norm(x + self.positionwise_feedforward(x)), cache


class TeacherEncoder(nn.Module):
    """Token and positional embeddings, then the layers."""

    def __init__(self, layers: int, input_vocab: int) -> None:
        super().__init__()
        self.tok_embedding = nn.Embedding(input_vocab, HIDDEN)
        self.pos_embedding = nn.Embedding(MAX_LENGTH, HIDDEN)
        self.layers = nn.ModuleList(TeacherEncoderLayer() for _ in range(layers))

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(src.shape[1], device=src.device)
        x = self.tok_embedding(src) * math.sqrt(HIDDEN) + self.pos_embedding(positions)
        for layer in self.layers:
            x = layer(x)
        return x


class TeacherDecoder(nn.Module):
    """Embeddings, layers, then the output projection, read one token at a time."""

    def __init__(self, layers: int, output_vocab: int) -> None:
        super().__init__()
        self.tok_embedding = nn.Embedding(output_vocab, HIDDEN)
        self.pos_embedding = nn.Embedding(MAX_LENGTH, HIDDEN)
        self.layers = nn.ModuleList(TeacherDecoderLayer() for _ in range(layers))
        self.fc_out = nn.Linear(HIDDEN, output_vocab)

    def start(self, enc_src: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Every layer's cross-attention keys and values, projected once for the run."""
        return [layer.encoder_attention.project_keys_values(enc_src) for layer in self.layers]

    def step(
        self,
        input_ids: torch.Tensor,
        cached: int,
        enc_keys_values: list[tuple[torch.Tensor, torch.Tensor]],
        caches: list[tuple[torch.Tensor, torch.Tensor] | None],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | None]]:
        """One decoding step: the token in `input_ids` sits at position `cached`."""
        x = self.tok_embedding(input_ids) * math.sqrt(HIDDEN) + self.pos_embedding.weight[cached]
        new_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for layer, keys_values, cache in zip(self.layers, enc_keys_values, caches):
            x, cache = layer(x, keys_values, cache)
            new_caches.append(cache)
        return self.fc_out(x), new_caches


class Teacher(nn.Module):
    """The seq2seq model of one ANARCII checkpoint, with the reference's decode loop."""

    def __init__(self, layers: int, output_vocab: int) -> None:
        super().__init__()
        self.encoder = TeacherEncoder(layers, 25)
        self.decoder = TeacherDecoder(layers, output_vocab)

    def greedy(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One token per input id, feeding back the argmax; no softmax, no masks.

        The first step reads src[0] (the <SOS>), every step the previous argmax, at the
        position equal to the number of tokens already cached. The output rows hold the
        chosen token and its top logit per step: the chain call, then one label per
        source token.
        """
        batch, steps = src.shape
        enc_keys_values = self.decoder.start(self.encoder(src))
        caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.decoder.layers)
        predicted = torch.empty(batch, steps, dtype=torch.long, device=src.device)
        top_logits = torch.empty(batch, steps, device=src.device)
        input_ids = src[:, :1]
        for step in range(steps):
            logits, caches = self.decoder.step(input_ids, step, enc_keys_values, caches)
            top, tokens = logits.squeeze(1).max(dim=-1)
            predicted[:, step] = tokens
            top_logits[:, step] = top
            input_ids = tokens.unsqueeze(1)
        return predicted, top_logits


def load_teacher(stem: str) -> Teacher:
    """Rebuild a teacher from its exported .f32 blob and manifest.

    Every manifest tensor is checked against the model's state dict by name and shape,
    and the blob must be exactly accounted for, so a layout drift fails loudly here.
    """
    manifest = json.loads((TEACHER_DIR / f"{stem}.json").read_text())
    floats = np.fromfile(TEACHER_DIR / f"{stem}.f32", dtype="<f4")
    entries = manifest["tensors"]
    layers = len({
        entry["name"].split(".")[2]
        for entry in entries
        if entry["name"].startswith("encoder.layers.")
    })
    output_vocab = next(
        entry["shape"][0] for entry in entries if entry["name"] == "decoder.tok_embedding.weight"
    )
    teacher = Teacher(layers, output_vocab)

    by_name: dict[str, torch.Tensor] = {}
    offset = 0
    for entry in entries:
        name, shape = entry["name"], tuple(entry["shape"])
        count = math.prod(shape)
        by_name[name] = torch.from_numpy(floats[offset:offset + count].copy()).view(shape)
        offset += count
    if "parameter_count" in manifest and offset != manifest["parameter_count"]:
        fail(f"{stem}: the blob holds {offset} floats, the manifest says {manifest['parameter_count']}")
    if offset != len(floats):
        fail(f"{stem}: the blob holds {len(floats)} floats, the manifest accounts for {offset}")
    shapes = {name: tuple(tensor.shape) for name, tensor in teacher.state_dict().items()}
    if set(by_name) != set(shapes):
        missing = sorted(set(shapes) - set(by_name))
        extra = sorted(set(by_name) - set(shapes))
        fail(f"{stem}: the manifest and the model disagree; missing {missing}, unexpected {extra}")
    for name, tensor in by_name.items():
        if tensor.shape != shapes[name]:
            fail(f"{stem}: {name} has shape {list(tensor.shape)}, the model wants {list(shapes[name])}")
    teacher.load_state_dict(by_name)
    teacher.eval()
    return teacher


TEACHERS: dict[str, Teacher] = {}

# Where the teachers run: main() sets it from --device, and everything the teachers
# touch reads it — the decode, the labeling batches and the self-check. The GPU
# makes the autoregressive decode about ten times faster; the CPU keeps the script
# honest on a machine without one.
DEVICE = torch.device("cpu")


def teacher_for(stem: str) -> Teacher:
    """The run's teacher of `stem`, loaded once, onto the run's device."""
    if stem not in TEACHERS:
        TEACHERS[stem] = load_teacher(stem).to(DEVICE)
    return TEACHERS[stem]


def chain_call_name(token: int, stem: str) -> str | None:
    """The chain letter a teacher's first step calls, None when it calls none."""
    names = TEACHER_CHAIN_NAMES_TCR if stem.startswith("tcr") else TEACHER_CHAIN_NAMES
    return names.get(token)


def reference_score(predicted: list[int], top_logits: list[float], residues: int) -> float:
    """The reference's score of one teacher run, for the golden self-check.

    Port of the scoring half of src/anarcii/postprocess.rs `build`: the counted tokens
    are everything but pad, sos, skip and the insertion, each takes the top logit of the
    step after it, and fewer than 50 counted steps score 0.
    """
    first_eos = next((index + 1 for index, token in enumerate(predicted) if token == EOS), residues + 2)
    eos_position = min(first_eos, residues + 2)
    total, counted = 0.0, 0
    for index in range(1, eos_position):
        token = predicted[index - 1]
        if token not in (PAD, SOS, SKIP, INSERTION):
            total += top_logits[index]
            counted += 1
    return total / counted if counted >= 50 else 0.0


def self_check_teachers() -> None:
    """The teachers must reproduce the golden fixtures before anything trains on them."""
    for golden_file, stem in [
        (FIXTURE_DIR / "anarcii_golden.jsonl", "antibody_4_2_128_512"),
        (FIXTURE_DIR / "anarcii_tcr_golden.jsonl", "tcr_4_2_128_512"),
    ]:
        golden = json.loads(golden_file.read_text().splitlines()[0])
        teacher = teacher_for(stem)
        src = torch.tensor([input_ids(golden["sequence"])], dtype=torch.long, device=DEVICE)
        with torch.inference_mode():
            predicted, top_logits = teacher.greedy(src)
        called = chain_call_name(int(predicted[0, 0]), stem)
        score = reference_score(predicted[0].tolist(), top_logits[0].tolist(), len(golden["sequence"]))
        report = (
            f"teacher self-check {stem}: chain {called}, score {score:.4f} "
            f"(golden {golden['chain']}, {golden['score']:.4f})"
        )
        if called != golden["chain"] or abs(score - golden["score"]) >= 0.1:
            fail(report + " - the teacher port does not match the reference")
        print(report)


# ### Teacher labeling of the corpus


def teacher_labels(predicted: list[int], residues: int) -> tuple[list[int] | None, str | None]:
    """The NAT labels of one teacher run, or why the run is not a labeling.

    The label of residue i is the teacher's prediction at i + 1, the chain call sits at
    0. The ids carry over unchanged: skip, the positions and the insertion token are the
    same numbers in every output vocabulary. An early <EOS> leaves the rest skip; any
    token the post-processing would reject (pad, a repeated chain call) fails the row,
    as it would fail a numbering.
    """
    if not CHAIN_CALL_MIN <= predicted[0] <= CHAIN_CALL_MAX:
        return None, "no chain call"
    labels: list[int] = []
    for offset in range(residues):
        token = predicted[offset + 1]
        if token == EOS:
            break
        if token == SKIP or token == INSERTION or POSITION_MIN <= token <= POSITION_MAX:
            labels.append(token)
        else:
            return None, "invalid label"
    labels.extend([SKIP] * (residues - len(labels)))
    if not any(POSITION_MIN <= token <= POSITION_MAX for token in labels):
        return None, "no position"
    return labels, None


def read_label_cache(path: Path) -> dict[tuple[str, str, str], list[int] | None]:
    """The cache's labels by sequence identity, or an empty dict when there is none.

    A row is its (sequence, chain, species) key, so a cache written for the whole
    corpus serves any subset of it, and a cache written with different teachers is
    discarded whole: its header stores the teacher stems, and a mismatch empties it.
    """
    if not path.is_file():
        return {}
    frame = pl.read_parquet(path)
    header = frame.row(0, named=True)
    if header["sequence"] != CACHE_SENTINEL:
        return {}
    return {
        (cached["sequence"], cached["chain"], cached["species"]): cached["labels"]
        for cached in frame.slice(1).iter_rows(named=True)
    }


def write_label_cache(path: Path, labels: dict[tuple[str, str, str], list[int] | None]) -> None:
    """The labels behind a header row that names the teachers that produced them.

    Sorted by key, so the same labels always write the same file.
    """
    stems = ",".join(
        sorted({TEACHER_STEMS[chain] for _, chain, _ in labels})
    )
    keys = sorted(labels)
    frame = pl.DataFrame(
        {
            "sequence": [CACHE_SENTINEL] + [key[0] for key in keys],
            "chain": [stems] + [key[1] for key in keys],
            "species": [str(len(keys))] + [key[2] for key in keys],
            "labels": [[]] + [labels[key] for key in keys],
        },
        schema={
            "sequence": pl.String,
            "chain": pl.String,
            "species": pl.String,
            "labels": pl.List(pl.UInt16),
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.write_parquet(temporary)
    temporary.replace(path)


def label_corpus(rows: list[Row], cache_path: Path | None) -> list[Row]:
    """Every row's teacher labels, decoded greedily in equal-length batches.

    The teacher reads one unpadded sequence, so a batch may only hold sequences of one
    length: sorted by length, the batches reproduce the single-sequence decode exactly.
    Rows the cache already holds are not decoded again, and the run's labels are
    merged back into the cache, so it grows towards the whole corpus.
    """
    labels: dict[tuple[str, str, str], list[int] | None] = (
        read_label_cache(cache_path) if cache_path is not None else {}
    )
    fresh = [row for row in rows if (row.sequence, row.chain, row.species) not in labels]
    if len(fresh) < len(rows):
        print(f"labels: {len(rows) - len(fresh)} rows from cache {cache_path}, {len(fresh)} to label")

    # A GPU batch of the small teacher is cheap in memory and amortizes the decode's
    # per-step overhead; on the CPU, threads are the only parallelism and 128 is where
    # the gains flatten out.
    teacher_batch = TEACHER_BATCH if DEVICE.type == "cpu" else 512

    failures: Counter[tuple[str, str]] = Counter()
    by_stem: dict[str, list[int]] = {}
    for index, row in enumerate(fresh):
        by_stem.setdefault(TEACHER_STEMS[row.chain], []).append(index)
    for stem, indices in sorted(by_stem.items()):
        teacher = teacher_for(stem)
        indices.sort(key=lambda index: len(fresh[index].sequence))
        start = 0
        while start < len(indices):
            length = len(fresh[indices[start]].sequence)
            end = start
            while end < len(indices) and len(fresh[indices[end]].sequence) == length:
                end += 1
            for offset in range(start, end, teacher_batch):
                batch = indices[offset : min(offset + teacher_batch, end)]
                src = torch.tensor(
                    [input_ids(fresh[index].sequence) for index in batch], dtype=torch.long, device=DEVICE
                )
                with torch.inference_mode():
                    predicted, _ = teacher.greedy(src)
                for local, index in enumerate(batch):
                    row_labels, reason = teacher_labels(predicted[local].tolist(), length)
                    row = fresh[index]
                    labels[(row.sequence, row.chain, row.species)] = row_labels
                    if row_labels is None:
                        failures[(row.chain, reason)] += 1
            start = end

    kept = sum(1 for row in rows if labels[(row.sequence, row.chain, row.species)] is not None)
    dropped = len(rows) - kept
    summary = f"labels: {kept}/{len(rows)} sequences labeled"
    if dropped:
        summary += f", {dropped} dropped"
    print(summary)
    for (chain, reason), count in sorted(failures.items()):
        print(f"  {chain}: {count} dropped ({reason})")
    if cache_path is not None and fresh:
        write_label_cache(cache_path, labels)
    return [
        Row(row.sequence, row.chain, row.species, labels[(row.sequence, row.chain, row.species)])
        for row in rows
    ]


# ### The corpus


def corpus_files(data: Path) -> list[Path]:
    """The corpus parquet(s) behind --data: one file, a cache of per-(chain, species)
    parquets (its manifest.json marks it complete), or a directory holding either."""
    if data.is_file():
        return [data]
    for candidate in (data / "cache", data):
        if (candidate / "manifest.json").is_file():
            files = sorted(candidate.glob("*/*.parquet"))
            if files:
                return files
    path = data / CORPUS_FILE
    if path.is_file():
        return [path]
    fail(f"no corpus at {data} (looked for a parquet file, a cache directory with "
         f"manifest.json, or {CORPUS_FILE})")


def load_corpus(data: Path) -> list[Row]:
    """The corpus, cleaned: upper cased, non-standard bytes as X, deduped, sorted.

    The cleaning mirrors the tokenizer exactly: upper case first, then every byte that
    is not one of the 20 standard residues becomes X, which keeps the sequences and
    their future labels aligned.
    """
    paths = corpus_files(data)
    frame = pl.read_parquet(paths)
    missing = {"sequence", "chain", "species"} - set(frame.columns)
    if missing:
        fail(f"{paths} lack the columns {sorted(missing)}")
    before = frame.height
    cleaned = (
        frame.select("sequence", "chain", "species")
        .drop_nulls()
        .with_columns(
            pl.col("sequence").str.to_uppercase().str.replace_all("[^ACDEFGHIKLMNPQRSTVWXY]", "X")
        )
        .filter(pl.col("sequence").str.len_bytes().is_between(1, MAX_RESIDUES, closed="both"))
        .unique(subset=["chain", "sequence"], keep="first", maintain_order=True)
        .sort("chain", "sequence")
    )
    rows = [Row(sequence, chain, species, None) for sequence, chain, species in cleaned.iter_rows()]
    unknown = sorted({row.chain for row in rows} - set(TEACHER_STEMS))
    if unknown:
        fail(f"the corpus holds chains the teacher map does not know: {unknown}")
    print(f"corpus: {len(rows)} sequences kept ({before - len(rows)} rows empty, over-long or duplicate)")
    return rows


def largest_remainder(counts: dict[str, int], limit: int) -> dict[str, int]:
    """Quotas summing to `limit`, proportional to the counts (Hare quota)."""
    total = sum(counts.values())
    quotas = {chain: limit * count // total for chain, count in counts.items()}
    remainders = sorted(counts, key=lambda chain: (-(limit * counts[chain] % total), chain))
    for chain in remainders[: limit - sum(quotas.values())]:
        quotas[chain] += 1
    return quotas


def subsample(rows: list[Row], limit: int, rng: np.random.Generator) -> list[Row]:
    """A stratified subsample: every chain keeps its share, drawn without replacement."""
    if limit <= 0 or limit >= len(rows):
        return rows
    by_chain: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_chain.setdefault(row.chain, []).append(index)
    quotas = largest_remainder({chain: len(indices) for chain, indices in by_chain.items()}, limit)
    picked: list[int] = []
    for chain in sorted(by_chain):
        indices = by_chain[chain]
        quota = quotas[chain]
        if quota >= len(indices):
            picked.extend(indices)
        else:
            picked.extend(int(index) for index in rng.choice(indices, size=quota, replace=False))
    picked.sort()
    print(f"subsampled to {len(picked)} sequences, stratified by chain")
    return [rows[index] for index in picked]


def split(rows: list[Row], rng: np.random.Generator) -> tuple[list[Row], list[Row]]:
    """A seeded random 2% validation split (a cluster-aware split is future work)."""
    count = max(1, round(VALIDATION_FRACTION * len(rows)))
    if len(rows) - count < 1:
        fail("the corpus is too small to split off a validation set")
    order = rng.permutation(len(rows))
    validation = [rows[int(index)] for index in order[:count]]
    training = [rows[int(index)] for index in order[count:]]
    print(f"split: {len(training)} train, {len(validation)} validation")
    return training, validation


# ### The NAT


class NativeEncoderLayer(nn.Module):
    """The model.rs encoder layer: post-norm residuals around attention and FF.

    The submodules are declared norms-first so the state dict's order is the blob order
    of the checkpoint stub's manifest.
    """

    def __init__(self) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(HIDDEN, eps=1e-5)
        self.ff_layer_norm = nn.LayerNorm(HIDDEN, eps=1e-5)
        self.self_attention = SelfAttention()
        self.positionwise_feedforward = PositionwiseFeedforward()

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        attended, _ = self.self_attention(x, pad_mask=pad_mask)
        x = self.self_attn_layer_norm(x + attended)
        return self.ff_layer_norm(x + self.positionwise_feedforward(x))


class NativeEncoder(nn.Module):
    """The reused encoder over 27 input tokens: residues plus the two slot tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.tok_embedding = nn.Embedding(INPUT_VOCAB, HIDDEN)
        self.pos_embedding = nn.Embedding(MAX_LENGTH, HIDDEN)
        self.layers = nn.ModuleList(NativeEncoderLayer() for _ in range(LAYERS))

    def forward(self, ids: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.tok_embedding(ids) * math.sqrt(HIDDEN) + self.pos_embedding(positions)
        for layer in self.layers:
            x = layer(x, pad_mask)
        return x


class NativeModel(nn.Module):
    """The NAT: one encoder pass, and one output projection over every position.

    The head labels the residues 1..=L at the rows 1..=L, and carries the chain and the
    species logits at the two slot rows the input appends.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = NativeEncoder()
        self.fc_out = nn.Linear(HIDDEN, OUTPUT_VOCAB)

    def forward(self, ids: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.fc_out(self.encoder(ids, pad_mask))


# ### Batches and augmentation


def augment_row(
    sequence: str,
    labels: list[int],
    rng: np.random.Generator,
    max_flank: int = AUGMENT_FLANK,
    truncation_3p_rate: float = AUGMENT_TRUNCATION_RATE,
    extra_flank_rate: float = AUGMENT_EXTRA_FLANK_RATE,
) -> tuple[str, list[int]]:
    """The teacher's augmentation recipe: trimmed ends, then random flanks.

    The flanks are random standard residues the labels skip; the truncations cut the
    core, so the model sees numberings that start and end late. With probability
    extra_flank_rate, each end gets a further 5-20 random residues on top, so the
    model also sees long prefix/postfix runs. The flanks never push the input past
    the model's 200-residue context.
    """
    core, core_labels = sequence, labels
    if rng.random() < AUGMENT_TRUNCATION_RATE:
        cut = int(rng.integers(1, AUGMENT_TRUNCATION + 1))
        core, core_labels = core[cut:], core_labels[cut:]
    if rng.random() < truncation_3p_rate:
        cut = int(rng.integers(1, AUGMENT_TRUNCATION + 1))
        core, core_labels = core[: max(0, len(core) - cut)], core_labels[: max(0, len(core_labels) - cut)]
    budget = MAX_RESIDUES - len(core)
    before = int(rng.integers(0, min(max_flank, budget) + 1))
    after = int(rng.integers(0, min(max_flank, budget - before) + 1))
    if rng.random() < extra_flank_rate:
        extra = int(rng.integers(AUGMENT_EXTRA_FLANK_MIN, AUGMENT_EXTRA_FLANK_MAX + 1))
        before += min(extra, budget - before)
        extra = int(rng.integers(AUGMENT_EXTRA_FLANK_MIN, AUGMENT_EXTRA_FLANK_MAX + 1))
        after += min(extra, budget - before - after)
    prefix = "".join(
        STANDARD_RESIDUES[index] for index in rng.integers(0, len(STANDARD_RESIDUES), size=before)
    )
    suffix = "".join(
        STANDARD_RESIDUES[index] for index in rng.integers(0, len(STANDARD_RESIDUES), size=after)
    )
    return (
        prefix + core + suffix,
        [SKIP] * before + core_labels + [SKIP] * after,
    )


def build_batch(
    rows: list[Row],
    indices: list[int],
    rng: np.random.Generator | None,
    augment: bool,
    max_flank: int = AUGMENT_FLANK,
    truncation_3p_rate: float = AUGMENT_TRUNCATION_RATE,
    extra_flank_rate: float = AUGMENT_EXTRA_FLANK_RATE,
    insertion_weight: float = 1.0,
    flank_skip_weight: float = 1.0,
    internal_skip_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One padded batch: input ids, targets, per-row loss weights and residue mask.

    The input rows are [SOS] + residues + [EOS] + [chain, species slots]; the targets
    hold the teacher's labels at the residue rows and the metadata's chain and species
    at the slot rows. SOS, EOS and the padding carry weight 0, and padded keys are
    masked out of the attention, so a padded row computes what a single sequence would.

    The per-row weight is what makes the loss punish early termination specifically:
    the shipping walk breaks at the first SKIP once numbering has started, so a SKIP
    row is fatal only when a position row follows it in the same sequence. Such
    internal SKIPs get `internal_skip_weight`; SKIP rows with no position after them
    (prefix and postfix flanks, where SKIP is the correct label) get `flank_skip_weight`;
    insertion rows get `insertion_weight`; everything else 1.
    """
    prepared = []
    for index in indices:
        row = rows[index]
        sequence, labels = (
            augment_row(row.sequence, row.labels, rng, max_flank, truncation_3p_rate, extra_flank_rate)
            if augment
            else (row.sequence, row.labels)
        )
        prepared.append((sequence, labels, row.chain, row.species))
    width = max(len(sequence) for sequence, _, _, _ in prepared) + 4
    ids, targets, weights, residue_mask = [], [], [], []
    for sequence, labels, chain, species in prepared:
        row_ids = [SOS] + [residue_id(letter) for letter in sequence] + [EOS, CHAIN_SLOT, SPECIES_SLOT]
        row_targets = [PAD] + labels + [PAD, NAT_CHAIN_IDS[chain], NAT_SPECIES_IDS.get(species, 140)]
        # A SKIP is internal when a position label follows it in this row.
        position_after = [False] * (len(labels) + 1)
        for index in range(len(labels) - 1, -1, -1):
            position_after[index] = position_after[index + 1] or (
                POSITION_MIN <= labels[index] <= POSITION_MAX
            )
        row_weights = [0.0] + [
            (
                internal_skip_weight
                if target == SKIP and position_after[index]
                else flank_skip_weight
                if target == SKIP
                else insertion_weight
                if target == INSERTION
                else 1.0
            )
            for index, target in enumerate(labels)
        ] + [0.0, 1.0, 1.0]
        padding = width - len(row_ids)
        ids.append(row_ids + [PAD] * padding)
        targets.append(row_targets + [PAD] * padding)
        weights.append(row_weights + [0.0] * padding)
        residue_mask.append([0] + [1] * len(labels) + [0] * (padding + 3))
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(weights, dtype=torch.float32),
        torch.tensor(residue_mask, dtype=torch.bool),
    )


# ### Training and evaluation


def schedule_multiplier(step: int, total_steps: int) -> float:
    """Linear warmup to the peak, then cosine decay to 10% of it."""
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    remaining = total_steps - WARMUP_STEPS
    if remaining <= 0:
        return 1.0
    progress = min(1.0, (step - WARMUP_STEPS) / remaining)
    return LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * progress))


def has_monotonic_violation(labels: list[int]) -> bool:
    """Whether the argmax labels ever step back to an earlier IMGT position.

    The Rust Viterbi forbids the decrease by construction; the raw argmax need not, and
    this counts the sequences where it does.
    """
    current = 0
    for token in labels:
        if POSITION_MIN <= token <= POSITION_MAX:
            position = token - 3
            if position < current:
                return True
            current = position
    return False


def evaluate(model: NativeModel, rows: list[Row], batch_size: int) -> dict[str, float]:
    """Argmax metrics on the clean rows: per-position, the slots, and monotonicity.

    The span metrics measure what the shipping path actually does: its walk breaks
    at the first internal SKIP, so `skip_breaks` (a predicted SKIP at a numbered row
    once numbering started) and `span_end_match` (the last numbered row matches the
    teacher's) track the early-span-end failure directly.
    """
    model.eval()
    device = next(model.parameters()).device
    positions = correct = chains = species = full = violations = sequences = 0
    breaks = insertion_rows = insertion_hits = span_ends = 0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            indices = list(range(start, min(start + batch_size, len(rows))))
            ids, targets, _, residue_mask = build_batch(rows, indices, None, False)
            ids, targets, residue_mask = ids.to(device), targets.to(device), residue_mask.to(device)
            predicted = model(ids, pad_mask=ids == PAD).argmax(dim=-1)
            hits = (predicted == targets) & residue_mask
            positions += int(residue_mask.sum())
            correct += int(hits.sum())
            for row in range(len(indices)):
                length = int(residue_mask[row].sum())
                row_predicted = predicted[row].tolist()
                row_targets = targets[row].tolist()
                slot = length + 2  # the chain and species slots close the row
                chains += int(row_predicted[slot] == row_targets[slot])
                species += int(row_predicted[slot + 1] == row_targets[slot + 1])
                full += int(
                    all(
                        row_predicted[position] == row_targets[position]
                        for position in range(1, length + 1)
                    )
                )
                violations += int(has_monotonic_violation(row_predicted[1 : length + 1]))
                sequences += 1
                seen_numbered = False
                for index in range(1, length + 1):
                    target = row_targets[index]
                    token = row_predicted[index]
                    if POSITION_MIN <= target <= POSITION_MAX:
                        if token == SKIP:
                            breaks += int(seen_numbered)
                        else:
                            seen_numbered = True
                    elif target == INSERTION:
                        insertion_rows += 1
                        insertion_hits += int(token == INSERTION)
                span_ends += int(
                    max(
                        (index for index in range(1, length + 1) if POSITION_MIN <= row_targets[index] <= POSITION_MAX),
                        default=0,
                    )
                    == max(
                        (index for index in range(1, length + 1) if POSITION_MIN <= row_predicted[index] <= POSITION_MAX),
                        default=0,
                    )
                )
    return {
        "position_accuracy": correct / positions,
        "chain_accuracy": chains / sequences,
        "species_accuracy": species / sequences,
        "full_agreement": full / sequences,
        "monotonic_violation_rate": violations / sequences,
        "skip_break_rate": breaks / sequences,
        "insertion_recall": insertion_hits / max(insertion_rows, 1),
        "span_end_match": span_ends / sequences,
    }


def train_model(
    model: NativeModel,
    training: list[Row],
    validation: list[Row],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> dict[str, float]:
    """The training loop: two AdamW groups, warmup-cosine schedule, one eval per epoch."""
    device = next(model.parameters()).device
    parameters = [
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for name, p in parameters if not name.startswith("fc_out")], "lr": args.lr_encoder},
            {"params": [p for name, p in parameters if name.startswith("fc_out")], "lr": args.lr_head},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    steps_per_epoch = math.ceil(len(training) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: schedule_multiplier(step, total_steps)
    )
    log_every = max(1, steps_per_epoch // 25)
    print(f"training: {total_steps} steps ({steps_per_epoch} per epoch), warmup {WARMUP_STEPS} steps")
    print("epoch  position  chain  species  full    breaks  ins-recall  span-end")
    final: dict[str, float] = {}
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(training)).tolist()
        losses: list[float] = []
        for start in range(0, len(order), args.batch_size):
            ids, targets, weights, _ = build_batch(
                training,
                order[start : start + args.batch_size],
                rng,
                not args.no_augment,
                args.max_flank,
                args.truncation_3p_rate,
                args.extra_flank_rate,
                args.insertion_weight,
                args.flank_skip_weight,
                args.internal_skip_weight,
            )
            ids, targets, weights = ids.to(device), targets.to(device), weights.to(device)
            logits = model(ids, pad_mask=ids == PAD)
            per_position = F.cross_entropy(
                logits.transpose(1, 2), targets, label_smoothing=LABEL_SMOOTHING, reduction="none"
            )
            loss = (per_position * weights).sum() / weights.sum().clamp(min=1e-6)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([parameter for _, parameter in parameters], GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            step += 1
            losses.append(loss.item())
            if step % log_every == 0 or start + args.batch_size >= len(order):
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.4f}")
        metrics = evaluate(model, validation, args.batch_size)
        metrics["train_loss"] = sum(losses) / len(losses)
        final = metrics
        print(
            f"epoch {epoch}  {metrics['position_accuracy']:.4f}    "
            f"{metrics['chain_accuracy']:.3f}  {metrics['species_accuracy']:.3f}   "
            f"{metrics['full_agreement']:.3f}  {metrics['skip_break_rate']:.3f}  "
            f"{metrics['insertion_recall']:.3f}      {metrics['span_end_match']:.3f}"
        )
        if args.checkpoint_every and epoch % args.checkpoint_every == 0:
            export(model, args.out_dir / f"epoch-{epoch:02d}", metrics, args, epoch=epoch)
    return final


# ### The export


def export(
    model: NativeModel,
    out_dir: Path,
    metrics: dict,
    args: argparse.Namespace,
    epoch: int | None = None,
) -> None:
    """Write the NAT checkpoint in the blob format the Rust side embeds, then verify it.

    The blob order is the state dict's, which the module declares to match the stub
    manifest's: the embeddings, then per layer the two norms, the attention and the
    feed-forward, then the head. The manifest is checked against the stub when the stub
    is present, so a layout drift fails here and not on the Rust side.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    tensors = [(name, tuple(tensor.shape)) for name, tensor in state.items()]
    parameter_count = sum(math.prod(shape) for _, shape in tensors)

    stub = REPO_ROOT / "resources" / "nat" / f"{NAT_STEM}.json"
    if stub.is_file() and stub.resolve() != (out_dir / f"{NAT_STEM}.json").resolve():
        expected = json.loads(stub.read_text())
        expected_tensors = [(entry["name"], tuple(entry["shape"])) for entry in expected["tensors"]]
        if expected_tensors != tensors:
            fail("the export layout does not match the checkpoint stub's manifest")
        if expected["parameter_count"] != parameter_count:
            fail(f"the export holds {parameter_count} parameters, the stub says {expected['parameter_count']}")

    f32_path = out_dir / f"{NAT_STEM}.f32"
    with f32_path.open("wb") as blob:
        for name, _ in tensors:
            # Off the training device first: numpy reads host memory only.
            data = state[name].to("cpu", torch.float32).contiguous()
            blob.write(data.view(-1).numpy().astype("<f4").tobytes())
    manifest = {
        "kind": "nat",
        "layers": LAYERS,
        "parameter_count": parameter_count,
        "source": "scripts/train_nat.py on data/antigen_receptors_sample.parquet",
        "tensors": [{"name": name, "shape": list(shape)} for name, shape in tensors],
    }
    json_path = out_dir / f"{NAT_STEM}.json"
    json_path.write_text(json.dumps(manifest, indent=2) + "\n")
    torch.save(
        {
            "state_dict": state,
            "config": {
                "layers": LAYERS,
                "hidden": HIDDEN,
                "heads": HEADS,
                "ff": FF,
                "input_vocab": INPUT_VOCAB,
                "output_vocab": OUTPUT_VOCAB,
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr_encoder": args.lr_encoder,
                "lr_head": args.lr_head,
            },
            "epoch": epoch if epoch is not None else args.epochs,
            "metrics": metrics,
        },
        out_dir / f"{NAT_STEM}.pt",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # The export self-check: the files on disk must agree with each other and the count.
    floats = f32_path.stat().st_size // 4
    declared = sum(math.prod(entry["shape"]) for entry in json.loads(json_path.read_text())["tensors"])
    if floats != declared or floats != parameter_count:
        fail(
            f"the export self-check failed: {floats} floats on disk, {declared} declared, "
            f"{parameter_count} parameters"
        )
    print(f"exported {json_path} ({len(tensors)} tensors, {parameter_count} parameters)")
    print(f"exported {f32_path} ({f32_path.stat().st_size} bytes)")
    print(f"exported {out_dir / (NAT_STEM + '.pt')} and {out_dir / 'metrics.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data",
                        help="corpus parquet, HF cache directory, or directory holding either")
    parser.add_argument("--max-sequences", type=int, default=20000, help="stratified subsample size, 0 = all")
    parser.add_argument("--no-augment", action="store_true", help="skip augmentation, for debugging")
    parser.add_argument("--label-cache", type=Path, default=None, help="parquet cache of the teacher labels")
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="label the corpus into the label cache and stop: no training, no export",
    )
    parser.add_argument(
        "--dump-val",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the validation split with its teacher labels as JSONL and stop: "
        "the input of the Rust-side agreement scoring (examples/nat_agreement.rs). "
        "The flags must match the training run whose validation set is wanted.",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr-encoder", type=float, default=3e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument(
        "--insertion-weight",
        type=float,
        default=1.0,
        help="loss weight of the rows whose true class is the insertion token (1.0 = unweighted; "
        "insertions are 1%% of rows while the shipping path under-predicts them badly)",
    )
    parser.add_argument(
        "--flank-skip-weight",
        type=float,
        default=1.0,
        help="loss weight of the true-SKIP rows at the flanks (no position after them, where "
        "SKIP is correct). The flank augmentation makes such rows 27%% of all rows, so values "
        "below 1 keep them from dominating",
    )
    parser.add_argument(
        "--internal-skip-weight",
        type=float,
        default=1.0,
        help="loss weight of the true-SKIP rows that have a position after them: the shipping "
        "walk breaks at the first SKIP once numbering has started, so these rows are exactly "
        "the early-termination the loss should punish (try 10-25)",
    )
    parser.add_argument(
        "--max-flank",
        type=int,
        default=AUGMENT_FLANK,
        help=f"the flank augmentation's largest junk run at each end (default {AUGMENT_FLANK}; "
        "smaller values cut the SKIP mass the loss trains on)",
    )
    parser.add_argument(
        "--truncation-3p-rate",
        type=float,
        default=AUGMENT_TRUNCATION_RATE,
        help=f"per-sequence chance of cutting up to {AUGMENT_TRUNCATION} residues off the 3' end "
        f"(default {AUGMENT_TRUNCATION_RATE}; 0 keeps the model from learning that numberings "
        "end mid-domain)",
    )
    parser.add_argument(
        "--extra-flank-rate",
        type=float,
        default=AUGMENT_EXTRA_FLANK_RATE,
        help=f"per-sequence chance of adding {AUGMENT_EXTRA_FLANK_MIN}-{AUGMENT_EXTRA_FLANK_MAX} extra "
        f"random residues at each end, on top of the flank augmentation (default "
        f"{AUGMENT_EXTRA_FLANK_RATE}; long prefix/postfix runs are where early termination shows)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--init",
        type=Path,
        default=None,
        metavar="PT",
        help="a torch checkpoint from a previous run (its nat_*.pt) to warm-start the "
        "weights from, instead of the seeded random init",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        metavar="N",
        help="export an intermediate checkpoint into out-dir/epoch-XX every N epochs "
        "(0 = only the final export at the end of training)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="cpu, cuda, or auto (cuda when a GPU is present). Both the teachers' "
        "labeling decode and the NAT's training run there; a GPU labels an order of "
        "magnitude faster, since the decode's cost is its sequential depth.",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "resources" / "nat")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    """The torch device the NAT trains and evaluates on."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        fail("--device cuda, but no GPU is available")
    return device


def dump_val(validation: list[Row], path: Path) -> None:
    """The validation split with its teacher labels, one JSON object per line.

    The example `examples/nat_agreement.rs` reads this and scores the shipping Rust
    path against the teacher. The labels are one unified vocabulary id per residue
    of the sequence, in order.
    """
    with open(path, "w") as handle:
        for row in validation:
            labels = row.labels
            if labels is None or len(labels) != len(row.sequence):
                fail(f"unlabeled or misaligned labels at {row.chain} {row.sequence[:24]}…")
            handle.write(
                json.dumps(
                    {
                        "sequence": row.sequence,
                        "chain": row.chain,
                        "species": row.species,
                        "labels": labels,
                    }
                )
                + "\n"
            )
    print(f"validation: {len(validation)} rows dumped to {path}")


def main() -> None:
    global DEVICE
    args = parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    DEVICE = resolve_device(args.device)
    rows = load_corpus(args.data)
    rows = subsample(rows, args.max_sequences, rng)
    # The NAT's init is drawn before any teacher loads, so it depends on the seed only.
    model = NativeModel().to(DEVICE)
    if args.init is not None:
        checkpoint = torch.load(args.init, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print(f"warm-started the weights from {args.init}")
    print(f"device: {DEVICE}")
    self_check_teachers()
    rows = label_corpus(rows, args.label_cache)
    rows = [row for row in rows if row.labels is not None]
    if args.labels_only:
        print(f"labels-only: {len(rows)} labeled rows in {args.label_cache}")
        return
    training, validation = split(rows, rng)
    if args.dump_val:
        dump_val(validation, args.dump_val)
        return
    metrics = train_model(model, training, validation, args, rng)
    metrics.update(
        {
            "epochs": args.epochs,
            "seed": args.seed,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "train_sequences": len(training),
            "validation_sequences": len(validation),
            "teacher_stems": sorted({TEACHER_STEMS[row.chain] for row in rows}),
            "augmented": not args.no_augment,
        }
    )
    export(model, args.out_dir, metrics, args)


if __name__ == "__main__":
    main()
