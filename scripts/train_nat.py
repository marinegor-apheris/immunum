# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.6", "polars>=1.30", "numpy>=1.26", "pyarrow>=15"]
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
decodes with a monotonic Viterbi over the per-position label table, where IMGT numbers
may never decrease. The encoder reuses the layer of src/anarcii/model.rs verbatim
(post-norm, 4 heads, hidden 128, FF 512), stacked --layers deep; only the input
vocabulary grows from 25 to 27 tokens for the two slot tokens, and the output
projection labels all 148 unified vocabulary ids at every position.

The Viterbi also scores the step from one label to the next with a transition table:
how often IMGT position q follows position p, and how often an insertion follows p.
The table is counted here from the teacher's labels of the training split (per chain,
species averaged, shrunk towards the average of the chains), stored in the checkpoint's
manifest, and read by the Rust side. Training uses the same table: beside the
per-position cross-entropy, the loss has a sequence-level term, the negative
log-likelihood of the teacher's whole labelling under the Viterbi's own lattice (a
conditional random field), so the encoder is fitted to the read-off that ships.
--transitions none switches the table and that term off, which is the old recipe.

The pipeline: load and clean the corpus, subsample it stratified by chain, split off a
seeded random 2% validation set, label every sequence with the ported ANARCII teachers
(greedy, batched, optionally cached), train on the teacher's labels plus corpus
metadata, evaluate after every epoch, and export the weights in the NAT blob format
that the Rust side embeds.

Before anything trains, the teachers are rebuilt in torch from their exported .f32
blobs and manifests and must reproduce the first golden fixture of the antibody and
TCR models (the chain call and the score, within 0.1): a mismatch means the teacher
port is wrong, and the script aborts rather than train on garbage.

The export contract is the checkpoint stub's manifest, when resources/nat holds one
for the run's shape (nat_4_2_128_512.json for two layers: 28 tensors, 445,972
parameters), and within each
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
    --layers N         encoder layers (default 4; the first checkpoint had 2)
    --transitions MODE the transition table: per-chain (default), shared (one table for
                       every chain) or none (no table, cross-entropy only)
    --crf-weight X     weight of the sequence-level term (default 1.0)
    --ce-weight X      weight of the per-residue cross-entropy (default 1.0)
    --learn-transitions  fine-tune the table's listed scores instead of keeping the counts
    --out-dir PATH     where the checkpoint lands (default <repo>/resources/nat)
"""

import argparse
import itertools
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
TEACHER_DIR = REPO_ROOT / "resources" / "anarcii"
FIXTURE_DIR = REPO_ROOT / "fixtures"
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
DEFAULT_LAYERS = 4


def nat_stem(layers: int) -> str:
    """The checkpoint's file stem: heads, layers, hidden and feed-forward width."""
    return f"nat_{HEADS}_{layers}_{HIDDEN}_{FF}"


# The lattice of the Rust Viterbi (src/nat/decode.rs), which the sequence-level loss
# mirrors: the state is the last IMGT position reached, 0 for none yet.
STATES = 129
SKIP_BREAK_PENALTY = 3.0  # a SKIP once numbering has started; the same constant as decode.rs
CDR_RANGES = ((27, 38), (56, 65), (105, 117))  # postprocess.rs: insertions inside a CDR
CDR_INSERTION_STARTS = (32, 60, 111)  # may only anchor at these positions
NAT_CHAIN_NAMES = ("IGH", "IGL", "IGK", "TRA", "TRB", "TRG", "TRD")  # chain ids 133..=139
TRANSITION_FLOOR = 1e-4  # the probability of a forward step the table does not list
TRANSITION_KAPPA = 2.0  # pseudo-observations of the shared table in each chain's table
TRANSITION_GROUP_CAP = 1000  # a species (or chain) weighs in by its sequences, up to this many
NEG = -1e5  # "impossible" in the lattice sums: finite, so no gradient ever sees inf - inf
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
POSITION_128_LABEL = 131  # IMGT 128 (label = position + 3): the first constant-region residue
NEIGHBOUR_CHAIN_RATE = 0.6
NEIGHBOUR_ROUNDS = 4
NEIGHBOUR_RATE = 0.3  # of the numbered rows: a real second domain (whole or cut) joins the row as flank
NEIGHBOUR_LINKER_MAX = 15
MASK_ROW_RATE = 0.1  # of the rows: residues anywhere in the row (flanks included) are replaced by X
MASK_FRACTION = (0.02, 0.15)  # a masked row's own per-residue chance is drawn from this range
TAIL_STUB_RATE = 0.6  # of the rows that end at IMGT 127 on a chain that has a 128: chance the real constant region follows
TAIL_STUB_MAX = 30
# The constant-region starts a numbering continues into: the first residue is IMGT 128 for
# heavy, TRA and TRG (ANARCII labels it so; light chains and TRB end at 127).
TAIL_STUBS: dict[str, list[str]] = {
    "igh": [
        "ASTKGPSVFPLAPSSKSTSGGTAALGCLVK",  # human IgG1
        "ASTKGPSVFPLAPCSRSTSESTAALGCLVK",  # human IgG2/4
        "GSASAPTLFPLVSCENSPSDTSSVAVGCLA",  # human IgM
        "ASPTSPKVFPLSLCSTQPDGNVVIACLVQG",  # human IgA
        "AKTTPPSVYPLAPGSAAQTNSMVTLGCLVK",  # mouse IgG1
    ],
    "tca": ["NIQNPDPAVYQLRDSKSSDKSVCLFTDFDS", "IQNPEPAVYQLKDPRSQDSTLCLFTDFDSQ"],
    "tcg": ["DKQLDADVSPKPTIFLPSIAETKLQKAGTY"],
}
STANDARD_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"  # what the flanks draw from: no X

CACHE_SENTINEL = "__nat_label_cache_header__"


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


# ### Segments: what the set-valued loss is computed over
#
# Every residue falls in one segment: 1 prefix, 2..=8 the IMGT regions FR1, CDR1, FR2, CDR2,
# FR3, CDR3, FR4, 9 postfix; 0 is "no claim" (padding, and a SKIP in the middle of the numbering).
# The segment loss asks only that the residue's label is one of its segment's: SKIP for the
# flanks, an IMGT position of the region inside the domain (or the insertion token, in a CDR).

SEGMENT_PREFIX, SEGMENT_POSTFIX = 1, 9
SEGMENT_NAMES = ("none", "prefix", "FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4", "postfix")
REGION_STARTS = (1, 27, 39, 56, 66, 105, 118)  # FR1 1-26, CDR1 27-38, FR2 39-55, CDR2 56-65, FR3 66-104, CDR3 105-117, FR4 118-128


def region_of_position(position: int) -> int:
    return 2 + sum(position >= start for start in REGION_STARTS[1:])


# label id -> segment id, for the labels that are IMGT positions (0 for all others)
REGION_OF_LABEL = np.zeros(256, dtype=np.uint8)
for _position in range(1, 129):
    REGION_OF_LABEL[_position + 3] = region_of_position(_position)


def segment_allowed_labels() -> np.ndarray:
    """[10, OUTPUT_VOCAB] bool: the labels a residue of each segment may take."""
    allowed = np.zeros((10, OUTPUT_VOCAB), dtype=bool)
    allowed[SEGMENT_PREFIX, SKIP] = allowed[SEGMENT_POSTFIX, SKIP] = True
    for position in range(1, 129):
        allowed[region_of_position(position), position + 3] = True
    # The insertion token is a CDR's alone (IMGT puts its insertion sites at 32, 60 and 111-112): allowed in a
    # framework, a run of insertions would satisfy the loss wherever the model has no numbering to give.
    allowed[[3, 5, 7], INSERTION] = True
    return allowed


SEGMENT_ALLOWED = segment_allowed_labels()


def segments_from_labels(labels: np.ndarray) -> np.ndarray:
    """The segment ids of a [rows, residues] label matrix (PAD past each row's end).

    A position takes its IMGT region and an insertion the region of the position before it;
    a SKIP before the first position is prefix, one after the last postfix, and one inside
    the numbering belongs to nothing. A row with no position at all claims nothing.
    """
    is_position = (labels >= POSITION_MIN) & (labels <= POSITION_MAX)
    last = np.maximum.accumulate(REGION_OF_LABEL[labels], axis=1)
    later = np.cumsum(is_position[:, ::-1], axis=1, dtype=np.int16)[:, ::-1] - is_position
    numbered = is_position.any(axis=1)[:, None]
    skip = labels == SKIP
    segments = np.where(is_position | (labels == INSERTION), last, 0)
    segments = np.where(skip & (last == 0) & numbered, SEGMENT_PREFIX, segments)
    segments = np.where(skip & (later == 0) & (last > 0), SEGMENT_POSTFIX, segments)
    return segments.astype(np.uint8)


class Row(NamedTuple):
    """One corpus row: the cleaned sequence, its metadata, and the teacher's labels."""

    sequence: str
    chain: str
    species: str
    labels: list[int] | None
    # The row's loss weight, 1 unless --teacher-parquet balances the groups.
    weight: float = 1.0
    # A segment-only row (no numbering): the residue counts of FR1, CDR1, FR2, CDR2, FR3,
    # CDR3 and FR4, then the residues after the domain (a constant-region start: its first residue
    # is FR4's IMGT 128 on the chains that have one), in order. Its `labels` are None and only
    # the segment loss sees it.
    segments: tuple[int, ...] | None = None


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


# ### The pre-computed teacher numberings (--teacher-parquet)

TEACHER_SPECIES = {"alpaca": "camel"}  # the species slot has no id for alpaca: the camelids share one
NON_RESIDUE = re.compile("[^ACDEFGHIKLMNPQRSTVWXY]")
TEACHER_ROW_GROUP_COLUMNS = ["chain", "species", "ok", "label_chain_match", "sequence"]


def teacher_row_labels(sequence: str, positions: str, start: int, end: int) -> list[int] | None:
    """The NAT labels of one pre-computed numbering, or None when it does not align.

    `positions` holds one IMGT token per residue: a number, a number with an insertion
    letter, or `.` for a residue the teacher left unnumbered. The tokens start at the
    residue `start` (and end at `end`, inclusive), or, in the rows whose tokens cover the
    whole sequence, at residue 0. Insertion letters become the insertion token, `.` and
    everything outside the tokens become SKIP.
    """
    tokens = positions.split()
    length = len(sequence)
    if len(tokens) == length:
        offset = 0
    elif len(tokens) == end - start + 1 and end < length:
        offset = start
    else:
        return None
    labels = [SKIP] * length
    for index, token in enumerate(tokens, start=offset):
        if token == ".":
            continue
        if token.isdigit():
            position = int(token)
            if not 1 <= position <= POSITION_MAX - 3:
                return None
            labels[index] = position + 3
        elif token[:-1].isdigit() and token[-1].isalpha():
            labels[index] = INSERTION
        else:
            return None
    if not any(POSITION_MIN <= token <= POSITION_MAX for token in labels):
        return None
    return labels


class TeacherCorpus:
    """The pre-computed teacher numberings, read by row group so memory stays flat.

    Only rows the teacher numbered (`ok`) with a chain call that matches the corpus
    chain, and at most MAX_RESIDUES long, are eligible. The index is the row's place in
    the file; groups are (chain, species) pairs.
    """

    def __init__(self, path: Path):
        self.path = path
        self.file = pq.ParquetFile(path)
        groups, indices, clean = [], [], []
        offset = 0
        for group in range(self.file.num_row_groups):
            frame = pl.from_arrow(self.file.read_row_group(group, columns=TEACHER_ROW_GROUP_COLUMNS))
            # A row that holds anything but the 20 amino acids and X (B, Z, U, ...) is never trained on or
            # validated on; it still takes its place in the split, so that the held-out rows of an earlier run stay held out
            valid = frame.select(
                (~pl.col("sequence").str.to_uppercase().str.contains("[^ACDEFGHIKLMNPQRSTVWYX]")).fill_null(False)
            ).to_series().to_numpy()
            keep = frame.select(
                (
                    pl.col("ok")
                    & pl.col("label_chain_match")
                    & pl.col("sequence").str.len_bytes().is_between(1, MAX_RESIDUES, closed="both")
                ).fill_null(False)
            ).to_series().to_numpy()
            names = (frame["chain"] + "|" + frame["species"]).to_numpy()
            groups.append(names[keep])
            clean.append(valid[keep])
            indices.append(np.flatnonzero(keep) + offset)
            offset += frame.height
        self.rows = offset
        names = np.concatenate(groups)
        self.indices = np.concatenate(indices)
        self.clean = np.concatenate(clean)
        print(f"teacher corpus: {int((~self.clean).sum())} eligible rows hold a letter other than the 20 amino acids and X; they are left out")
        self.group_names, self.group_of = np.unique(names, return_inverse=True)
        print(f"teacher corpus: {len(self.indices)} of {self.rows} rows eligible, {len(self.group_names)} chain|species groups")

    def pools(self, validation_cap: int, rng: np.random.Generator):
        """Per group: (training pool, validation rows), indices into the file. A group
        holds out 5% of its rows for validation, at most `validation_cap`."""
        training, validation = {}, {}
        for group in range(len(self.group_names)):
            members = self.indices[self.group_of == group]
            usable = self.clean[self.group_of == group]
            order = rng.permutation(len(members))
            members, usable = members[order], usable[order]
            held = min(validation_cap, len(members) // 20)
            validation[group], training[group] = members[:held][usable[:held]], members[held:][usable[held:]]
        return training, validation

    def read(self, wanted: np.ndarray) -> tuple[list[Row], list[int]]:
        """The labeled rows at the file indices `wanted`, in file order, and the group
        of each."""
        wanted = np.sort(wanted)
        group_index = {name: g for g, name in enumerate(self.group_names)}
        rows: list[Row] = []
        row_groups: list[int] = []
        dropped = 0
        offset = 0
        for group in range(self.file.num_row_groups):
            count = self.file.metadata.row_group(group).num_rows
            low, high = np.searchsorted(wanted, [offset, offset + count])
            if high > low:
                frame = pl.from_arrow(
                    self.file.read_row_group(
                        group, columns=["sequence", "chain", "species", "positions", "query_start", "query_end"]
                    )
                )[wanted[low:high] - offset]
                for sequence, chain, species, positions, start, end in frame.iter_rows():
                    labels = teacher_row_labels(sequence, positions, start, end)
                    if labels is None:
                        dropped += 1
                        continue
                    # As load_corpus cleans: upper case, anything outside the alphabet is X.
                    sequence = NON_RESIDUE.sub("X", sequence.upper())
                    rows.append(Row(sequence, chain, TEACHER_SPECIES.get(species, species), labels))
                    row_groups.append(group_index[f"{chain}|{species}"])
            offset += count
        if dropped:
            print(f"  {dropped} of {len(wanted)} rows did not align their tokens with the sequence and were dropped")
        return rows, row_groups


def draw_epoch(
    pools: dict[int, np.ndarray], total: int, floor: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """One epoch's file indices and their groups: `total` rows drawn without replacement,
    in proportion to the groups' sizes, except that every group gets at least `floor`
    (all of it, when it holds fewer). The rest of the groups share what remains."""
    sizes = {group: len(pool) for group, pool in pools.items()}
    quotas: dict[int, int] = {}
    free = dict(sizes)
    while True:
        budget = total - sum(quotas.values())
        shares = largest_remainder({str(g): n for g, n in free.items()}, budget)
        low = [g for g in free if shares[str(g)] < min(floor, sizes[g])]
        if not low:
            quotas.update({g: shares[str(g)] for g in free})
            break
        for g in low:
            quotas[g] = min(floor, sizes[g])
            del free[g]
    picked, groups = [], []
    for group, quota in sorted(quotas.items()):
        picked.append(rng.choice(pools[group], size=quota, replace=False))
        groups.append(np.full(quota, group))
    return np.concatenate(picked), np.concatenate(groups)


def focused_rows(
    corpus: TeacherCorpus, pools, chains: list[str], total: int, share: float, rng: np.random.Generator, label: str
) -> list[Row]:
    """An epoch that concentrates on some chains: `share` of the rows come from the
    groups of `chains` (the same number from each group, drawn with replacement, since
    these groups are small and the augmentation makes every repeat a new input), the rest
    from every other group alike, without replacement. The rows carry weight 1, so the
    composition alone sets the emphasis."""
    focus = [g for g, name in enumerate(corpus.group_names) if name.split("|")[0] in chains]
    other = [g for g in pools if g not in focus]
    if not focus:
        fail(f"--focus-chains {chains} match no group of {sorted(corpus.group_names)}")
    n_focus = round(total * share)
    picked = []
    for g in focus:
        picked.append(rng.choice(pools[g], size=n_focus // len(focus), replace=True))
    each = (total - n_focus) // len(other)
    for g in other:
        picked.append(rng.choice(pools[g], size=min(each, len(pools[g])), replace=False))
    wanted = np.concatenate(picked)
    print(f"{label}: {len(wanted)} rows: {n_focus // len(focus) * len(focus)} from "
          + ", ".join(corpus.group_names[g] for g in focus)
          + f" (pools of {[len(pools[g]) for g in focus]}), {each} from each of {len(other)} other groups")
    rows, _ = corpus.read(wanted)
    return rows


def balanced_rows(
    corpus: TeacherCorpus, pools, total: int, floor: int, rng: np.random.Generator, label: str,
    boost: dict[str, float] | None = None,
) -> list[Row]:
    """An epoch of labeled rows whose loss weights are the inverse of their group's
    count in the epoch, normalised so that the weights sum to 1 over the epoch: every
    group carries the same total weight, whatever its size, so a group with a tenth of
    another's rows weighs ten times as much per row. `Row.weight` is that weight times
    the number of rows, a mean of 1.

    `boost` ({"chain|species": factor}) upsamples the groups a benchmark found weak: such a
    group gets `factor` times its rows, drawn again with replacement when its pool is too
    small (each copy is augmented on its own), and `factor` shares of the loss weight."""
    wanted, groups = draw_epoch(pools, total, floor, rng)
    shares: dict[int, float] = {}
    if boost:
        index = {name: g for g, name in enumerate(corpus.group_names)}
        for name, factor in boost.items():
            if name not in index:
                fail(f"--boost names {name!r}, which is not one of {sorted(index)}")
            shares[index[name]] = factor
            group = index[name]
            have = int((groups == group).sum())
            more = int(round(have * (factor - 1)))
            if more > 0:
                wanted = np.concatenate([wanted, rng.choice(pools[group], size=more, replace=True)])
                groups = np.concatenate([groups, np.full(more, group)])
    counts = Counter(groups.tolist())
    print(f"{label}: {len(wanted)} rows, per group: "
          + ", ".join(f"{corpus.group_names[g]} {n}" for g, n in sorted(counts.items())))
    rows, row_groups = corpus.read(wanted)
    kept = Counter(row_groups)
    share = {g: shares.get(g, 1.0) for g in kept}
    weights = {g: share[g] / (sum(share.values()) * n) for g, n in kept.items()}
    assert abs(sum(weights[g] * n for g, n in kept.items()) - 1.0) < 1e-9
    ratio = max(weights.values()) / min(weights.values())
    print(f"{label}: weights sum to 1 over the epoch, one share per group; heaviest row {ratio:.0f}x the lightest")
    count = len(rows)
    return [row._replace(weight=weights[g] * count) for row, g in zip(rows, row_groups)]


GENAIRR_SEGMENT_COLUMNS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]
GENAIRR_CHAINS = {"IGH": "igh", "IGK": "igk", "IGL": "igl", "TRA": "tca", "TRB": "tcb", "TRG": "tcg", "TRD": "tcd"}
GENAIRR_SPECIES = {"alpaca": "camel", "dromedary": "camel", "mouse_c57bl6j": "mouse"}
FR4_POSITIONS = 11  # IMGT 118-128
HAS_POSITION_128 = {"igh", "tca", "tcg"}  # the chains whose IMGT 128 is the first residue after the J segment


class SegmentCorpus:
    """The segment-only dataset (GenAIRR): one substring per region, no numbering.

    The file is read one row group at a time and only the needed columns. Its groups are
    (species, chain) pairs of consecutive row groups; the last row group of each is held
    out for validation and an epoch draws its rows from a random other row group of each.
    Only productive sequences without a stop codon, at most MAX_RESIDUES long, are used.
    """

    def __init__(self, path: Path):
        self.path = path
        self.file = pq.ParquetFile(path)
        # A v2 file also has a `profile` (cow_ultralong, vhh): a special population of its species|chain, a group of its own
        profiled = "profile" in self.file.schema_arrow.names
        by_group: dict[tuple[str, str, str], list[int]] = {}
        for index in range(self.file.num_row_groups):
            names = self.file.read_row_group(index, columns=["species", "chain"] + (["profile"] if profiled else [])).slice(0, 1).to_pylist()[0]
            by_group.setdefault((names["species"], names["chain"], names.get("profile") or "none"), []).append(index)
        self.groups = {key: value for key, value in by_group.items() if key[1] in GENAIRR_CHAINS}
        print(f"segment corpus: {self.file.metadata.num_rows} rows, {len(self.groups)} species|chain groups")

    def read(self, row_group: int, species: str, chain: str, count: int, rng: np.random.Generator) -> list[Row]:
        """Up to `count` rows of one row group, drawn at random without replacement."""
        # `tail_aa` (data/genairr_dataset.py --tail-rate): the start of the constant region after the domain
        has_tail = "tail_aa" in self.file.schema_arrow.names
        frame = pl.from_arrow(
            self.file.read_row_group(
                row_group, columns=GENAIRR_SEGMENT_COLUMNS + ["productive", "stop_codon"] + (["tail_aa"] if has_tail else [])
            )
        )
        if not has_tail:
            frame = frame.with_columns(pl.lit("").alias("tail_aa"))
        frame = frame.with_columns(pl.col("tail_aa").fill_null(""))
        frame = frame.filter(pl.col("productive") & ~pl.col("stop_codon"))
        lengths = sum(frame[column].str.len_bytes() for column in GENAIRR_SEGMENT_COLUMNS) + frame["tail_aa"].str.len_bytes()
        frame = frame.filter(lengths <= MAX_RESIDUES)
        frame = frame.filter(pl.all_horizontal(pl.col(c).str.len_bytes() > 0 for c in GENAIRR_SEGMENT_COLUMNS))
        if frame.height > count:
            frame = frame[rng.choice(frame.height, size=count, replace=False)]
        names = pl.concat_str(GENAIRR_SEGMENT_COLUMNS + ["tail_aa"])
        sequences = frame.select(names.alias("sequence"))["sequence"].to_list()
        counts = frame.select([pl.col(c).str.len_bytes() for c in GENAIRR_SEGMENT_COLUMNS + ["tail_aa"]]).rows()
        species = GENAIRR_SPECIES.get(species, species)
        chain_name = GENAIRR_CHAINS[chain]
        rows = []
        for sequence, parts in zip(sequences, counts):
            *regions, tail = parts
            if tail and chain_name in HAS_POSITION_128 and regions[-1] < FR4_POSITIONS:
                # the tail's first residue is IMGT 128, which belongs to FR4; the rest is postfix. A J segment
                # that already fills IMGT 118-128 (11 residues, as in some camelid alleles) leaves the tail
                # past the numbering: it is all postfix.
                regions[-1] += 1
                tail -= 1
            rows.append(Row(NON_RESIDUE.sub("X", sequence.upper()), chain_name, species, None, 1.0, (*regions, tail)))
        return rows

    def draw(self, total: int, rng: np.random.Generator, label: str) -> list[Row]:
        """`total` rows, the same number from each species|chain group (training row groups)."""
        each = math.ceil(total / len(self.groups))
        rows: list[Row] = []
        for (species, chain, _), indices in sorted(self.groups.items()):
            rows += self.read(int(rng.choice(indices[:-1])), species, chain, each, rng)
        print(f"{label}: {len(rows)} segment rows, {each} from each of {len(self.groups)} species|chain groups")
        return rows

    def validation(self, per_group: int, rng: np.random.Generator) -> list[Row]:
        rows: list[Row] = []
        for (species, chain, _), indices in sorted(self.groups.items()):
            rows += self.read(indices[-1], species, chain, per_group, rng)
        return rows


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

    def __init__(self, layers: int) -> None:
        super().__init__()
        self.tok_embedding = nn.Embedding(INPUT_VOCAB, HIDDEN)
        self.pos_embedding = nn.Embedding(MAX_LENGTH, HIDDEN)
        self.layers = nn.ModuleList(NativeEncoderLayer() for _ in range(layers))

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

    def __init__(self, layers: int = DEFAULT_LAYERS) -> None:
        super().__init__()
        self.encoder = NativeEncoder(layers)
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


class EpochData(NamedTuple):
    """An epoch's rows as padded arrays, ready to be sliced into batches.

    `residues` and `labels` are (rows, MAX_RESIDUES) uint8, PAD past each sequence's
    end; `lengths` counts the residues; `chain` is the chain id minus CHAIN_CALL_MIN, an
    index into the transition tables; `chain_id` and `species_id` are the slots' targets.
    """

    residues: np.ndarray
    labels: np.ndarray
    lengths: np.ndarray
    chain: np.ndarray
    chain_id: np.ndarray
    species_id: np.ndarray
    weight: np.ndarray
    segments: np.ndarray  # (rows, MAX_RESIDUES) uint8 segment ids, 0 past the end
    numbered: np.ndarray  # bool: the row has a numbering (else only the segment loss sees it)
    species_known: np.ndarray  # bool: the species slot is trained on this row


RESIDUE_IDS = np.full(256, INPUT_X, dtype=np.uint8)
for _letter in INPUT_RESIDUES:
    RESIDUE_IDS[ord(_letter)] = INPUT_RESIDUES.index(_letter) + 4
FLANK_IDS = np.array([residue_id(letter) for letter in STANDARD_RESIDUES], dtype=np.uint8)
CONSERVED_POSITIONS = (23, 41, 89, 104, 118, 119, 121, 128)
CONSERVED_LABELS = torch.tensor([position + 3 for position in CONSERVED_POSITIONS])
FLANK_WIDTH = AUGMENT_FLANK + AUGMENT_EXTRA_FLANK_MAX  # the most one end can gain
AUGMENT_CHUNK = 100_000  # rows augmented per polars pass


def pad_rows(flat: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """The concatenated rows as a (rows, MAX_RESIDUES) matrix, PAD after each row."""
    matrix = np.full((len(lengths), MAX_RESIDUES), PAD, dtype=np.uint8)
    matrix[np.arange(MAX_RESIDUES)[None, :] < lengths[:, None]] = flat
    return matrix


def prepare_epoch(
    rows: list[Row],
    rng: np.random.Generator | None,
    augment: bool,
    max_flank: int = AUGMENT_FLANK,
    truncation_3p_rate: float = AUGMENT_TRUNCATION_RATE,
    extra_flank_rate: float = AUGMENT_EXTRA_FLANK_RATE,
    tail_stub_rate: float = TAIL_STUB_RATE,
    mask_row_rate: float = MASK_ROW_RATE,
    neighbour_rate: float = NEIGHBOUR_RATE,
    neighbour_chain_rate: float = NEIGHBOUR_CHAIN_RATE,
) -> EpochData:
    """Pad (and, with `rng`, augment) a whole epoch at once.

    The augmentation is augment_row's recipe, drawn for every row in numpy and applied
    as polars list expressions, which run on every core: trimmed ends, then random
    flanks the labels skip, then (with a chance) extra flank, none of it past the
    model's context.
    """
    lengths = np.fromiter((len(row.sequence) for row in rows), dtype=np.int64, count=len(rows))
    flat_residues = RESIDUE_IDS[np.frombuffer("".join(row.sequence for row in rows).encode("ascii"), dtype=np.uint8)]
    flat_labels = np.fromiter(
        itertools.chain.from_iterable(row.labels if row.labels is not None else [SKIP] * len(row.sequence) for row in rows),
        dtype=np.uint8,
        count=int(lengths.sum()),
    )
    residues, labels = pad_rows(flat_residues, lengths), pad_rows(flat_labels, lengths)
    numbered = np.fromiter((row.labels is not None for row in rows), dtype=bool, count=len(rows))
    # The segments: from the labels of a numbered row, from the substrings of the other.
    segments = np.zeros_like(labels)
    for low in range(0, len(rows), AUGMENT_CHUNK):
        high = min(low + AUGMENT_CHUNK, len(rows))
        segments[low:high] = segments_from_labels(labels[low:high])
    if not numbered.all():
        only = np.flatnonzero(~numbered)
        parts = np.array([rows[i].segments for i in only], dtype=np.int64)
        flat = np.repeat(np.tile(np.arange(2, 2 + parts.shape[1], dtype=np.uint8), len(only)), parts.ravel())
        segments[only] = pad_rows(flat, lengths[only])
    lengths_before, lengths_residues = lengths.copy(), residues
    if augment:
        count = len(rows)
        cut5 = np.where(rng.random(count) < AUGMENT_TRUNCATION_RATE, rng.integers(1, AUGMENT_TRUNCATION + 1, count), 0)
        cut5 = np.minimum(cut5, lengths)
        cut3 = np.where(rng.random(count) < truncation_3p_rate, rng.integers(1, AUGMENT_TRUNCATION + 1, count), 0)
        cut3 = np.minimum(cut3, lengths - cut5)
        core = lengths - cut5 - cut3
        budget = MAX_RESIDUES - core
        before = (rng.random(count) * (np.minimum(max_flank, budget) + 1)).astype(np.int64)
        after = (rng.random(count) * (np.minimum(max_flank, budget - before) + 1)).astype(np.int64)
        extra = rng.random(count) < extra_flank_rate
        extra_before = rng.integers(AUGMENT_EXTRA_FLANK_MIN, AUGMENT_EXTRA_FLANK_MAX + 1, count)
        before = before + np.where(extra, np.minimum(extra_before, budget - before), 0)
        extra_after = rng.integers(AUGMENT_EXTRA_FLANK_MIN, AUGMENT_EXTRA_FLANK_MAX + 1, count)
        after = after + np.where(extra, np.minimum(extra_after, budget - before - after), 0)
        # A core that ends at IMGT 127 on a chain with a 128 may be followed by the real
        # constant region, whose first residue is 128: the corpus rows stop at the J segment,
        # and a flank labelled SKIP after 127 would teach the model to drop the 128.
        last_label = labels[np.arange(count), np.maximum(lengths - 1, 0)]
        stub_rows = np.zeros(count, dtype=bool)
        stub_chosen = np.zeros(count, dtype=np.int64)
        stub_length = np.zeros(count, dtype=np.int64)
        if tail_stub_rate > 0:
            chains = np.array([row.chain for row in rows])
            stub_rows = (
                numbered & (cut3 == 0) & (last_label == POSITION_128_LABEL - 1)
                & np.isin(chains, list(TAIL_STUBS)) & (rng.random(count) < tail_stub_rate)
            )
            stub_length = np.where(stub_rows, rng.integers(1, TAIL_STUB_MAX + 1, count), 0)
            room = budget - before
            stub_length = np.minimum(stub_length, room)
            stub_rows &= stub_length > 0
            stub_length = np.where(stub_rows, stub_length, 0)
            after = np.where(stub_rows, np.maximum(after, stub_length), after)
        def assemble(column: str, flank: str, end_flank: str) -> pl.Expr:
            return (
                pl.concat_list(
                    pl.col(flank).list.head(pl.col("before")),
                    pl.col(column).list.slice(pl.col("cut5"), pl.col("core")),
                    pl.col(end_flank).list.head(pl.col("after")),
                    pl.col("pad"),
                )
                .list.head(MAX_RESIDUES)
                .list.to_array(MAX_RESIDUES)
            )

        # In chunks, so the list columns of a million rows never sit in memory together.
        out_residues = np.empty_like(residues)
        out_labels = np.empty_like(labels)
        out_segments = np.empty_like(segments)
        for low in range(0, count, AUGMENT_CHUNK):
            high = min(low + AUGMENT_CHUNK, count)
            size = high - low
            frame = pl.DataFrame(
                {
                    "residues": pl.Series(residues[low:high]).cast(pl.List(pl.UInt8)),
                    "labels": pl.Series(labels[low:high]).cast(pl.List(pl.UInt8)),
                    "prefix": pl.Series(FLANK_IDS[rng.integers(0, len(FLANK_IDS), (size, FLANK_WIDTH))]).cast(pl.List(pl.UInt8)),
                    "suffix": pl.Series(FLANK_IDS[rng.integers(0, len(FLANK_IDS), (size, FLANK_WIDTH))]).cast(pl.List(pl.UInt8)),
                    "skips": pl.Series(np.full((size, FLANK_WIDTH), SKIP, dtype=np.uint8)).cast(pl.List(pl.UInt8)),
                    "segments": pl.Series(segments[low:high]).cast(pl.List(pl.UInt8)),
                    "heads": pl.Series(np.full((size, FLANK_WIDTH), SEGMENT_PREFIX, dtype=np.uint8)).cast(pl.List(pl.UInt8)),
                    "tails": pl.Series(np.full((size, FLANK_WIDTH), SEGMENT_POSTFIX, dtype=np.uint8)).cast(pl.List(pl.UInt8)),
                    "pad": pl.Series(np.zeros((size, MAX_RESIDUES), dtype=np.uint8)).cast(pl.List(pl.UInt8)),
                    "cut5": cut5[low:high], "core": core[low:high],
                    "before": before[low:high], "after": after[low:high],
                }
            )
            out = frame.select(
                assemble("residues", "prefix", "suffix").alias("residues"),
                assemble("labels", "skips", "skips").alias("labels"),
                assemble("segments", "heads", "tails").alias("segments"),
            )
            out_residues[low:high] = out["residues"].to_numpy()
            out_labels[low:high] = out["labels"].to_numpy()
            out_segments[low:high] = out["segments"].to_numpy()
        residues, labels, segments = out_residues, out_labels, out_segments
        lengths = before + core + after
        if stub_rows.any():
            chains = np.array([row.chain for row in rows])
            for chain, stubs in TAIL_STUBS.items():
                chosen = np.flatnonzero(stub_rows & (chains == chain))
                if not len(chosen):
                    continue
                table = np.full((len(stubs), TAIL_STUB_MAX), PAD, dtype=np.uint8)
                for index, stub in enumerate(stubs):
                    table[index, : len(stub[:TAIL_STUB_MAX])] = RESIDUE_IDS[np.frombuffer(stub[:TAIL_STUB_MAX].encode("ascii"), dtype=np.uint8)]
                variant = rng.integers(0, len(stubs), len(chosen))
                offsets = np.arange(TAIL_STUB_MAX)[None, :]
                live = offsets < stub_length[chosen][:, None]
                columns = np.minimum((before + core)[chosen][:, None] + offsets, residues.shape[1] - 1)
                target_rows = np.broadcast_to(chosen[:, None], columns.shape)
                residues[target_rows[live], columns[live]] = table[variant][live]
                labels[target_rows[live], columns[live]] = SKIP
                segments[target_rows[live], columns[live]] = SEGMENT_POSTFIX
                first = (before + core)[chosen]
                labels[chosen, first] = POSITION_128_LABEL
                segments[chosen, first] = 8
        if neighbour_rate > 0:
            # The windowed decoder hands the model windows with two domains, or a whole domain
            # beside one a window edge cut, and the model must number exactly one of them. Here a
            # second real domain (another row of the epoch, often cut) joins a row on either side,
            # labelled SKIP like any flank; the decoder finds the other one from the residues left.
            width = residues.shape[1]
            previous = None
            for round_ in range(NEIGHBOUR_ROUNDS):
                # a second round only extends the rows the first one gave a neighbour: long inputs, up to the context
                if round_ == 0:
                    chosen = np.flatnonzero(numbered & (rng.random(count) < neighbour_rate))
                else:
                    chosen = previous[rng.random(len(previous)) < neighbour_chain_rate]
                if not len(chosen):
                    break
                other = rng.integers(0, count, len(chosen))
                source_length = lengths_before[other]
                take = np.maximum(1, (source_length * rng.uniform(0.3, 1.0, len(chosen))).astype(np.int64))
                linker = rng.integers(0, NEIGHBOUR_LINKER_MAX + 1, len(chosen))
                room = width - lengths[chosen]
                after_side = rng.random(len(chosen)) < 0.5
                take = np.minimum(take, np.maximum(room - linker, 0))
                extra = np.where(take > 0, linker + take, 0)
                cut_link = linker
                columns = np.arange(width)[None, :]
                for side in (True, False):
                    pick = np.flatnonzero((after_side == side) & (take > 0))
                    rows_ = chosen[pick]
                    if not len(rows_):
                        continue
                    n = extra[pick][:, None]
                    l = cut_link[pick][:, None]
                    # the neighbour part: `l` linker residues, then `take` residues of the other row, from its
                    # start (before side keeps the end of a cut domain) or its end
                    src = other[pick][:, None]
                    src_len = source_length[pick][:, None]
                    tk = take[pick][:, None]
                    if side:
                        local = columns - lengths[rows_][:, None]  # 0 at the first appended column
                        inside = (local >= 0) & (local < n)
                        from_other = local - l
                        start = 0
                        index = np.clip(start + from_other, 0, width - 1)
                    else:
                        # prepend: the neighbour part first, then the row shifted right by n
                        local = columns
                        inside = local < n
                        from_other = local - l
                        index = np.clip(src_len - tk + from_other, 0, width - 1)
                    neighbour = np.where(
                        (from_other >= 0) & inside,
                        lengths_residues[src[:, 0][:, None], index],
                        FLANK_IDS[rng.integers(0, len(FLANK_IDS), (len(rows_), width))],
                    )
                    if side:
                        block = residues[rows_]
                        block = np.where(inside, neighbour, block)
                        residues[rows_] = block
                        labels[rows_] = np.where(inside, SKIP, labels[rows_])
                        segments[rows_] = np.where(inside, SEGMENT_POSTFIX, segments[rows_])
                    else:
                        shifted = np.clip(columns - n, 0, width - 1)
                        shift_valid = columns >= n
                        for array, fill in ((residues, None), (labels, SKIP), (segments, SEGMENT_PREFIX)):
                            moved = np.take_along_axis(array[rows_], shifted, axis=1)
                            head = neighbour if array is residues else np.full_like(moved, fill)
                            array[rows_] = np.where(inside, head, np.where(shift_valid, moved, PAD if array is residues else 0))
                    lengths[rows_] = lengths[rows_] + extra[pick]
                previous = chosen[take > 0]
        if mask_row_rate > 0:
            # As in masked-language-model training: a tenth of the rows have residues replaced
            # by X, uniformly over the whole row, flanks included. The labels stay the teacher's,
            # so the model learns to number through unknown residues (ANARCII does the same).
            masked_rows = rng.random(count) < mask_row_rate
            chance = rng.uniform(*MASK_FRACTION, count)
            draw = rng.random(residues.shape) < chance[:, None]
            inside = np.arange(residues.shape[1])[None, :] < lengths[:, None]
            residues[draw & inside & masked_rows[:, None]] = INPUT_X
    return EpochData(
        residues,
        labels,
        lengths,
        np.array([NAT_CHAIN_IDS[row.chain] - CHAIN_CALL_MIN for row in rows], dtype=np.int64),
        np.array([NAT_CHAIN_IDS[row.chain] for row in rows], dtype=np.int64),
        np.array([NAT_SPECIES_IDS.get(row.species, 140) for row in rows], dtype=np.int64),
        np.array([row.weight for row in rows], dtype=np.float32),
        segments,
        numbered,
        numbered | np.array([row.species in NAT_SPECIES_IDS for row in rows], dtype=bool),
    )


def make_batch(
    data: EpochData,
    indices: np.ndarray,
    device: torch.device,
    insertion_weight: float = 0.5,
    flank_skip_weight: float = 1.0,
    internal_skip_weight: float = 1.0,
    conserved_weight: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One padded batch, built on `device` from slices of the epoch's arrays: input ids,
    targets, per-row loss weights, residue mask, and each sequence's chain as an index
    into the transition tables (chain id - 133), then the segment ids [batch, residues]
    and which rows are numbered. A segment-only row has no label targets: its residue rows
    weigh 0 (only the segment loss reads them) and its species slot weighs 0 unless the
    species is one the slot names.

    The input rows are [SOS] + residues + [EOS] + [chain, species slots]; the targets
    hold the teacher's labels at the residue rows and the metadata's chain and species
    at the slot rows. SOS, EOS and the padding carry weight 0, and padded keys are
    masked out of the attention, so a padded row computes what a single sequence would.

    The per-row weight is what makes the loss punish early termination specifically:
    the shipping walk breaks at the first SKIP once numbering has started, so a SKIP
    row is fatal only when a position row follows it in the same sequence. Such
    internal SKIPs get `internal_skip_weight`; SKIP rows with no position after them
    (prefix and postfix flanks, where SKIP is the correct label) get `flank_skip_weight`;
    insertion rows get `insertion_weight`; the framework anchors (IMGT 23, 41, 89, 104, 118,
    119, 121 and 128, the first constant-region residue) get `conserved_weight`, so the
    cysteines and the tryptophan count for more than an insertion like 111A; everything
    else 1. Every weight is scaled by
    the sequence's own weight.
    """
    lengths = torch.from_numpy(data.lengths[indices]).to(device)
    longest = int(lengths.max())
    width = longest + 4
    batch = len(indices)
    rows = torch.arange(batch, device=device)
    residues = torch.from_numpy(data.residues[indices, :longest]).to(device).long()
    labels = torch.from_numpy(data.labels[indices, :longest]).to(device).long()
    row_weight = torch.from_numpy(data.weight[indices]).to(device)

    ids = torch.full((batch, width), PAD, dtype=torch.long, device=device)
    ids[:, 0] = SOS
    ids[:, 1 : 1 + longest] = residues
    ids[rows, lengths + 1] = EOS
    ids[rows, lengths + 2] = CHAIN_SLOT
    ids[rows, lengths + 3] = SPECIES_SLOT

    targets = torch.full((batch, width), PAD, dtype=torch.long, device=device)
    targets[:, 1 : 1 + longest] = labels
    targets[rows, lengths + 2] = torch.from_numpy(data.chain_id[indices]).to(device)
    targets[rows, lengths + 3] = torch.from_numpy(data.species_id[indices]).to(device)

    valid = torch.arange(longest, device=device)[None, :] < lengths[:, None]
    is_position = (labels >= POSITION_MIN) & (labels <= POSITION_MAX)
    # A SKIP is internal when a position label follows it in this row.
    positions_from_here = is_position.flip(1).cumsum(1).flip(1)
    position_after = (positions_from_here - is_position.long()) > 0
    residue_weight = torch.ones(batch, longest, device=device)
    if conserved_weight != 1.0:
        anchors = torch.isin(labels, CONSERVED_LABELS.to(device))
        residue_weight = torch.where(anchors, torch.full_like(residue_weight, conserved_weight), residue_weight)
    residue_weight = torch.where(labels == INSERTION, torch.full_like(residue_weight, insertion_weight), residue_weight)
    skip_weight = torch.where(
        position_after,
        torch.full_like(residue_weight, internal_skip_weight),
        torch.full_like(residue_weight, flank_skip_weight),
    )
    numbered = torch.from_numpy(data.numbered[indices]).to(device)
    residue_weight = torch.where(labels == SKIP, skip_weight, residue_weight) * valid * numbered[:, None]
    weights = torch.zeros(batch, width, device=device)
    weights[:, 1 : 1 + longest] = residue_weight
    weights[rows, lengths + 2] = 1.0
    weights[rows, lengths + 3] = torch.from_numpy(data.species_known[indices]).to(device).float()
    weights = weights * row_weight[:, None]

    residue_mask = torch.zeros(batch, width, dtype=torch.bool, device=device)
    residue_mask[:, 1 : 1 + longest] = valid
    chain_index = torch.from_numpy(data.chain[indices]).to(device)
    segments = torch.from_numpy(data.segments[indices, :longest]).to(device).long()
    return ids, targets, weights, residue_mask, chain_index, segments, numbered


# ### The transition table and the lattice


class TransitionTable(NamedTuple):
    """The counted table: per chain, the log-score of every listed step and insertion.

    `steps[chain][(state, position)]` scores IMGT `position` following `state` (0 is
    "numbering not started", so its row is where a numbering starts), and
    `insertions[chain][state]` an insertion while at `state`. `chain` is the NAT chain
    id minus 133. The shared table is the average of the chains, and the fallback the
    Rust side uses for a chain without a table of its own.
    """

    steps: list[dict[tuple[int, int], float]]
    insertions: list[dict[int, float]]
    shared_steps: dict[tuple[int, int], float]
    shared_insertions: dict[int, float]
    mode: str
    # `ends[chain][state]` scores the numbering stopping at `state` (its last position).
    # An empty table scores every ending 0 (the tables before the end event existed).
    ends: list[dict[int, float]] = []
    shared_ends: dict[int, float] = {}


END = -1  # the event of a numbering stopping at a state


def label_events(labels: list[int]):
    """The (state, event) pairs of one labelling: a position 1..=128, INSERTION, or END
    at the last position, which is what makes stopping early cost something.

    SKIP is not an event of the table: the lattice scores it with a constant. An
    insertion before any position has nothing to attach to and is left out.
    """
    state = 0
    for token in labels:
        if POSITION_MIN <= token <= POSITION_MAX:
            position = token - 3
            yield state, position
            state = position
        elif token == INSERTION and state:
            yield state, INSERTION
    if state:
        yield state, END


def count_transitions(
    rows: list[Row],
    mode: str,
    rng: np.random.Generator,
    augment: tuple[int, float, float] | None,
) -> TransitionTable:
    """Count the table from the training rows' teacher labels.

    With augmentation on, each row is counted once as the loss will see it (its ends
    trimmed at the augmentation's rate), so the start row of the table knows that a
    numbering can begin a few positions in. Within a chain the species are averaged as
    probabilities, not pooled as counts, each weighted by its sequences up to
    TRANSITION_GROUP_CAP: the well-covered species count equally, so the largest does
    not own the table, and a handful of sequences (the V-NARs, which share the heavy
    chain's id) cannot move it. The chains are averaged the same way into the shared
    table. `per-chain` shrinks each chain towards the shared table, which is worth
    TRANSITION_KAPPA observations at every state; `shared` gives every chain the
    shared table.
    """
    counts: dict[int, dict[str, dict[int, Counter]]] = {}
    sizes: dict[int, Counter] = {}
    for row in rows:
        labels = row.labels if augment is None else augment_row(row.sequence, row.labels, rng, *augment)[1]
        chain = NAT_CHAIN_IDS[row.chain] - CHAIN_CALL_MIN
        sizes.setdefault(chain, Counter())[row.species] += 1
        by_state = counts.setdefault(chain, {}).setdefault(row.species, {})
        for state, event in label_events(labels):
            by_state.setdefault(state, Counter())[event] += 1

    def normalise(counter: Counter) -> dict[int, float]:
        total = sum(counter.values())
        return {event: count / total for event, count in counter.items()}

    def average(weighted: list[tuple[float, dict[int, float]]]) -> dict[int, float]:
        total = sum(weight for weight, _ in weighted)
        events = set().union(*(distribution for _, distribution in weighted))
        return {
            event: sum(weight * distribution.get(event, 0.0) for weight, distribution in weighted) / total
            for event in events
        }

    # Per chain: the species-averaged distribution of every state, and its observations.
    chain_probabilities: dict[int, dict[int, dict[int, float]]] = {}
    chain_observations: dict[int, dict[int, int]] = {}
    for chain, by_species in counts.items():
        groups = [
            (min(sizes[chain][species], TRANSITION_GROUP_CAP), by_species[species]) for species in sorted(by_species)
        ]
        states = set().union(*(group for _, group in groups))
        chain_probabilities[chain] = {
            state: average([(weight, normalise(group[state])) for weight, group in groups if state in group])
            for state in states
        }
        chain_observations[chain] = {
            state: sum(sum(group[state].values()) for _, group in groups if state in group) for state in states
        }
    states = set().union(*chain_probabilities.values()) if chain_probabilities else set()
    chain_weight = {chain: min(sum(sizes[chain].values()), TRANSITION_GROUP_CAP) for chain in chain_probabilities}
    shared = {
        state: average(
            [(chain_weight[chain], p[state]) for chain, p in chain_probabilities.items() if state in p]
        )
        for state in states
    }

    def entries(
        probabilities: dict[int, dict[int, float]],
    ) -> tuple[dict[tuple[int, int], float], dict[int, float], dict[int, float]]:
        steps: dict[tuple[int, int], float] = {}
        insertions: dict[int, float] = {}
        ends: dict[int, float] = {}
        for state, distribution in probabilities.items():
            for event, probability in distribution.items():
                if probability < TRANSITION_FLOOR:
                    continue
                if event == END:
                    ends[state] = math.log(probability)
                elif event == INSERTION:
                    if insertion_anchor_is_legal(state):
                        insertions[state] = math.log(probability)
                else:
                    steps[(state, event)] = math.log(probability)
        return steps, insertions, ends

    shared_steps, shared_insertions, shared_ends = entries(shared)
    steps, insertions, ends = [], [], []
    for chain in range(len(NAT_CHAIN_NAMES)):
        if mode == "shared" or chain not in chain_probabilities:
            steps.append(dict(shared_steps))
            insertions.append(dict(shared_insertions))
            ends.append(dict(shared_ends))
            continue
        own, observed = chain_probabilities[chain], chain_observations[chain]
        shrunk = {}
        for state in states:
            n = observed.get(state, 0)
            events = set(own.get(state, {})) | set(shared[state])
            shrunk[state] = {
                event: (n * own.get(state, {}).get(event, 0.0) + TRANSITION_KAPPA * shared[state].get(event, 0.0))
                / (n + TRANSITION_KAPPA)
                for event in events
            }
        chain_steps, chain_insertions, chain_ends = entries(shrunk)
        steps.append(chain_steps)
        insertions.append(chain_insertions)
        ends.append(chain_ends)
    listed = ", ".join(
        f"{name} {len(steps[chain])}+{len(insertions[chain])}" for chain, name in enumerate(NAT_CHAIN_NAMES)
    )
    print(f"transitions ({mode}): steps+insertion sites per chain: {listed}; shared {len(shared_steps)}+{len(shared_insertions)}; end states {len(shared_ends)}")
    return TransitionTable(steps, insertions, shared_steps, shared_insertions, mode, ends, shared_ends)


def load_exported_table(document: dict) -> TransitionTable:
    """A table in the rows src/nat/decode.rs reads (resources/nat/transitions.json):
    per chain, `step` rows [state, position, score] and `insertion` rows [state, score],
    and a `shared` table for the chains without their own."""
    tables = document["tables"]

    def rows(table: dict) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
        steps = {(int(state), int(position)): float(score) for state, position, score in table["step"]}
        insertions = {int(state): float(score) for state, score in table["insertion"]}
        return steps, insertions

    def end_rows(table: dict) -> dict[int, float]:
        return {int(state): float(score) for state, score in table.get("end", [])}

    shared_steps, shared_insertions = rows(tables["shared"])
    shared_ends = end_rows(tables["shared"])
    steps, insertions, ends = [], [], []
    for name in NAT_CHAIN_NAMES:
        chain_steps, chain_insertions = rows(tables[name]) if name in tables else (shared_steps, shared_insertions)
        steps.append(dict(chain_steps))
        insertions.append(dict(chain_insertions))
        ends.append(end_rows(tables[name]) if name in tables else dict(shared_ends))
    listed = ", ".join(f"{name} {len(steps[i])}+{len(insertions[i])}" for i, name in enumerate(NAT_CHAIN_NAMES))
    print(f"transitions (exported table): steps+insertion sites per chain: {listed}; shared {len(shared_steps)}+{len(shared_insertions)}")
    return TransitionTable(steps, insertions, shared_steps, shared_insertions, "per-chain", ends, shared_ends)


def load_transition_table(path: Path) -> TransitionTable:
    """Read a table extracted from reference numberings (extract_transition_table.py).

    Its chains hold `log_score[state][position or "ins"]` (already smoothed per chain)
    and the `start` counts of the first position. The scores are used as they are; the
    shared table is the average of the chains' probabilities, each chain weighing in by
    its sequences up to TRANSITION_GROUP_CAP, as count_transitions does. VNAR shares the
    heavy chain's id and is left out. Entries below TRANSITION_FLOOR are dropped and
    insertions are kept only at legal anchors.
    """
    document = json.loads(path.read_text())
    if "tables" in document:
        return load_exported_table(document)
    chains = document["chains"]
    distributions: dict[int, dict[int, dict[int, float]]] = {}
    weights: dict[int, float] = {}
    for chain, name in enumerate(NAT_CHAIN_NAMES):
        if name not in chains:
            continue
        entry = chains[name]
        by_state: dict[int, dict[int, float]] = {}
        total = sum(entry["start"].values())
        by_state[0] = {int(position): count / total for position, count in entry["start"].items()}
        for state, scores in entry["log_score"].items():
            by_state[int(state)] = {
                INSERTION if event == "ins" else int(event): math.exp(score) for event, score in scores.items()
            }
        distributions[chain] = by_state
        weights[chain] = min(entry["sequences"], TRANSITION_GROUP_CAP)
    if not distributions:
        fail(f"{path} holds none of the chains {NAT_CHAIN_NAMES}")

    def entries(probabilities: dict[int, dict[int, float]]) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
        steps: dict[tuple[int, int], float] = {}
        insertions: dict[int, float] = {}
        for state, distribution in probabilities.items():
            for event, probability in distribution.items():
                if probability < TRANSITION_FLOOR:
                    continue
                if event == INSERTION:
                    if insertion_anchor_is_legal(state):
                        insertions[state] = math.log(probability)
                else:
                    steps[(state, event)] = math.log(probability)
        return steps, insertions

    states = set().union(*distributions.values())
    shared: dict[int, dict[int, float]] = {}
    for state in states:
        having = [chain for chain in distributions if state in distributions[chain]]
        total = sum(weights[chain] for chain in having)
        events = set().union(*(distributions[chain][state] for chain in having))
        shared[state] = {
            event: sum(weights[chain] * distributions[chain][state].get(event, 0.0) for chain in having) / total
            for event in events
        }
    shared_steps, shared_insertions = entries(shared)
    steps, insertions = [], []
    for chain in range(len(NAT_CHAIN_NAMES)):
        if chain in distributions:
            chain_steps, chain_insertions = entries(distributions[chain])
        else:
            chain_steps, chain_insertions = dict(shared_steps), dict(shared_insertions)
        steps.append(chain_steps)
        insertions.append(chain_insertions)
    listed = ", ".join(f"{name} {len(steps[i])}+{len(insertions[i])}" for i, name in enumerate(NAT_CHAIN_NAMES))
    print(f"transitions (from {path}): steps+insertion sites per chain: {listed}; shared {len(shared_steps)}+{len(shared_insertions)}")
    return TransitionTable(steps, insertions, shared_steps, shared_insertions, "per-chain")


def insertion_anchor_is_legal(position: int) -> bool:
    """decode.rs `insertion_anchor_is_legal`: inside a CDR only its third residue anchors a run."""
    return position in CDR_INSERTION_STARTS or not any(start <= position <= end for start, end in CDR_RANGES)


SCAN_BLOCK = 32  # residue rows per compiled block of the scan


def forward_block(
    alpha: torch.Tensor, positions: torch.Tensor, skip: torch.Tensor, insert: torch.Tensor, active: torch.Tensor,
    step_from: torch.Tensor, step_to: torch.Tensor, excess: torch.Tensor, insertion: torch.Tensor,
    skip_score: torch.Tensor, floor: float,
) -> torch.Tensor:
    """SCAN_BLOCK rows of the forward algorithm: alpha [batch, STATES] in, alpha after the block out.
    `positions` [batch, block, 128], `skip` and `insert` [batch, block], `active` [batch, block] (False past a
    sequence's end: alpha passes through). The same recurrence as Lattice.log_partition, as a function of
    tensors only, so that torch.compile builds one small graph that every block of every width reuses."""
    for row in range(positions.shape[1]):
        floor_term = torch.logcumsumexp(alpha, dim=1)[:, :-1] + floor
        contribution = alpha.gather(1, step_from) + excess
        peak = torch.full_like(alpha, NEG).scatter_reduce(1, step_to, contribution, "amax", include_self=True).detach()
        total = torch.exp(NEG - peak).scatter_add(1, step_to, torch.exp(contribution - peak.gather(1, step_to)))
        arrive = torch.logaddexp(floor_term, (peak + torch.log(total))[:, 1:])
        stay = torch.logaddexp(alpha + skip_score + skip[:, row, None], alpha + insertion + insert[:, row, None])
        moved = torch.cat([stay[:, :1], torch.logaddexp(positions[:, row] + arrive, stay[:, 1:])], dim=1).clamp(min=NEG)
        alpha = torch.where(active[:, row, None], moved, alpha)
    return alpha


class Lattice(nn.Module):
    """The Viterbi's lattice of src/nat/decode.rs, as sums for the loss and as the read-off.

    A path labels every residue with SKIP, an IMGT position or the insertion token; its
    state is the last position it wrote. Its score is the sum of its labels' emissions
    (log-softmax rows) and of its transitions:

      a position q > state   the table's score for (state, q), at least the floor;
                             an unlisted forward step scores the floor
      the insertion token    the table's score at `state`, the floor where the table has
                             none; impossible before any position or at an illegal anchor
      SKIP                   free before numbering starts, -SKIP_BREAK_PENALTY after

    `log_partition` sums every path and `gold_score` scores the teacher's, so their
    difference is the negative log-likelihood of the teacher's whole labelling;
    `viterbi` is the best path, the labels the Rust side reads off.
    """

    def __init__(self, table: TransitionTable, learn: bool) -> None:
        super().__init__()
        chains = len(NAT_CHAIN_NAMES)
        width = max(1, max(len(steps) for steps in table.steps))
        step_from = torch.zeros(chains, width, dtype=torch.long)
        step_to = torch.zeros(chains, width, dtype=torch.long)
        step_score = torch.full((chains, width), NEG)
        step_listed = torch.zeros(chains, width, dtype=torch.bool)
        self.floor = math.log(TRANSITION_FLOOR)
        insertion_score = torch.full((chains, STATES), self.floor)
        insertion_listed = torch.zeros(chains, STATES, dtype=torch.bool)
        for chain in range(chains):
            for index, ((state, position), score) in enumerate(sorted(table.steps[chain].items())):
                step_from[chain, index], step_to[chain, index] = state, position
                step_score[chain, index], step_listed[chain, index] = score, True
            for state, score in table.insertions[chain].items():
                insertion_score[chain, state], insertion_listed[chain, state] = score, True
        has_ends = any(table.ends) or bool(table.shared_ends)
        end_score = torch.full((chains, STATES), self.floor if has_ends else 0.0)
        end_listed = torch.zeros(chains, STATES, dtype=torch.bool)
        for chain, listed_ends in enumerate(table.ends):
            for state, score in listed_ends.items():
                end_score[chain, state], end_listed[chain, state] = score, True
        self.register_buffer("end_listed", end_listed)
        self.table = table
        self.learn = learn
        self.scan = False  # crf_terms sums with the block scan (the training script switches it on)
        self.register_buffer("step_from", step_from)
        self.register_buffer("step_to", step_to)
        self.register_buffer("step_listed", step_listed)
        self.register_buffer("insertion_listed", insertion_listed)
        self.register_buffer(
            "insertion_legal",
            torch.tensor([state > 0 and insertion_anchor_is_legal(state) for state in range(STATES)]),
        )
        self.register_buffer("skip_score", torch.tensor([0.0] + [-SKIP_BREAK_PENALTY] * (STATES - 1)))
        # forward[state, position]: only a strictly larger position may follow a state
        self.register_buffer("forward_mask", torch.ones(STATES, STATES, dtype=torch.bool).triu(1))
        if learn:
            self.step_score = nn.Parameter(step_score)
            self.insertion_score = nn.Parameter(insertion_score)
            self.end_score = nn.Parameter(end_score)
        else:
            self.register_buffer("end_score", end_score)
            self.register_buffer("step_score", step_score)
            self.register_buffer("insertion_score", insertion_score)

    def effective(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The scores the lattice uses: the dense step table [chains, state, position],
        the insertion scores [chains, state], and per listed step the log of what it
        adds over the floor (the sums count the floor once for every forward step)."""
        chains = self.step_score.shape[0]
        listed = torch.where(self.step_listed, self.step_score.clamp(min=self.floor), self.step_score.new_tensor(NEG))
        dense = self.step_score.new_full((STATES, STATES), self.floor).masked_fill(~self.forward_mask, NEG)
        dense = dense.expand(chains, STATES, STATES).reshape(chains, -1)
        index = self.step_from * STATES + self.step_to
        dense = dense.scatter(1, index, torch.where(self.step_listed, listed, dense.gather(1, index)))
        insertion = torch.where(self.insertion_legal[None, :], self.insertion_score, self.insertion_score.new_tensor(NEG))
        above = listed - self.floor
        excess = torch.where(
            self.step_listed & (above > 1e-6),
            self.floor + torch.log(torch.expm1(above.clamp(min=1e-6))),
            above.new_tensor(NEG),
        )
        return dense.view(chains, STATES, STATES), insertion, excess

    def log_partition(self, emissions: torch.Tensor, lengths: torch.Tensor, chains: torch.Tensor) -> torch.Tensor:
        """log of the summed exp-scores of every path, per sequence (the forward algorithm).

        `emissions` is [batch, residues, OUTPUT_VOCAB], log-softmax rows of the residue
        rows only. The step into a position sums over every smaller state: the floor for
        all of them through a running log-sum, plus what the listed steps add over it.
        """
        _, insertion, excess = self.effective()
        step_from, step_to, excess = self.step_from[chains], self.step_to[chains], excess[chains]
        insertion = insertion[chains]
        positions = emissions[:, :, POSITION_MIN : POSITION_MAX + 1]
        skip, insert = emissions[:, :, SKIP], emissions[:, :, INSERTION]
        alpha = emissions.new_full((emissions.shape[0], STATES), NEG)
        alpha[:, 0] = 0.0
        for row in range(emissions.shape[1]):
            floor_term = torch.logcumsumexp(alpha, dim=1)[:, :-1] + self.floor
            contribution = alpha.gather(1, step_from) + excess
            peak = torch.full_like(alpha, NEG).scatter_reduce(1, step_to, contribution, "amax", include_self=True).detach()
            total = torch.exp(NEG - peak).scatter_add(1, step_to, torch.exp(contribution - peak.gather(1, step_to)))
            arrive = torch.logaddexp(floor_term, (peak + torch.log(total))[:, 1:])
            stay = torch.logaddexp(alpha + self.skip_score + skip[:, row, None], alpha + insertion + insert[:, row, None])
            moved = torch.cat([stay[:, :1], torch.logaddexp(positions[:, row] + arrive, stay[:, 1:])], dim=1).clamp(min=NEG)
            alpha = torch.where((row < lengths)[:, None], moved, alpha)
        return torch.logsumexp(alpha + self.end_score[chains], dim=1)

    def log_partition_scan(self, emissions: torch.Tensor, lengths: torch.Tensor, chains: torch.Tensor) -> torch.Tensor:
        """log_partition as a scan over blocks of SCAN_BLOCK rows: the same sums, but the graph torch.compile
        sees is one block, whatever the sequence length, so a 512-row batch compiles as fast as a 64-row one.
        Rows past the last block are padded and masked by `lengths`."""
        _, insertion, excess = self.effective()
        step_from, step_to, excess = self.step_from[chains], self.step_to[chains], excess[chains]
        insertion = insertion[chains]
        batch, rows, _ = emissions.shape
        padded = -(-rows // SCAN_BLOCK) * SCAN_BLOCK
        emissions = F.pad(emissions, (0, 0, 0, padded - rows))
        active = torch.arange(padded, device=emissions.device)[None, :] < lengths[:, None]
        positions = emissions[:, :, POSITION_MIN : POSITION_MAX + 1]
        skip, insert = emissions[:, :, SKIP], emissions[:, :, INSERTION]
        block = getattr(self, "compiled_block", None) or forward_block
        alpha = emissions.new_full((batch, STATES), NEG)
        alpha[:, 0] = 0.0
        for low in range(0, padded, SCAN_BLOCK):
            high = low + SCAN_BLOCK
            alpha = block(
                alpha, positions[:, low:high].contiguous(), skip[:, low:high].contiguous(),
                insert[:, low:high].contiguous(), active[:, low:high].contiguous(),
                step_from, step_to, excess, insertion, self.skip_score, self.floor,
            )
        return torch.logsumexp(alpha + self.end_score[chains], dim=1)

    def compile_scan(self, mode: str) -> None:
        """Compile the scan's block step (once; every width and batch reuses it)."""
        self.compiled_block = torch.compile(forward_block, mode=mode, dynamic=False)

    def gold_score(
        self, emissions: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor, chains: torch.Tensor
    ) -> torch.Tensor:
        """The score of the path `labels` spells, per sequence; below NEG / 2 when the
        labels are not a path of the lattice (a repeated or decreasing position, an
        insertion with no legal anchor)."""
        dense, insertion, _ = self.effective()
        rows = torch.arange(emissions.shape[1], device=emissions.device)
        active = rows[None, :] < lengths[:, None]
        is_position = (labels >= POSITION_MIN) & (labels <= POSITION_MAX) & active
        position = torch.where(is_position, labels - 3, torch.zeros_like(labels))
        # The state before a row is the largest position written before it: on a path
        # the positions only rise, and where they do not, the step below is impossible.
        state = F.pad(position.cummax(dim=1).values, (1, 0))[:, :-1]
        chain = chains[:, None].expand_as(labels)
        transition = torch.where(
            is_position,
            dense[chain, state, position],
            torch.where(labels == INSERTION, insertion[chain, state], self.skip_score[state]),
        )
        emission = emissions.gather(2, labels[:, :, None]).squeeze(2)
        body = torch.where(active, transition + emission, emission.new_zeros(())).sum(dim=1)
        final = position.cummax(dim=1).values[:, -1]  # the last position written: the state it ends in
        return body + self.end_score[chains, final]

    def crf_terms(
        self, emissions: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor, chains: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(log_partition, gold_score)` per sequence: the two sums of the sequence-level loss,
        in one function so that `torch.compile` can fuse the whole forward algorithm."""
        partition = self.log_partition_scan(emissions, lengths, chains) if self.scan else self.log_partition(emissions, lengths, chains)
        return partition, self.gold_score(emissions, labels, lengths, chains)

    @torch.no_grad()
    def viterbi(self, emissions: torch.Tensor, lengths: torch.Tensor, chains: torch.Tensor) -> torch.Tensor:
        """The best path's labels, [batch, residues]; PAD past each sequence's end."""
        dense, insertion, _ = self.effective()
        dense, insertion = dense[chains], insertion[chains]
        batch, residues, _ = emissions.shape
        states = torch.arange(STATES, device=emissions.device).expand(batch, STATES)
        position_labels = states + 3
        alpha = emissions.new_full((batch, STATES), NEG)
        alpha[:, 0] = 0.0
        chosen_labels, chosen_previous = [], []
        for row in range(residues):
            arrive, previous = (alpha[:, :, None] + dense).max(dim=1)
            best = arrive + F.pad(emissions[:, row, POSITION_MIN : POSITION_MAX + 1], (1, 0), value=NEG)
            label = position_labels.clone()
            skip = alpha + self.skip_score + emissions[:, row, SKIP, None]
            take = skip > best
            best, label, previous = torch.where(take, skip, best), label.masked_fill(take, SKIP), torch.where(take, states, previous)
            insert = alpha + insertion + emissions[:, row, INSERTION, None]
            take = insert > best
            best, label, previous = torch.where(take, insert, best), label.masked_fill(take, INSERTION), torch.where(take, states, previous)
            active = (row < lengths)[:, None]
            alpha = torch.where(active, best.clamp(min=NEG), alpha)
            chosen_labels.append(torch.where(active, label, torch.full_like(label, PAD)))
            chosen_previous.append(torch.where(active, previous, states))
        state = (alpha + self.end_score[chains]).argmax(dim=1)
        labels = torch.full((batch, residues), PAD, dtype=torch.long, device=emissions.device)
        for row in range(residues - 1, -1, -1):
            labels[:, row] = chosen_labels[row].gather(1, state[:, None]).squeeze(1)
            state = chosen_previous[row].gather(1, state[:, None]).squeeze(1)
        return labels

    def export(self) -> dict:
        """The table as the checkpoint manifest carries it, and as decode.rs reads it:
        per chain `step` rows [state, position, score] and `insertion` rows [state, score]."""

        def rows(steps: dict[tuple[int, int], float], insertions: dict[int, float], ends: dict[int, float]) -> dict:
            table = {
                "step": [[state, position, round(score, 4)] for (state, position), score in sorted(steps.items())],
                "insertion": [[state, round(score, 4)] for state, score in sorted(insertions.items())],
            }
            if ends:
                table["end"] = [[state, round(score, 4)] for state, score in sorted(ends.items())]
            return table

        tables = {"shared": rows(self.table.shared_steps, self.table.shared_insertions, self.table.shared_ends)}
        if self.table.mode == "per-chain" or self.learn:
            step_score = self.step_score.detach().cpu()
            insertion_score = self.insertion_score.detach().cpu()
            end_score = self.end_score.detach().cpu()
            for chain, name in enumerate(NAT_CHAIN_NAMES):
                steps = {
                    (int(self.step_from[chain, index]), int(self.step_to[chain, index])): float(step_score[chain, index])
                    for index in range(step_score.shape[1])
                    if bool(self.step_listed[chain, index])
                }
                insertions = {
                    state: float(insertion_score[chain, state])
                    for state in range(STATES)
                    if bool(self.insertion_listed[chain, state])
                }
                ends = {
                    state: float(end_score[chain, state])
                    for state in range(STATES)
                    if bool(self.end_listed[chain, state])
                }
                tables[name] = rows(steps, insertions, ends)
        return {
            "mode": self.table.mode,
            "learned": self.learn,
            "floor": round(self.floor, 4),
            "kappa": TRANSITION_KAPPA,
            "skip_break_penalty": SKIP_BREAK_PENALTY,
            "tables": tables,
        }


def self_check_lattice() -> None:
    """The lattice's sums and read-off against plain enumeration, before anything trains.

    A four-residue sequence whose emissions allow ten labels has 10,000 labellings;
    scoring each with the rules written out in Python gives the partition sum, the best
    path and any path's score, which the batched tensor code must reproduce.
    """
    generator = torch.Generator().manual_seed(0)
    table = TransitionTable(
        steps=[{(0, 1): -0.2, (0, 2): -1.8, (1, 2): -0.01, (2, 3): -0.3, (2, 5): -1.4, (3, 5): -0.05,
                (5, 32): -2.0, (32, 33): -0.7, (111, 112): -0.4, (1, 111): -30.0}] * len(NAT_CHAIN_NAMES),
        insertions=[{32: -0.9, 111: -0.2}] * len(NAT_CHAIN_NAMES),
        shared_steps={}, shared_insertions={}, mode="per-chain",
        ends=[{3: -0.5, 5: -0.2, 33: -1.0}] * len(NAT_CHAIN_NAMES), shared_ends={},
    )
    lattice = Lattice(table, learn=False)
    allowed = [SKIP, INSERTION] + [position + 3 for position in (1, 2, 3, 5, 32, 33, 111, 112)]
    residues = 4
    emissions = torch.full((1, residues, OUTPUT_VOCAB), NEG)
    emissions[0, :, allowed] = torch.randn(residues, len(allowed), generator=generator) * 2.0
    floor = math.log(TRANSITION_FLOOR)

    def path_score(labels: tuple[int, ...]) -> float | None:
        state, score = 0, 0.0
        for row, label in enumerate(labels):
            score += float(emissions[0, row, label])
            if label == SKIP:
                score -= SKIP_BREAK_PENALTY if state else 0.0
            elif label == INSERTION:
                if not state or not insertion_anchor_is_legal(state):
                    return None
                score += table.insertions[0].get(state, floor)
            else:
                position = label - 3
                if position <= state:
                    return None
                score += max(floor, table.steps[0].get((state, position), floor))
                state = position
        return score + table.ends[0].get(state, floor)

    import itertools

    scored = [(path_score(labels), labels) for labels in itertools.product(allowed, repeat=residues)]
    valid = [(score, labels) for score, labels in scored if score is not None]
    peak = max(score for score, _ in valid)
    expected_partition = peak + math.log(sum(math.exp(score - peak) for score, _ in valid))
    expected_best = max(valid)[1]
    lengths, chains = torch.tensor([residues]), torch.tensor([0])
    partition = float(lattice.log_partition(emissions, lengths, chains))
    best = tuple(lattice.viterbi(emissions, lengths, chains)[0].tolist())
    sample_score, sample = valid[len(valid) // 3]
    gold = float(lattice.gold_score(emissions, torch.tensor([sample]), lengths, chains))
    invalid = next(labels for score, labels in scored if score is None)
    rejected = float(lattice.gold_score(emissions, torch.tensor([invalid]), lengths, chains))
    report = (
        f"lattice self-check: log-partition {partition:.4f} (enumerated {expected_partition:.4f}), "
        f"path score {gold:.4f} ({sample_score:.4f}), best path {'matches' if best == expected_best else 'differs'}"
    )
    if (
        abs(partition - expected_partition) > 1e-3
        or abs(gold - sample_score) > 1e-3
        or best != expected_best
        or rejected > NEG / 2
    ):
        fail(report + " - the lattice does not match the enumeration")
    print(report)


# ### Training and evaluation


CRF_BUCKETS = (136, 168, 200)  # the residue-row widths the compiled forward algorithm is built for
CRF_MAX_WIDTH = 264  # the widest batch the sequence-level (CRF) loss covers
CRF_STRIDE = 64  # past the last bucket (long contexts), one bucket per this many residues


def crf_buckets() -> tuple[int, ...]:
    """The widths of the unrolled (--no-crf-scan) compiled forward algorithm: the fixed short ones, then one every
    CRF_STRIDE up to CRF_MAX_WIDTH. Unrolled, torch.compile is slow beyond a few hundred rows; the scan has no such cap."""
    cap = min(MAX_RESIDUES, CRF_MAX_WIDTH)
    sizes = {size for size in CRF_BUCKETS if size < cap}
    sizes.update(range(max(CRF_BUCKETS) + CRF_STRIDE, cap, CRF_STRIDE))
    sizes.add(cap)
    return tuple(sorted(sizes))


def batch_order(lengths: np.ndarray, batch_size: int, rng: np.random.Generator, bucketed: bool) -> np.ndarray:
    """The epoch's row order. Batches are padded to their longest row and attention is
    quadratic, so with long contexts a random batch costs the longest row's price: sort
    in chunks of 50 batches by length (noisy keys), cut into batches, and shuffle the
    batches, so each batch is near-uniform in length yet every epoch sees a new mix."""
    order = rng.permutation(len(lengths))
    if not bucketed:
        return order
    chunk = batch_size * 50
    pieces = []
    for low in range(0, len(order), chunk):
        part = order[low : low + chunk]
        pieces.append(part[np.argsort(lengths[part] + rng.random(len(part)), kind="stable")])
    ordered = np.concatenate(pieces)
    starts = np.arange(0, len(ordered), batch_size)
    shuffled = rng.permutation(len(starts))
    return np.concatenate([ordered[starts[i] : starts[i] + batch_size] for i in shuffled])


def schedule_multiplier(step: int, total_steps: int, warmup: int = WARMUP_STEPS) -> float:
    """Linear warmup to the peak, then cosine decay to 10% of it."""
    if step < warmup:
        return (step + 1) / warmup
    remaining = total_steps - warmup
    if remaining <= 0:
        return 1.0
    progress = min(1.0, (step - warmup) / remaining)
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


def evaluate(
    model: NativeModel, rows: list[Row], batch_size: int, lattice: "Lattice | None" = None
) -> dict[str, float]:
    """Argmax metrics on the clean rows: per-position, the slots, and monotonicity.

    With a lattice, the same rows are also read off with its Viterbi, the way the Rust
    side reads them: `viterbi_position_accuracy` and `viterbi_full_agreement` are the
    labels that ship, where the argmax metrics are the head's rows on their own.

    The span metrics measure what the shipping path actually does: its walk breaks
    at the first internal SKIP, so `skip_breaks` (a predicted SKIP at a numbered row
    once numbering started) and `span_end_match` (the last numbered row matches the
    teacher's) track the early-span-end failure directly.
    """
    model.eval()
    device = next(model.parameters()).device
    positions = correct = chains = species = full = violations = sequences = 0
    breaks = insertion_rows = insertion_hits = span_ends = 0
    viterbi_correct = viterbi_full = 0
    data = prepare_epoch(rows, None, False)
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            indices = np.arange(start, min(start + batch_size, len(rows)))
            ids, targets, _, residue_mask, chain_index, _, _ = make_batch(data, indices, device)
            logits = model(ids, pad_mask=ids == PAD)
            predicted = logits.argmax(dim=-1)
            if lattice is not None:
                lengths = residue_mask.sum(dim=1)
                width = int(lengths.max())
                decoded = lattice.viterbi(
                    F.log_softmax(logits[:, 1 : width + 1], dim=-1), lengths, chain_index.to(device)
                )
                wrong = (decoded != targets[:, 1 : width + 1]) & residue_mask[:, 1 : width + 1]
                viterbi_correct += int(lengths.sum()) - int(wrong.sum())
                viterbi_full += int((~wrong.any(dim=1)).sum())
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
    metrics = {
        "position_accuracy": correct / positions,
        "chain_accuracy": chains / sequences,
        "species_accuracy": species / sequences,
        "full_agreement": full / sequences,
        "monotonic_violation_rate": violations / sequences,
        "skip_break_rate": breaks / sequences,
        "insertion_recall": insertion_hits / max(insertion_rows, 1),
        "span_end_match": span_ends / sequences,
    }
    if lattice is not None:
        metrics["viterbi_position_accuracy"] = viterbi_correct / positions
        metrics["viterbi_full_agreement"] = viterbi_full / sequences
    return metrics


def evaluate_groups(
    model: NativeModel, rows: list[Row], batch_size: int, lattice: "Lattice | None" = None
) -> dict[str, dict[str, float]]:
    """The held-out rows per chain|species group, read off as the binary does (the lattice's Viterbi when there is
    one): `rows` is the share of rows whose every label is the teacher's, `span_end` the share whose last numbered
    residue is the teacher's, `residues` the share of residues with the teacher's label, and `chain` / `species` the
    share of rows whose slot calls are right. A small group (VNAR, TCR gamma and delta) is where a global average
    hides a loss, so the epoch's log carries this table."""
    model.eval()
    device = next(model.parameters()).device
    data = prepare_epoch(rows, None, False)
    tally: dict[str, list[float]] = {}
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            indices = np.arange(start, min(start + batch_size, len(rows)))
            ids, targets, _, residue_mask, chain_index, _, _ = make_batch(data, indices, device)
            logits = model(ids, pad_mask=ids == PAD)
            argmax = logits.argmax(dim=-1)
            lengths = residue_mask.sum(dim=1)
            width = int(lengths.max())
            emissions = F.log_softmax(logits[:, 1 : width + 1], dim=-1)
            decoded = lattice.viterbi(emissions, lengths, chain_index.to(device)) if lattice is not None else emissions.argmax(dim=-1)
            gold = targets[:, 1 : width + 1]
            valid = residue_mask[:, 1 : width + 1]
            wrong = (decoded != gold) & valid
            is_position = lambda labels: (labels >= POSITION_MIN) & (labels <= POSITION_MAX) & valid
            index = torch.arange(width, device=device)[None, :] + 1
            last_gold = torch.where(is_position(gold), index, torch.zeros_like(index)).max(dim=1).values
            last_got = torch.where(is_position(decoded), index, torch.zeros_like(index)).max(dim=1).values
            for row, source in enumerate(indices):
                length = int(lengths[row])
                key = f"{rows[source].chain}|{rows[source].species}"
                entry = tally.setdefault(key, [0, 0, 0, 0, 0, 0, 0])
                entry[0] += 1
                entry[1] += int(not wrong[row].any())
                entry[2] += int(last_gold[row] == last_got[row])
                entry[3] += length - int(wrong[row].sum())
                entry[4] += length
                entry[5] += int(argmax[row, length + 2] == targets[row, length + 2])
                entry[6] += int(argmax[row, length + 3] == targets[row, length + 3])
    return {
        key: {"n": int(e[0]), "rows": e[1] / e[0], "span_end": e[2] / e[0], "residues": e[3] / e[4], "chain": e[5] / e[0], "species": e[6] / e[0]}
        for key, e in sorted(tally.items())
    }


def print_groups(groups: dict[str, dict[str, float]], label: str) -> None:
    print(f"{label} per group (held-out rows; Viterbi): group, n, rows exact, span end, residues, chain, species")
    for key, g in groups.items():
        print(f"{label}   {key:12s} {g['n']:5d}  {g['rows']:.3f}  {g['span_end']:.3f}  {g['residues']:.4f}  {g['chain']:.3f}  {g['species']:.3f}")


def evaluate_segments(
    model: NativeModel, rows: list[Row], batch_size: int, lattice: "Lattice | None" = None
) -> dict[str, float]:
    """How the model segments held-out segment-only rows, read off as the binary does
    (the lattice's Viterbi; the argmax without one): the share of residues in their
    segment, of rows with every residue right, and of rows whose numbering stops five or
    more residues short (`segment_early_stop_rate`, the failure that puts the rest of the
    domain into the postfix) or starts that late. The rows are clean, so the postfix and
    the prefix should be empty."""
    model.eval()
    device = next(model.parameters()).device
    data = prepare_epoch(rows, None, False)
    residues = exact = early_stop = early_start = right = 0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            indices = np.arange(start, min(start + batch_size, len(rows)))
            ids, _, _, residue_mask, chain_index, segments, _ = make_batch(data, indices, device)
            logits = model(ids, pad_mask=ids == PAD)
            lengths = residue_mask.sum(dim=1)
            width = int(lengths.max())
            emissions = F.log_softmax(logits[:, 1 : width + 1], dim=-1)
            if lattice is not None:
                labels = lattice.viterbi(emissions, lengths, chain_index.to(device))
            else:
                labels = emissions.argmax(dim=-1)
            labels = labels.masked_fill(~residue_mask[:, 1 : width + 1], PAD)
            predicted = torch.from_numpy(segments_from_labels(labels.cpu().numpy().astype(np.uint8))).to(device).long()
            wrong = (predicted != segments[:, :width]) & residue_mask[:, 1 : width + 1]
            residues += int(lengths.sum())
            right += int(lengths.sum()) - int(wrong.sum())
            exact += int((~wrong.any(dim=1)).sum())
            early_stop += int(((predicted == SEGMENT_POSTFIX).sum(dim=1) >= 5).sum())
            early_start += int(((predicted == SEGMENT_PREFIX).sum(dim=1) >= 5).sum())
    return {
        "segment_residue_accuracy": right / residues,
        "segment_row_accuracy": exact / len(rows),
        "segment_early_stop_rate": early_stop / len(rows),
        "segment_early_start_rate": early_start / len(rows),
    }


def train_model(
    model: NativeModel,
    training: list[Row],
    validation: list[Row],
    args: argparse.Namespace,
    rng: np.random.Generator,
    lattice: "Lattice | None" = None,
    resample=None,
    segment_validation: list[Row] | None = None,
) -> dict[str, float]:
    """The training loop: two AdamW groups, warmup-cosine schedule, one eval per epoch.

    The loss is the per-position cross-entropy, as before, plus, with a lattice, the
    sequence-level term: the negative log-likelihood of the teacher's whole labelling
    under the lattice, per residue. A teacher labelling that is not a path of the
    lattice (rare: an insertion the post-processing would refuse) keeps only its
    cross-entropy. A learned table trains at the head's rate and without weight decay,
    which would pull its scores towards 0, a probability of one.
    """
    device = next(model.parameters()).device
    parameters = [
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    groups = [
        {"params": [p for name, p in parameters if not name.startswith("fc_out")], "lr": args.lr_encoder},
        {"params": [p for name, p in parameters if name.startswith("fc_out")], "lr": args.lr_head},
    ]
    table_parameters = list(lattice.parameters()) if lattice is not None else []
    if table_parameters:
        groups.append({"params": table_parameters, "lr": args.lr_head, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(training) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: schedule_multiplier(step, total_steps, args.warmup_steps)
    )
    log_every = max(1, steps_per_epoch // 25)
    print(f"training: {total_steps} steps ({steps_per_epoch} per epoch), warmup {args.warmup_steps} steps")
    print("epoch  position  chain  species  full    breaks  ins-recall  span-end" + ("  viterbi-position  viterbi-full" if lattice is not None else ""))
    final: dict[str, float] = {}
    allowed_labels = torch.from_numpy(SEGMENT_ALLOWED)
    # the path loss's masks: a residue that claims no segment (id 0) may take any label
    free_labels = torch.from_numpy(np.concatenate([np.ones((1, OUTPUT_VOCAB), dtype=bool), SEGMENT_ALLOWED[1:]]))
    unreachable_segments = 0
    crf_terms = lattice.crf_terms if lattice is not None else None
    lattice_partition = (lambda *a: lattice.log_partition_scan(*a) if lattice.scan else lattice.log_partition(*a)) if lattice is not None else None
    if lattice is not None:
        lattice.scan = args.crf_scan
        if args.crf_scan and args.compile_crf and device.type == "cuda":
            # The forward algorithm is a Python loop over residue rows: eagerly it is tens of thousands of kernel
            # launches per step (the step is CPU-bound). The scan compiles one block of SCAN_BLOCK rows once and
            # loops over blocks, so the graph does not grow with the sequence (an unrolled 512-row graph had not
            # finished compiling after twelve minutes) and every width, up to the full context, is covered.
            lattice.compile_scan(args.compile_mode)
            print(f"crf: scan, torch.compile(mode={args.compile_mode}) of a {SCAN_BLOCK}-row block")
        elif not args.crf_scan and args.compile_crf and device.type == "cuda":
            crf_terms = torch.compile(lattice.crf_terms, mode=args.compile_mode, dynamic=False)
            print(f"crf: unrolled torch.compile(mode={args.compile_mode}), residue rows padded to {crf_buckets()}")
    crf_compiled = lattice is not None and not args.crf_scan and args.compile_crf and device.type == "cuda"
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        if resample is not None and epoch > 1:
            # Drop the last epoch's rows and arrays first: two epochs at once would not fit
            # next to another process in memory.
            training = data = None
            training = resample(epoch)  # a fresh draw of the epoch's rows
        # The whole epoch is padded and augmented at once (polars, on every core); the
        # batches are slices of it, assembled on the device.
        data = prepare_epoch(
            training, rng, not args.no_augment, args.max_flank, args.truncation_3p_rate, args.extra_flank_rate,
            args.tail_stub_rate, args.mask_row_rate, args.neighbour_rate, args.neighbour_chain_rate,
        )
        order = batch_order(data.lengths, args.batch_size, rng, args.length_buckets)
        losses: list[float] = []
        off_lattice = 0
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            ids, targets, weights, residue_mask, chain_index, segments, numbered = make_batch(
                data, batch, device, args.insertion_weight, args.flank_skip_weight, args.internal_skip_weight,
                args.conserved_weight,
            )
            logits = model(ids, pad_mask=ids == PAD)
            per_position = F.cross_entropy(
                logits.transpose(1, 2), targets, label_smoothing=LABEL_SMOOTHING, reduction="none"
            )
            path_segments = args.segment_weight and args.segment_loss == "path" and lattice is not None
            if args.segment_weight and not path_segments:
                # The set-valued loss: -log of the probability the residue's label is one of its
                # segment's, so a residue in the CDR2 is right with any CDR2 position.
                longest = segments.shape[1]
                log_probs = F.log_softmax(logits[:, 1 : 1 + longest], dim=-1)
                allowed = allowed_labels.to(device)[segments]
                mass = torch.logsumexp(log_probs.masked_fill(~allowed, NEG), dim=-1)
                claimed = (segments > 0).float() * torch.from_numpy(data.weight[batch]).to(device)[:, None]
                segment_loss = -(mass * claimed).sum() / claimed.sum().clamp(min=1e-6)
                loss_segment = args.segment_weight * segment_loss
            else:
                loss_segment = None
            if lattice is None:
                loss = (per_position * weights).sum() / weights.sum().clamp(min=1e-6)
            else:
                residue_mask, chain_index = residue_mask.to(device), chain_index.to(device)
                # The slots keep their weight; --ce-weight scales the residue rows only.
                scaled = torch.where(residue_mask, weights * args.ce_weight, weights)
                loss = (per_position * scaled).sum() / weights.sum().clamp(min=1e-6)
                lengths = residue_mask.sum(dim=1)
                width = int(lengths.max())
                emissions = F.log_softmax(logits[:, 1 : width + 1], dim=-1)
                labels = targets[:, 1 : width + 1]
                if crf_compiled:
                    # The compiled forward algorithm wants a few fixed shapes: pad the residue rows
                    # to the next bucket (the padding is masked by `lengths`).
                    bucket = next(size for size in crf_buckets() if size >= width)
                    emissions = F.pad(emissions, (0, 0, 0, bucket - width))
                    labels = F.pad(labels, (0, bucket - width), value=PAD)
                partition, gold = crf_terms(emissions, labels, lengths, chain_index)
                if path_segments and (~numbered).any():
                    # The segment loss over whole paths: -log of the share of the lattice's probability that
                    # lies on paths whose every residue has a label of its own segment. A path of the lattice
                    # (positions that only rise, insertions only at legal sites) cannot be a lone run of
                    # insertions or a numbering that stops short, which the per-residue sets let through.
                    seg_ids = F.pad(segments[:, :width].to(device), (0, emissions.shape[1] - width))
                    constrained = lattice_partition(
                        emissions.masked_fill(~free_labels.to(device)[seg_ids], NEG), lengths, chain_index
                    )
                    seg_rows = ~numbered.to(device)
                    reachable = constrained > NEG / 2
                    unreachable_segments += int((seg_rows & ~reachable).sum())
                    use = seg_rows & reachable
                    if use.any():
                        row_weight = torch.from_numpy(data.weight[batch]).to(device)
                        loss_segment = args.segment_weight * (row_weight * (partition - constrained))[use].sum() / (
                            row_weight * lengths
                        )[use].sum()
                on_lattice = (gold > NEG / 2) & numbered
                off_lattice += int((~on_lattice & numbered).sum())
                if on_lattice.any() and args.crf_weight:
                    row_weight = torch.from_numpy(data.weight[batch]).to(device)
                    sequence_loss = (row_weight * (partition - gold))[on_lattice].sum() / (
                        row_weight * lengths
                    )[on_lattice].sum()
                    loss = loss + args.crf_weight * sequence_loss
            if loss_segment is not None:
                loss = loss + loss_segment
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                [parameter for _, parameter in parameters] + table_parameters, GRAD_CLIP
            )
            optimizer.step()
            scheduler.step()
            step += 1
            losses.append(loss.item())
            if step % log_every == 0 or start + args.batch_size >= len(order):
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.4f}")
        metrics = evaluate(model, validation, args.batch_size, lattice)
        metrics["train_loss"] = sum(losses) / len(losses)
        if segment_validation:
            metrics.update(evaluate_segments(model, segment_validation, args.batch_size, lattice))
            print(
                f"epoch {epoch} segments: residues {metrics['segment_residue_accuracy']:.4f}, "
                f"rows {metrics['segment_row_accuracy']:.4f}, early stop {metrics['segment_early_stop_rate']:.4f}, "
                f"early start {metrics['segment_early_start_rate']:.4f}"
            )
        final = metrics
        groups = evaluate_groups(model, validation, args.batch_size, lattice)
        print_groups(groups, f"epoch {epoch}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "group_metrics.jsonl").open("a") as handle:
            handle.write(json.dumps({"epoch": epoch + args.epoch_offset, "groups": groups}) + "\n")
        print(
            f"epoch {epoch}  {metrics['position_accuracy']:.4f}    "
            f"{metrics['chain_accuracy']:.3f}  {metrics['species_accuracy']:.3f}   "
            f"{metrics['full_agreement']:.3f}  {metrics['skip_break_rate']:.3f}  "
            f"{metrics['insertion_recall']:.3f}      {metrics['span_end_match']:.3f}"
            + (
                f"     {metrics['viterbi_position_accuracy']:.4f}            {metrics['viterbi_full_agreement']:.3f}"
                if lattice is not None
                else ""
            )
        )
        if unreachable_segments:
            print(f"epoch {epoch}: {unreachable_segments} segment rows had no lattice path inside their segments (left out of the path loss)")
            unreachable_segments = 0
        if off_lattice:
            print(f"epoch {epoch}: {off_lattice} training rows were not paths of the lattice (cross-entropy only)")
        if args.checkpoint_every and epoch % args.checkpoint_every == 0:
            export(model, args.out_dir / f"epoch-{epoch:02d}", metrics, args, epoch=epoch, lattice=lattice)
    return final


# ### The export


def export(
    model: NativeModel,
    out_dir: Path,
    metrics: dict,
    args: argparse.Namespace,
    epoch: int | None = None,
    lattice: "Lattice | None" = None,
) -> None:
    """Write the NAT checkpoint in the blob format the Rust side embeds, then verify it.

    The transition table is not part of the blob: it goes into the manifest, under
    `transitions`, in the rows src/nat/decode.rs reads.

    The blob order is the state dict's, which the module declares to match the stub
    manifest's: the embeddings, then per layer the two norms, the attention and the
    feed-forward, then the head. The manifest is checked against the stub when the stub
    is present, so a layout drift fails here and not on the Rust side.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = len(model.encoder.layers)
    stem = nat_stem(layers)
    state = model.state_dict()
    tensors = [(name, tuple(tensor.shape)) for name, tensor in state.items()]
    parameter_count = sum(math.prod(shape) for _, shape in tensors)

    stub = REPO_ROOT / "resources" / "nat" / f"{stem}.json"
    if stub.is_file() and stub.resolve() != (out_dir / f"{stem}.json").resolve():
        expected = json.loads(stub.read_text())
        expected_tensors = [(entry["name"], tuple(entry["shape"])) for entry in expected["tensors"]]
        # The position table's row count is the context length (--max-residues), so only it may differ.
        def layout(entries):
            return [(name, shape if name != "encoder.pos_embedding.weight" else shape[1:]) for name, shape in entries]

        if layout(expected_tensors) != layout(tensors):
            fail("the export layout does not match the checkpoint stub's manifest")
        table_rows = dict(tensors)["encoder.pos_embedding.weight"][0] - dict(expected_tensors)["encoder.pos_embedding.weight"][0]
        if expected["parameter_count"] + table_rows * HIDDEN != parameter_count:
            fail(f"the export holds {parameter_count} parameters, the stub says {expected['parameter_count']}")

    f32_path = out_dir / f"{stem}.f32"
    with f32_path.open("wb") as blob:
        for name, _ in tensors:
            # Off the training device first: numpy reads host memory only.
            data = state[name].to("cpu", torch.float32).contiguous()
            blob.write(data.view(-1).numpy().astype("<f4").tobytes())
    manifest = {
        "kind": "nat",
        "layers": layers,
        "parameter_count": parameter_count,
        "source": "scripts/train_nat.py on data/antigen_receptors_sample.parquet",
        "tensors": [{"name": name, "shape": list(shape)} for name, shape in tensors],
    }
    if lattice is not None:
        manifest["transitions"] = lattice.export()
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(manifest, indent=2) + "\n")
    torch.save(
        {
            "state_dict": state,
            "config": {
                "layers": layers,
                "transitions": args.transitions,
                "learn_transitions": args.learn_transitions,
                "crf_weight": args.crf_weight,
                "ce_weight": args.ce_weight,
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
            "lattice": lattice.state_dict() if lattice is not None else None,
        },
        out_dir / f"{stem}.pt",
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
    print(f"exported {out_dir / (stem + '.pt')} and {out_dir / 'metrics.json'}")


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
    parser.add_argument(
        "--max-residues",
        type=int,
        default=512,
        help=f"the context cap: longest sequence trained on and the learned position table "
        f"(max + 10 rows; default 512; the corpus rows are at most 200 residues, so longer "
        f"rows come from the neighbour augmentation). A larger value than the --init checkpoint's "
        "grows the table: the new rows start from the mean of the trained rows plus noise",
    )
    parser.add_argument(
        "--length-buckets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="group batches by length (shuffled), so long contexts do not make every batch "
        "pay the longest row's quadratic attention",
    )
    parser.add_argument(
        "--conserved-weight",
        type=float,
        default=3.0,
        help="loss weight of the framework anchors (IMGT 23, 41, 89, 104, 118, 119, 121, 128); "
        "with --insertion-weight below 1, an insertion like 111A counts for less than a cysteine",
    )
    parser.add_argument(
        "--neighbour-rate",
        type=float,
        default=NEIGHBOUR_RATE,
        help=f"share of the numbered rows that get a real second domain (another row of the epoch, "
        f"30-100%% of it, behind a short linker) as flank, labelled SKIP, on a random side "
        f"(default {NEIGHBOUR_RATE}; 0 disables). The windowed decoder's windows hold two domains "
        "or a cut fragment beside a whole one, and the model must number exactly one",
    )
    parser.add_argument(
        "--mask-row-rate",
        type=float,
        default=MASK_ROW_RATE,
        help=f"share of the training rows that get residues replaced by X, anywhere in the row "
        f"(flanks included), each with a per-row chance drawn from {MASK_FRACTION} "
        f"(default {MASK_ROW_RATE}; 0 disables)",
    )
    parser.add_argument(
        "--tail-stub-rate",
        type=float,
        default=TAIL_STUB_RATE,
        help=f"chance that a heavy/TRA/TRG row ending at IMGT 127 is followed by the real "
        f"constant-region start, whose first residue is 128 (default {TAIL_STUB_RATE}; 0 restores "
        "the old 'everything after 127 is SKIP' labelling that makes the model drop the 128)",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr-encoder", type=float, default=3e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument(
        "--insertion-weight",
        type=float,
        default=0.5,
        help="loss weight of the rows whose true class is the insertion token (default 0.5, below 1 so a 111A counts for less than a conserved cysteine; 1.0 = unweighted; "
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
    parser.add_argument(
        "--layers",
        type=int,
        default=DEFAULT_LAYERS,
        help=f"encoder layers (default {DEFAULT_LAYERS}). One encoder pass costs about the same "
        "per layer, so depth is paid for in inference time; the first checkpoint had 2",
    )
    parser.add_argument(
        "--transitions",
        choices=["per-chain", "shared", "none"],
        default="per-chain",
        help="the transition table of the Viterbi and of the sequence-level loss term: one "
        "table per chain (shrunk towards their average), one shared table for every chain, "
        "or none (no table, cross-entropy only: the recipe before the table existed)",
    )
    parser.add_argument(
        "--crf-weight",
        type=float,
        default=1.0,
        help="weight of the sequence-level term, the teacher labelling's negative "
        "log-likelihood under the Viterbi's lattice, per residue (default 1.0)",
    )
    parser.add_argument(
        "--ce-weight",
        type=float,
        default=1.0,
        help="weight of the per-residue cross-entropy when the sequence-level term is on "
        "(default 1.0). It keeps the head's rows calibrated, which the confidence score "
        "reads; the chain and species slots always train at 1",
    )
    parser.add_argument(
        "--count-transitions",
        action="store_true",
        help="count the table from the training rows' teacher labels instead of reading "
        "--transitions-file (the table then differs from the one the decoder embeds)",
    )
    parser.add_argument(
        "--learn-transitions",
        action="store_true",
        help="fine-tune the listed scores of the transition table with the model instead of "
        "keeping the counted values (unlisted steps stay at the floor)",
    )
    parser.add_argument(
        "--transitions-file",
        type=Path,
        default=REPO_ROOT / "resources" / "nat" / "transitions.json",
        help="the transition table of the Viterbi and the loss: by default resources/nat/transitions.json, "
        "the one table the Rust decoder embeds. Either that file's format or "
        "extract_transition_table.py's JSON from reference numberings; --transitions none "
        "switches the table off",
    )
    parser.add_argument(
        "--teacher-parquet",
        type=Path,
        default=None,
        help="pre-computed teacher numberings (sequence, chain, species, positions, ...): "
        "trains on these instead of labeling --data with the teachers. Every epoch draws "
        "--epoch-rows rows, at least --min-per-group of each chain|species group, and "
        "weights the rows by the inverse of their group's count in the draw",
    )
    parser.add_argument("--boost", default="", help="comma list of chain|species=factor (e.g. vnar|shark=4): upsample those "
                        "teacher groups by the factor, with replacement if need be, and weigh them by it")
    parser.add_argument("--neighbour-chain-rate", type=float, default=NEIGHBOUR_CHAIN_RATE,
                        help="chance that a row with a neighbour domain gets one more, up to the context (long inputs)")
    parser.add_argument("--epoch-rows", type=int, default=1_000_000, help="rows drawn per epoch (default 1M)")
    parser.add_argument("--epoch-offset", type=int, default=0,
                        help="added to the epoch number in the seed of each epoch's draw: a continued run "
                        "(--init) sets it past the epochs already trained, so it sees new rows; the validation "
                        "split depends on --seed only and stays the same")
    parser.add_argument("--focus-chains", default=None,
                        help="comma-separated corpus chains (e.g. tcd,tcg,vnar): an epoch of --focus-share rows from "
                        "their groups (drawn with replacement) and the rest from every other group alike, "
                        "unweighted; replaces the balanced draw")
    parser.add_argument("--focus-share", type=float, default=0.9, help="share of a focused epoch drawn from --focus-chains")
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS,
                        help="linear warmup steps (default 1000); a short fine-tune sets fewer")
    parser.add_argument("--segment-parquet", type=Path, default=None,
                        help="a segment-only dataset (GenAIRR: fwr1_aa..fwr4_aa per row, no numbering): "
                        "--segment-share of every epoch's rows come from it and train the segment loss only")
    parser.add_argument("--segment-share", type=float, default=0.5,
                        help="share of an epoch's --epoch-rows drawn from --segment-parquet (default 0.5: half "
                        "numbered, half segment-only)")
    parser.add_argument("--eval-only", action="store_true",
                        help="load --init, print the per chain|species validation table and exit (no training)")
    parser.add_argument("--segment-loss", choices=["path", "residue"], default="path",
                        help="how a segment-only row is scored: over whole lattice paths (default: -log of the probability "
                        "of the paths whose every residue has a label of its segment) or per residue (a set-valued "
                        "cross entropy, which a run of insertions satisfies); path needs the transition lattice")
    parser.add_argument("--segment-weight", type=float, default=1.0,
                        help="weight of the set-valued segment loss, computed on every row (0 switches it off)")
    parser.add_argument("--crf-scan", action=argparse.BooleanOptionalAction, default=True,
                        help="sum the CRF's forward algorithm as a scan over blocks of 32 rows, one compiled block "
                        "for every width (default); --no-crf-scan compiles the unrolled loop, capped at 264 residues")
    parser.add_argument("--compile-crf", action=argparse.BooleanOptionalAction, default=True,
                        help="torch.compile the CRF term on CUDA (default on): ~200-row Python loop otherwise "
                        "leaves the GPU idle behind kernel launches")
    parser.add_argument("--compile-mode", default="max-autotune-no-cudagraphs",
                        help="torch.compile mode of the CRF term (default max-autotune-no-cudagraphs; "
                        "reduce-overhead adds CUDA graphs)")
    parser.add_argument("--segment-validation", type=int, default=100,
                        help="held-out segment rows per species|chain group (default 100)")
    parser.add_argument("--min-per-group", type=int, default=1000,
                        help="every chain|species group has at least this many rows in an epoch (all of it if smaller)")
    parser.add_argument("--validation-cap", type=int, default=500,
                        help="validation rows per group: 5%% of the group, at most this many")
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
    global DEVICE, MAX_RESIDUES, MAX_LENGTH
    args = parse_args()
    MAX_RESIDUES = args.max_residues
    MAX_LENGTH = MAX_RESIDUES + 10
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    DEVICE = resolve_device(args.device)
    corpus = pools = None
    segment_validation = None
    if args.teacher_parquet is None:
        rows = load_corpus(args.data)
        rows = subsample(rows, args.max_sequences, rng)
    # The NAT's init is drawn before any teacher loads, so it depends on the seed only.
    model = NativeModel(args.layers).to(DEVICE)
    if args.init is not None:
        # A checkpoint with fewer layers warm-starts the layers it has; the rest keep
        # their seeded init.
        checkpoint = torch.load(args.init, map_location=DEVICE, weights_only=False)
        own = model.state_dict()
        usable = {
            name: tensor
            for name, tensor in checkpoint["state_dict"].items()
            if name in own and tensor.shape == own[name].shape
        }
        old_table = checkpoint["state_dict"].get("encoder.pos_embedding.weight")
        new_table = own.get("encoder.pos_embedding.weight")
        if old_table is not None and new_table is not None and old_table.shape != new_table.shape:
            # Grow (or shrink) the learned position table. Rows past the trained ones start
            # from the trained rows' mean (the rows past ~150 are barely trained) plus noise.
            rows = min(old_table.shape[0], new_table.shape[0])
            grown = old_table[old_table.shape[0] - 60 : old_table.shape[0] - 10].mean(0, keepdim=True).repeat(new_table.shape[0], 1)
            grown = grown + 0.02 * torch.randn_like(grown)
            grown[:rows] = old_table[:rows].to(grown.device)
            usable["encoder.pos_embedding.weight"] = grown
            print(f"position table resized {tuple(old_table.shape)} -> {tuple(new_table.shape)}")
        if not usable:
            fail(f"{args.init} shares no tensor with a {args.layers}-layer model")
        model.load_state_dict(usable, strict=False)
        fresh = sorted({name.split(".")[2] for name in own if name not in usable and name.startswith("encoder.layers.")})
        print(
            f"warm-started {len(usable)}/{len(own)} tensors from {args.init}"
            + (f"; encoder layers {', '.join(fresh)} start from the seeded init" if fresh else "")
        )
    print(f"device: {DEVICE}")
    resample = None
    boost = {name: float(factor) for name, factor in (item.rsplit("=", 1) for item in args.boost.split(",") if item)}
    if args.teacher_parquet is not None:
        corpus = TeacherCorpus(args.teacher_parquet)
        training_pools, validation_pools = corpus.pools(args.validation_cap, rng)
        validation, _ = corpus.read(np.concatenate(list(validation_pools.values())))
        print(f"validation: {len(validation)} rows, held out per group before any epoch is drawn")

        segment_corpus = None
        if args.segment_parquet is not None:
            segment_corpus = SegmentCorpus(args.segment_parquet)
            segment_validation = segment_corpus.validation(args.segment_validation, np.random.default_rng([args.seed, 5]))
            print(f"segment validation: {len(segment_validation)} rows")
        segment_rows = round(args.epoch_rows * args.segment_share) if segment_corpus is not None else 0

        def resample(epoch: int) -> list[Row]:
            if segment_corpus is not None:
                seed = epoch + args.epoch_offset
                numbered = balanced_rows(corpus, training_pools, args.epoch_rows - segment_rows, args.min_per_group,
                                         np.random.default_rng([args.seed, 2, seed]), f"epoch {epoch}", boost)
                return numbered + segment_corpus.draw(segment_rows, np.random.default_rng([args.seed, 4, seed]),
                                                      f"epoch {epoch}")
            if args.focus_chains:
                return focused_rows(corpus, training_pools, args.focus_chains.split(","), args.epoch_rows,
                                    args.focus_share, np.random.default_rng([args.seed, 3, epoch + args.epoch_offset]),
                                    f"epoch {epoch}")
            return balanced_rows(corpus, training_pools, args.epoch_rows, args.min_per_group,
                                 np.random.default_rng([args.seed, 2, epoch + args.epoch_offset]), f"epoch {epoch}", boost)

        training = resample(1) if not args.eval_only else []
        rows = validation  # all the metadata the manifest needs; the epoch's rows stay with train_model
    else:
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
    lattice = None
    if args.transitions != "none":
        self_check_lattice()
        # Its own generator: counting the table must not shift the training's draws.
        if not args.count_transitions:
            table = load_transition_table(args.transitions_file)
        else:
            table = count_transitions(
                [row for row in training if row.labels is not None],
                args.transitions,
                np.random.default_rng([args.seed, 1]),
                None if args.no_augment else (args.max_flank, args.truncation_3p_rate, args.extra_flank_rate),
            )
        lattice = Lattice(table, args.learn_transitions).to(DEVICE)
    if args.eval_only:
        print_groups(evaluate_groups(model, validation, args.batch_size, lattice), "eval")
        return
    train_count = len(training)
    holder = [training]
    del training  # train_model owns the rows now, so it can free them between epochs
    metrics = train_model(model, holder.pop(), validation, args, rng, lattice, resample, segment_validation)
    metrics.update(
        {
            "epochs": args.epochs,
            "seed": args.seed,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "train_sequences": train_count,
            "validation_sequences": len(validation),
            "teacher_stems": sorted({TEACHER_STEMS[row.chain] for row in rows}),
            "augmented": not args.no_augment,
            "layers": args.layers,
            "transitions": args.transitions,
            "learn_transitions": args.learn_transitions,
        }
    )
    export(model, args.out_dir, metrics, args, lattice=lattice)


if __name__ == "__main__":
    main()
