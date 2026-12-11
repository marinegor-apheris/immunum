# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "torch>=2.6",
# ]
# ///

"""Export any of the five ANARCII checkpoints to raw float32 blobs for Rust.

Usage:
    uv run scripts/export_anarcii_weights.py PATH_TO_PT_FILE --commit COMMIT

Loads a PyTorch checkpoint (a state dict saved with torch.save) and writes, into
resources/anarcii/:

- <stem>.json: provenance (source repository, commit, licence), the parameter
  count, and every tensor's name and shape in state-dict order.
- <stem>.f32: the tensor data of every entry in that order, as raw little-endian
  float32 in PyTorch's row-major order, with no header and no padding.

The script accepts the antibody accuracy and speed models, the TCR accuracy and
speed models, and the VNAR (shark) accuracy model; see MODEL_SPECS. The names,
shapes and order must match the ones verified against the reference repository;
anything else fails the export. The files are redistributed under the
BSD-3-Clause licence, see resources/anarcii/LICENSE-ANARCII.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import torch

SOURCE_URL = "https://github.com/oxpig/ANARCII"
LICENSE_ID = "BSD-3-Clause"

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "resources" / "anarcii"

# stem -> (layers, output tokens, parameters)
MODEL_SPECS = {
    "antibody_4_2_128_512": (2, 136, 1_017_608),
    "antibody_4_1_128_512": (1, 136, 554_760),
    "tcr_4_2_128_512": (2, 137, 1_017_865),
    "tcr_4_1_128_512": (1, 137, 555_017),
    "shark_4_2_128_512": (2, 136, 1_017_608),
}


def expected_tensors(
    layers: int, output_dim: int
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """The tensors of a checkpoint, in state-dict order."""
    tensors: list[tuple[str, tuple[int, ...]]] = [
        ("encoder.tok_embedding.weight", (25, 128)),
        ("encoder.pos_embedding.weight", (210, 128)),
    ]
    for i in range(layers):
        prefix = f"encoder.layers.{i}"
        tensors += [
            (f"{prefix}.self_attn_layer_norm.weight", (128,)),
            (f"{prefix}.self_attn_layer_norm.bias", (128,)),
            (f"{prefix}.ff_layer_norm.weight", (128,)),
            (f"{prefix}.ff_layer_norm.bias", (128,)),
            (f"{prefix}.self_attention.multihead_attn.in_proj_weight", (384, 128)),
            (f"{prefix}.self_attention.multihead_attn.in_proj_bias", (384,)),
            (f"{prefix}.self_attention.multihead_attn.out_proj.weight", (128, 128)),
            (f"{prefix}.self_attention.multihead_attn.out_proj.bias", (128,)),
            (f"{prefix}.positionwise_feedforward.fc_1.weight", (512, 128)),
            (f"{prefix}.positionwise_feedforward.fc_1.bias", (512,)),
            (f"{prefix}.positionwise_feedforward.fc_2.weight", (128, 512)),
            (f"{prefix}.positionwise_feedforward.fc_2.bias", (128,)),
        ]
    tensors += [
        ("decoder.tok_embedding.weight", (output_dim, 128)),
        ("decoder.pos_embedding.weight", (210, 128)),
    ]
    for i in range(layers):
        prefix = f"decoder.layers.{i}"
        tensors += [
            (f"{prefix}.self_attn_layer_norm.weight", (128,)),
            (f"{prefix}.self_attn_layer_norm.bias", (128,)),
            (f"{prefix}.enc_attn_layer_norm.weight", (128,)),
            (f"{prefix}.enc_attn_layer_norm.bias", (128,)),
            (f"{prefix}.ff_layer_norm.weight", (128,)),
            (f"{prefix}.ff_layer_norm.bias", (128,)),
            (f"{prefix}.self_attention.multihead_attn.in_proj_weight", (384, 128)),
            (f"{prefix}.self_attention.multihead_attn.in_proj_bias", (384,)),
            (f"{prefix}.self_attention.multihead_attn.out_proj.weight", (128, 128)),
            (f"{prefix}.self_attention.multihead_attn.out_proj.bias", (128,)),
            (f"{prefix}.encoder_attention.multihead_attn.in_proj_weight", (384, 128)),
            (f"{prefix}.encoder_attention.multihead_attn.in_proj_bias", (384,)),
            (f"{prefix}.encoder_attention.multihead_attn.out_proj.weight", (128, 128)),
            (f"{prefix}.encoder_attention.multihead_attn.out_proj.bias", (128,)),
            (f"{prefix}.positionwise_feedforward.fc_1.weight", (512, 128)),
            (f"{prefix}.positionwise_feedforward.fc_1.bias", (512,)),
            (f"{prefix}.positionwise_feedforward.fc_2.weight", (128, 512)),
            (f"{prefix}.positionwise_feedforward.fc_2.bias", (128,)),
        ]
    tensors += [
        ("decoder.fc_out.weight", (output_dim, 128)),
        ("decoder.fc_out.bias", (output_dim,)),
    ]
    return tuple(tensors)


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


def check_tensor(
    expected: tuple[tuple[str, tuple[int, ...]], ...],
    index: int,
    name: str,
    tensor: torch.Tensor,
) -> None:
    if index >= len(expected):
        fail(
            f"unexpected extra tensor {index} ({name!r}); expected {len(expected)} tensors"
        )
    expected_name, expected_shape = expected[index]
    if name != expected_name:
        fail(f"tensor {index}: got name {name!r}, expected {expected_name!r}")
    if tuple(tensor.shape) != expected_shape:
        fail(
            f"tensor {name!r}: got shape {list(tensor.shape)}, "
            f"expected {list(expected_shape)}"
        )
    if not tensor.is_floating_point():
        fail(f"tensor {name!r} has non-floating-point dtype {tensor.dtype}")


def export(pt_path: Path, commit: str) -> None:
    stem = pt_path.stem
    if stem not in MODEL_SPECS:
        fail(
            f"unknown checkpoint {stem!r}; expected one of {', '.join(MODEL_SPECS)}"
        )
    layers, output_dim, expected_parameter_count = MODEL_SPECS[stem]
    expected = expected_tensors(layers, output_dim)

    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        fail(f"{pt_path} does not hold a state dict with string keys")
    if len(state) != len(expected):
        fail(f"got {len(state)} tensors, expected {len(expected)}")

    json_path = OUTPUT_DIR / f"{stem}.json"
    f32_path = OUTPUT_DIR / f"{stem}.f32"

    tensors = []
    floats_written = 0
    with f32_path.open("wb") as f32:
        for index, (name, tensor) in enumerate(state.items()):
            check_tensor(expected, index, name, tensor)
            data = tensor.cpu().to(torch.float32).contiguous()
            count = data.numel()
            values = data.reshape(-1).tolist()
            # '<f' pins little-endian IEEE 754 float32, whatever the host is.
            f32.write(struct.pack(f"<{count}f", *values))
            tensors.append({"name": name, "shape": list(tensor.shape)})
            floats_written += count
            print(f"{name} {list(tensor.shape)}")

    parameter_count = sum(t.numel() for t in state.values())
    if parameter_count != expected_parameter_count:
        fail(
            f"parameter count is {parameter_count}, expected {expected_parameter_count}"
        )
    file_size = f32_path.stat().st_size
    if not floats_written == parameter_count == file_size // 4:
        fail(
            f"floats written ({floats_written}), parameter count ({parameter_count}) "
            f"and file size / 4 ({file_size // 4}) disagree"
        )

    provenance = {
        "source": SOURCE_URL,
        "commit": commit,
        "license": LICENSE_ID,
        "parameter_count": parameter_count,
        "tensors": tensors,
    }
    json_path.write_text(json.dumps(provenance, indent=2) + "\n")

    print(f"tensors: {len(state)}")
    print(f"parameter count: {parameter_count}")
    print(f"wrote {f32_path} ({file_size} bytes)")
    print(f"wrote {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument(
        "pt_file", type=Path, help="path to the .pt checkpoint to export"
    )
    parser.add_argument(
        "--commit",
        required=True,
        help="commit of the ANARCII repository the checkpoint came from, recorded in the JSON",
    )
    args = parser.parse_args()
    commit = args.commit.strip()
    if not commit:
        fail("--commit must not be empty")
    if not args.pt_file.is_file():
        fail(f"{args.pt_file} does not exist")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export(args.pt_file, commit)


if __name__ == "__main__":
    main()
