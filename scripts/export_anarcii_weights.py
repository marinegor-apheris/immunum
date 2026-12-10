# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "torch>=2.6",
# ]
# ///

"""Export the ANARCII antibody model weights to a raw float32 blob for Rust.

Usage:
    uv run scripts/export_anarcii_weights.py PATH_TO_PT_FILE --commit COMMIT

Loads a PyTorch checkpoint (a state dict saved with torch.save) and writes, into
resources/anarcii/:

- <stem>.json: provenance (source repository, commit, licence), the parameter
  count, and every tensor's name and shape in state-dict order.
- <stem>.f32: the tensor data of every entry in that order, as raw little-endian
  float32 in PyTorch's row-major order, with no header and no padding.

The names, shapes and order must match the ones verified against the reference
repository; anything else fails the export. The files are redistributed under
the BSD-3-Clause licence, see resources/anarcii/LICENSE-ANARCII.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import torch

SOURCE_URL = "https://github.com/oxpig/ANARCII"
LICENSE_ID = "BSD-3-Clause"

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "resources" / "anarcii"

# The tensors of the antibody "accuracy" model (antibody_4_2_128_512), in state-dict
# order, verified against commit 785a131 of the reference repository. The exporter
# fails if the checkpoint holds anything else.
EXPECTED_TENSORS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("encoder.tok_embedding.weight", (25, 128)),
    ("encoder.pos_embedding.weight", (210, 128)),
    ("encoder.layers.0.self_attn_layer_norm.weight", (128,)),
    ("encoder.layers.0.self_attn_layer_norm.bias", (128,)),
    ("encoder.layers.0.ff_layer_norm.weight", (128,)),
    ("encoder.layers.0.ff_layer_norm.bias", (128,)),
    ("encoder.layers.0.self_attention.multihead_attn.in_proj_weight", (384, 128)),
    ("encoder.layers.0.self_attention.multihead_attn.in_proj_bias", (384,)),
    ("encoder.layers.0.self_attention.multihead_attn.out_proj.weight", (128, 128)),
    ("encoder.layers.0.self_attention.multihead_attn.out_proj.bias", (128,)),
    ("encoder.layers.0.positionwise_feedforward.fc_1.weight", (512, 128)),
    ("encoder.layers.0.positionwise_feedforward.fc_1.bias", (512,)),
    ("encoder.layers.0.positionwise_feedforward.fc_2.weight", (128, 512)),
    ("encoder.layers.0.positionwise_feedforward.fc_2.bias", (128,)),
    ("encoder.layers.1.self_attn_layer_norm.weight", (128,)),
    ("encoder.layers.1.self_attn_layer_norm.bias", (128,)),
    ("encoder.layers.1.ff_layer_norm.weight", (128,)),
    ("encoder.layers.1.ff_layer_norm.bias", (128,)),
    ("encoder.layers.1.self_attention.multihead_attn.in_proj_weight", (384, 128)),
    ("encoder.layers.1.self_attention.multihead_attn.in_proj_bias", (384,)),
    ("encoder.layers.1.self_attention.multihead_attn.out_proj.weight", (128, 128)),
    ("encoder.layers.1.self_attention.multihead_attn.out_proj.bias", (128,)),
    ("encoder.layers.1.positionwise_feedforward.fc_1.weight", (512, 128)),
    ("encoder.layers.1.positionwise_feedforward.fc_1.bias", (512,)),
    ("encoder.layers.1.positionwise_feedforward.fc_2.weight", (128, 512)),
    ("encoder.layers.1.positionwise_feedforward.fc_2.bias", (128,)),
    ("decoder.tok_embedding.weight", (136, 128)),
    ("decoder.pos_embedding.weight", (210, 128)),
    ("decoder.layers.0.self_attn_layer_norm.weight", (128,)),
    ("decoder.layers.0.self_attn_layer_norm.bias", (128,)),
    ("decoder.layers.0.enc_attn_layer_norm.weight", (128,)),
    ("decoder.layers.0.enc_attn_layer_norm.bias", (128,)),
    ("decoder.layers.0.ff_layer_norm.weight", (128,)),
    ("decoder.layers.0.ff_layer_norm.bias", (128,)),
    ("decoder.layers.0.self_attention.multihead_attn.in_proj_weight", (384, 128)),
    ("decoder.layers.0.self_attention.multihead_attn.in_proj_bias", (384,)),
    ("decoder.layers.0.self_attention.multihead_attn.out_proj.weight", (128, 128)),
    ("decoder.layers.0.self_attention.multihead_attn.out_proj.bias", (128,)),
    ("decoder.layers.0.encoder_attention.multihead_attn.in_proj_weight", (384, 128)),
    ("decoder.layers.0.encoder_attention.multihead_attn.in_proj_bias", (384,)),
    ("decoder.layers.0.encoder_attention.multihead_attn.out_proj.weight", (128, 128)),
    ("decoder.layers.0.encoder_attention.multihead_attn.out_proj.bias", (128,)),
    ("decoder.layers.0.positionwise_feedforward.fc_1.weight", (512, 128)),
    ("decoder.layers.0.positionwise_feedforward.fc_1.bias", (512,)),
    ("decoder.layers.0.positionwise_feedforward.fc_2.weight", (128, 512)),
    ("decoder.layers.0.positionwise_feedforward.fc_2.bias", (128,)),
    ("decoder.layers.1.self_attn_layer_norm.weight", (128,)),
    ("decoder.layers.1.self_attn_layer_norm.bias", (128,)),
    ("decoder.layers.1.enc_attn_layer_norm.weight", (128,)),
    ("decoder.layers.1.enc_attn_layer_norm.bias", (128,)),
    ("decoder.layers.1.ff_layer_norm.weight", (128,)),
    ("decoder.layers.1.ff_layer_norm.bias", (128,)),
    ("decoder.layers.1.self_attention.multihead_attn.in_proj_weight", (384, 128)),
    ("decoder.layers.1.self_attention.multihead_attn.in_proj_bias", (384,)),
    ("decoder.layers.1.self_attention.multihead_attn.out_proj.weight", (128, 128)),
    ("decoder.layers.1.self_attention.multihead_attn.out_proj.bias", (128,)),
    ("decoder.layers.1.encoder_attention.multihead_attn.in_proj_weight", (384, 128)),
    ("decoder.layers.1.encoder_attention.multihead_attn.in_proj_bias", (384,)),
    ("decoder.layers.1.encoder_attention.multihead_attn.out_proj.weight", (128, 128)),
    ("decoder.layers.1.encoder_attention.multihead_attn.out_proj.bias", (128,)),
    ("decoder.layers.1.positionwise_feedforward.fc_1.weight", (512, 128)),
    ("decoder.layers.1.positionwise_feedforward.fc_1.bias", (512,)),
    ("decoder.layers.1.positionwise_feedforward.fc_2.weight", (128, 512)),
    ("decoder.layers.1.positionwise_feedforward.fc_2.bias", (128,)),
    ("decoder.fc_out.weight", (136, 128)),
    ("decoder.fc_out.bias", (136,)),
)

EXPECTED_PARAMETER_COUNT = sum(math.prod(shape) for _, shape in EXPECTED_TENSORS)


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


def check_tensor(index: int, name: str, tensor: torch.Tensor) -> None:
    if index >= len(EXPECTED_TENSORS):
        fail(
            f"unexpected extra tensor {index} ({name!r}); expected {len(EXPECTED_TENSORS)} tensors"
        )
    expected_name, expected_shape = EXPECTED_TENSORS[index]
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
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        fail(f"{pt_path} does not hold a state dict with string keys")
    if len(state) != len(EXPECTED_TENSORS):
        fail(f"got {len(state)} tensors, expected {len(EXPECTED_TENSORS)}")

    stem = pt_path.stem
    json_path = OUTPUT_DIR / f"{stem}.json"
    f32_path = OUTPUT_DIR / f"{stem}.f32"

    tensors = []
    floats_written = 0
    with f32_path.open("wb") as f32:
        for index, (name, tensor) in enumerate(state.items()):
            check_tensor(index, name, tensor)
            data = tensor.cpu().to(torch.float32).contiguous()
            count = data.numel()
            values = data.reshape(-1).tolist()
            # '<f' pins little-endian IEEE 754 float32, whatever the host is.
            f32.write(struct.pack(f"<{count}f", *values))
            tensors.append({"name": name, "shape": list(tensor.shape)})
            floats_written += count
            print(f"{name} {list(tensor.shape)}")

    parameter_count = sum(t.numel() for t in state.values())
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        fail(
            f"parameter count is {parameter_count}, expected {EXPECTED_PARAMETER_COUNT}"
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
