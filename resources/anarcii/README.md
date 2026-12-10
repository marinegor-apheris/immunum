# ANARCII weights

The weights of the ANARCII antibody "accuracy" model
(`antibody_4_2_128_512`), converted for the `anarcii` backend of immunum:

- `antibody_4_2_128_512.f32`: every tensor of the model's state dict, in
  state-dict order, as raw little-endian float32 in row-major order, with no
  header and no padding. 1,017,608 parameters, 4,070,432 bytes.
- `antibody_4_2_128_512.json`: provenance (source repository and commit,
  licence, parameter count) and each tensor's name and shape, in the same
  order as the `.f32` file.
- `LICENSE-ANARCII`: the BSD-3-Clause licence the weights are redistributed
  under.

They come from [ANARCII](https://github.com/oxpig/ANARCII) at commit `785a131`
and were converted by `scripts/export_anarcii_weights.py`. To regenerate them
(the path to the checkpoint and the commit are arguments):

    uv run scripts/export_anarcii_weights.py /tmp/opencode/ref/ANARCII/src/anarcii/models/antibody/antibody_4_2_128_512.pt --commit 785a131

The `.f32` file is embedded in binaries built with the `anarcii` Cargo
feature, via `include_bytes!`.
