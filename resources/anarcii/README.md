# ANARCII weights

The weights of the five ANARCII models, converted for the `anarcii` backend of
immunum:

- `antibody_4_2_128_512`: antibody accuracy, 2 layers, 1,017,608 parameters.
  - `antibody_4_2_128_512.f32`: every tensor of the model's state dict, in
    state-dict order, as raw little-endian float32 in row-major order, with no
    header and no padding. 4,070,432 bytes.
  - `antibody_4_2_128_512.json`: provenance (source repository and commit,
    licence, parameter count) and each tensor's name and shape, in the same
    order as the `.f32` file.
- `antibody_4_1_128_512`: antibody speed, 1 layer, 554,760 parameters. Same
  `.f32` layout and `.json` provenance as above; 2,219,040 bytes of weights.
- `tcr_4_2_128_512`: TCR accuracy, 2 layers, 1,017,865 parameters. Same `.f32`
  layout and `.json` provenance as above; 4,071,460 bytes of weights.
- `tcr_4_1_128_512`: TCR speed, 1 layer, 555,017 parameters. Same `.f32` layout
  and `.json` provenance as above; 2,220,068 bytes of weights.
- `shark_4_2_128_512`: VNAR/shark accuracy, 2 layers, 1,017,608 parameters.
  Same `.f32` layout and `.json` provenance as above; 4,070,432 bytes of
  weights.
- `LICENSE-ANARCII`: the BSD-3-Clause licence the weights are redistributed
  under.

They come from [ANARCII](https://github.com/oxpig/ANARCII) release 2.0.8 at
commit `785a131` and were converted by `scripts/export_anarcii_weights.py`. To
regenerate one (the path to the checkpoint and the commit are arguments):

    uv run scripts/export_anarcii_weights.py /tmp/opencode/ref/ANARCII/src/anarcii/models/antibody/antibody_4_2_128_512.pt --commit 785a131

The `.f32` files are embedded in binaries built with the `anarcii` Cargo
feature, via `include_bytes!`.
