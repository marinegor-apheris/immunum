//! Fills the single-pass model from the embedded checkpoint.
//!
//! The checkpoint is the state dict `scripts/train_nat.py` writes after training: the
//! same manifest plus raw little-endian float32 blob the ANARCII checkpoints use, with
//! the names and shapes in the JSON beside the values. Every `Linear` weight arrives in
//! PyTorch's `[out, in]` layout and is transposed to Burn's `[in, out]`; a bias needs
//! no change. The reading itself is [`Tensors`](crate::anarcii::weights::Tensors),
//! shared with the ANARCII loader — one reader for both checkpoint formats, since
//! their formats are the same by design.
//!
//! A mismatch — a missing name, an unexpected shape, bytes left over — panics with
//! the tensor's name: the files are embedded, so that is a build error and not
//! something a user can cause.

use std::sync::OnceLock;

use burn::tensor::Device;

use crate::anarcii::model::{Encoder, HIDDEN, MAX_LENGTH};
use crate::anarcii::weights::Tensors;
use crate::nat::model::NatModel;
use crate::nat::{INPUT_VOCAB, OUTPUT_VOCAB};

/// The manifest and data of the checkpoint, and the parameter count the training
/// script checked when it wrote it.
struct Checkpoint {
    manifest: &'static [u8],
    data: &'static [u8],
    parameters: usize,
    layers: usize,
}

const NAT: Checkpoint = Checkpoint {
    manifest: include_bytes!("../../resources/nat/nat_4_4_128_512.json"),
    data: include_bytes!("../../resources/nat/nat_4_4_128_512.f32"),
    parameters: 842_516,
    layers: 4,
};

/// The device the model runs on: Burn's `flex` CPU backend, the same device the
/// ANARCII backend runs on.
pub(crate) fn device() -> Device {
    crate::anarcii::weights::device()
}

/// The checkpoint's manifest: the tensor list, and the transition table when the
/// checkpoint was trained with one.
pub(crate) fn manifest() -> &'static [u8] {
    NAT.manifest
}

/// The transition table embedded in the binary (`scripts/export_transition_table.py`
/// converts the reference-numbering table into it). It serves a checkpoint whose
/// manifest carries no `transitions` of its own.
pub(crate) fn embedded_transitions() -> &'static [u8] {
    include_bytes!("../../resources/nat/transitions.json")
}

/// The model, filled from the embedded weights.
pub(crate) fn load(device: &Device) -> NatModel {
    let tensors = Tensors::read(NAT.manifest, NAT.data, NAT.parameters);
    let layers = usize::try_from(manifest_layers(NAT.manifest)).expect("the layer count is positive");
    assert_eq!(
        layers, NAT.layers,
        "the manifest says {layers} layers, the checkpoint constant says {}",
        NAT.layers
    );
    NatModel {
        encoder: Encoder {
            tok_embedding: tensors.embedding("encoder.tok_embedding.weight", INPUT_VOCAB, device),
            pos_embedding: tensors.embedding("encoder.pos_embedding.weight", MAX_LENGTH, device),
            layers: (0..layers)
                .map(|index| tensors.encoder_layer(index, device))
                .collect(),
        },
        fc_out: tensors.linear("fc_out", [HIDDEN, OUTPUT_VOCAB], device),
    }
}

/// The `layers` field of a manifest, read before the tensors: the single-pass
/// model has no decoder, so its layer count is only stated, not implied by the
/// tensor list.
fn manifest_layers(manifest: &[u8]) -> i64 {
    let manifest: serde_json::Value =
        serde_json::from_slice(manifest).expect("the weight manifest is not JSON");
    manifest["layers"].as_i64().expect("the manifest has no `layers`")
}

/// The model of the checkpoint, loaded once per process and reused for every
/// sequence.
pub(crate) fn model(device: &Device) -> &'static NatModel {
    static NAT: OnceLock<NatModel> = OnceLock::new();
    NAT.get_or_init(|| load(device))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checkpoint_manifest_agrees_with_the_module() {
        let value: serde_json::Value =
            serde_json::from_slice(NAT.manifest).expect("the manifest");
        assert_eq!(value["kind"].as_str(), Some("nat"));
        assert_eq!(value["layers"].as_i64(), Some(NAT.layers as i64));

        let declared: usize = value["tensors"]
            .as_array()
            .expect("the manifest has a `tensors` list")
            .iter()
            .map(|entry| {
                entry["shape"]
                    .as_array()
                    .expect("every tensor has a shape")
                    .iter()
                    .map(|dim| dim.as_u64().expect("a dimension") as usize)
                    .product::<usize>()
            })
            .sum();
        assert_eq!(declared, NAT.parameters);
        assert_eq!(NAT.data.len(), NAT.parameters * 4);
    }

    #[test]
    fn the_checkpoint_loads_with_its_shape() {
        let device = device();
        let model = load(&device);
        assert_eq!(model.encoder.layers.len(), NAT.layers);
        assert_eq!(model.encoder.tok_embedding.weight.dims(), [INPUT_VOCAB, HIDDEN]);
        assert_eq!(model.encoder.pos_embedding.weight.dims(), [MAX_LENGTH, HIDDEN]);
        assert_eq!(model.fc_out.weight.dims(), [HIDDEN, OUTPUT_VOCAB]);
    }

    #[test]
    fn the_first_embedding_value_is_the_first_float_of_the_file() {
        let device = device();
        let model = load(&device);
        let first = model
            .encoder
            .tok_embedding
            .weight
            .val()
            .to_data()
            .try_to_vec::<f32>()
            .expect("float32 values");
        let expected = f32::from_le_bytes(NAT.data[0..4].try_into().expect("four bytes"));
        assert_eq!(first[0], expected);
    }

    #[test]
    fn the_model_is_loaded_once_per_process() {
        let device = device();
        let first = model(&device) as *const NatModel;
        let second = model(&device) as *const NatModel;
        assert_eq!(first, second);
    }
}
