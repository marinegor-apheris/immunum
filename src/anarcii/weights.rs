//! Fills the model from the embedded weights.
//!
//! The weights are the PyTorch state dict of the reference's checkpoint, written by the
//! export script as raw little-endian float32 in the order of the state dict, with the
//! names and shapes in the JSON beside them. Every `Linear` weight arrives in PyTorch's
//! `[out, in]` layout and is transposed to Burn's `[in, out]`; a bias needs no change.
//!
//! The loader looks every tensor up by name, so the order of the state dict is only used
//! to slice the blob. A mismatch — a missing name, an unexpected shape, bytes left over —
//! panics with the tensor's name: the files are embedded, so that is a build error and not
//! something a user can cause.

use std::collections::HashMap;

use burn::module::Param;
use burn::nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use burn::tensor::{Device, Tensor, TensorData};

use super::model::{
    AttentionProjections, Decoder, DecoderLayer, Encoder, EncoderLayer, Model, MultiheadAttention,
    PositionwiseFeedforward, FF, HIDDEN, MAX_LENGTH,
};
use crate::anarcii::tokenizer::INPUT_VOCAB_SIZE;
use crate::anarcii::ModelKind;

/// The manifest and data of each checkpoint, and the parameter count the export script checked.
struct Checkpoint {
    manifest: &'static [u8],
    data: &'static [u8],
    parameters: usize,
}

const ANTIBODY_ACCURACY: Checkpoint = Checkpoint {
    manifest: include_bytes!("../../resources/anarcii/antibody_4_2_128_512.json"),
    data: include_bytes!("../../resources/anarcii/antibody_4_2_128_512.f32"),
    parameters: 1_017_608,
};
const ANTIBODY_SPEED: Checkpoint = Checkpoint {
    manifest: include_bytes!("../../resources/anarcii/antibody_4_1_128_512.json"),
    data: include_bytes!("../../resources/anarcii/antibody_4_1_128_512.f32"),
    parameters: 554_760,
};
const TCR_ACCURACY: Checkpoint = Checkpoint {
    manifest: include_bytes!("../../resources/anarcii/tcr_4_2_128_512.json"),
    data: include_bytes!("../../resources/anarcii/tcr_4_2_128_512.f32"),
    parameters: 1_017_865,
};
const TCR_SPEED: Checkpoint = Checkpoint {
    manifest: include_bytes!("../../resources/anarcii/tcr_4_1_128_512.json"),
    data: include_bytes!("../../resources/anarcii/tcr_4_1_128_512.f32"),
    parameters: 555_017,
};
const VNAR: Checkpoint = Checkpoint {
    manifest: include_bytes!("../../resources/anarcii/shark_4_2_128_512.json"),
    data: include_bytes!("../../resources/anarcii/shark_4_2_128_512.f32"),
    parameters: 1_017_608,
};

impl ModelKind {
    /// The checkpoint this kind loads.
    fn checkpoint(self) -> &'static Checkpoint {
        match self {
            Self::AntibodyAccuracy => &ANTIBODY_ACCURACY,
            Self::AntibodySpeed => &ANTIBODY_SPEED,
            Self::TcrAccuracy => &TCR_ACCURACY,
            Self::TcrSpeed => &TCR_SPEED,
            Self::Vnar => &VNAR,
        }
    }
}

/// The device the model runs on: Burn's `flex` CPU backend.
pub(crate) fn device() -> Device {
    Device::flex()
}

/// Every tensor of the checkpoint by name, its values in PyTorch's layout.
pub(crate) struct Tensors {
    by_name: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl Tensors {
    /// Reads the manifest and slices the data blob in its order.
    pub(crate) fn read(manifest: &[u8], data: &[u8], parameter_count: usize) -> Self {
        let manifest: serde_json::Value =
            serde_json::from_slice(manifest).expect("the weight manifest is not JSON");
        let entries = manifest["tensors"]
            .as_array()
            .expect("the manifest has no `tensors` list");

        assert_eq!(
            data.len() % 4,
            0,
            "the weight blob holds {} bytes, not a multiple of 4",
            data.len()
        );
        let floats: Vec<f32> = data
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("a 4-byte chunk")))
            .collect();

        let mut by_name = HashMap::new();
        let mut read = 0;
        for entry in entries {
            let name = entry["name"].as_str().expect("every tensor has a name");
            let shape: Vec<usize> = entry["shape"]
                .as_array()
                .expect("every tensor has a shape")
                .iter()
                .map(|dim| dim.as_u64().expect("a dimension") as usize)
                .collect();
            let numel: usize = shape.iter().product();
            let values = floats
                .get(read..read + numel)
                .unwrap_or_else(|| {
                    panic!(
                        "the weight blob ended at {read} floats before {} wanted {numel}",
                        name
                    )
                })
                .to_vec();
            read += numel;
            if by_name.insert(name.to_string(), (values, shape)).is_some() {
                panic!("the weight manifest lists {name} twice");
            }
        }
        assert_eq!(
            read,
            floats.len(),
            "the weight blob holds {} floats, the manifest accounts for {read}",
            floats.len()
        );
        assert_eq!(
            read, parameter_count,
            "the weights hold {read} parameters, expected {parameter_count}"
        );

        Self { by_name }
    }

    /// The values of one tensor, checked against the expected shape.
    pub(crate) fn values(&self, name: &str, expected: &[usize]) -> Vec<f32> {
        let (values, shape) = self
            .by_name
            .get(name)
            .unwrap_or_else(|| panic!("the weights have no tensor {name}"));
        assert_eq!(
            shape, expected,
            "the weights' tensor {name} has shape {shape:?}, expected {expected:?}"
        );
        values.clone()
    }

    /// A 2-D weight in Burn's `[in, out]` layout, transposed from the checkpoint's
    /// `[out, in]`: Burn's `[i, j]` is the checkpoint's `[j, i]`.
    pub(crate) fn weight(
        &self,
        name: &str,
        expected: [usize; 2],
        device: &Device,
    ) -> Param<Tensor<2>> {
        let [in_, out] = expected;
        let values = self.values(name, &[out, in_]);
        let values: &[f32] = &values;
        let transposed: Vec<f32> = (0..in_)
            .flat_map(|in_index| (0..out).map(move |out_index| values[out_index * in_ + in_index]))
            .collect();
        Param::from_data(TensorData::new(transposed, [in_, out]), device)
    }

    /// A 1-D bias, which needs no transposition.
    pub(crate) fn bias(&self, name: &str, expected: usize, device: &Device) -> Param<Tensor<1>> {
        let values = self.values(name, &[expected]);
        Param::from_data(TensorData::new(values, [expected]), device)
    }

    /// A linear layer: the weight transposed, the bias as it is. `expected` is Burn's
    /// `[in, out]`, which the checkpoint holds as `[out, in]`.
    pub(crate) fn linear(&self, prefix: &str, expected: [usize; 2], device: &Device) -> Linear {
        Linear {
            weight: self.weight(&format!("{prefix}.weight"), expected, device),
            bias: Some(self.bias(&format!("{prefix}.bias"), expected[1], device)),
        }
    }

    /// A layer norm, whose epsilon Burn holds privately: the norm is built from its config
    /// and only the gamma and beta are replaced.
    pub(crate) fn layer_norm(&self, prefix: &str, device: &Device) -> LayerNorm {
        let mut norm = LayerNormConfig::new(HIDDEN).init(device);
        norm.gamma = self.bias(&format!("{prefix}.weight"), HIDDEN, device);
        norm.beta = Some(self.bias(&format!("{prefix}.bias"), HIDDEN, device));
        norm
    }

    /// An embedding, whose weight needs no transposition.
    pub(crate) fn embedding(&self, name: &str, n_embedding: usize, device: &Device) -> Embedding {
        Embedding {
            weight: Param::from_data(
                TensorData::new(
                    self.values(name, &[n_embedding, HIDDEN]),
                    [n_embedding, HIDDEN],
                ),
                device,
            ),
        }
    }

    /// An attention block: the packed query, key and value projections split into three
    /// linears, then the output projection. `prefix` is the reference module's path, which
    /// holds the projections under `multihead_attn`.
    pub(crate) fn attention(&self, prefix: &str, device: &Device) -> MultiheadAttention {
        let packed = self.values(
            &format!("{prefix}.multihead_attn.in_proj_weight"),
            &[3 * HIDDEN, HIDDEN],
        );
        let packed_bias = self.values(
            &format!("{prefix}.multihead_attn.in_proj_bias"),
            &[3 * HIDDEN],
        );
        let projection = |index: usize| {
            // The projection's rows are one block of HIDDEN rows of the packed weight.
            let rows = &packed[index * HIDDEN * HIDDEN..(index + 1) * HIDDEN * HIDDEN];
            let weight: Vec<f32> = (0..HIDDEN)
                .flat_map(|column| (0..HIDDEN).map(move |row| rows[row * HIDDEN + column]))
                .collect();
            let bias = packed_bias[index * HIDDEN..(index + 1) * HIDDEN].to_vec();
            Linear {
                weight: Param::from_data(TensorData::new(weight, [HIDDEN, HIDDEN]), device),
                bias: Some(Param::from_data(TensorData::new(bias, [HIDDEN]), device)),
            }
        };
        MultiheadAttention {
            qkv: AttentionProjections {
                query: projection(0),
                key: projection(1),
                value: projection(2),
            },
            out_proj: self.linear(
                &format!("{prefix}.multihead_attn.out_proj"),
                [HIDDEN, HIDDEN],
                device,
            ),
        }
    }

    /// The two feed-forward linears.
    pub(crate) fn feedforward(&self, prefix: &str, device: &Device) -> PositionwiseFeedforward {
        PositionwiseFeedforward {
            fc_1: self.linear(&format!("{prefix}.fc_1"), [HIDDEN, FF], device),
            fc_2: self.linear(&format!("{prefix}.fc_2"), [FF, HIDDEN], device),
        }
    }

    /// One encoder layer.
    pub(crate) fn encoder_layer(&self, index: usize, device: &Device) -> EncoderLayer {
        let prefix = format!("encoder.layers.{index}");
        EncoderLayer {
            self_attention: self.attention(&format!("{prefix}.self_attention"), device),
            self_attn_layer_norm: self
                .layer_norm(&format!("{prefix}.self_attn_layer_norm"), device),
            ff_layer_norm: self.layer_norm(&format!("{prefix}.ff_layer_norm"), device),
            positionwise_feedforward: self
                .feedforward(&format!("{prefix}.positionwise_feedforward"), device),
        }
    }

    /// One decoder layer.
    fn decoder_layer(&self, index: usize, device: &Device) -> DecoderLayer {
        let prefix = format!("decoder.layers.{index}");
        DecoderLayer {
            self_attention: self.attention(&format!("{prefix}.self_attention"), device),
            encoder_attention: self.attention(&format!("{prefix}.encoder_attention"), device),
            self_attn_layer_norm: self
                .layer_norm(&format!("{prefix}.self_attn_layer_norm"), device),
            enc_attn_layer_norm: self.layer_norm(&format!("{prefix}.enc_attn_layer_norm"), device),
            ff_layer_norm: self.layer_norm(&format!("{prefix}.ff_layer_norm"), device),
            positionwise_feedforward: self
                .feedforward(&format!("{prefix}.positionwise_feedforward"), device),
        }
    }
}

/// The model, filled from the embedded weights.
pub(crate) fn load(kind: ModelKind, device: &Device) -> Model {
    let checkpoint = kind.checkpoint();
    let tensors = Tensors::read(checkpoint.manifest, checkpoint.data, checkpoint.parameters);
    let layers = kind.layers();
    let output_vocab_size = kind.output_vocab_size();
    Model {
        encoder: Encoder {
            tok_embedding: tensors.embedding(
                "encoder.tok_embedding.weight",
                INPUT_VOCAB_SIZE,
                device,
            ),
            pos_embedding: tensors.embedding("encoder.pos_embedding.weight", MAX_LENGTH, device),
            layers: (0..layers)
                .map(|index| tensors.encoder_layer(index, device))
                .collect(),
        },
        decoder: Decoder {
            tok_embedding: tensors.embedding(
                "decoder.tok_embedding.weight",
                output_vocab_size,
                device,
            ),
            pos_embedding: tensors.embedding("decoder.pos_embedding.weight", MAX_LENGTH, device),
            layers: (0..layers)
                .map(|index| tensors.decoder_layer(index, device))
                .collect(),
            fc_out: tensors.linear("decoder.fc_out", [HIDDEN, output_vocab_size], device),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names and shapes of a manifest's tensors.
    fn manifest(checkpoint: &Checkpoint) -> Vec<(String, Vec<usize>)> {
        let value: serde_json::Value =
            serde_json::from_slice(checkpoint.manifest).expect("the manifest");
        value["tensors"]
            .as_array()
            .expect("the manifest has a `tensors` list")
            .iter()
            .map(|entry| {
                (
                    entry["name"].as_str().expect("a name").to_string(),
                    entry["shape"]
                        .as_array()
                        .expect("a shape")
                        .iter()
                        .map(|dim| dim.as_u64().expect("a dimension") as usize)
                        .collect(),
                )
            })
            .collect()
    }

    /// The raw floats of one named tensor of the antibody accuracy checkpoint, as it holds them.
    fn raw(name: &str) -> Vec<f32> {
        let checkpoint = &ANTIBODY_ACCURACY;
        Tensors::read(checkpoint.manifest, checkpoint.data, checkpoint.parameters)
            .by_name
            .get(name)
            .unwrap_or_else(|| panic!("the manifest has no {name}"))
            .0
            .clone()
    }

    /// The values of a parameter, as a flat vector.
    fn floats(param: &Param<Tensor<1>>) -> Vec<f32> {
        param.val().to_data().try_to_vec().expect("float32 values")
    }

    /// The values of a 2-D weight, as a flat vector.
    fn matrix(param: &Param<Tensor<2>>) -> Vec<f32> {
        param.val().to_data().try_to_vec().expect("float32 values")
    }

    #[test]
    fn every_parameter_count_is_its_manifests() {
        for kind in [
            ModelKind::AntibodyAccuracy,
            ModelKind::AntibodySpeed,
            ModelKind::TcrAccuracy,
            ModelKind::TcrSpeed,
            ModelKind::Vnar,
        ] {
            let checkpoint = kind.checkpoint();
            let total: usize = manifest(checkpoint)
                .iter()
                .map(|(_, shape)| shape.iter().product::<usize>())
                .sum();
            assert_eq!(
                total, checkpoint.parameters,
                "{kind:?}: the manifest's tensors hold {total} values"
            );
            assert_eq!(
                checkpoint.data.len(),
                total * 4,
                "{kind:?}: the blob holds {total} values"
            );
        }
    }

    #[test]
    fn every_checkpoint_loads_with_its_shape() {
        let device = device();
        for kind in [
            ModelKind::AntibodyAccuracy,
            ModelKind::AntibodySpeed,
            ModelKind::TcrAccuracy,
            ModelKind::TcrSpeed,
            ModelKind::Vnar,
        ] {
            let model = load(kind, &device);
            assert_eq!(model.encoder.layers.len(), kind.layers(), "{kind:?}");
            assert_eq!(model.decoder.layers.len(), kind.layers(), "{kind:?}");
            assert_eq!(
                model.decoder.fc_out.weight.dims(),
                [HIDDEN, kind.output_vocab_size()],
                "{kind:?}"
            );
        }
    }

    #[test]
    fn the_first_embedding_value_is_the_first_float_of_the_file() {
        let device = device();
        let model = load(ModelKind::AntibodyAccuracy, &device);
        let first = matrix(&model.encoder.tok_embedding.weight);
        assert_eq!(first[0], raw("encoder.tok_embedding.weight")[0]);
        assert_eq!(
            first[0],
            f32::from_le_bytes(ANTIBODY_ACCURACY.data[0..4].try_into().expect("four bytes"))
        );
    }

    #[test]
    fn an_output_bias_value_matches_the_checkpoint() {
        let device = device();
        let model = load(ModelKind::AntibodyAccuracy, &device);
        let bias = floats(
            model
                .decoder
                .fc_out
                .bias
                .as_ref()
                .expect("the output projection has a bias"),
        );
        let expected = raw("decoder.fc_out.bias");
        assert_eq!(bias.len(), ModelKind::AntibodyAccuracy.output_vocab_size());
        assert_eq!(bias[42], expected[42], "one value of the output bias");
    }

    #[test]
    fn a_weight_is_transposed_from_the_checkpoint() {
        let device = device();
        let model = load(ModelKind::AntibodyAccuracy, &device);
        // decoder.fc_out.weight: the checkpoint holds [out, in] = [136, 128], Burn's Linear
        // wants [in, out] = [128, 136], so Burn's [i, j] is the checkpoint's [j, i].
        let burn = matrix(&model.decoder.fc_out.weight);
        let (out, in_) = (ModelKind::AntibodyAccuracy.output_vocab_size(), HIDDEN);
        assert_eq!(burn.len(), in_ * out);
        let expected = raw("decoder.fc_out.weight");
        assert_eq!(expected.len(), out * in_);
        for (i, j) in [(0, 0), (5, 7), (127, 135), (64, 68)] {
            assert_eq!(burn[i * out + j], expected[j * in_ + i], "at [{i}, {j}]");
        }
    }

    #[test]
    fn a_packed_projection_splits_into_three() {
        let device = device();
        let model = load(ModelKind::AntibodyAccuracy, &device);
        // The checkpoint's in_proj_weight packs the query, key and value projections as
        // rows of [3 * HIDDEN, HIDDEN]; Burn's three linears are each [HIDDEN, HIDDEN].
        let packed = raw("decoder.layers.0.self_attention.multihead_attn.in_proj_weight");
        let packed_bias = raw("decoder.layers.0.self_attention.multihead_attn.in_proj_bias");
        assert_eq!(packed.len(), 3 * HIDDEN * HIDDEN);
        assert_eq!(packed_bias.len(), 3 * HIDDEN);

        let attention = &model.decoder.layers[0].self_attention;
        for (index, name) in [(0usize, "query"), (1, "key"), (2, "value")] {
            let linear = match name {
                "query" => &attention.qkv.query,
                "key" => &attention.qkv.key,
                _ => &attention.qkv.value,
            };
            let weight = matrix(&linear.weight);
            let bias = floats(linear.bias.as_ref().expect("every projection has a bias"));
            // Burn's [i, j] is the checkpoint's row `index * HIDDEN + j` at column `i`.
            for (i, j) in [(0, 0), (5, 7), (127, 127)] {
                assert_eq!(
                    weight[i * HIDDEN + j],
                    packed[(index * HIDDEN + j) * HIDDEN + i],
                    "{name} at [{i}, {j}]"
                );
            }
            assert_eq!(bias[0], packed_bias[index * HIDDEN]);
            assert_eq!(bias[1], packed_bias[index * HIDDEN + 1]);
        }
    }
}
