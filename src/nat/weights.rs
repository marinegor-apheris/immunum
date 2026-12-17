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

use crate::anarcii::model::{Encoder, HIDDEN};
use crate::anarcii::weights::Tensors;
use crate::nat::model::NatModel;
use crate::nat::{INPUT_VOCAB, OUTPUT_VOCAB};

/// The manifest and data of the checkpoint, and the parameter count the training
/// script checked when it wrote it.
struct Checkpoint {
    manifest: &'static [u8],
    data: &'static [u8],
    layers: usize,
}

const NAT: Checkpoint = Checkpoint {
    manifest: include_bytes!("../../resources/nat/nat_4_4_128_512.json"),
    data: include_bytes!("../../resources/nat/nat_4_4_128_512.f32"),
    layers: 4,
};

/// Where the model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum NatDevice {
    /// Burn's `flex` CPU backend with its SIMD kernels, the device the ANARCII backend runs on.
    #[default]
    Cpu,
    /// The first GPU backend this build has, in Burn's own order: CUDA, Metal, ROCm, Vulkan.
    Gpu,
}

/// Whether this build has any GPU backend at all.
pub(crate) const GPU_COMPILED: bool = cfg!(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
));

/// The CPU device.
pub(crate) fn device() -> Device {
    crate::anarcii::weights::device()
}

/// The GPU device: CUDA when the build has it, otherwise whichever of Metal, ROCm and Vulkan
/// Burn's default picks among the compiled ones. Only call this after [`gpu_status`] said yes.
#[cfg(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub(crate) fn gpu_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        Device::cuda(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Device::default()
    }
}

#[cfg(not(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
)))]
pub(crate) fn gpu_device() -> Device {
    unreachable!("a build without a GPU backend never asks for the GPU device")
}

/// The device a [`NatDevice`] names.
pub(crate) fn device_of(which: NatDevice) -> Device {
    match which {
        NatDevice::Cpu => device(),
        NatDevice::Gpu => gpu_device(),
    }
}

/// Whether a GPU can run the model here: `Ok` when the build has a GPU backend and a one-line
/// computation on it works, otherwise the reason it can't. The answer is computed once.
pub(crate) fn gpu_status() -> &'static Result<(), String> {
    static STATUS: OnceLock<Result<(), String>> = OnceLock::new();
    STATUS.get_or_init(probe_gpu)
}

fn probe_gpu() -> Result<(), String> {
    use burn::tensor::{Tensor, TensorData};

    if !GPU_COMPILED {
        return Err(
            "this build has no GPU backend: rebuild immunum with the `cuda`, `metal`, \
                    `rocm` or `vulkan` feature"
                .to_string(),
        );
    }
    // A machine without a usable GPU makes the backend panic while it looks for one: catch
    // that, and keep its message off stderr, as it is reported as the error instead.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = std::panic::catch_unwind(|| {
        let device = gpu_device();
        let ones = Tensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0], [2]), &device);
        let doubled: Vec<f32> = ones
            .mul_scalar(2.0)
            .to_data()
            .try_to_vec()
            .expect("float32 values");
        doubled == [2.0, 4.0]
    });
    std::panic::set_hook(hook);
    match outcome {
        Ok(true) => Ok(()),
        Ok(false) => Err("the GPU returned a wrong answer to a one-line check".to_string()),
        Err(panic) => {
            let message = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_string()))
                .unwrap_or_else(|| "the backend failed to start".to_string());
            Err(format!("no usable GPU was found ({message})"))
        }
    }
}

/// The transition table embedded in the binary (`scripts/export_transition_table.py`
/// converts a table into it): the only table, for the decoder and for training.
pub(crate) fn embedded_transitions() -> &'static [u8] {
    include_bytes!("../../resources/nat/transitions.json")
}

/// The rows of the learned position table, read from the manifest's tensor list: the
/// checkpoint decides how long a sequence the model can read, not a constant.
pub(crate) fn position_rows() -> usize {
    let manifest: serde_json::Value =
        serde_json::from_slice(NAT.manifest).expect("the weight manifest is not JSON");
    manifest["tensors"]
        .as_array()
        .expect("the manifest has no `tensors` list")
        .iter()
        .find(|entry| entry["name"].as_str() == Some("encoder.pos_embedding.weight"))
        .and_then(|entry| entry["shape"][0].as_u64())
        .expect("the manifest has no position table") as usize
}

/// The parameters the manifest declares: the sum of its tensors' shapes.
fn declared_parameters() -> usize {
    let manifest: serde_json::Value =
        serde_json::from_slice(NAT.manifest).expect("the weight manifest is not JSON");
    manifest["tensors"]
        .as_array()
        .expect("the manifest has no `tensors` list")
        .iter()
        .map(|entry| {
            entry["shape"]
                .as_array()
                .expect("every tensor has a shape")
                .iter()
                .map(|dim| dim.as_u64().expect("a dimension") as usize)
                .product::<usize>()
        })
        .sum()
}

/// The longest sequence the model reads in one pass: the position table holds the residues
/// plus `<SOS>`, `<EOS>` and the two slots, with six rows to spare.
pub(crate) fn max_residues() -> usize {
    position_rows() - 10
}

/// The model, filled from the embedded weights.
pub(crate) fn load(device: &Device) -> NatModel {
    let tensors = Tensors::read(NAT.manifest, NAT.data, declared_parameters());
    let layers =
        usize::try_from(manifest_layers(NAT.manifest)).expect("the layer count is positive");
    assert_eq!(
        layers, NAT.layers,
        "the manifest says {layers} layers, the checkpoint constant says {}",
        NAT.layers
    );
    NatModel {
        encoder: Encoder {
            tok_embedding: tensors.embedding("encoder.tok_embedding.weight", INPUT_VOCAB, device),
            pos_embedding: tensors.embedding(
                "encoder.pos_embedding.weight",
                position_rows(),
                device,
            ),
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
    manifest["layers"]
        .as_i64()
        .expect("the manifest has no `layers`")
}

/// The model of the checkpoint on `which`, loaded once per process and device and reused for
/// every sequence.
pub(crate) fn model(which: NatDevice) -> &'static NatModel {
    static CPU: OnceLock<NatModel> = OnceLock::new();
    static GPU: OnceLock<NatModel> = OnceLock::new();
    match which {
        NatDevice::Cpu => CPU.get_or_init(|| load(&device())),
        NatDevice::Gpu => GPU.get_or_init(|| load(&gpu_device())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checkpoint_manifest_agrees_with_the_module() {
        let value: serde_json::Value = serde_json::from_slice(NAT.manifest).expect("the manifest");
        assert_eq!(value["kind"].as_str(), Some("nat"));
        assert_eq!(value["layers"].as_i64(), Some(NAT.layers as i64));

        assert_eq!(NAT.data.len(), declared_parameters() * 4);
    }

    #[test]
    fn the_checkpoint_loads_with_its_shape() {
        let device = device();
        let model = load(&device);
        assert_eq!(model.encoder.layers.len(), NAT.layers);
        assert_eq!(
            model.encoder.tok_embedding.weight.dims(),
            [INPUT_VOCAB, HIDDEN]
        );
        assert_eq!(
            model.encoder.pos_embedding.weight.dims(),
            [position_rows(), HIDDEN]
        );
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
        let first = model(NatDevice::Cpu) as *const NatModel;
        let second = model(NatDevice::Cpu) as *const NatModel;
        assert_eq!(first, second);
    }
}
