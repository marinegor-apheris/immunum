//! The single-pass network: the ANARCII encoder with a linear head.
//!
//! The encoder is [`Encoder`](crate::anarcii::model::Encoder), the very module the
//! sequence-to-sequence port runs, so a NAT checkpoint and an ANARCII checkpoint share
//! everything but the head and the two extra slot rows of the embedding table. The decoder
//! of the original model is gone: where it wrote one token per step and so spent about a
//! hundred and thirty sequential small matmuls per sequence, the head scores every output
//! label at every position in one pass, and [`decode`](super::decode) reads the numbering
//! off the score table.
//!
//! The input carries two extra tokens after the sequence's `<EOS>`: the chain slot and the
//! species slot. The encoder is bidirectional, so each slot reads the whole sequence, and
//! the head row at a slot carries that slot's call the way a `<CLS>` token carries a
//! classification. The slots are learned embeddings with no information of their own; what
//! they call comes from the sequence, unless the caller restricts a slot through
//! [`NatOptions`](super::NatOptions), which masks the call down to what the caller already
//! knows.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::kind::Int;
use burn::tensor::{Device, Tensor, TensorData};

use crate::anarcii::model::{key_mask, Encoder};

/// The encoder and the head. There is no decoder.
#[derive(Module, Debug)]
pub struct NatModel {
    /// The encoder, as the sequence-to-sequence port runs it.
    pub(crate) encoder: Encoder,
    /// The output projection, from the hidden size to the unified label set.
    pub(crate) fc_out: Linear,
}

impl NatModel {
    /// The logits of every label at every input position, `[batch, length, OUTPUT_VOCAB]`.
    /// `src` holds whole sequences of one length, the input ids with their chain and
    /// species slots.
    pub(crate) fn forward(&self, src: Tensor<2, Int>) -> Tensor<3> {
        self.fc_out.forward(self.encoder.forward(src))
    }

    /// [`forward`](Self::forward) over a batch padded with `<PAD>` at the end of each row:
    /// `mask` (see [`key_mask`]) hides the padded keys from the encoder's self-attention.
    pub(crate) fn forward_masked(&self, src: Tensor<2, Int>, mask: &Tensor<4>) -> Tensor<3> {
        self.fc_out
            .forward(self.encoder.forward_masked(src, Some(mask)))
    }

    /// The logits of a batch of sequences as host values, `[rows * width * OUTPUT_VOCAB]`
    /// floats read back in one go: row `r`'s position `p` sits at
    /// `(r * width + p) * OUTPUT_VOCAB`.
    ///
    /// Row `r` is `inputs[r]` (one sequence's ids with its two slots, so the slots sit right
    /// after that row's own `<EOS>`) followed by `<PAD>` up to `width`. Each token keeps its own
    /// position index, as padding goes at the end, and the padded keys are masked, so the
    /// logits of the first `inputs[r].len()` positions are those the sequence gets alone. A
    /// batch with no padding builds no mask, and runs the very arithmetic of one sequence.
    /// `rows` may exceed `inputs.len()` (the spare rows repeat the first input) and `width` may
    /// exceed the longest input; both are for a GPU's benefit, to bound the shapes it sees.
    pub(crate) fn logits_batch(
        &self,
        inputs: &[Vec<u16>],
        rows: usize,
        width: usize,
        device: &Device,
    ) -> Vec<f32> {
        let source_of = |row: usize| if row < inputs.len() { row } else { 0 };
        let mut ids = vec![0i64; rows * width];
        let mut real = Vec::with_capacity(rows);
        for row in 0..rows {
            let input = &inputs[source_of(row)];
            for (slot, &id) in ids[row * width..].iter_mut().zip(input) {
                *slot = i64::from(id);
            }
            real.push(input.len());
        }
        let src = Tensor::<2, Int>::from_ints(TensorData::new(ids, [rows, width]), device);
        let logits = if real.iter().any(|&length| length < width) {
            self.forward_masked(src, &key_mask(&real, width, device))
        } else {
            self.forward(src)
        };
        logits
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("the logits are float32")
    }

    /// The logits of one sequence as host values, row-major over the input's positions:
    /// `[length * OUTPUT_VOCAB]` floats, the row of position `p` at `p * OUTPUT_VOCAB`.
    /// Everything downstream of this is plain Rust, so the Viterbi head stays free of any
    /// backend.
    ///
    /// `input` is the ids of one sequence with its slots: `[<SOS>, residues, <EOS>, chain
    /// slot, species slot]`, at most 204 of them, which is inside the positional table's
    /// 210 rows.
    pub(crate) fn logits(&self, input: &[u16], device: &Device) -> Vec<f32> {
        let ids: Vec<i64> = input.iter().map(|&id| i64::from(id)).collect();
        let src = Tensor::<2, Int>::from_ints(TensorData::new(ids, [1, input.len()]), device);
        let logits = self.forward(src);
        logits
            .to_data()
            .try_to_vec()
            .expect("the logits of the loaded weights are float32")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nat::weights::position_rows;
    use crate::nat::weights::{self, device};
    use crate::nat::{CHAIN_SLOT, EOS, INPUT_VOCAB, OUTPUT_VOCAB, SOS, SPECIES_SLOT};

    #[test]
    fn the_head_scores_every_label_at_every_position() {
        let device = device();
        let model = weights::load(&device);
        // Two residues and their bookends and slots.
        let input = [SOS, 4, 5, EOS, CHAIN_SLOT, SPECIES_SLOT];
        let logits = model.logits(&input, &device);

        assert_eq!(logits.len(), input.len() * OUTPUT_VOCAB);
        // The head of the random-init stub scores finite values everywhere.
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn a_sequence_fills_the_positional_table_but_never_passes_it() {
        // The most residues the checkpoint accepts, plus the bookends and slots, inside the
        // rows the positional embedding holds.
        let most = crate::nat::weights::max_residues();
        let input: Vec<u16> = [SOS]
            .into_iter()
            .chain(std::iter::repeat_n(4, most))
            .chain([EOS, CHAIN_SLOT, SPECIES_SLOT])
            .collect();
        assert_eq!(input.len(), most + 4);
        assert!(input.len() <= position_rows());

        let device = device();
        let model = weights::load(&device);
        let logits = model.logits(&input, &device);
        assert_eq!(logits.len(), input.len() * OUTPUT_VOCAB);
    }

    #[test]
    fn the_input_vocabulary_fits_the_checkpoint_embedding() {
        // The loader asserts the manifest against the module; this pins the row counts.
        assert_eq!(INPUT_VOCAB, 27);
        assert_eq!(OUTPUT_VOCAB, 148);
    }
}
