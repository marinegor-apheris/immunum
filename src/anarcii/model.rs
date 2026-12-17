//! The transformer: a port of the reference `inference/model.py` to Burn.
//!
//! A post-norm sequence-to-sequence transformer with the checkpoints' shape: a hidden size of
//! [`HIDDEN`], [`HEADS`] attention heads, a feed-forward of [`FF`], learned positional
//! embeddings of [`MAX_LENGTH`] rows, 25 input tokens, and one or two encoder and decoder
//! layers. The output width and the number of layers come from the checkpoint.
//!
//! # Port
//!
//! - Embedding: `tok_embedding(ids) * sqrt(HIDDEN) + pos_embedding(position)`.
//! - Attention: `softmax(q kᵀ / sqrt(HEAD_DIM)) v` per head, then the output projection.
//! - Layer norm: PyTorch's, epsilon 1e-5, with weight and bias.
//! - Post-norm residuals: `x = norm(x + sublayer(x))`.
//! - Feed-forward: `fc_2(relu(fc_1(x)))`.
//! - The output projection `fc_out` runs once, after the last decoder layer.
//!
//! # Masks
//!
//! The reference masks padded positions and, for the decoder's self-attention, future
//! positions. A causal mask is never reachable here: every decoder call sees a single
//! query token, whose key-value cache already holds every previous key. A source mask is
//! reachable only when sequences of different lengths are decoded together as one padded
//! batch: then the keys of the padding must not take part in the encoder's self-attention
//! or in the decoder's cross-attention, and [`key_mask`] builds the additive mask for it.
//! One sequence on its own has no padding, so it gets no mask and runs exactly the
//! unmasked arithmetic. A batch's decoder self-attention needs no mask: every row feeds
//! one real or throw-away token per step, so every row's cache holds the same number of
//! keys, all its own. Rows never exchange anything, so a row past its own length only
//! computes tokens the caller discards.
//!
//! # Decoding
//!
//! The encoder runs once per sequence. The decoder then runs once per token it writes, and
//! keeps what the steps share in a [`DecoderState`]: the encoder's keys and values, which
//! every step's cross-attention reads, and each layer's self-attention cache, which grows by
//! one token per step so that each query sees every token written so far.

use burn::module::Module;
use burn::nn::{Embedding, LayerNorm, Linear};
use burn::tensor::kind::Int;
use burn::tensor::{activation, Tensor};

/// The reference's `seq_max_len`: the bookends plus
/// [`MAX_SEQUENCE_LENGTH`](crate::anarcii::MAX_SEQUENCE_LENGTH) residues.
pub(crate) const MAX_LENGTH: usize = 210;
/// The width of the model.
pub(crate) const HIDDEN: usize = 128;
/// The attention heads.
pub(crate) const HEADS: usize = 4;
/// The feed-forward width.
pub(crate) const FF: usize = 512;

/// The width of one attention head.
const HEAD_DIM: usize = HIDDEN / HEADS;

/// Puts a token sequence into per-head rows: `[batch, length, HIDDEN]` becomes
/// `[batch, HEADS, length, HEAD_DIM]`.
fn heads(x: Tensor<3>, batch: usize, length: usize) -> Tensor<4> {
    x.reshape([batch, length, HEADS, HEAD_DIM]).swap_dims(1, 2)
}

/// The additive attention mask that hides the padding of a batch from the keys: `0` for the
/// first `lengths[row]` keys of a row and a large negative number for the rest, shaped
/// `[batch, 1, 1, width]` to broadcast over the heads and the queries. The softmax gives a
/// hidden key exactly zero weight, so a padded row attends to what an unpadded one does.
pub(crate) fn key_mask(
    lengths: &[usize],
    width: usize,
    device: &burn::tensor::Device,
) -> Tensor<4> {
    let mut values = Vec::with_capacity(lengths.len() * width);
    for &length in lengths {
        values.extend((0..width).map(|key| if key < length { 0.0f32 } else { MASKED }));
    }
    Tensor::<4>::from_data(
        burn::tensor::TensorData::new(values, [lengths.len(), 1, 1, width]),
        device,
    )
}

/// What a hidden key's score becomes. Finite, so that a row of nothing but hidden keys
/// (never one that is read) can't make NaNs.
const MASKED: f32 = -1.0e9;

/// Keys and values after their projections, in per-head rows:
/// `[batch, HEADS, length, HEAD_DIM]`.
#[derive(Debug, Clone)]
pub struct KeysValues {
    /// The keys.
    key: Tensor<4>,
    /// The values.
    value: Tensor<4>,
}

/// The three projections of an attention block. The reference's `in_proj_weight` holds all
/// three stacked; Burn's `Linear` cannot express that, so they are separate.
#[derive(Module, Debug)]
pub struct AttentionProjections {
    /// The query projection.
    pub(crate) query: Linear,
    /// The key projection.
    pub(crate) key: Linear,
    /// The value projection.
    pub(crate) value: Linear,
}

/// One attention block: the query, key and value projections, the scaled dot product over
/// the heads, then the output projection.
#[derive(Module, Debug)]
pub struct MultiheadAttention {
    /// The query, key and value projections.
    pub(crate) qkv: AttentionProjections,
    /// The output projection.
    pub(crate) out_proj: Linear,
}

impl MultiheadAttention {
    /// The keys and values of `x` under this block's projections.
    fn project_keys_values(&self, x: &Tensor<3>) -> KeysValues {
        let [batch, length, _] = x.dims();
        KeysValues {
            key: heads(self.qkv.key.forward(x.clone()), batch, length),
            value: heads(self.qkv.value.forward(x.clone()), batch, length),
        }
    }

    /// The scaled dot product over projected heads, then the output projection:
    /// `out_proj(softmax(q kᵀ / sqrt(HEAD_DIM)) v)`, with the softmax over the keys.
    ///
    /// `mask`, if any, is added to the scores before the softmax; see [`key_mask`].
    fn attend(
        &self,
        query: Tensor<4>,
        keys_values: &KeysValues,
        mask: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let [batch, _, length, _] = query.dims();
        // Scores over the keys, per head: [batch, HEADS, length, key length]
        let mut scores = query
            .matmul(keys_values.key.clone().transpose())
            .div_scalar((HEAD_DIM as f32).sqrt());
        if let Some(mask) = mask {
            scores = scores + mask.clone();
        }
        let weights = activation::softmax(scores, 3);
        let attended = weights.matmul(keys_values.value.clone());
        // [batch, HEADS, length, HEAD_DIM] -> [batch, length, HEADS, HEAD_DIM] -> HIDDEN
        let attended = attended.swap_dims(1, 2).reshape([batch, length, HIDDEN]);
        self.out_proj.forward(attended)
    }

    /// Self-attention: `x` is the query, and its keys and values join those in `cache`,
    /// which comes back holding both. Without a cache, `x` attends to itself alone.
    ///
    /// `mask` hides keys of a padded batch from every query, as in [`attend`](Self::attend).
    fn forward_self(
        &self,
        x: Tensor<3>,
        cache: &mut Option<KeysValues>,
        mask: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let [batch, length, _] = x.dims();
        let mut keys_values = self.project_keys_values(&x);
        if let Some(previous) = cache.take() {
            keys_values.key = Tensor::cat(vec![previous.key, keys_values.key], 2);
            keys_values.value = Tensor::cat(vec![previous.value, keys_values.value], 2);
        }
        let query = heads(self.qkv.query.forward(x), batch, length);
        let output = self.attend(query, &keys_values, mask);
        *cache = Some(keys_values);
        output
    }
}

/// The two linear layers of the reference's `PositionwiseFeedforwardLayer`.
#[derive(Module, Debug)]
pub struct PositionwiseFeedforward {
    /// The first layer, from the hidden size to the feed-forward size.
    pub(crate) fc_1: Linear,
    /// The second layer, back to the hidden size.
    pub(crate) fc_2: Linear,
}

impl PositionwiseFeedforward {
    /// `fc_2(relu(fc_1(x)))`.
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.fc_2.forward(activation::relu(self.fc_1.forward(x)))
    }
}

/// One encoder layer: self-attention, then the feed-forward, each with its own norm.
#[derive(Module, Debug)]
pub struct EncoderLayer {
    /// The self-attention.
    pub(crate) self_attention: MultiheadAttention,
    /// The norm after the self-attention.
    pub(crate) self_attn_layer_norm: LayerNorm,
    /// The norm after the feed-forward.
    pub(crate) ff_layer_norm: LayerNorm,
    /// The feed-forward.
    pub(crate) positionwise_feedforward: PositionwiseFeedforward,
}

impl EncoderLayer {
    /// The reference's forward: `norm(x + self_attention(x))`, then
    /// `norm(x + feedforward(x))`.
    fn forward(&self, x: Tensor<3>, mask: Option<&Tensor<4>>) -> Tensor<3> {
        let attended = self.self_attention.forward_self(x.clone(), &mut None, mask);
        let x = self.self_attn_layer_norm.forward(x + attended);
        let fed = self.positionwise_feedforward.forward(x.clone());
        self.ff_layer_norm.forward(x + fed)
    }
}

/// One decoder layer: self-attention, cross-attention to the encoder, the feed-forward,
/// each with its own norm.
#[derive(Module, Debug)]
pub struct DecoderLayer {
    /// The self-attention.
    pub(crate) self_attention: MultiheadAttention,
    /// The cross-attention to the encoder's states.
    pub(crate) encoder_attention: MultiheadAttention,
    /// The norm after the self-attention.
    pub(crate) self_attn_layer_norm: LayerNorm,
    /// The norm after the cross-attention.
    pub(crate) enc_attn_layer_norm: LayerNorm,
    /// The norm after the feed-forward.
    pub(crate) ff_layer_norm: LayerNorm,
    /// The feed-forward.
    pub(crate) positionwise_feedforward: PositionwiseFeedforward,
}

impl DecoderLayer {
    /// The reference's forward for one token: the token attends to every token this layer's
    /// cache holds, then to the encoder's keys and values, then the feed-forward.
    fn forward(
        &self,
        x: Tensor<3>,
        enc_keys_values: &KeysValues,
        cache: &mut Option<KeysValues>,
        cross_mask: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let self_attn = self.self_attention.forward_self(x.clone(), cache, None);
        let x = self.self_attn_layer_norm.forward(x + self_attn);

        let [batch, length, _] = x.dims();
        let query = heads(
            self.encoder_attention.qkv.query.forward(x.clone()),
            batch,
            length,
        );
        let enc_attn = self
            .encoder_attention
            .attend(query, enc_keys_values, cross_mask);
        let x = self.enc_attn_layer_norm.forward(x + enc_attn);

        let fed = self.positionwise_feedforward.forward(x.clone());
        self.ff_layer_norm.forward(x + fed)
    }
}

/// The encoder: token and positional embeddings, then its layers.
#[derive(Module, Debug)]
pub struct Encoder {
    /// The token embedding, `[25, HIDDEN]`.
    pub(crate) tok_embedding: Embedding,
    /// The positional embedding, `[MAX_LENGTH, HIDDEN]`.
    pub(crate) pos_embedding: Embedding,
    /// The layers.
    pub(crate) layers: Vec<EncoderLayer>,
}

impl Encoder {
    /// The reference's forward: the token embedding scaled by `sqrt(HIDDEN)` plus the
    /// positional embedding, then every layer.
    pub(crate) fn forward(&self, src: Tensor<2, Int>) -> Tensor<3> {
        self.forward_masked(src, None)
    }

    /// [`forward`](Self::forward) over a padded batch: `mask` hides the padding's keys.
    pub(crate) fn forward_masked(
        &self,
        src: Tensor<2, Int>,
        mask: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let [_, length] = src.dims();
        let positions =
            Tensor::<1, Int>::arange(0..length as i64, &src.device()).reshape([1, length]);
        let scale = (HIDDEN as f32).sqrt();
        let mut x = self.tok_embedding.forward(src).mul_scalar(scale)
            + self.pos_embedding.forward(positions);
        for layer in &self.layers {
            x = layer.forward(x, mask);
        }
        x
    }
}

/// The decoder: embeddings, its layers, then the output projection.
#[derive(Module, Debug)]
pub struct Decoder {
    /// The token embedding, `[136, HIDDEN]`.
    pub(crate) tok_embedding: Embedding,
    /// The positional embedding, `[MAX_LENGTH, HIDDEN]`.
    pub(crate) pos_embedding: Embedding,
    /// The layers.
    pub(crate) layers: Vec<DecoderLayer>,
    /// The output projection, from the hidden size to the 136 output tokens.
    pub(crate) fc_out: Linear,
}

/// What a decoding run keeps between its steps.
pub struct DecoderState {
    /// The encoder's keys and values for each layer's cross-attention.
    cross: Vec<KeysValues>,
    /// What each layer's self-attention has seen so far.
    caches: Vec<Option<KeysValues>>,
    /// Hides the padding of the encoder's output from the cross-attention, when the run
    /// decodes a padded batch.
    cross_mask: Option<Tensor<4>>,
}

impl Decoder {
    /// The state a decoding run starts from, given the encoder's output and the mask over its
    /// padding, if it has any. The encoder's keys
    /// and values are projected here, once for the whole run: every step reads the same.
    fn start(&self, enc_src: &Tensor<3>, cross_mask: Option<Tensor<4>>) -> DecoderState {
        DecoderState {
            cross: self
                .layers
                .iter()
                .map(|layer| layer.encoder_attention.project_keys_values(enc_src))
                .collect(),
            caches: vec![None; self.layers.len()],
            cross_mask,
        }
    }

    /// One decoding step for the single token in `input`, which sits at the position equal
    /// to the number of tokens each cache already holds. The output projection runs once,
    /// after the last layer.
    fn step(&self, input: Tensor<2, Int>, state: &mut DecoderState) -> Tensor<3> {
        let cached = state
            .caches
            .first()
            .and_then(Option::as_ref)
            .map_or(0, |cache| cache.key.dims()[2]);
        let positions = Tensor::<2, Int>::from_ints([[cached as i64]], &input.device());
        let scale = (HIDDEN as f32).sqrt();
        let mut x = self.tok_embedding.forward(input).mul_scalar(scale)
            + self.pos_embedding.forward(positions);
        for ((layer, enc_keys_values), cache) in
            self.layers.iter().zip(&state.cross).zip(&mut state.caches)
        {
            x = layer.forward(x, enc_keys_values, cache, state.cross_mask.as_ref());
        }
        self.fc_out.forward(x)
    }
}

/// The whole model.
#[derive(Module, Debug)]
pub struct Model {
    /// The encoder.
    pub(crate) encoder: Encoder,
    /// The decoder.
    pub(crate) decoder: Decoder,
}

impl Model {
    /// The encoder's hidden state of every token, `[batch, length, HIDDEN]`.
    pub(crate) fn encode(&self, src: Tensor<2, Int>) -> Tensor<3> {
        self.encoder.forward(src)
    }

    /// What a decoding run over a sequence keeps between its steps. `enc_src` is that
    /// sequence's output of [`encode`](Self::encode).
    pub(crate) fn decoder_state(&self, enc_src: &Tensor<3>) -> DecoderState {
        self.decoder.start(enc_src, None)
    }

    /// [`encode`](Self::encode) for a batch padded to one length: `mask` is the
    /// [`key_mask`] of the rows' real lengths.
    pub(crate) fn encode_masked(&self, src: Tensor<2, Int>, mask: &Tensor<4>) -> Tensor<3> {
        self.encoder.forward_masked(src, Some(mask))
    }

    /// [`decoder_state`](Self::decoder_state) for a padded batch: the cross-attention of
    /// every step hides the padding `mask` marks.
    pub(crate) fn decoder_state_masked(
        &self,
        enc_src: &Tensor<3>,
        mask: Tensor<4>,
    ) -> DecoderState {
        self.decoder.start(enc_src, Some(mask))
    }

    /// One decoding step: the logits of every output token, for the token in `input`.
    pub(crate) fn decode_step(&self, input: Tensor<2, Int>, state: &mut DecoderState) -> Tensor<3> {
        self.decoder.step(input, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anarcii::tokenizer;
    use crate::anarcii::ModelKind;
    use burn::tensor::TensorData;

    #[test]
    fn the_encoder_returns_finite_states_of_the_expected_shape() {
        let device = crate::anarcii::weights::device();
        let model = crate::anarcii::weights::load(ModelKind::AntibodyAccuracy, &device);
        // A short sequence with its bookends: [<SOS>, A, C, D, <EOS>]
        let src = tokenizer::encode("ACD");
        let ids: Vec<i64> = src.iter().map(|&id| i64::from(id)).collect();
        let tensor = Tensor::<2, Int>::from_ints(TensorData::new(ids, [1, src.len()]), &device);

        let states = model.encode(tensor);

        assert_eq!(states.dims(), [1, src.len(), HIDDEN]);
        let values = states.to_data().try_to_vec::<f32>().expect("float values");
        assert!(values.iter().all(|value| value.is_finite()));
    }
}
