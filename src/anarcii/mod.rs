//! The ANARCII numbering backend: sequence-to-sequence transformers that read a sequence and
//! write IMGT positions (`anarcii` feature).
//!
//! The models are ports of ANARCII's checkpoints (Oxford Protein Informatics Group,
//! BSD-3-Clause): the antibody accuracy and speed models, the TCR accuracy and speed models, and
//! the VNAR ("shark") model. Their weights are embedded from `resources/anarcii/`; see the notice
//! there.
//!
//! - [`tokenizer`] maps residues and numbering tokens to model IDs and back.
//! - [`model`] is the transformer, [`weights`] fills it from the embedded weights, and [`decode`]
//!   runs it step by step.
//! - [`postprocess`] turns the predicted tokens into a numbering.
//!
//! Everything here stops at IMGT positions: the result is converted to the states the alignment
//! backend also produces, so the numbering schemes are applied by the same code for both backends.

mod decode;

// The single-pass backend (`nat`) reuses this module's encoder, its input tokenizer,
// its post-processing and its weight loading — their formats are the shared ground
// the two backends stand on — so those submodules are reachable from the whole crate.
pub(crate) mod model;
pub(crate) mod postprocess;
pub(crate) mod tokenizer;
pub(crate) mod weights;

use crate::alignment::AlignedPosition;
use crate::types::Chain;

/// The most residues a model reads; the reference numbers longer sequences through a window
/// search that isn't ported.
pub(crate) const MAX_SEQUENCE_LENGTH: usize = 200;

/// The model's score, divided by this, is a confidence in `0..=1`: the antibody cut-off score of
/// 15 is a confidence of 0.5, the default `min_confidence`.
pub(crate) const SCORE_SCALE: f32 = 30.0;

/// One of the five checkpoints ANARCII ships.
///
/// The two antibody models and the two TCR models differ in their layer count; the TCR models
/// also write a fourth chain letter and have one more output token. The VNAR model numbers heavy
/// chains and has the antibody architecture, but the reference gives it its own cut-off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelKind {
    /// `antibody_4_2_128_512`: two layers, the "accuracy" model.
    AntibodyAccuracy,
    /// `antibody_4_1_128_512`: one layer, the "speed" model.
    AntibodySpeed,
    /// `tcr_4_2_128_512`: two layers, the "accuracy" model.
    TcrAccuracy,
    /// `tcr_4_1_128_512`: one layer, the "speed" model.
    TcrSpeed,
    /// `shark_4_2_128_512`: two layers, the VNAR model.
    Vnar,
}

impl crate::types::Method {
    /// The checkpoint this method numbers with, `None` for alignment and for the
    /// single-pass model, which has its own checkpoint outside the ANARCII suite.
    pub(crate) fn model_kind(self) -> Option<ModelKind> {
        use crate::types::Method;
        Some(match self {
            Method::Alignment => return None,
            Method::Nat | Method::NatCpu | Method::NatGpu => return None,
            Method::AnarciiAntibody | Method::BurnAntibody => ModelKind::AntibodyAccuracy,
            Method::AnarciiAntibodySpeed | Method::BurnAntibodySpeed => ModelKind::AntibodySpeed,
            Method::AnarciiTcr | Method::BurnTcr => ModelKind::TcrAccuracy,
            Method::AnarciiTcrSpeed | Method::BurnTcrSpeed => ModelKind::TcrSpeed,
            Method::AnarciiVnar | Method::BurnVnar => ModelKind::Vnar,
        })
    }
}

impl ModelKind {
    /// The number of encoder layers, and of decoder layers.
    pub(crate) fn layers(self) -> usize {
        match self {
            Self::AntibodyAccuracy | Self::TcrAccuracy | Self::Vnar => 2,
            Self::AntibodySpeed | Self::TcrSpeed => 1,
        }
    }

    /// The number of tokens in the output vocabulary: the TCR models add a fourth chain letter.
    pub(crate) fn output_vocab_size(self) -> usize {
        match self {
            Self::TcrAccuracy | Self::TcrSpeed => 137,
            _ => 136,
        }
    }

    /// Whether this is one of the TCR models, whose vocabulary writes `A`, `B`, `G`, `D`.
    pub(crate) fn is_tcr(self) -> bool {
        matches!(self, Self::TcrAccuracy | Self::TcrSpeed)
    }

    /// The lowest score the reference accepts for this model.
    pub(crate) fn cutoff_score(self) -> f32 {
        match self {
            Self::AntibodyAccuracy | Self::AntibodySpeed => 15.0,
            Self::TcrAccuracy | Self::TcrSpeed => 25.0,
            Self::Vnar => 24.0,
        }
    }
}

/// The post-processing's account of a sequence the model couldn't number
pub(crate) use postprocess::Failure;

/// A sequence numbered by the model, before any numbering scheme is applied.
#[derive(Debug, PartialEq)]
pub(crate) struct ModelNumbering {
    /// The chain the model called: `H`, `K` or `L`
    pub chain: Chain,
    /// The reference's score: the mean top logit over the steps that count towards it
    pub score: f32,
    /// 0-based index of the first numbered residue in the sequence
    pub query_start: usize,
    /// 0-based index of the last numbered residue in the sequence
    pub query_end: usize,
    /// One state per residue in `query_start..=query_end`
    pub states: Vec<AlignedPosition>,
}

/// Number `sequence` with `kind` as the ANARCII package does.
///
/// An error when the model couldn't number it: its score is below the model's cut-off, or it
/// predicted something that isn't a numbering.
pub(crate) fn number(sequence: &str, kind: ModelKind) -> Result<ModelNumbering, Failure> {
    refuse_long(sequence)?;
    decode::run(sequence, kind)
}

/// Align `sequence` with `kind`, leaving its score to the annotator's minimum confidence.
///
/// An error when the model's output is no numbering.
pub(crate) fn align(sequence: &str, kind: ModelKind) -> Result<ModelNumbering, Failure> {
    refuse_long(sequence)?;
    decode::align(sequence, kind)
}

/// The model reads a bounded context, so a longer sequence is refused before it runs.
fn refuse_long(sequence: &str) -> Result<(), Failure> {
    if sequence.len() > MAX_SEQUENCE_LENGTH {
        return Err(Failure {
            score: 0.0,
            reason: format!("Sequence is longer than {MAX_SEQUENCE_LENGTH} residues."),
        });
    }
    Ok(())
}
