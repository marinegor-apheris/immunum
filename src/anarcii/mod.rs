//! The ANARCII numbering backend: a sequence-to-sequence transformer that reads a sequence and
//! writes IMGT positions (`anarcii` feature).
//!
//! The model is a port of the antibody "accuracy" model of ANARCII (Oxford Protein Informatics
//! Group, BSD-3-Clause). Its weights are embedded from `resources/anarcii/`; see the notice there.
//!
//! - [`tokenizer`] maps residues and numbering tokens to model IDs and back.
//! - [`model`] is the transformer, [`weights`] fills it from the embedded weights, and [`decode`]
//!   runs it step by step.
//! - [`postprocess`] turns the predicted tokens into a numbering.
//!
//! Everything here stops at IMGT positions: the result is converted to the states the alignment
//! backend also produces, so the numbering schemes are applied by the same code for both backends.

mod decode;
mod model;
mod postprocess;
mod tokenizer;
mod weights;

use crate::alignment::AlignedPosition;
use crate::types::Chain;

/// The most residues the model reads; the reference numbers longer sequences through a window
/// search that isn't ported.
pub(crate) const MAX_SEQUENCE_LENGTH: usize = 200;

/// The model's score, divided by this, is a confidence in `0..=1`: the reference's own cut-off
/// score of 15 is a confidence of 0.5, the default `min_confidence`.
pub(crate) const SCORE_SCALE: f32 = 30.0;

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

/// Number `sequence` with the model as the ANARCII package does.
///
/// An error when the model couldn't number it: its score is below the cut-off, or it predicted
/// something that isn't a numbering.
pub(crate) fn number(sequence: &str) -> Result<ModelNumbering, Failure> {
    refuse_long(sequence)?;
    decode::run(sequence)
}

/// Align `sequence` with the model, leaving its score to the annotator's minimum confidence.
///
/// An error when the model's output is no numbering.
pub(crate) fn align(sequence: &str) -> Result<ModelNumbering, Failure> {
    refuse_long(sequence)?;
    decode::align(sequence)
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
