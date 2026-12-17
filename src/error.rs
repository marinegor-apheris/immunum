//! Error types for immunum
//!
//! immunum fails in two ways, and every interface reports them differently on purpose:
//!
//! - [`Error`]: immunum was set up or called wrongly, such as an unknown chain name. Nothing can be
//!   done until the caller fixes it, so every interface raises it: Python raises `immunum.Error`,
//!   JavaScript throws an `Error`, Polars fails when the expression is built and the CLI exits with
//!   status 1.
//! - [`SequenceError`]: one sequence couldn't be numbered. A batch shouldn't stop for it, so every
//!   interface returns it in that sequence's result, as `error` with its [`SequenceError::kind`] as
//!   `error_kind`.

use thiserror::Error;

use crate::types::{Chain, Method, Scheme};

/// Result of an immunum call: [`Error`] unless given, `Result<T, SequenceError>` for one sequence
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// immunum was set up or called wrongly. Every interface raises it.
#[derive(Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// An unknown chain name, or no chains at all
    #[error("{0}")]
    InvalidChain(String),

    /// An unknown scheme name
    #[error("{0}")]
    InvalidScheme(String),

    /// An unknown numbering method name
    #[error("{0}")]
    InvalidMethod(String),

    /// A scheme asked to number a chain it has no rules for
    #[error("{scheme} scheme only supported for antibody chains (IGH, IGK, IGL), not {chain:?}")]
    UnsupportedChain { scheme: Scheme, chain: Chain },

    /// A method asked for in a build that does not include it
    #[error(
        "{method} method is not available in this build: rebuild immunum with the `anarcii` feature"
    )]
    MethodUnavailable { method: Method },

    /// A device asked for explicitly that this machine or build cannot provide
    #[error("{method} method needs a GPU, but none can be used: {reason}")]
    DeviceUnavailable { method: Method, reason: String },

    /// `number_many` asked of a method that is not a GPU method
    #[error(
        "`number_many` is for the GPU methods ({gpu}), and {method} runs on the CPU: for one \
         sequence use `number()`, and for many sequences on the CPU use the Polars expression \
         (`immunum.polars.number`)",
        gpu = method.gpu_hint()
    )]
    NumberManyNeedsGpu { method: Method },

    /// A method that cannot number one of the configured chains
    #[error("{method} method only supported for {chains} chains, not {chain:?}", chains = method.chain_description())]
    UnsupportedMethodChain { method: Method, chain: Chain },

    /// A minimum confidence outside `[0, 1]`
    #[error("min_confidence must be in [0, 1], got {0}")]
    InvalidMinConfidence(f32),

    /// A position that doesn't read as a number with an optional insertion letter
    #[error("invalid position: {0}")]
    InvalidPosition(String),

    /// A numbering paired with a sequence other than the one it numbered
    #[error("numbered residues {start}..={end} lie outside a sequence of length {length}")]
    WrongSequence {
        start: usize,
        end: usize,
        length: usize,
    },
}

impl Error {
    /// What went wrong, as a stable code every interface reports alongside the message
    pub fn kind(&self) -> &'static str {
        match self {
            Error::InvalidChain(_) => "invalid_chain",
            Error::InvalidScheme(_) => "invalid_scheme",
            Error::InvalidMethod(_) => "invalid_method",
            Error::UnsupportedChain { .. } => "unsupported_chain",
            Error::MethodUnavailable { .. } => "method_unavailable",
            Error::UnsupportedMethodChain { .. } => "unsupported_method_chain",
            Error::DeviceUnavailable { .. } => "device_unavailable",
            Error::NumberManyNeedsGpu { .. } => "number_many_needs_gpu",
            Error::InvalidMinConfidence(_) => "invalid_min_confidence",
            Error::InvalidPosition(_) => "invalid_position",
            Error::WrongSequence { .. } => "wrong_sequence",
        }
    }
}

/// One sequence couldn't be numbered. Every interface returns it in that sequence's result.
#[derive(Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SequenceError {
    /// Too short, too long, or holding a character that isn't a letter
    #[error("{0}")]
    InvalidSequence(String),

    /// The best alignment's confidence is below the annotator's minimum
    #[error("alignment confidence {confidence:.4} is below min_confidence {threshold:.4}")]
    LowConfidence { confidence: f32, threshold: f32 },

    /// The ANARCII model didn't number the sequence. With `anarcii_legacy`, its score may be
    /// below the model's own cut-off; otherwise what it predicted is no numbering. `reason`
    /// says which, as the reference reports it.
    #[error("the anarcii model did not number the sequence: {reason} (score {score:.2})")]
    ModelDeclined { score: f32, reason: String },

    /// A search for every domain found none: the best alignment is confident but covers fewer
    /// residues than a domain must
    #[error("domain length {length} is below minimum {minimum}")]
    DomainTooShort { length: usize, minimum: usize },

    /// A part longer than the model reads
    #[error("sequence length {length} exceeds the maximum {maximum} the anarcii method numbers")]
    SequenceTooLong { length: usize, maximum: usize },

    /// The model called a chain the annotator wasn't asked to number
    #[error("numbered as chain {chain} but only {configured:?} are configured")]
    ChainMismatch {
        chain: Chain,
        configured: Vec<Chain>,
    },
}

impl SequenceError {
    /// What went wrong, as a stable code every interface reports as `error_kind`
    pub fn kind(&self) -> &'static str {
        match self {
            SequenceError::InvalidSequence(_) => "invalid_sequence",
            // The model refusing a sequence and a confidence below the minimum both leave the
            // sequence without a numbering, so they share a kind
            SequenceError::LowConfidence { .. } | SequenceError::ModelDeclined { .. } => {
                "low_confidence"
            }
            SequenceError::DomainTooShort { .. } => "domain_too_short",
            SequenceError::SequenceTooLong { .. } => "sequence_too_long",
            SequenceError::ChainMismatch { .. } => "chain_mismatch",
        }
    }
}
