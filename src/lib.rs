//! High-performance antibody and TCR sequence numbering.
//!
//! `immunum` numbers antibody and T-cell receptor (TCR) variable domain sequences
//! using Needleman-Wunsch semi-global alignment against position-specific scoring
//! matrices (PSSM) built from consensus sequences with BLOSUM62 substitution scores.
//! Chain type is detected automatically by aligning against all requested chains and
//! selecting the best match.
//!
//! With the `anarcii` feature, an annotator can also number sequences with ports of ANARCII's
//! sequence-to-sequence models — antibody, TCR and VNAR, in accuracy and speed variants where
//! ANARCII ships one — either with ANARCII's own rules after the model or as a plain aligner:
//! see [`Method`] and [`Annotator::with_method`]. The model methods produce IMGT positions,
//! which every numbering scheme is then derived from.
//!
//! # Supported chains and schemes
//!
//! | Chain | Type | Schemes |
//! |-------|------|---------|
//! | IGH | Antibody heavy | IMGT, Kabat, Chothia, Martin, AHo |
//! | IGK | Antibody kappa | IMGT, Kabat, Chothia, Martin, AHo |
//! | IGL | Antibody lambda | IMGT, Kabat, Chothia, Martin, AHo |
//! | TRA | TCR alpha | IMGT |
//! | TRB | TCR beta | IMGT |
//! | TRG | TCR gamma | IMGT |
//! | TRD | TCR delta | IMGT |
//!
//! # Quick start
//!
//! ```rust
//! use immunum::{Annotator, Chain, Scheme};
//!
//! // Create an annotator for all antibody chains with IMGT numbering
//! let annotator = Annotator::new(&[Chain::IGH, Chain::IGK, Chain::IGL], Scheme::IMGT, None).unwrap();
//!
//! let sequence = "QVQLVQSGAEVKRPGSSVTVSCKASGGSFSTYALSWVRQAPGRGLEWMGGVIPLLTITNYAPRFQGRITITADRSTSTAYLELNSLRPEDTAVYYCAREGTTGKPIGAFAHWGQGTLVTVSS";
//! let result = annotator.number(sequence).unwrap();
//!
//! println!("Chain:      {}", result.chain);       // H
//! println!("Confidence: {:.2}", result.confidence);
//!
//! // Iterate over (IMGT position, amino acid) pairs
//! for (pos, aa) in result.residues(sequence).unwrap() {
//!     println!("{pos} -> {aa}");
//! }
//! ```
//!
//! # Key types
//!
//! - [`Annotator`] — main entry point; holds loaded scoring matrices and numbers sequences
//! - [`NumberingResult`] — the output of [`Annotator::number`]: positions, chain, confidence
//! - [`Position`] — a position such as `111` or `111A`
//! - [`Chain`] — chain type (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`)
//! - [`Scheme`] — numbering scheme (`IMGT`, `Kabat`, `Chothia`, `Martin` or `Aho`)
//! - [`Method`] — numbering backend (`Alignment`, the `Anarcii*` methods with ANARCII's
//!   rules after the model, or the `Burn*` methods using the model as a plain aligner)
//! - [`Error`] — a setup mistake, such as an unknown chain name; [`SequenceError`] — a sequence
//!   that couldn't be numbered
//!
//! # Modules
//!
//! - [`annotator`] — high-level annotation API
//! - [`alignment`] — Needleman-Wunsch semi-global alignment
//! - [`numbering`] — IMGT, Kabat, Chothia, Martin and AHo numbering rules
//! - [`scoring`] — position-specific scoring matrices
//! - [`io`] — FASTA parsing and TSV/JSON/JSONL output
//! - `cli` — the `immunum` command line (`cli` feature)
//! - [`types`] — core domain types
//! - [`error`] — error types
//! - `anarcii` — the language-model numbering backend (`anarcii` feature)

pub mod alignment;
pub mod annotator;
pub mod error;
pub mod numbering;
pub mod scoring;
pub mod types;

#[cfg(all(feature = "cli", not(target_arch = "wasm32")))]
pub mod cli;
#[cfg(not(target_arch = "wasm32"))]
pub mod io;
#[cfg(not(target_arch = "wasm32"))]
pub mod validation;

pub use numbering::aho;
pub use numbering::chothia;
pub use numbering::imgt;
pub use numbering::kabat;
pub use numbering::martin;

pub use alignment::{align, Alignment};
pub use annotator::{
    per_domain, Annotator, Domain, NumberingResult, SegmentResult, DEFAULT_MIN_CONFIDENCE,
};
pub use error::{Error, Result, SequenceError};
pub use scoring::ScoringMatrix;
pub use types::{
    scheme_supports_chain, Chain, Insertion, Method, NumberingRule, Position, Region, Scheme,
};

#[cfg(not(target_arch = "wasm32"))]
pub use io::{read_fasta, read_input, NumberedRecord, OutputFormat, Record, SegmentedRecord};
#[cfg(not(target_arch = "wasm32"))]
pub use validation::{load_validation_csv, validate_entry, ValidationEntry, ValidationResult};

/// The ANARCII language-model numbering backend (`anarcii` feature)
#[cfg(feature = "anarcii")]
pub(crate) mod anarcii;

/// The single-pass numbering model (`anarcii` feature): the NAT redesign of the
/// ANARCII backend, one encoder pass and a monotonic read-off per sequence
#[cfg(feature = "anarcii")]
pub(crate) mod nat;

/// Times the single-pass model's batched forward pass; for `examples/nat_gpu_bench.rs`.
#[cfg(feature = "anarcii")]
#[doc(hidden)]
pub fn nat_forward_seconds(
    sequences: &[String],
    batch_size: usize,
    repeats: usize,
    cuda: bool,
) -> f64 {
    nat::time_forward(sequences, batch_size, repeats, cuda)
}

/// Times the single-pass model end to end, batched: the forward pass, then each sequence's
/// Viterbi and post-processing. Returns the seconds and the number of numbered sequences.
#[cfg(feature = "anarcii")]
#[doc(hidden)]
pub fn nat_end_to_end_seconds(
    sequences: &[String],
    batch_size: usize,
    repeats: usize,
    cuda: bool,
) -> (f64, usize) {
    nat::time_end_to_end(sequences, batch_size, repeats, cuda)
}

#[cfg(any(feature = "python", feature = "polars"))]
mod python;

#[cfg(feature = "polars")]
mod polars;

#[cfg(feature = "wasm")]
mod wasm;
