//! High-level API for sequence annotation and chain detection
use std::cell::RefCell;

/// The sizes of the windows `nat` numbers a long sequence in
#[cfg(feature = "anarcii")]
const NAT_WINDOWS: [usize; 3] = [128, 192, 256];
/// How far apart the windows of each size start
#[cfg(feature = "anarcii")]
const NAT_STRIDE: usize = 32;
use std::ops::Range;

use crate::alignment::{align, AlignBuffer, AlignedPosition, Alignment};
use crate::error::{Error, Result, SequenceError};
use crate::numbering::{apply_numbering, segment as segment_positions, SEGMENT_NAMES};
use crate::scoring::ScoringMatrix;
use crate::types::{Chain, Method, Position, Scheme};

#[cfg(feature = "python")]
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

/// Result of numbering a sequence
#[cfg_attr(feature = "python", pyclass(get_all))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NumberingResult {
    /// Detected chain type
    pub chain: Chain,
    /// Numbering scheme used
    pub scheme: Scheme,
    /// Numbered positions for the aligned region only (length == query_end - query_start + 1)
    pub positions: Vec<Position>,
    /// First aligned consensus position
    pub cons_start: usize,
    /// Last aligned consensus position
    pub cons_end: usize,
    /// Confidence score: the normalized alignment score, or with a model method the
    /// model's score divided by 30. Between 0 and 1.
    pub confidence: f32,
    /// 0-based index of the first antibody residue in the query (0 when no prefix)
    pub query_start: usize,
    /// 0-based index of the last antibody residue in the query (query.len()-1 when no suffix)
    pub query_end: usize,
}

/// Result of segmenting a sequence into FR/CDR regions
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentResult {
    pub prefix: String,
    pub fr1: String,
    pub cdr1: String,
    pub fr2: String,
    pub cdr2: String,
    pub fr3: String,
    pub cdr3: String,
    pub fr4: String,
    pub postfix: String,
}

impl SegmentResult {
    /// Each segment's residues with its name from [`SEGMENT_NAMES`], in sequence order
    pub fn regions(&self) -> [(&'static str, &str); 9] {
        let segments = [
            &self.prefix,
            &self.fr1,
            &self.cdr1,
            &self.fr2,
            &self.cdr2,
            &self.fr3,
            &self.cdr3,
            &self.fr4,
            &self.postfix,
        ];
        std::array::from_fn(|i| (SEGMENT_NAMES[i], segments[i].as_str()))
    }
}

/// Default minimum confidence threshold for accepting a numbering result.
///
/// Based on empirical analysis of validated sequences:
/// - Antibody sequences (IGH/IGK/IGL): min ~0.51, median ~0.78-0.85
/// - TCR sequences (TRA/TRB/TRG/TRD): min ~0.28, median ~0.62-0.83
///
/// A threshold of 0.5 filters non-immunoglobulin sequences while retaining
/// all validated antibody sequences. Some low-scoring TCR sequences (notably
/// TCR-A p5=0.39, TCR-B p5=0.49) may fall below this threshold due to less
/// complete consensus data. Set to 0.0 to disable filtering.
pub const DEFAULT_MIN_CONFIDENCE: f32 = 0.5;

/// Minimum allowed input sequence length.
pub const MIN_SEQUENCE_LENGTH: usize = 30;

/// Maximum allowed input sequence length.
pub const MAX_SEQUENCE_LENGTH: usize = 10000;

/// Validate that `sequence` contains only standard amino acid characters
/// (case-insensitive) and that its length is within the allowed bounds.
fn validate_sequence(sequence: &str) -> Result<(), SequenceError> {
    let len = sequence.len();
    if len < MIN_SEQUENCE_LENGTH {
        return Err(SequenceError::InvalidSequence(format!(
            "sequence length {} is below minimum {}",
            len, MIN_SEQUENCE_LENGTH
        )));
    }
    if len > MAX_SEQUENCE_LENGTH {
        return Err(SequenceError::InvalidSequence(format!(
            "sequence length {} exceeds maximum {}",
            len, MAX_SEQUENCE_LENGTH
        )));
    }
    for (i, b) in sequence.bytes().enumerate() {
        if !b.is_ascii_alphabetic() {
            return Err(SequenceError::InvalidSequence(format!(
                "invalid character {:?} at position {i}",
                b as char
            )));
        }
    }
    Ok(())
}

thread_local! {
    // Reused by every alignment on this thread. Kept between calls only up to `KEPT_ALIGN_CELLS`.
    static ALIGN_BUFFER: RefCell<AlignBuffer> = RefCell::new(AlignBuffer::new());
}

/// The most alignment matrix cells a thread keeps between calls: what a 1,000-residue query needs
/// against a 128-position consensus, about 650 KB. A longer query still aligns, but its matrices are
/// freed when its call returns.
const KEPT_ALIGN_CELLS: usize = 1_001 * 129;

/// Per-domain results as every interface returns them: one per domain from
/// [`Annotator::number_domains`] or [`Annotator::segment_domains`], or, when the sequence couldn't
/// be searched, its error as the single result.
pub fn per_domain<T>(results: Result<Vec<T>, SequenceError>) -> Vec<Result<T, SequenceError>> {
    match results {
        Ok(results) => results.into_iter().map(Ok).collect(),
        Err(e) => vec![Err(e)],
    }
}

/// An annotator for numbering sequences.
///
/// It numbers with one [`Method`]: by alignment, or with the ANARCII model when built with
/// the `anarcii` feature. [`Annotator::new`] numbers by alignment;
/// [`Annotator::with_method`] chooses.
#[cfg_attr(
    feature = "python",
    pyclass(name = "_Annotator", module = "immunum._internal")
)]
#[cfg_attr(feature = "wasm", wasm_bindgen::prelude::wasm_bindgen(skip_typescript))]
#[derive(Clone, Serialize, Deserialize)]
pub struct Annotator {
    pub(crate) matrices: Vec<(Chain, ScoringMatrix)>,
    pub(crate) scheme: Scheme,
    pub(crate) chains: Vec<Chain>,
    pub(crate) min_confidence: f32,
    // Defaulted, so an annotator stored as JSON before methods existed still reads back
    #[serde(default)]
    pub(crate) method: Method,
}

impl Annotator {
    /// This annotator as a Polars expression runs it: `nat` there means `nat:cpu`, and a `:gpu`
    /// method, `nat:gpu` included, is refused even when a GPU exists, because the rows of an
    /// expression already run in parallel on the cores.
    #[cfg_attr(not(feature = "polars"), allow(dead_code))]
    pub(crate) fn for_polars(mut self) -> Result<Self> {
        // A GPU for the ANARCII models is for the plain Python interface only: it pays off
        // when one call numbers many sequences together, while the rows of an expression
        // already run on every core, one sequence at a time.
        if self.method.is_gpu_model() || self.method == Method::NatGpu {
            return Err(Error::DeviceUnavailable {
                method: self.method,
                reason: format!(
                    "a Polars expression runs its rows in parallel on the CPU cores, where a \
                     GPU does not help: use `{}` there, and `{}` from the Python `Annotator` \
                     (`number` or `number_many`) for the GPU",
                    self.method.on_cpu().name(),
                    self.method.name()
                ),
            });
        }
        if self.method == Method::Nat {
            self.method = Method::NatCpu;
        }
        Ok(self)
    }

    /// An error when `method` runs on a GPU and this machine or build has none to use.
    #[cfg(feature = "anarcii")]
    pub(crate) fn check_device(method: Method) -> Result<()> {
        if method == Method::NatGpu || method.is_gpu_model() {
            if let Err(reason) = crate::nat::gpu_status() {
                return Err(Error::DeviceUnavailable {
                    method,
                    reason: reason.clone(),
                });
            }
        }
        Ok(())
    }

    /// An annotator that numbers by alignment, from chains and a scheme.
    pub fn new(chains: &[Chain], scheme: Scheme, min_confidence: Option<f32>) -> Result<Self> {
        Self::with_method(chains, scheme, min_confidence, Method::Alignment)
    }

    /// An annotator from chains, a scheme and a numbering method.
    ///
    /// A model method needs the `anarcii` feature and numbers only its checkpoint's chains
    /// ([`Method::supports_chain`]): a chain outside them is an error, like a scheme without
    /// rules for that chain.
    pub fn with_method(
        chains: &[Chain],
        scheme: Scheme,
        min_confidence: Option<f32>,
        method: Method,
    ) -> Result<Self> {
        if chains.is_empty() {
            return Err(Error::InvalidChain("no chains given".to_string()));
        }
        if let Some(confidence) = min_confidence.filter(|c| !(0.0..=1.0).contains(c)) {
            return Err(Error::InvalidMinConfidence(confidence));
        }

        for &chain in chains {
            scheme.validate_chain(chain)?;
            if method.uses_model() && !method.supports_chain(chain) {
                return Err(Error::UnsupportedMethodChain { method, chain });
            }
        }

        #[cfg(not(feature = "anarcii"))]
        if method.uses_model() {
            return Err(Error::MethodUnavailable { method });
        }

        // An explicit GPU is an error now, before any sequence is numbered, when there is none.
        #[cfg(feature = "anarcii")]
        Self::check_device(method)?;

        let matrices = chains
            .iter()
            .map(|&chain| (chain, ScoringMatrix::load(chain)))
            .collect();

        Ok(Self {
            matrices,
            scheme,
            chains: chains.to_vec(),
            min_confidence: min_confidence.unwrap_or(DEFAULT_MIN_CONFIDENCE),
            method,
        })
    }

    /// An annotator from chain and scheme names, as a user writes them: see [`Chain::parse_names`]
    /// for the chains and [`Scheme`] for the scheme. Numbers by alignment.
    pub fn from_names<'a>(
        chains: impl IntoIterator<Item = &'a str>,
        scheme: &str,
        min_confidence: Option<f32>,
    ) -> Result<Self> {
        Self::from_names_with_method(chains, scheme, min_confidence, Method::Alignment)
    }

    /// An annotator from chain, scheme and method names, as a user writes them: see
    /// [`Chain::parse_names`], [`Scheme`] and [`Method`].
    pub fn from_names_with_method<'a>(
        chains: impl IntoIterator<Item = &'a str>,
        scheme: &str,
        min_confidence: Option<f32>,
        method: Method,
    ) -> Result<Self> {
        Self::with_method(
            &Chain::parse_names(chains)?,
            scheme.parse()?,
            min_confidence,
            method,
        )
    }

    /// How this annotator numbers sequences
    pub fn method(&self) -> Method {
        self.method
    }

    /// Number a sequence with this annotator's [`Method`] and apply the numbering scheme
    pub fn number(&self, sequence: &str) -> Result<NumberingResult, SequenceError> {
        validate_sequence(sequence)?;
        Ok(self.best_domain(sequence)?.numbered_as(self.scheme))
    }

    /// Number many sequences together on the GPU, one result per sequence, in the order given:
    /// each is what [`Annotator::number`] returns for that sequence, an error included. A
    /// sequence that can't be numbered doesn't stop the others.
    ///
    /// Only the explicit GPU methods (`nat:gpu`, `anarcii_*:gpu`, `burn_*:gpu`) have a batched
    /// call: the sequences are decoded in padded batches sorted by length, which is what the GPU
    /// is fast at. For any other method this is an
    /// [`Error::NumberManyNeedsGpu`], returned before any sequence is numbered: number one
    /// sequence with [`number`](Self::number), and many on the CPU with the Polars expression.
    pub fn number_many(
        &self,
        sequences: &[&str],
    ) -> Result<Vec<Result<NumberingResult, SequenceError>>> {
        if !(self.method.is_gpu_model() || self.method == Method::NatGpu) {
            return Err(Error::NumberManyNeedsGpu {
                method: self.method,
            });
        }
        #[cfg(feature = "anarcii")]
        return Ok(self.number_batch(sequences));
        #[cfg(not(feature = "anarcii"))]
        Err(Error::MethodUnavailable {
            method: self.method,
        })
    }

    /// The batched decode behind [`number_many`](Self::number_many), on whichever device this
    /// annotator's method runs, with no check of the method. It exists so tests can compare the
    /// batched decode against single-sequence numbering on the CPU; it is not a public interface.
    #[doc(hidden)]
    #[cfg(feature = "anarcii")]
    pub fn number_batch(&self, sequences: &[&str]) -> Vec<Result<NumberingResult, SequenceError>> {
        if self.method.is_nat() {
            self.number_many_nat(sequences)
        } else {
            self.number_many_with_model(sequences)
        }
    }

    /// [`number_batch`](Self::number_batch) for the `nat` models: the sequences that fit the
    /// model run together in padded batches, then each gets the steps `number` takes.
    #[cfg(feature = "anarcii")]
    fn number_many_nat(&self, sequences: &[&str]) -> Vec<Result<NumberingResult, SequenceError>> {
        let mut results: Vec<Option<Result<NumberingResult, SequenceError>>> =
            (0..sequences.len()).map(|_| None).collect();
        let maximum = crate::nat::max_residues();
        let mut runnable = Vec::new();
        for (index, sequence) in sequences.iter().enumerate() {
            if let Err(error) = validate_sequence(sequence) {
                results[index] = Some(Err(error));
            } else if sequence.len() > maximum {
                results[index] = Some(Err(SequenceError::SequenceTooLong {
                    length: sequence.len(),
                    maximum,
                }));
            } else {
                runnable.push(index);
            }
        }
        let residues: Vec<&str> = runnable.iter().map(|&index| sequences[index]).collect();
        let options = crate::nat::NatOptions {
            allowed_chains: self.chains.clone(),
            allowed_species: None,
            device: self.method.model_device(),
        };
        let numberings = crate::nat::align_many(&residues, &options);
        for (&index, numbering) in runnable.iter().zip(numberings) {
            let sequence = sequences[index];
            results[index] = Some(
                numbering
                    .map_err(|failure| SequenceError::ModelDeclined {
                        score: failure.score,
                        reason: failure.reason,
                    })
                    .and_then(|numbered| {
                        self.model_domain_from(sequence, 0..sequence.len(), numbered.inner)
                    })
                    .and_then(|domain| {
                        if domain.confidence < self.min_confidence {
                            Err(SequenceError::LowConfidence {
                                confidence: domain.confidence,
                                threshold: self.min_confidence,
                            })
                        } else {
                            Ok(domain.numbered_as(self.scheme))
                        }
                    }),
            );
        }
        results
            .into_iter()
            .map(|result| result.expect("every sequence has a result"))
            .collect()
    }

    /// [`number_batch`](Self::number_batch) for the ANARCII and `burn_*` models: the batched model
    /// run, then the same steps [`number`](Self::number) takes for each sequence.
    #[cfg(feature = "anarcii")]
    fn number_many_with_model(
        &self,
        sequences: &[&str],
    ) -> Vec<Result<NumberingResult, SequenceError>> {
        use crate::anarcii::{align_many, number_many, window, MAX_SEQUENCE_LENGTH};

        let method = self.method;
        let kind = method
            .model_kind()
            .expect("every model method has a checkpoint");
        let mut results: Vec<Option<Result<NumberingResult, SequenceError>>> =
            (0..sequences.len()).map(|_| None).collect();
        // The sequences the model runs on: the valid ones that fit its context
        let mut runnable = Vec::new();
        for (index, sequence) in sequences.iter().enumerate() {
            if let Err(error) = validate_sequence(sequence) {
                results[index] = Some(Err(error));
            } else {
                runnable.push(index);
            }
        }
        // A sequence longer than the context is cut to one slice, as `number` does
        let parts: Vec<Range<usize>> = runnable
            .iter()
            .map(|&index| {
                let sequence = sequences[index];
                if sequence.len() > MAX_SEQUENCE_LENGTH {
                    window::slice_of(sequence, kind, method.model_device())
                } else {
                    0..sequence.len()
                }
            })
            .collect();
        let residues: Vec<&str> = runnable
            .iter()
            .zip(&parts)
            .map(|(&index, part)| &sequences[index][part.clone()])
            .collect();
        let device = method.model_device();
        let numberings = if method.uses_anarcii_rules() {
            number_many(&residues, kind, device)
        } else {
            align_many(&residues, kind, device)
        };
        for ((&index, part), numbering) in runnable.iter().zip(parts).zip(numberings) {
            let sequence = sequences[index];
            results[index] = Some(
                numbering
                    .map_err(|failure| SequenceError::ModelDeclined {
                        score: failure.score,
                        reason: failure.reason,
                    })
                    .and_then(|numbering| self.model_domain_from(sequence, part, numbering))
                    .and_then(|domain| {
                        if domain.confidence < self.min_confidence {
                            Err(SequenceError::LowConfidence {
                                confidence: domain.confidence,
                                threshold: self.min_confidence,
                            })
                        } else {
                            Ok(domain.numbered_as(self.scheme))
                        }
                    }),
            );
        }
        results
            .into_iter()
            .map(|result| result.expect("every sequence has a result"))
            .collect()
    }

    /// Segment a sequence into FR/CDR regions
    pub fn segment(&self, sequence: &str) -> Result<SegmentResult, SequenceError> {
        Ok(self
            .number(sequence)?
            .segment_within(sequence, 0..sequence.len()))
    }

    /// Every domain in `sequence` numbered under this annotator's scheme, ordered by position; see
    /// [`Annotator::domains`] for how they're found, and for the error when there is none.
    pub fn number_domains(&self, sequence: &str) -> Result<Vec<NumberingResult>, SequenceError> {
        Ok(self
            .domains(sequence)?
            .iter()
            .map(|domain| domain.numbered_as(self.scheme))
            .collect())
    }

    /// The FR/CDR split of every domain in `sequence`, ordered by position; see
    /// [`Annotator::domains`] for how they're found. Every residue lands in exactly one domain's
    /// segments: a domain's prefix holds the residues since the previous domain (or the start of the
    /// sequence), and only the last domain has the residues after it as its postfix. The domains'
    /// segments in order therefore rebuild `sequence`. See [`Annotator::domains`] for the error when
    /// there is no domain.
    pub fn segment_domains(&self, sequence: &str) -> Result<Vec<SegmentResult>, SequenceError> {
        let domains = self.number_domains(sequence)?;
        let mut start = 0;
        Ok(domains
            .iter()
            .enumerate()
            .map(|(i, domain)| {
                let end = if i + 1 == domains.len() {
                    sequence.len()
                } else {
                    domain.query_end + 1
                };
                let segments = domain.segment_within(sequence, start..end);
                start = end;
                segments
            })
            .collect())
    }

    /// Every variable domain in `sequence`, ordered by position; never empty.
    ///
    /// Aligns the sequence and keeps the best alignment's domain, then searches the residues before and
    /// after it the same way, each on its own, so every domain is the best alignment of the residues
    /// around it that no other domain holds. A part stops being searched once it is shorter than
    /// [`MIN_SEQUENCE_LENGTH`] or its best alignment falls below the minimum confidence. A domain
    /// shorter than [`MIN_SEQUENCE_LENGTH`] is not reported, but the residues around it are searched.
    ///
    /// When there is no domain, the error says why, from the best alignment of the whole sequence:
    /// [`SequenceError::LowConfidence`] when it falls below the minimum confidence, as
    /// [`Annotator::number`] reports it, or [`SequenceError::DomainTooShort`] when it is confident but
    /// too short and the residues around it hold no domain either.
    pub fn domains(&self, sequence: &str) -> Result<Vec<Domain>, SequenceError> {
        validate_sequence(sequence)?;
        if let Some(window) = self.window_for(sequence) {
            return self.windowed_domains(sequence, window);
        }
        let best = self.best_domain(sequence)?;
        let best_length = best.query_end + 1 - best.query_start;
        let mut domains = self.search_part(sequence, best, 0..sequence.len(), self.min_confidence);
        if domains.is_empty() {
            return Err(SequenceError::DomainTooShort {
                length: best_length,
                minimum: MIN_SEQUENCE_LENGTH,
            });
        }
        domains.sort_by_key(|domain| domain.query_start);
        for i in 1..domains.len() {
            domains[i - 1].tail_limit = domains[i].query_start;
        }
        Ok(domains)
    }

    // Every confident alignment found in `part`, whose best alignment is `best`, with the part of the
    // sequence each was the best of; see `domains`.
    fn search_part(
        &self,
        sequence: &str,
        best: Domain,
        part: Range<usize>,
        minimum: f32,
    ) -> Vec<Domain> {
        let mut found = vec![(best, part)];
        let mut domains = Vec::new();
        while let Some((domain, part)) = found.pop() {
            for side in [
                part.start..domain.query_start,
                domain.query_end + 1..part.end,
            ] {
                if side.len() >= MIN_SEQUENCE_LENGTH {
                    // A side the model can't number simply holds no domain
                    if let Ok(next) = self.aligned_domain(sequence, side.clone()) {
                        if next.confidence >= minimum {
                            found.push((next, side));
                        }
                    }
                }
            }
            if domain.confidence >= minimum
                && domain.query_end + 1 - domain.query_start >= MIN_SEQUENCE_LENGTH
            {
                domains.push(domain);
            }
        }
        domains
    }

    // The window the `nat` model reads `sequence` in, when the sequence is longer than one pass
    #[cfg(feature = "anarcii")]
    fn window_for(&self, sequence: &str) -> Option<usize> {
        let window = self.windows()?.into_iter().max().unwrap_or(0);
        (sequence.len() > window).then_some(window)
    }

    // The window sizes this method's model reads a long sequence in; none for alignment
    #[cfg(feature = "anarcii")]
    fn windows(&self) -> Option<[usize; 3]> {
        match self.method {
            Method::Alignment => None,
            method if method.is_nat() => Some(NAT_WINDOWS),
            // The ANARCII models cut a long sequence to one slice instead (`anarcii::window`)
            _ => None,
        }
    }

    #[cfg(not(feature = "anarcii"))]
    fn window_for(&self, _sequence: &str) -> Option<usize> {
        None
    }

    /// The domains of a sequence longer than the model's context: windows of `window` residues
    /// overlapping by half are numbered on their own (each by the search of [`Annotator::domains`]),
    /// the domains a window numbered completely are kept, and of the overlapping ones the most
    /// confident wins, so the result is non-overlapping and ordered by position.
    ///
    /// A domain touching the edge of a window the sequence goes on past may be cut by it, so only the
    /// window that holds it away from its edges can report it: the window stride is half a window, so
    /// a domain up to half a window long is complete in at least one window.
    fn windowed_domains(
        &self,
        sequence: &str,
        window: usize,
    ) -> Result<Vec<Domain>, SequenceError> {
        // Windows of every size, starting every NAT_STRIDE residues, the last of each size flush with
        // the end of the sequence: a domain up to a window less a stride is whole in some window, and
        // the best-supported reading across the windows wins below.
        let mut parts: Vec<Range<usize>> = Vec::new();
        for size in self.windows().unwrap_or(NAT_WINDOWS) {
            let size = size.min(sequence.len());
            let mut start = 0;
            loop {
                parts.push(start..start + size);
                if start + size >= sequence.len() {
                    break;
                }
                start = (start + NAT_STRIDE).min(sequence.len() - size);
            }
        }
        let mut candidates = Vec::new();
        let mut first_error = None;
        for part in parts {
            match self.aligned_domain(sequence, part.clone()) {
                Ok(best) => {
                    // A window's best reading may be a fragment cut by its edge, below the minimum
                    // confidence, with a complete domain beside it: the sides are searched anyway.
                    if best.confidence < self.min_confidence {
                        first_error.get_or_insert(SequenceError::LowConfidence {
                            confidence: best.confidence,
                            threshold: self.min_confidence,
                        });
                    }
                    for domain in self.search_part(sequence, best, part.clone(), 0.0) {
                        let cut_left = part.start > 0 && domain.query_start == part.start;
                        let cut_right =
                            part.end < sequence.len() && domain.query_end + 1 == part.end;
                        if !cut_left && !cut_right {
                            candidates.push(domain);
                        }
                    }
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        // Which of the overlapping readings the sequence is numbered by is the model's call, not
        // the annotator's confidence: that scores a numbering against the chain's consensus, which
        // a domain unlike it (a VNAR) fails whole while a fragment of it passes. A reading is
        // supported by the model's score times the residues it numbers, so a complete domain beats
        // the fragments of it, and the set of non-overlapping readings with the most support is
        // kept (weighted interval scheduling). The confidence is applied to what was kept, below.
        let support = |domain: &Domain| {
            domain.model_score.max(0.0) * (domain.query_end + 1 - domain.query_start) as f32
        };
        candidates.sort_by_key(|domain| (domain.query_end, domain.query_start));
        // best[i]: the most support among the first i candidates; before[i]: how many of them
        // end before candidate i starts
        let mut best = vec![0.0f32; candidates.len() + 1];
        let mut before = Vec::with_capacity(candidates.len());
        for (i, domain) in candidates.iter().enumerate() {
            let count =
                candidates[..i].partition_point(|other| other.query_end < domain.query_start);
            before.push(count);
            best[i + 1] = best[i].max(best[count] + support(domain));
        }
        let mut kept: Vec<Domain> = Vec::new();
        let mut i = candidates.len();
        while i > 0 {
            if best[i] > best[i - 1] {
                kept.push(candidates[i - 1].clone());
                i = before[i - 1];
            } else {
                i -= 1;
            }
        }
        // A window holding a cut fragment beside a whole domain can read them as one muddle, and so
        // miss the whole one: the gaps between the domains kept are numbered on their own, as the
        // residues around a domain are in a sequence of one context.
        loop {
            kept.sort_by_key(|domain| domain.query_start);
            let mut edges = vec![0];
            for domain in &kept {
                edges.extend([domain.query_start, domain.query_end + 1]);
            }
            edges.push(sequence.len());
            let before = kept.len();
            for gap in edges.chunks(2).map(|pair| pair[0]..pair[1]) {
                if gap.len() >= MIN_SEQUENCE_LENGTH && gap.len() <= window {
                    if let Ok(best) = self.aligned_domain(sequence, gap.clone()) {
                        kept.extend(self.search_part(sequence, best, gap, 0.0));
                    }
                }
            }
            if kept.len() == before {
                break;
            }
        }
        // Only now the annotator's confidence: a reading it doesn't accept is no domain
        kept.retain(|domain| domain.confidence >= self.min_confidence);
        if kept.is_empty() {
            return Err(first_error.unwrap_or(SequenceError::DomainTooShort {
                length: 0,
                minimum: MIN_SEQUENCE_LENGTH,
            }));
        }
        kept.sort_by_key(|domain| domain.query_start);
        for i in 1..kept.len() {
            kept[i - 1].tail_limit = kept[i].query_start;
        }
        Ok(kept)
    }

    fn best_domain(&self, sequence: &str) -> Result<Domain, SequenceError> {
        let domain = self.aligned_domain(sequence, 0..sequence.len())?;
        if domain.confidence < self.min_confidence {
            return Err(SequenceError::LowConfidence {
                confidence: domain.confidence,
                threshold: self.min_confidence,
            });
        }
        Ok(domain)
    }

    // The domain of `sequence[part]`, whatever its confidence, placed in `sequence`
    fn aligned_domain(&self, sequence: &str, part: Range<usize>) -> Result<Domain, SequenceError> {
        match self.method {
            Method::Alignment => {
                let (chain, alignment) = self.get_best_alignment(&sequence[part.clone()]);
                let confidence = if alignment.max_confidence_score > 0.0 {
                    (alignment.confidence_score / alignment.max_confidence_score).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                Ok(Domain::new(
                    chain,
                    alignment,
                    confidence,
                    part.start,
                    sequence.len(),
                ))
            }
            method => self.model_domain(sequence, part, method),
        }
    }

    // The domain the model numbers in `sequence[part]`, placed in `sequence`
    #[cfg(feature = "anarcii")]
    fn model_domain(
        &self,
        sequence: &str,
        part: Range<usize>,
        method: Method,
    ) -> Result<Domain, SequenceError> {
        // A sequence longer than the ANARCII models' context is cut to one slice, the way the
        // package does (see `anarcii::window`), and the slice numbered
        let part = if !method.is_nat() && part.len() > crate::anarcii::MAX_SEQUENCE_LENGTH {
            let kind = method
                .model_kind()
                .expect("every model method has a checkpoint");
            let slice = crate::anarcii::window::slice_of(
                &sequence[part.clone()],
                kind,
                method.model_device(),
            );
            part.start + slice.start..part.start + slice.end
        } else {
            part
        };
        let residues = &sequence[part.clone()];
        let maximum = if method.is_nat() {
            crate::nat::max_residues()
        } else {
            crate::anarcii::MAX_SEQUENCE_LENGTH
        };
        if residues.len() > maximum {
            return Err(SequenceError::SequenceTooLong {
                length: residues.len(),
                maximum,
            });
        }
        // The `anarcii_*` methods keep the model's own rule on the score, which refuses a
        // sequence whatever the annotator's minimum is. The `burn_*` methods leave the score
        // to the minimum.
        // The single-pass `nat` model has its own checkpoint, and the chains this annotator
        // was built with are infilled into its chain call: they become the only chain the
        // model can call, so the model's chain identification complies with the annotator's
        // by construction.
        let numbering = if method.is_nat() {
            use crate::nat::NatOptions;
            let device = method.model_device();
            let numbered = crate::nat::align(
                residues,
                &NatOptions {
                    allowed_chains: self.chains.clone(),
                    allowed_species: None,
                    device,
                },
            )
            .map_err(|failure| SequenceError::ModelDeclined {
                score: failure.score,
                reason: failure.reason,
            })?;
            // The model also calls a species, from its tail slot; the annotator's result
            // has no field for it yet, so the call stays on `NatNumbering` until one
            // exists.
            let _ = numbered.species;
            numbered.inner
        } else {
            let kind = method
                .model_kind()
                .expect("every model method has a checkpoint");
            if method.uses_anarcii_rules() {
                crate::anarcii::number(residues, kind, method.model_device())
            } else {
                crate::anarcii::align(residues, kind, method.model_device())
            }
            .map_err(|failure| SequenceError::ModelDeclined {
                score: failure.score,
                reason: failure.reason,
            })?
        };
        self.model_domain_from(sequence, part, numbering)
    }

    // The domain a model's `numbering` of `sequence[part]` makes: the chain the annotator was
    // built with, and the model's confidence, as `model_domain` and `number_many` both give it
    #[cfg(feature = "anarcii")]
    fn model_domain_from(
        &self,
        sequence: &str,
        part: Range<usize>,
        numbering: crate::anarcii::ModelNumbering,
    ) -> Result<Domain, SequenceError> {
        use crate::anarcii::SCORE_SCALE;

        let method = self.method;
        let residues = &sequence[part.clone()];
        if !self.chains.contains(&numbering.chain) {
            return Err(SequenceError::ChainMismatch {
                chain: numbering.chain,
                configured: self.chains.clone(),
            });
        }
        // The `nat` model's logits are not on the scale the alignment's confidence is, and a model
        // score is not comparable with it, so its numbering is scored against the chain's
        // consensus the way an alignment is: one confidence for both methods. The other model
        // methods report their model's score, as ANARCII does.
        let confidence = if method.is_nat() {
            let matrix = self
                .matrices
                .iter()
                .find(|(chain, _)| *chain == numbering.chain)
                .map(|(_, matrix)| matrix);
            match matrix {
                Some(matrix) => matrix.numbering_confidence(
                    &residues.as_bytes()[numbering.query_start..],
                    &numbering.states,
                ),
                None => 0.0,
            }
        } else {
            (numbering.score / SCORE_SCALE).clamp(0.0, 1.0)
        };
        Ok(Domain::from_states(
            numbering.chain,
            confidence,
            part.start + numbering.query_start,
            part.start + numbering.query_end,
            numbering.states,
            sequence.len(),
        )
        .with_model_score(numbering.score))
    }

    // Only a deserialized annotator from a build with the feature can get here
    #[cfg(not(feature = "anarcii"))]
    fn model_domain(
        &self,
        _sequence: &str,
        _part: Range<usize>,
        _method: Method,
    ) -> Result<Domain, SequenceError> {
        Err(SequenceError::InvalidSequence(
            "the anarcii method is not available in this build".to_string(),
        ))
    }

    /// Align the sequence to all loaded chain types and return the best match
    /// If multiple chains were provided during initialization, this will align to all
    /// of them and return the best match. If only one chain was provided, it will
    /// align to that chain directly.
    fn get_best_alignment(&self, sequence: &str) -> (Chain, Alignment) {
        ALIGN_BUFFER.with_borrow_mut(|buf| {
            // Align to all loaded chain types and find best match by raw alignment score
            let mut best: Option<(Chain, Alignment)> = None;
            for (chain, matrix) in &self.matrices {
                let alignment = align(sequence, &matrix.positions, Some(&mut *buf));
                let is_better = match &best {
                    Some((_, prev)) => alignment.score > prev.score,
                    None => true,
                };
                if is_better {
                    best = Some((*chain, alignment));
                }
            }
            buf.release_above(KEPT_ALIGN_CELLS);
            best.expect("`Annotator::new` rejects an empty chain list")
        })
    }
}

/// A variable domain found in a sequence: the alignment that found it, before a numbering scheme is
/// applied. Number it under as many schemes as needed; none aligns again.
#[derive(Debug, Clone)]
pub struct Domain {
    chain: Chain,
    confidence: f32,
    // The model's own score of the numbering (the mean top logit; 0 for an alignment): what the
    // windowed search ranks readings by, before `confidence` is applied
    model_score: f32,
    query_start: usize,
    query_end: usize,
    cons_start: usize,
    cons_end: usize,
    // One alignment state per residue in `query_start..=query_end`
    states: Vec<AlignedPosition>,
    // First index the AHo tail residue may not reach: the next domain's start, or the sequence end.
    tail_limit: usize,
}

impl Domain {
    // `alignment` aligned the residues of the searched sequence from `offset` on
    fn new(
        chain: Chain,
        alignment: Alignment,
        confidence: f32,
        offset: usize,
        tail_limit: usize,
    ) -> Self {
        Self {
            chain,
            confidence,
            model_score: 0.0,
            query_start: offset + alignment.query_start,
            query_end: offset + alignment.query_end,
            cons_start: alignment.cons_start as usize,
            cons_end: alignment.cons_end as usize,
            states: alignment.positions[alignment.query_start..=alignment.query_end].to_vec(),
            tail_limit,
        }
    }

    // A domain the model numbered: one state per residue from `query_start` to `query_end`, with
    // the consensus range the states cover
    #[cfg_attr(not(feature = "anarcii"), allow(dead_code))]
    pub(crate) fn from_states(
        chain: Chain,
        confidence: f32,
        query_start: usize,
        query_end: usize,
        states: Vec<AlignedPosition>,
        tail_limit: usize,
    ) -> Self {
        debug_assert_eq!(states.len(), query_end + 1 - query_start);
        let mut cons = states.iter().filter_map(|state| match state {
            AlignedPosition::Aligned(position) => Some(*position as usize),
            AlignedPosition::Insertion() => None,
        });
        let cons_start = cons.next().unwrap_or(1);
        let cons_end = cons.next_back().unwrap_or(cons_start);

        Self {
            chain,
            confidence,
            model_score: 0.0,
            query_start,
            query_end,
            cons_start,
            cons_end,
            states,
            tail_limit,
        }
    }

    #[cfg_attr(not(feature = "anarcii"), allow(dead_code))]
    pub(crate) fn with_model_score(mut self, model_score: f32) -> Self {
        self.model_score = model_score;
        self
    }

    pub fn chain(&self) -> Chain {
        self.chain
    }

    /// Confidence of this domain's alignment
    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    /// 0-based index of the domain's first residue in the searched sequence
    pub fn query_start(&self) -> usize {
        self.query_start
    }

    /// 0-based index of the domain's last residue
    pub fn query_end(&self) -> usize {
        self.query_end
    }

    /// First aligned consensus position
    pub fn cons_start(&self) -> usize {
        self.cons_start
    }

    /// Last aligned consensus position
    pub fn cons_end(&self) -> usize {
        self.cons_end
    }

    /// This domain numbered under `scheme`, from the alignment that found it. An error when `scheme`
    /// doesn't number this domain's chain.
    pub fn number(&self, scheme: Scheme) -> Result<NumberingResult> {
        scheme.validate_chain(self.chain)?;
        Ok(self.numbered_as(scheme))
    }

    // This domain numbered under `scheme`, which numbers its chain
    fn numbered_as(&self, scheme: Scheme) -> NumberingResult {
        let mut positions = apply_numbering(&self.states, scheme, self.chain);
        let mut query_end = self.query_end;

        // AHo light chains carry one extra C-terminal position (149) beyond the IMGT-numbered
        // region: IMGT ends light chains at 127 -> AHo 148, so the 149 residue has no IMGT
        // state and is appended here when a residue follows, matching ANARCI's number_aho tail
        // rule. Heavy chains populate IMGT 128 -> AHo 149 directly and need no append.
        if scheme == Scheme::Aho
            && matches!(self.chain, Chain::IGK | Chain::IGL)
            && positions.last() == Some(&Position::new(148))
            && query_end + 1 < self.tail_limit
        {
            positions.push(Position::new(149));
            query_end += 1;
        }

        NumberingResult {
            chain: self.chain,
            scheme,
            positions,
            cons_start: self.cons_start,
            cons_end: self.cons_end,
            confidence: self.confidence,
            query_start: self.query_start,
            query_end,
        }
    }
}

impl NumberingResult {
    /// Each numbered position with its residue. `sequence` is the whole sequence that was numbered,
    /// flanking residues included.
    pub fn residues<'a>(
        &'a self,
        sequence: &'a str,
    ) -> Result<impl Iterator<Item = (&'a Position, char)> + 'a> {
        Ok(self.positions.iter().zip(self.numbered(sequence)?.chars()))
    }

    /// The FR/CDR split of `sequence`, the whole sequence that was numbered. The residues before the
    /// numbered ones open the prefix and the residues after them close the postfix, so the regions in
    /// order rebuild `sequence`.
    pub fn segment(&self, sequence: &str) -> Result<SegmentResult> {
        self.numbered(sequence)?;
        Ok(self.segment_within(sequence, 0..sequence.len()))
    }

    // The FR/CDR split of `sequence[span]`, which holds the residues this result numbered: the
    // residues of `span` before them open the prefix and those after them close the postfix
    fn segment_within(&self, sequence: &str, span: Range<usize>) -> SegmentResult {
        let numbered = &sequence[self.query_start..=self.query_end];
        let mut map = segment_positions(&self.positions, numbered, self.scheme, self.chain);
        let [mut prefix, fr1, cdr1, fr2, cdr2, fr3, cdr3, fr4, mut postfix] =
            SEGMENT_NAMES.map(|name| map.remove(name).unwrap_or_default());
        prefix.insert_str(0, &sequence[span.start..self.query_start]);
        postfix.push_str(&sequence[self.query_end + 1..span.end]);

        SegmentResult {
            prefix,
            fr1,
            cdr1,
            fr2,
            cdr2,
            fr3,
            cdr3,
            fr4,
            postfix,
        }
    }

    // The residues of `sequence` this result numbered
    fn numbered<'a>(&self, sequence: &'a str) -> Result<&'a str> {
        sequence
            .get(self.query_start..=self.query_end)
            .ok_or(Error::WrongSequence {
                start: self.query_start,
                end: self.query_end,
                length: sequence.len(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ALL_CHAINS, IG_CHAINS, TCR_CHAINS};

    #[test]
    fn test_create_annotator() {
        let annotator = Annotator::new(ALL_CHAINS, Scheme::IMGT, None).unwrap();
        assert_eq!(annotator.matrices.len(), 7);
    }

    #[test]
    fn test_create_annotator_with_chains() {
        let annotator = Annotator::new(&[Chain::IGH, Chain::IGK], Scheme::IMGT, None).unwrap();
        assert_eq!(annotator.matrices.len(), 2);
    }

    #[test]
    fn the_method_defaults_to_alignment() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        assert_eq!(annotator.method(), Method::Alignment);
    }

    #[test]
    fn an_annotator_saved_before_methods_deserializes_as_alignment() {
        let json = r#"{"matrices":[],"scheme":"IMGT","chains":[],"min_confidence":0.5}"#;
        let annotator: Annotator = serde_json::from_str(json).unwrap();
        assert_eq!(annotator.method(), Method::Alignment);
    }

    #[test]
    fn each_model_method_rejects_chains_its_checkpoint_cannot_number() {
        let antibody = [
            Method::AnarciiAntibody,
            Method::AnarciiAntibodySpeed,
            Method::BurnAntibody,
            Method::BurnAntibodySpeed,
        ];
        let tcr = [
            Method::AnarciiTcr,
            Method::AnarciiTcrSpeed,
            Method::BurnTcr,
            Method::BurnTcrSpeed,
        ];
        for &chain in TCR_CHAINS {
            for method in antibody {
                assert!(matches!(
                    Annotator::with_method(&[chain], Scheme::IMGT, None, method),
                    Err(Error::UnsupportedMethodChain { .. })
                ));
            }
        }
        for &chain in IG_CHAINS {
            for method in tcr {
                assert!(matches!(
                    Annotator::with_method(&[chain], Scheme::IMGT, None, method),
                    Err(Error::UnsupportedMethodChain { .. })
                ));
            }
        }
        for chain in [Chain::IGK, Chain::IGL] {
            for method in [Method::AnarciiVnar, Method::BurnVnar] {
                assert!(matches!(
                    Annotator::with_method(&[chain], Scheme::IMGT, None, method),
                    Err(Error::UnsupportedMethodChain { .. })
                ));
            }
        }
        for (chain, method) in [
            (Chain::IGH, Method::AnarciiAntibody),
            (Chain::IGH, Method::AnarciiAntibodySpeed),
            (Chain::TRA, Method::AnarciiTcr),
            (Chain::TRB, Method::AnarciiTcrSpeed),
            (Chain::IGH, Method::AnarciiVnar),
            (Chain::IGK, Method::BurnAntibody),
            (Chain::IGL, Method::BurnAntibodySpeed),
            (Chain::TRG, Method::BurnTcr),
            (Chain::TRD, Method::BurnTcrSpeed),
            (Chain::IGH, Method::BurnVnar),
            // The single-pass model carries every chain in its one vocabulary.
            (Chain::IGH, Method::Nat),
            (Chain::IGK, Method::Nat),
            (Chain::IGL, Method::Nat),
            (Chain::TRA, Method::Nat),
            (Chain::TRB, Method::Nat),
            (Chain::TRG, Method::Nat),
            (Chain::TRD, Method::Nat),
        ] {
            // Without the `anarcii` feature the same call is `MethodUnavailable` instead.
            assert!(
                matches!(
                    Annotator::with_method(&[chain], Scheme::IMGT, None, method),
                    Ok(_) | Err(Error::MethodUnavailable { .. })
                ),
                "{method:?} should number {chain:?}"
            );
        }
    }

    #[cfg(not(feature = "anarcii"))]
    #[test]
    fn model_methods_need_their_feature() {
        for (chain, method) in [
            (Chain::IGH, Method::AnarciiAntibody),
            (Chain::TRA, Method::AnarciiTcr),
            (Chain::IGH, Method::AnarciiVnar),
            (Chain::IGH, Method::BurnAntibody),
            (Chain::TRA, Method::BurnTcr),
            (Chain::IGH, Method::BurnVnar),
            (Chain::IGH, Method::Nat),
        ] {
            assert!(matches!(
                Annotator::with_method(&[chain], Scheme::IMGT, None, method),
                Err(Error::MethodUnavailable { .. })
            ));
        }
    }

    // The single-pass model over its random-init checkpoint: whatever the weights
    // score, the annotator's wiring runs — the chains the annotator was built with are
    // infilled into the chain call, so a numbering that comes back carries one of
    // them, and a refusal is a clean error record.
    #[cfg(feature = "anarcii")]
    #[test]
    fn the_nat_method_numbers_through_the_annotator_or_refuses_cleanly() {
        let annotator = Annotator::with_method(
            &[Chain::IGH, Chain::IGK],
            Scheme::IMGT,
            Some(0.0),
            Method::Nat,
        )
        .unwrap();
        let sequence = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYGLNWVRQAPGQGLEWMGWINT
            YTNPNYAQGFTGRFVFSLDTSVRTAYLQMYLCLADDSVKTGTGGTQ"
            .replace(['\n', ' '], "");
        match annotator.number(&sequence) {
            Ok(result) => {
                assert!(
                    result.chain == Chain::IGH || result.chain == Chain::IGK,
                    "the infilled chain call is one of the annotator's"
                );
            }
            Err(error) => match error {
                SequenceError::ModelDeclined { .. }
                | SequenceError::LowConfidence { .. }
                | SequenceError::DomainTooShort { .. } => {}
                other => panic!("unexpected error: {other:?}"),
            },
        }
    }

    // The range was only checked by the Python wrapper; JavaScript, Polars and the CLI accepted any value.
    #[test]
    fn min_confidence_must_lie_in_zero_to_one() {
        for accepted in [None, Some(0.0), Some(1.0)] {
            assert!(Annotator::new(&[Chain::IGH], Scheme::IMGT, accepted).is_ok());
        }
        for rejected in [-0.01, 1.01, f32::NAN] {
            assert!(matches!(
                Annotator::new(&[Chain::IGH], Scheme::IMGT, Some(rejected)),
                Err(Error::InvalidMinConfidence(_))
            ));
        }
    }

    #[test]
    fn test_number_igh_sequence() {
        let annotator = Annotator::new(ALL_CHAINS, Scheme::IMGT, None).unwrap();

        // Known IGH sequence
        let sequence = "QVQLVQSGAEVKRPGSSVTVSCKASGGSFSTYALSWVRQAPGRGLEWMGGVIPLLTITNYAPRFQGRITITADRSTSTAYLELNSLRPEDTAVYYCAREGTTGKPIGAFAHWGQGTLVTVSS";

        let result = annotator.number(sequence).unwrap();

        // Should detect as IGH
        assert_eq!(result.chain, Chain::IGH);
        assert_eq!(result.scheme, Scheme::IMGT);
        assert!(result.confidence > 0.0 && result.confidence <= 1.0);
        assert_eq!(
            result.positions.len(),
            result.query_end - result.query_start + 1
        );
    }

    #[test]
    fn test_number_with_single_chain() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let sequence = "QVQLVQSGAEVKRPGSSVTVSCKASGGSFSTYALSWVRQAPGRGLEWMGGVIPLLTITNYAPRFQGRITITADRSTSTAYLELNSLRPEDTAVYYCAREGTTGKPIGAFAHWGQGTLVTVSS";

        let result = annotator.number(sequence).unwrap();
        assert_eq!(result.chain, Chain::IGH);
    }

    #[test]
    fn test_empty_sequence() {
        let annotator = Annotator::new(ALL_CHAINS, Scheme::IMGT, None).unwrap();
        let result = annotator.number("");
        assert!(result.is_err());
    }

    // Full IGH from the task description (FR1 through FR4)
    const FULL_IGH: &str = "EVQLVESGGGLVQPGGSLRLSCAASGFNVSYSSIHWVRQAPGKGLEWVAYIYPSSGYTSYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCARSYSTKLAMDYWGQGTLVTVSS";

    // PDB 1EFQ chain A, from fixtures/validation/ab_K_imgt.csv.
    const KAPPA: &str = "DIVMTQSPDSLAVSLGERATINCKSSQSVLYSSNSKNYLAWYQDKPGQPPKLLIYWASTRESGVPDRFSGSGSGTDFTLTISSLQAEDVAVYYCQQYYSTPYSFGQGTKLEIK";
    // The human kappa constant region. AHo numbers the residue after a kappa domain as position 149.
    const KAPPA_CONSTANT: &str = "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC";
    const LINKER: &str = "GGGGSGGGGSGGGGS";
    const ANTIBODY_CHAINS: &[Chain] = &[Chain::IGH, Chain::IGK, Chain::IGL];

    fn spans(sequence: &str) -> Vec<(usize, usize, Chain)> {
        Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None)
            .unwrap()
            .domains(sequence)
            .unwrap()
            .iter()
            .map(|domain| (domain.query_start, domain.query_end, domain.chain))
            .collect()
    }

    #[test]
    fn a_domain_numbers_like_number_in_every_scheme() {
        let kappa_with_constant = format!("{KAPPA}{KAPPA_CONSTANT}");
        let heavy_with_one = format!("{FULL_IGH}A");
        let kappa_with_one = format!("{KAPPA}A");
        for sequence in [
            FULL_IGH,
            KAPPA,
            kappa_with_constant.as_str(),
            heavy_with_one.as_str(),
            kappa_with_one.as_str(),
        ] {
            for scheme in [
                Scheme::IMGT,
                Scheme::Kabat,
                Scheme::Chothia,
                Scheme::Martin,
                Scheme::Aho,
            ] {
                let annotator = Annotator::new(ANTIBODY_CHAINS, scheme, None).unwrap();
                let expected = annotator.number(sequence).unwrap();
                let domains = annotator.domains(sequence).unwrap();
                assert_eq!(domains.len(), 1, "{scheme} {sequence}");
                let got = domains[0].number(scheme).unwrap();
                assert_eq!(got.positions, expected.positions, "{scheme} {sequence}");
                assert_eq!(
                    (got.query_start, got.query_end),
                    (expected.query_start, expected.query_end)
                );
                assert_eq!(
                    (got.chain, got.cons_start, got.cons_end),
                    (expected.chain, expected.cons_start, expected.cons_end)
                );
                assert_eq!(got.confidence, expected.confidence);
            }
        }
    }

    #[test]
    fn aho_numbers_the_residue_after_a_kappa_domain() {
        let sequence = format!("{KAPPA}{KAPPA_CONSTANT}");
        let annotator = Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None).unwrap();
        let domain = &annotator.domains(&sequence).unwrap()[0];
        assert_eq!(domain.number(Scheme::IMGT).unwrap().query_end, 112);
        assert_eq!(domain.number(Scheme::Aho).unwrap().query_end, 113);
    }

    #[test]
    fn finds_both_domains_of_an_scfv() {
        assert_eq!(
            spans(&format!("{FULL_IGH}{LINKER}{KAPPA}")),
            vec![(0, 118, Chain::IGH), (134, 246, Chain::IGK)]
        );
    }

    // A sequence longer than the model's context is numbered in overlapping windows, and the
    // domains each window numbered whole are returned once, in order.
    #[cfg(feature = "anarcii")]
    #[test]
    fn nat_finds_every_domain_of_a_sequence_longer_than_its_context() {
        // Heavy-linker-kappa-linker units, until the sequence is more than one context long
        let unit = format!("{FULL_IGH}{LINKER}{KAPPA}{LINKER}");
        let repeats = crate::nat::max_residues() / unit.len() + 2;
        let sequence = unit.repeat(repeats);
        assert!(sequence.len() > crate::nat::max_residues());
        let annotator =
            Annotator::with_method(ANTIBODY_CHAINS, Scheme::IMGT, None, Method::NatCpu).unwrap();
        let domains = annotator.domains(&sequence).unwrap();
        let found: Vec<_> = domains
            .iter()
            .map(|domain| (domain.query_start, domain.query_end, domain.chain))
            .collect();
        assert_eq!(found.len(), 2 * repeats, "{found:?}");
        let starts = (0..repeats).flat_map(|i| {
            [
                i * unit.len(),
                i * unit.len() + FULL_IGH.len() + LINKER.len(),
            ]
        });
        for (domain, start) in found.iter().zip(starts) {
            assert!(domain.0.abs_diff(start) <= 2, "{found:?}");
        }
        assert!(found
            .iter()
            .enumerate()
            .all(|(i, domain)| { domain.2 == if i % 2 == 0 { Chain::IGH } else { Chain::IGK } }));
        assert!(found.windows(2).all(|pair| pair[0].1 < pair[1].0));
    }

    #[test]
    fn a_kappa_domain_keeps_its_aho_tail_out_of_the_next_domain() {
        let sequence = format!("{KAPPA}{FULL_IGH}");
        let annotator = Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None).unwrap();
        let domains = annotator.domains(&sequence).unwrap();
        assert_eq!(domains.len(), 2);
        let first = domains[0].number(Scheme::Aho).unwrap();
        assert!(first.query_end < domains[1].query_start);
    }

    // The residues after a domain are aligned on their own, so a domain that lost its N-terminal
    // residues can skip the consensus positions it lacks, as it can at the start of a sequence.
    #[test]
    fn an_n_truncated_domain_after_another_numbers_like_on_its_own() {
        let annotator = Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None).unwrap();
        for start in [40, 60, 80] {
            let truncated = &FULL_IGH[start..];
            let domains = annotator
                .domains(&format!("{FULL_IGH}{truncated}"))
                .unwrap();
            assert_eq!(domains.len(), 2, "FULL_IGH[{start}..]");
            let got = domains[1].number(Scheme::IMGT).unwrap();
            let expected = annotator.number(truncated).unwrap();
            assert_eq!(got.positions, expected.positions, "FULL_IGH[{start}..]");
            assert_eq!(
                (got.query_start, got.query_end),
                (
                    FULL_IGH.len() + expected.query_start,
                    FULL_IGH.len() + expected.query_end
                )
            );
            assert_eq!(got.confidence, expected.confidence);
        }
    }

    #[test]
    fn finds_abutting_domains() {
        assert_eq!(
            spans(&format!("{FULL_IGH}{KAPPA}")),
            vec![(0, 118, Chain::IGH), (119, 231, Chain::IGK)]
        );
    }

    #[test]
    fn keeps_a_truncated_domain_beside_a_full_one() {
        assert_eq!(
            spans(&format!("{FULL_IGH}{}", &KAPPA[..57])),
            vec![(0, 118, Chain::IGH), (119, 175, Chain::IGK)]
        );
    }

    #[test]
    fn an_x_inside_a_domain_keeps_it_whole() {
        let sequence = format!("{}X{}", &FULL_IGH[..60], &FULL_IGH[61..]);
        assert_eq!(spans(&sequence), vec![(0, 118, Chain::IGH)]);
    }

    // Why `sequence` holds no domain
    fn no_domain(sequence: &str) -> &'static str {
        Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None)
            .unwrap()
            .domains(sequence)
            .unwrap_err()
            .kind()
    }

    #[test]
    fn a_constant_region_holds_no_domain() {
        assert_eq!(no_domain(KAPPA_CONSTANT), "low_confidence");
    }

    #[test]
    fn an_x_run_holds_no_domain() {
        assert_eq!(no_domain(&"X".repeat(300)), "low_confidence");
    }

    #[test]
    fn segment_domains_puts_every_residue_in_exactly_one_domain() {
        let annotator = Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None).unwrap();
        let (leader, tag) = ("MKYLL", "HHHHHH");
        let scfv = format!("{leader}{FULL_IGH}{LINKER}{KAPPA}{tag}");
        let segments = annotator.segment_domains(&scfv).unwrap();

        let rebuilt: String = segments
            .iter()
            .flat_map(|s| s.regions())
            .map(|(_, residues)| residues)
            .collect();
        assert_eq!(rebuilt, scfv);
        let flanks: Vec<_> = segments
            .iter()
            .map(|s| (s.prefix.as_str(), s.postfix.as_str()))
            .collect();
        assert_eq!(flanks, [(leader, ""), (LINKER, tag)]);

        // Between the flanks, each domain splits as it does on its own
        for (segments, domain) in segments.iter().zip([FULL_IGH, KAPPA]) {
            let alone = annotator.segment(domain).unwrap();
            assert_eq!(segments.regions()[1..8], alone.regions()[1..8]);
        }
    }

    #[test]
    fn segment_of_a_later_domain_needs_the_whole_sequence() {
        let scfv = format!("{FULL_IGH}{LINKER}{KAPPA}");
        let annotator = Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None).unwrap();
        let kappa = annotator.domains(&scfv).unwrap()[1]
            .number(Scheme::IMGT)
            .unwrap();
        assert!(kappa.segment(&scfv).is_ok());
        assert!(kappa.segment(KAPPA).is_err());
    }

    #[test]
    fn an_annotator_is_shared_across_threads() {
        fn assert_sync<T: Send + Sync>() {}
        assert_sync::<Annotator>();
    }

    #[test]
    fn test_number_no_flanking_has_zero_query_start_end() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let result = annotator.number(FULL_IGH).unwrap();
        assert_eq!(result.query_start, 0);
        assert_eq!(result.query_end, FULL_IGH.len() - 1);
        assert_eq!(result.positions.len(), FULL_IGH.len());
    }

    #[test]
    fn test_number_with_prefix() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let prefix = "AAAAAA";
        let sequence = format!("{prefix}{FULL_IGH}");
        let result = annotator.number(&sequence).unwrap();
        assert_eq!(result.chain, Chain::IGH);
        assert_eq!(result.query_start, prefix.len());
        assert_eq!(result.query_end, sequence.len() - 1);
        assert_eq!(result.positions.len(), FULL_IGH.len());
    }

    #[test]
    fn test_number_with_suffix() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let suffix = "AAAAAAA";
        let sequence = format!("{FULL_IGH}{suffix}");
        let result = annotator.number(&sequence).unwrap();
        assert_eq!(result.chain, Chain::IGH);
        assert_eq!(result.query_start, 0);
        assert_eq!(result.query_end, FULL_IGH.len() - 1);
        assert_eq!(result.positions.len(), FULL_IGH.len());
    }

    // Expected values from ANARCI: one residue past the domain is never part of it, except that AHo
    // numbers the residue after a light chain as position 149.
    #[test]
    fn test_one_trailing_residue_numbers_like_none() {
        let chains = [Chain::IGH, Chain::IGK, Chain::IGL];
        for scheme in [
            Scheme::IMGT,
            Scheme::Kabat,
            Scheme::Chothia,
            Scheme::Martin,
            Scheme::Aho,
        ] {
            let annotator = Annotator::new(&chains, scheme, None).unwrap();
            for domain in [FULL_IGH, KAPPA] {
                let bare = annotator.number(domain).unwrap();
                for residue in ["A", "G", "R", "W"] {
                    let sequence = format!("{domain}{residue}");
                    let with_tail = annotator.number(&sequence).unwrap();
                    let aho_light_tail = scheme == Scheme::Aho && bare.chain == Chain::IGK;
                    let mut expected = bare.positions.clone();
                    if aho_light_tail {
                        expected.push(Position::new(149));
                    }

                    assert_eq!(
                        with_tail.positions, expected,
                        "{scheme} {:?}+{residue}",
                        bare.chain
                    );
                    assert_eq!(
                        with_tail.query_end,
                        bare.query_start + expected.len() - 1,
                        "{scheme} {:?}+{residue}",
                        bare.chain
                    );
                    if !aho_light_tail {
                        assert_eq!(
                            annotator.segment(&sequence).unwrap().fr4,
                            annotator.segment(domain).unwrap().fr4,
                            "{scheme} {:?}+{residue}",
                            bare.chain
                        );
                    }
                }
            }
        }
    }

    /// Kabat segmentation, heavy and light. Guards the chain-specific region tables end to end:
    /// under Kabat, CDR-H2 is 50-65 (16 positions) while CDR-L2 is 50-56 (7), and light numbering
    /// stops at 107. A single shared table cannot produce both, which is what this catches.
    #[test]
    fn test_segment_kabat_heavy_and_light_differ() {
        let heavy_seq = "QVQLVQSGAEVKRPGSSVTVSCKASGGSFSTYALSWVRQAPGRGLEWMGGVIPLLTITNYAPRFQGRITITADRSTSTAYLELNSLRPEDTAVYYCAREGTTGKPIGAFAHWGQGTLVTVSS";
        let heavy = Annotator::new(&[Chain::IGH], Scheme::Kabat, None)
            .unwrap()
            .segment(heavy_seq)
            .unwrap();

        // Every residue lands in exactly one region, and nothing spills into prefix/postfix.
        let rebuilt = format!(
            "{}{}{}{}{}{}{}",
            heavy.fr1, heavy.cdr1, heavy.fr2, heavy.cdr2, heavy.fr3, heavy.cdr3, heavy.fr4
        );
        assert_eq!(
            rebuilt, heavy_seq,
            "Kabat heavy segments must reconstruct the input"
        );
        assert!(heavy.prefix.is_empty() && heavy.postfix.is_empty());

        // CDR-H1 is Kabat's five-residue 31-35, not the ten-residue AbM 26-35.
        assert!(
            heavy.cdr1.len() <= 7,
            "Kabat CDR-H1 should be ~5 residues (31-35, plus any 35A/35B), got {} in {:?}",
            heavy.cdr1.len(),
            heavy.cdr1
        );
        // CDR-H2 spans 50-65, so it is far longer than the seven-residue light CDR2.
        assert!(
            heavy.cdr2.len() >= 14,
            "Kabat CDR-H2 spans 50-65, expected >=14 residues, got {} in {:?}",
            heavy.cdr2.len(),
            heavy.cdr2
        );

        let light_seq = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPPTFGQGTKVEIK";
        let light = Annotator::new(&[Chain::IGK], Scheme::Kabat, None)
            .unwrap()
            .segment(light_seq)
            .unwrap();
        let rebuilt = format!(
            "{}{}{}{}{}{}{}",
            light.fr1, light.cdr1, light.fr2, light.cdr2, light.fr3, light.cdr3, light.fr4
        );
        assert_eq!(
            rebuilt, light_seq,
            "Kabat light segments must reconstruct the input"
        );

        // CDR-L1 is 24-34: eleven positions, so clearly longer than CDR-H1.
        assert!(
            light.cdr1.len() >= 9,
            "Kabat CDR-L1 spans 24-34, expected >=9 residues, got {} in {:?}",
            light.cdr1.len(),
            light.cdr1
        );
        assert!(
            light.cdr2.len() <= 8,
            "Kabat CDR-L2 spans 50-56, expected <=8 residues, got {} in {:?}",
            light.cdr2.len(),
            light.cdr2
        );
        assert!(
            heavy.cdr2.len() > light.cdr2.len(),
            "Kabat CDR-H2 (50-65) must be longer than CDR-L2 (50-56)"
        );
    }

    /// Martin segmentation uses the AbM CDR definition, not Chothia's. On heavy chains AbM widens
    /// both loops -- H1 26-35 against Chothia's 26-32, H2 50-58 against 52-56 -- so the extra
    /// residues are exactly the ones Chothia hands to the flanking frameworks. On light chains AbM
    /// coincides with Kabat (24-34 / 50-56 / 89-97), which is what the light half checks.
    #[test]
    fn test_segment_martin_follows_abm_definition() {
        let heavy_seq = "QVQLVQSGAEVKRPGSSVTVSCKASGGSFSTYALSWVRQAPGRGLEWMGGVIPLLTITNYAPRFQGRITITADRSTSTAYLELNSLRPEDTAVYYCAREGTTGKPIGAFAHWGQGTLVTVSS";
        let martin = Annotator::new(&[Chain::IGH], Scheme::Martin, None)
            .unwrap()
            .segment(heavy_seq)
            .unwrap();
        let chothia = Annotator::new(&[Chain::IGH], Scheme::Chothia, None)
            .unwrap()
            .segment(heavy_seq)
            .unwrap();

        let rebuilt = format!(
            "{}{}{}{}{}{}{}{}{}",
            martin.prefix,
            martin.fr1,
            martin.cdr1,
            martin.fr2,
            martin.cdr2,
            martin.fr3,
            martin.cdr3,
            martin.fr4,
            martin.postfix
        );
        assert_eq!(
            rebuilt, heavy_seq,
            "Martin heavy segments must reconstruct the input"
        );

        // CDR-H1: AbM 26-35 = Chothia 26-32 plus 33, 34, 35, the first three Chothia FR2 residues.
        assert_eq!(
            martin.cdr1,
            format!("{}{}", chothia.cdr1, &chothia.fr2[..3]),
            "Martin CDR-H1 should extend Chothia's 26-32 to AbM's 26-35"
        );
        // CDR-H2: AbM 50-58 = Chothia 52-56 plus 50, 51 in front and 57, 58 behind.
        assert_eq!(
            martin.cdr2,
            format!(
                "{}{}{}",
                &chothia.fr2[chothia.fr2.len() - 2..],
                chothia.cdr2,
                &chothia.fr3[..2]
            ),
            "Martin CDR-H2 should span AbM's 50-58, not Chothia's 52-56"
        );
        // CDR-H3: AbM 95-102 opens one residue earlier than Chothia's 96-101 and closes one later.
        assert_eq!(
            martin.cdr3,
            format!(
                "{}{}{}",
                &chothia.fr3[chothia.fr3.len() - 1..],
                chothia.cdr3,
                &chothia.fr4[..1]
            ),
            "Martin CDR-H3 should span AbM's 95-102"
        );

        // AbM light is Kabat light, so both schemes must cut the same light chain identically.
        let light_seq = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPPTFGQGTKVEIK";
        let martin_light = Annotator::new(&[Chain::IGK], Scheme::Martin, None)
            .unwrap()
            .segment(light_seq)
            .unwrap();
        let kabat_light = Annotator::new(&[Chain::IGK], Scheme::Kabat, None)
            .unwrap()
            .segment(light_seq)
            .unwrap();
        assert_eq!(
            (
                martin_light.cdr1.as_str(),
                martin_light.cdr2.as_str(),
                martin_light.cdr3.as_str()
            ),
            (
                kabat_light.cdr1.as_str(),
                kabat_light.cdr2.as_str(),
                kabat_light.cdr3.as_str()
            ),
            "AbM light (24-34 / 50-56 / 89-97) coincides with Kabat light"
        );
    }

    #[test]
    fn test_segment_igh_sequence() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let sequence = "QVQLVQSGAEVKRPGSSVTVSCKASGGSFSTYALSWVRQAPGRGLEWMGGVIPLLTITNYAPRFQGRITITADRSTSTAYLELNSLRPEDTAVYYCAREGTTGKPIGAFAHWGQGTLVTVSS";
        let segments = annotator.segment(sequence).unwrap();
        assert_eq!(segments.fr1, "QVQLVQSGAEVKRPGSSVTVSCKAS");
        assert_eq!(segments.cdr1, "GGSFSTYA");
        assert_eq!(segments.cdr3, "AREGTTGKPIGAFAH");
        assert_eq!(segments.fr4, "WGQGTLVTVSS");
        assert!(segments.prefix.is_empty());
        assert!(segments.postfix.is_empty());
    }

    #[test]
    fn test_number_with_both_flanking() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let prefix = "AAAAAA";
        let suffix = "AAAAAAA";
        let sequence = format!("{prefix}{FULL_IGH}{suffix}");
        let result = annotator.number(&sequence).unwrap();
        assert_eq!(result.chain, Chain::IGH);
        assert_eq!(result.query_start, prefix.len());
        assert_eq!(result.query_end, prefix.len() + FULL_IGH.len() - 1);
        assert_eq!(result.positions.len(), FULL_IGH.len());
    }

    #[test]
    fn residues_skip_the_flanking_residues() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let sequence = format!("MGWSCIILFLVATATGVHSX{FULL_IGH}AAAAAAA");
        let flanked = annotator.number(&sequence).unwrap();
        let bare = annotator.number(FULL_IGH).unwrap();
        let got: Vec<_> = flanked.residues(&sequence).unwrap().collect();
        let expected: Vec<_> = bare.residues(FULL_IGH).unwrap().collect();
        assert_eq!(got, expected);
    }

    // Issue #58: residues the aligner leaves out were dropped instead of landing in prefix/postfix.
    #[test]
    fn segment_puts_flanking_residues_in_prefix_and_postfix() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let sequence = "AAAAAQVQLQESGGGLVQPGGSLRLSCAASGFTFSNYKMNWVRQAPGKGLEWVSDISQSGASISYTGSVKGRFTISRDNAKNTLYLQMNSLKPEDTAVYYCARCPAPFTRDCFDVTSTTYAYRGQGTQVTVSSHHHHHHEPEA";
        let s = annotator.segment(sequence).unwrap();
        assert_eq!(s.prefix, "AAAAA");
        assert_eq!(s.postfix, "HHHHHHEPEA");
        assert_eq!(s.fr4, "RGQGTQVTVSS");
        let rebuilt = [
            &s.prefix, &s.fr1, &s.cdr1, &s.fr2, &s.cdr2, &s.fr3, &s.cdr3, &s.fr4, &s.postfix,
        ]
        .map(String::as_str)
        .concat();
        assert_eq!(rebuilt, sequence);
    }

    #[test]
    fn a_numbering_needs_the_sequence_it_numbered() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        let result = annotator.number(&format!("AAAAAA{FULL_IGH}")).unwrap();
        assert!(result.residues(FULL_IGH).is_err());
        assert!(result.segment(FULL_IGH).is_err());
    }

    /// Truncated but productive camel VHH reads from the Observed Antibody Space (Li et al. 2017,
    /// bactrian camel, run SRR3544217). Each aligns such that a Kabat heavy CDR1 or CDR3 collapses to
    /// a single residue, which asks `number_with_rules` to delete every base position but one. Three
    /// Kabat `deletion_order` tables were one entry short of that and sliced out of bounds, so these
    /// panicked at `numbering.rs:175` under Kabat while numbering fine under IMGT.
    const TRUNCATED_VHH_READS: &[(&str, &str)] = &[
        (
            "CDR1",
            "GWFRQAPGKEREGGAYIYTSDGIARYSDSVKGRFTISVDGVKKILFLQMNELKAEDTATYYCASTGRSNDCGPAQKLLLHSARGGRDFGIWGQGTQVTVS",
        ),
        (
            "CDR3",
            "QLVESGGGLVQPGGSLRLSCAATGFTFSNNWMHWVRQAPGKGLEWVASISRSGGNTDYADSVKGRFTISRDNAKNTLYLHLNSLKPEDTAMYYCTNWGQGTQVTVS",
        ),
        (
            "CDR1",
            "GWFRQAPGKEREGVAFISSEGAPTYADSVQGRFTISRNVLPERLSLQMTRLKAEDTAMYYCALDPSWDGRRIVLHGTFAAWECPREERQAFGVWGLGTQVTVS",
        ),
        (
            "CDR3",
            "QLVESGGGLVQPGGSLRLSCAASGLTFSSHAMSWVRQAPGKGLEWVSGITGGGTSYYADPVKGRFTISRDNAKNSVYLQLNSLKAEDSAMYYCAKWGQGTQVTVS",
        ),
        (
            "CDR1",
            "TWVRQAPGKGLEWVSTINSGGDSTYYADSVKGRFTISQDSAKNILYLQMRSLKPEDTAMYYCAARSVGWCPLFEHWLGKRAYTPGGYFANWGQGTQVTVS",
        ),
        (
            "CDR1",
            "GWFRQAPGKEREGVAVIHKNIYVASNTPGAVFYADSVKGRFTISRDSAKNTLYLQMNSLKPEDAAMYSCAADSRYASCGWLLDRFRDFAYRGQGTQVTVS",
        ),
    ];

    #[test]
    fn numbers_truncated_reads_under_kabat() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::Kabat, None).unwrap();

        for (region, sequence) in TRUNCATED_VHH_READS {
            let result = annotator
                .number(sequence)
                .unwrap_or_else(|err| panic!("{region} read failed to number: {err}"));

            assert_eq!(result.scheme, Scheme::Kabat);
            assert_eq!(
                result.positions.len(),
                result.query_end - result.query_start + 1,
                "{region} read got {} positions for {} aligned residues",
                result.positions.len(),
                result.query_end - result.query_start + 1,
            );
        }
    }

    #[test]
    fn numbers_truncated_reads_under_imgt_too() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        for (region, sequence) in TRUNCATED_VHH_READS {
            annotator
                .number(sequence)
                .unwrap_or_else(|err| panic!("{region} read failed to number under IMGT: {err}"));
        }
    }

    fn imgt_segments(sequence: &str) -> SegmentResult {
        Annotator::new(ANTIBODY_CHAINS, Scheme::IMGT, None)
            .unwrap()
            .segment(sequence)
            .unwrap()
    }

    // Mouse IGHV2-9*02 with G54V, a CDR3 and IGHJ4. IGHV2 has a 7-residue CDR2.
    #[test]
    fn a_variable_cdr2_residue_keeps_fr2_whole() {
        for residue in ["I", "N", "H", "Q", "W", "G"] {
            let sequence = format!(
                "QVQLKESGPGLVAPSQSLSITCTVSGFSLTSYGVHWVRQPPGKGLEWLVV{residue}WAGGSTNYNSALMSRLSISKDNSKSQVFLKMNSLQTDDTAMYYCARDRGYYAMDYWGQGTSVTVSS"
            );
            let segments = imgt_segments(&sequence);
            assert_eq!(segments.fr2, "VHWVRQPPGKGLEWLVV", "{residue}");
            assert_eq!(segments.cdr2, format!("{residue}WAGGST"), "{residue}");
        }
    }

    /// The only heavy chains in `fixtures/validation/ab_H_imgt.csv` with a real FR2 deletion,
    /// with ANARCI's IMGT numbering of FR2 (39-55). 5gjs_H has the same sequence as 5gjt_H.
    const FR2_DELETION_HEAVY_CHAINS: &[(&str, &str, &str)] = &[
        (
            "5gjt_H",
            "QVQLQESGPGLVKPSETLSLTCSVSGASISSYYWIWIRQPGKGLEWIGRFYTSGSPNYNPSLRSRVTMSVDTSKNQFSLKLTSVTAADTAVYYCAREEHITFGGVIVRYWGQGTLVTVSP",
            "39W 40I 41W 42I 43R 44Q 46P 47G 48K 49G 50L 51E 52W 53I 54G 55R",
        ),
        (
            "1mfe_H",
            "EVQVQQSGTVLARPGASVKMSCKASGYTFTNYWMHWIKQRPGGLEWIGAIYPGNSATFYNHKFRAKTKLTAVTSTITAYMELSSLTNEDSAVYYCTRGGHGYYGDYWGQGASLTVSS",
            "39M 40H 41W 42I 43K 44Q 45R 46P 47G 49G 50L 51E 52W 53I 54G 55A",
        ),
        (
            "1yc8_B",
            "VQLVESGGGSVQAGGSLRLSCAVSGSTYSPCTTGWVRQAPGGLEWVSSISSPGTIYYQDSVKGRFTISRDNAKNTVYLQMNSLQREDTGMYYCQIQCRSIREYWGQGTQVTVS",
            "39T 40G 41W 42V 43R 44Q 45A 46P 47G 49G 50L 51E 52W 53V 54S 55S",
        ),
    ];

    // Antibody FR2 has a conservation multiplier floor (see `conservation_multiplier_floor` in
    // build.rs), so a gap anywhere in it costs at least as much as at a conserved position. That
    // keeps FR2 whole when CDR2 is mutated, but it also makes the real FR2 deletions in these chains
    // more expensive: 5gjt_H's gap sits at 45, the one antibody FR2 position the floor raised once
    // the occupancy check was dropped. If the floor grows, these deletions are the first to leave
    // FR2 for a neighbouring CDR (at a floor of 5.0, 5gjt_H's moves to CDR1). The IGH validation
    // test would not notice: it asserts a 99% perfect rate, which leaves room for about 20
    // regressions.
    #[test]
    fn a_real_fr2_deletion_stays_in_fr2() {
        let annotator = Annotator::new(&[Chain::IGH], Scheme::IMGT, None).unwrap();
        for (header, sequence, expected_fr2) in FR2_DELETION_HEAVY_CHAINS {
            let result = annotator.number(sequence).unwrap();
            let fr2 = result
                .residues(sequence)
                .unwrap()
                .filter(|(position, _)| (39..=55).contains(&position.number))
                .map(|(position, residue)| format!("{position}{residue}"))
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(fr2, *expected_fr2, "{header}");
        }
    }

    // Human IGKV1-39*01 and IGKJ1 with an extra S in FR1
    #[test]
    fn an_extra_fr1_residue_keeps_residue_1() {
        let segments = imgt_segments(
            "DIQMTQSPSSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPWTFGQGTKVEIK",
        );
        assert_eq!(segments.prefix, "");
        assert_eq!(segments.fr1, "DIQMTQSPSSSLSASVGDRVTITCRAS");
    }

    // Alpaca IGHV3-3*01 up to C104; the FR4 that follows each CDR3 lacks two J residues.
    const VHH_TO_CDR3: &str = "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYC";
    const SHORT_FR4: &str = "WGQGTVSS";

    #[test]
    fn a_tag_after_a_short_fr4_stays_out_of_the_domain() {
        let cdr3 = "AASGYYSGTSYGPSAS";
        let segments = imgt_segments(&format!("{VHH_TO_CDR3}{cdr3}{SHORT_FR4}GGGGSHHHHHH"));
        assert_eq!(segments.cdr3, cdr3);
        assert!(segments.fr4.starts_with("WGQG"), "{}", segments.fr4);
        assert!(segments.postfix.ends_with("GGGGSHHHHHH"));
    }

    #[test]
    fn a_long_cdr3_before_a_tail_keeps_its_fr4() {
        let cdr3 = "AADPTRGLSYSGQWERPDYAS";
        let segments = imgt_segments(&format!(
            "{VHH_TO_CDR3}{cdr3}{SHORT_FR4}{LINKER}{KAPPA_CONSTANT}"
        ));
        assert_eq!(segments.cdr3, cdr3);
        assert!(segments.fr4.starts_with("WGQG"), "{}", segments.fr4);
    }
}

#[cfg(all(test, feature = "anarcii"))]
mod nat_device_tests {
    use super::*;

    const HEAVY: &str = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYGISWVRQAPGQGLEWMGWISAYNGNTNYAQKLQGRVTMTTDTSTSTAYMELRSLRSDDTAVYYCARDYYGSGSYYFDYWGQGTLVTVSS";

    fn annotator(method: &str) -> Result<Annotator> {
        Annotator::from_names_with_method(["ig"], "imgt", Some(0.0), method.parse()?)
    }

    #[test]
    fn the_nat_methods_parse_in_any_case() {
        assert_eq!("nat".parse::<Method>().unwrap(), Method::Nat);
        assert_eq!("nat:cpu".parse::<Method>().unwrap(), Method::NatCpu);
        assert_eq!("NAT:GPU".parse::<Method>().unwrap(), Method::NatGpu);
        assert_eq!(Method::NatCpu.name(), "nat:cpu");
        assert!(Method::NatGpu.is_nat() && !Method::Alignment.is_nat());
    }

    #[test]
    fn the_gpu_suffix_parses_on_the_model_methods_and_only_selects_the_gpu() {
        for family in [
            "anarcii_antibody",
            "anarcii_antibody_speed",
            "anarcii_tcr",
            "anarcii_tcr_speed",
            "anarcii_vnar",
            "burn_antibody",
            "burn_antibody_speed",
            "burn_tcr",
            "burn_tcr_speed",
            "burn_vnar",
        ] {
            let cpu: Method = family.parse().unwrap();
            let gpu: Method = format!("{family}:GPU").parse().unwrap();
            assert_ne!(cpu, gpu);
            assert!(gpu.is_gpu_model() && !cpu.is_gpu_model());
            assert_eq!(gpu.on_cpu(), cpu);
            assert_eq!(gpu.name(), format!("{family}:gpu"));
            assert_eq!(gpu.model_kind(), cpu.model_kind());
            assert_eq!(gpu.uses_anarcii_rules(), cpu.uses_anarcii_rules());
            assert_eq!(cpu.model_device(), crate::nat::NatDevice::Cpu);
            assert_eq!(gpu.model_device(), crate::nat::NatDevice::Gpu);
        }
    }

    #[test]
    fn a_gpu_model_method_is_an_error_up_front_exactly_when_there_is_no_gpu() {
        match (crate::nat::gpu_status(), annotator("anarcii_antibody:gpu")) {
            (Ok(()), Ok(_)) => {}
            (Err(_), Err(Error::DeviceUnavailable { method, .. })) => {
                assert_eq!(method, Method::AnarciiAntibodyGpu);
            }
            (status, built) => panic!("GPU status {status:?}, building gave {:?}", built.err()),
        }
    }

    #[test]
    fn a_polars_expression_refuses_every_gpu_model_method() {
        let plain = annotator("anarcii_antibody").unwrap().for_polars().unwrap();
        assert_eq!(plain.method, Method::AnarciiAntibody);
        // Built by hand, so the check does not depend on this machine having a GPU
        let mut gpu = annotator("anarcii_antibody").unwrap();
        gpu.method = Method::AnarciiAntibodyGpu;
        let error = gpu.for_polars().err().expect("an error");
        assert_eq!(error.kind(), "device_unavailable");
        let message = error.to_string();
        assert!(message.contains("anarcii_antibody:gpu"), "{message}");
        assert!(message.contains("Polars"), "{message}");
    }

    #[test]
    fn nat_cpu_and_plain_nat_always_build_and_number() {
        for method in ["nat", "nat:cpu"] {
            let result = annotator(method).unwrap().number(HEAVY).unwrap();
            assert_eq!(result.chain, Chain::IGH, "{method}");
        }
    }

    #[test]
    fn nat_gpu_is_an_error_up_front_exactly_when_there_is_no_gpu() {
        match (crate::nat::gpu_status(), annotator("nat:gpu")) {
            (Ok(()), Ok(annotator)) => {
                assert_eq!(annotator.number(HEAVY).unwrap().chain, Chain::IGH);
            }
            (
                Err(reason),
                Err(Error::DeviceUnavailable {
                    method,
                    reason: got,
                }),
            ) => {
                assert_eq!(method, Method::NatGpu);
                assert_eq!(&got, reason);
            }
            (status, built) => panic!(
                "GPU status {status:?} but building nat:gpu gave {:?}",
                built.map(|_| ())
            ),
        }
    }

    #[test]
    fn a_polars_expression_runs_plain_nat_on_the_cpu_and_leaves_the_rest_alone() {
        let nat = annotator("nat").unwrap().for_polars().unwrap();
        assert_eq!(nat.method, Method::NatCpu);
        let cpu = annotator("nat:cpu").unwrap().for_polars().unwrap();
        assert_eq!(cpu.method, Method::NatCpu);
        let alignment = annotator("alignment").unwrap().for_polars().unwrap();
        assert_eq!(alignment.method, Method::Alignment);
    }

    #[test]
    fn a_polars_expression_refuses_nat_gpu_whether_or_not_a_gpu_exists() {
        // Built by hand, so the check does not depend on this machine having a GPU
        let mut gpu = annotator("nat").unwrap();
        gpu.method = Method::NatGpu;
        let error = gpu.for_polars().err().expect("an error");
        assert_eq!(error.kind(), "device_unavailable");
        let message = error.to_string();
        assert!(
            message.contains("nat:gpu") && message.contains("Polars"),
            "{message}"
        );
    }

    #[test]
    fn plain_nat_is_on_the_cpu_and_only_nat_gpu_is_on_the_gpu() {
        use crate::nat::NatDevice;
        assert_eq!(Method::Nat.model_device(), NatDevice::Cpu);
        assert_eq!(Method::NatCpu.model_device(), NatDevice::Cpu);
        assert_eq!(Method::NatGpu.model_device(), NatDevice::Gpu);
    }

    #[test]
    fn the_gpu_and_the_cpu_number_alike() {
        if crate::nat::gpu_status().is_err() {
            return;
        }
        let cpu = annotator("nat:cpu").unwrap();
        let gpu = annotator("nat:gpu").unwrap();
        let (a, b) = (cpu.number(HEAVY).unwrap(), gpu.number(HEAVY).unwrap());
        assert_eq!(a.positions, b.positions);
        assert!(
            (a.confidence - b.confidence).abs() < 1e-3,
            "{} vs {}",
            a.confidence,
            b.confidence
        );
    }
}
