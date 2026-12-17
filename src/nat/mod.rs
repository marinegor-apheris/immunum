//! The single-pass numbering model: one encoder pass per sequence, every residue and two
//! tail slots classified at once, and the numbering read off with a Viterbi pass that
//! forbids the IMGT numbers from going backwards.
//!
//! This is the non-autoregressive redesign of the [`anarcii`](crate::anarcii) backend: the
//! autoregressive decoder and its roughly hundred and thirty sequential steps are gone, and
//! what replaces them is a linear head over the encoder's states plus a dynamic program. The
//! model calls its own chain on a dedicated slot, and the chains the caller already knows —
//! the chains an [`Annotator`](crate::Annotator) was built with — are infilled as a
//! restriction on that call, so the model can never disagree with the caller's chain
//! identification.
//!
//! - [`model`] is the network: the ANARCII encoder reused verbatim and the linear head.
//! - [`weights`] fills it from the embedded checkpoint.
//! - [`decode`] runs the single pass, the chain and species calls and the Viterbi.
//!
//! The per-position labels, the chain letters and the species share one vocabulary, and the
//! two tail slots are two extra input tokens whose head rows carry the chain and species
//! calls. A checkpoint is written by `scripts/train_nat.py`; its format is the same manifest
//! plus raw float32 blob the ANARCII checkpoints use.

mod decode;
pub(crate) mod window;
pub(crate) use decode::{time_end_to_end, time_forward, window_scores};
mod model;
mod weights;
pub(crate) use weights::{device_of, gpu_status, max_residues, NatDevice};

use crate::types::Chain;

/// The four special tokens, shared with the ANARCII vocabularies. `<PAD>` and `<SOS>`
/// are part of the label table the checkpoint scores but label nothing at inference,
/// so only the tests name them.
#[cfg(test)]
pub(crate) const PAD: u16 = 0;
#[cfg(test)]
pub(crate) const SOS: u16 = 1;
pub(crate) const EOS: u16 = 2;
pub(crate) const SKIP: u16 = 3;

/// The first id of the IMGT positions: position `p` has id `POSITIONS + p - 1`.
pub(crate) const POSITIONS: u16 = 4;
/// The last id of the IMGT positions, position 128.
pub(crate) const LAST_POSITION: u16 = 131;
/// The id of the insertion token, whose runs post-processing expands into IMGT's
/// 111.1-style labels.
pub(crate) const INSERTION: u16 = 132;

/// The first id of the chain letters: H, L, K, then the TCR letters A, B, G, D.
pub(crate) const CHAIN_LETTERS: u16 = 133;
/// The last id of the chain letters.
pub(crate) const LAST_CHAIN_LETTER: u16 = 139;

/// The first id of the species tokens.
pub(crate) const SPECIES_TOKENS: u16 = 140;
/// The last id of the species tokens. The species call reads its row through
/// [`SPECIES_NAMES`], so only the tests name the bound.
#[cfg(test)]
pub(crate) const LAST_SPECIES: u16 = 147;

/// The output vocabulary: every label, chain letter and species token in one set, which the
/// head scores at every position.
pub(crate) const OUTPUT_VOCAB: usize = 148;

/// The two extra input tokens behind the residues: their head rows carry the chain and the
/// species call, the way a `[CLS]` token carries a classification.
pub(crate) const CHAIN_SLOT: u16 = 25;
pub(crate) const SPECIES_SLOT: u16 = 26;

/// The input vocabulary: the residues and specials plus the two slots.
pub(crate) const INPUT_VOCAB: usize = 27;

/// The species the model can call, at ids [`SPECIES_TOKENS`], and one for everything the
/// corpus could not name. The list is closed so the vocabulary is fixed at compile time;
/// species beyond it train as `Unknown`, and stay that way until the corpus names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Species {
    Unknown,
    Human,
    Mouse,
    Rabbit,
    Rat,
    Rhesus,
    Camel,
    Shark,
}

/// Every species in id order: [`Species::from_id`] and the species call read the
/// species-call row through this list.
pub(crate) const SPECIES_NAMES: [Species; 8] = [
    Species::Unknown,
    Species::Human,
    Species::Mouse,
    Species::Rabbit,
    Species::Rat,
    Species::Rhesus,
    Species::Camel,
    Species::Shark,
];

impl Species {
    /// The species of a species-token id, `None` past the vocabulary. The inference
    /// path reads its rows through [`SPECIES_NAMES`] instead, so only the tests name
    /// this; it stays for when the annotator grows a species field.
    #[cfg(test)]
    pub(crate) fn from_id(id: u16) -> Option<Self> {
        usize::from(id)
            .checked_sub(usize::from(SPECIES_TOKENS))
            .and_then(|index| SPECIES_NAMES.get(index).copied())
    }

    /// The species-token id of this species.
    pub(crate) fn id(self) -> u16 {
        SPECIES_TOKENS
            + SPECIES_NAMES
                .iter()
                .position(|&species| species == self)
                .expect("the species belongs to the vocabulary") as u16
    }

    /// The name the corpus metadata writes, and what the output reports. The
    /// annotator's result has no species field yet, so only the tests read it.
    #[cfg(test)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Human => "human",
            Self::Mouse => "mouse",
            Self::Rabbit => "rabbit",
            Self::Rat => "rat",
            Self::Rhesus => "rhesus",
            Self::Camel => "camel",
            Self::Shark => "shark",
        }
    }

    /// The species token of a corpus metadata name, `Unknown` for a name outside the
    /// vocabulary. The training script does the same mapping when it labels the
    /// species slot; this is its Rust half, for when the annotator grows a species
    /// field.
    #[cfg(test)]
    pub(crate) fn from_name(name: &str) -> Self {
        SPECIES_NAMES
            .iter()
            .copied()
            .find(|species| species.name() == name)
            .unwrap_or(Self::Unknown)
    }
}

/// The id of a chain letter in the NAT vocabulary, and the letter back.
///
/// The antibody letters keep the ids the ANARCII antibody vocabulary gives them, so a NAT
/// output over an antibody chain needs no translation; the TCR letters continue after them,
/// where the ANARCII antibody vocabulary ends.
fn chain_id(chain: Chain) -> u16 {
    match chain {
        Chain::IGH => 133,
        Chain::IGL => 134,
        Chain::IGK => 135,
        Chain::TRA => 136,
        Chain::TRB => 137,
        Chain::TRG => 138,
        Chain::TRD => 139,
    }
}

/// The chain of a chain-letter id in the NAT vocabulary, `None` for any other id.
fn chain_of_id(id: u16) -> Option<Chain> {
    match id {
        133 => Some(Chain::IGH),
        134 => Some(Chain::IGL),
        135 => Some(Chain::IGK),
        136 => Some(Chain::TRA),
        137 => Some(Chain::TRB),
        138 => Some(Chain::TRG),
        139 => Some(Chain::TRD),
        _ => None,
    }
}

/// What the caller tells the model it already knows.
///
/// An empty `allowed_chains` leaves the chain call free. A chain list restricts it to those
/// chains, which is how the annotator's chain identification is infilled: the chains the
/// annotator was built with become the only chain calls the model can make. A chain the
/// model would have called on its own becomes an error further down, the same as an
/// alignment against the wrong consensus, and never a wrong numbering.
#[derive(Debug, Clone, Default)]
pub(crate) struct NatOptions {
    /// The chains the model may call; empty for every chain it knows.
    pub allowed_chains: Vec<Chain>,
    /// The species the model may call; `None` for every species it knows.
    pub allowed_species: Option<Vec<Species>>,
    /// The device the model runs on.
    pub device: NatDevice,
}

/// A sequence the single-pass model numbered, with the species it called.
#[derive(Debug, PartialEq)]
pub(crate) struct NatNumbering {
    /// The numbering: the chain the model called, the score, the span and the states.
    pub inner: crate::anarcii::ModelNumbering,
    /// The species the model called from its tail slot.
    pub species: Species,
}

/// Number `sequence` with the single-pass model, or say why it couldn't.
///
/// Like the [`align`](crate::anarcii::align) of the ANARCII backend, this applies no rule of
/// its own on the score: the score is reported, and the annotator compares the confidence it
/// gives with its own minimum.
pub(crate) fn align(sequence: &str, options: &NatOptions) -> Result<NatNumbering, Failure> {
    decode::align(sequence, options)
}

/// [`align`] for many sequences at once, decoded together in padded batches: one result per
/// sequence, in order, each what `align` gives for that sequence alone.
pub(crate) fn align_many(
    sequences: &[&str],
    options: &NatOptions,
) -> Vec<Result<NatNumbering, Failure>> {
    decode::align_many(sequences, options)
}

/// The post-processing's account of a sequence the model couldn't number, shared with the
/// ANARCII backend.
pub(crate) use crate::anarcii::Failure;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_species_ids_round_trip() {
        for (index, &species) in SPECIES_NAMES.iter().enumerate() {
            let id = SPECIES_TOKENS + index as u16;
            assert_eq!(Species::from_id(id), Some(species));
            assert_eq!(species.id(), id);
        }
        assert_eq!(Species::from_id(SPECIES_TOKENS - 1), None);
        assert_eq!(Species::from_id(LAST_SPECIES + 1), None);
    }

    #[test]
    fn the_species_names_match_the_corpus_metadata() {
        for name in [
            "human", "mouse", "rabbit", "rat", "rhesus", "camel", "shark",
        ] {
            let species = Species::from_name(name);
            assert_eq!(species.name(), name);
            assert_ne!(species, Species::Unknown);
        }
        // Anything the corpus could not name, including a renamed variant of a known
        // species, is unknown.
        assert_eq!(Species::from_name("mouse_C57BL/6"), Species::Unknown);
        assert_eq!(Species::from_name("alpaca"), Species::Unknown);
        assert_eq!(Species::from_name(""), Species::Unknown);
    }

    #[test]
    fn the_chain_ids_cover_every_chain() {
        for chain in [
            Chain::IGH,
            Chain::IGK,
            Chain::IGL,
            Chain::TRA,
            Chain::TRB,
            Chain::TRG,
            Chain::TRD,
        ] {
            assert_eq!(chain_of_id(chain_id(chain)), Some(chain));
        }
        assert_eq!(chain_of_id(132), None);
        assert_eq!(chain_of_id(140), None);
    }

    #[test]
    fn the_chain_ids_keep_the_antibody_vocabulary() {
        // The antibody letters sit where the ANARCII antibody vocabulary has them, so its
        // post-processing reads a NAT chain call unchanged.
        assert_eq!(
            (
                chain_id(Chain::IGH),
                chain_id(Chain::IGL),
                chain_id(Chain::IGK)
            ),
            (133, 134, 135)
        );
        // The TCR letters continue after them.
        assert_eq!(
            (
                chain_id(Chain::TRA),
                chain_id(Chain::TRB),
                chain_id(Chain::TRG),
                chain_id(Chain::TRD)
            ),
            (136, 137, 138, 139)
        );
    }

    #[test]
    fn the_vocabulary_constants_match_the_checkpoint() {
        // The embedded checkpoint's head is [128, OUTPUT_VOCAB]; the loader asserts the
        // manifest against these constants, and this pins the spec table.
        assert_eq!((PAD, SOS, EOS, SKIP), (0, 1, 2, 3));
        assert_eq!(POSITIONS, 4);
        assert_eq!(LAST_POSITION, 131);
        assert_eq!(INSERTION, 132);
        assert_eq!(CHAIN_LETTERS, 133);
        assert_eq!(LAST_CHAIN_LETTER, 139);
        assert_eq!(SPECIES_TOKENS, 140);
        assert_eq!(LAST_SPECIES, 147);
        assert_eq!(OUTPUT_VOCAB, 148);
        assert_eq!(INPUT_VOCAB, 27);
    }
}
