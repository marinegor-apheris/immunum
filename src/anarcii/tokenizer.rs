//! The two vocabularies of the models: what they read and what they write.
//!
//! Both vocabularies start with the special tokens `<PAD>`, `<SOS>`, `<EOS>` and `<SKIP>` at
//! ids 0 to 3. The input vocabulary (the reference's `protein_antibody` and `protein_tcr`) is
//! the same for every model and continues with the upper case residues of
//! `acdefghiklmnpqrstvwXy` at ids 4 to 24, so `X` sits at 23 and `Y` at 24.
//!
//! The output vocabulary continues with the IMGT positions 1 to 128 at ids 4 to 131, then the
//! insertion token `X` at 132. The antibody and VNAR vocabularies (`number_antibody`) end with
//! the chain letters `H`, `L`, `K` at 133 to 135; the TCR vocabulary (`number_tcr`) ends with
//! `A`, `B`, `G`, `D` at 133 to 136.

use crate::anarcii::ModelKind;
use crate::types::Chain;

/// The four special tokens, shared by both vocabularies.
pub(crate) const PAD: u16 = 0;
pub(crate) const SOS: u16 = 1;
pub(crate) const EOS: u16 = 2;
pub(crate) const SKIP: u16 = 3;

/// Tokens in each vocabulary: 4 specials, then residues or numbering tokens.
pub(crate) const INPUT_VOCAB_SIZE: usize = 25;

/// The largest output vocabulary, the TCR one.
#[cfg(test)]
pub(crate) const MAX_OUTPUT_VOCAB_SIZE: usize = 137;

/// The residues of the input vocabulary from id 4: the 20 standard amino acids and `X`,
/// upper case, in the reference's order (which puts `X` before `Y`).
const INPUT_RESIDUES: [u8; 21] = *b"ACDEFGHIKLMNPQRSTVWXY";

/// The id of `X` in the input vocabulary: every non-standard residue is encoded as `X`.
const INPUT_X: u16 = 23;

/// The id of the insertion token `X` in the output vocabulary.
pub(crate) const INSERTION: u16 = 132;

/// Encodes `sequence` into input ids: `[<SOS>, residue ids, <EOS>]`, one id per residue with
/// no padding, as the reference bookends every sequence before encoding it.
///
/// The sequence is upper cased first, so lower case input is accepted. The reference's
/// non-standard residues `B O J U Z` and every other byte that is not one of the 20 standard
/// residues all become `X`, where the reference instead rejects the whole sequence.
pub(crate) fn encode(sequence: &str) -> Vec<u16> {
    let mut ids = Vec::with_capacity(sequence.len() + 2);
    ids.push(SOS);
    ids.extend(
        sequence
            .bytes()
            .map(|byte| input_id(byte.to_ascii_uppercase())),
    );
    ids.push(EOS);
    ids
}

/// The input id of an upper-cased residue byte: its place in the vocabulary, or `X`'s for
/// anything that is not one of the 20 standard residues.
fn input_id(byte: u8) -> u16 {
    INPUT_RESIDUES
        .iter()
        .position(|&residue| residue == byte)
        .map_or(INPUT_X, |index| (index as u16) + 4)
}

/// The residue letter of an input id, `X` for every non-standard residue, as the
/// post-processing needs it. The bookend ids never label a residue, but decode to `X` too.
pub(crate) fn residue_letter(id: u16) -> char {
    if (4..=24).contains(&id) {
        INPUT_RESIDUES[usize::from(id) - 4] as char
    } else {
        'X'
    }
}

/// A chain letter of an output vocabulary, at ids 133 on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChainLetter {
    H,
    L,
    K,
    A,
    B,
    G,
    D,
}

impl ChainLetter {
    /// The chain letter of an output vocabulary id, `None` for any other id.
    ///
    /// The antibody and VNAR vocabularies end at `H`, `L`, `K`; the TCR vocabulary at `A`, `B`,
    /// `G`, `D`. This makes `kind` decide what id 133 and the ids after it mean.
    pub(crate) fn from_id(id: u16, kind: ModelKind) -> Option<Self> {
        let letters = if kind.is_tcr() {
            [Self::A, Self::B, Self::G, Self::D].as_slice()
        } else {
            [Self::H, Self::L, Self::K].as_slice()
        };
        id.checked_sub(133)
            .and_then(|index| letters.get(usize::from(index)).copied())
    }

    /// The output vocabulary id of this chain letter.
    #[cfg(test)]
    pub(crate) fn id(self, kind: ModelKind) -> u16 {
        let letters = if kind.is_tcr() {
            [Self::A, Self::B, Self::G, Self::D].as_slice()
        } else {
            [Self::H, Self::L, Self::K].as_slice()
        };
        let index = letters
            .iter()
            .position(|letter| *letter == self)
            .expect("the letter belongs to the vocabulary");
        133 + index as u16
    }
}

impl From<ChainLetter> for Chain {
    /// `H` numbers a heavy chain, `K` a kappa and `L` a lambda light chain; `A`, `B`, `G` and
    /// `D` number the alpha, beta, gamma and delta chains of a TCR.
    fn from(letter: ChainLetter) -> Self {
        match letter {
            ChainLetter::H => Chain::IGH,
            ChainLetter::K => Chain::IGK,
            ChainLetter::L => Chain::IGL,
            ChainLetter::A => Chain::TRA,
            ChainLetter::B => Chain::TRB,
            ChainLetter::G => Chain::TRG,
            ChainLetter::D => Chain::TRD,
        }
    }
}

/// One output token: what the model can write at a decoding step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputToken {
    Pad,
    Start,
    End,
    Skip,
    /// An IMGT position, 1 to 128.
    Position(u8),
    /// The insertion token `X`, which labels a residue whose position comes from the
    /// integers around its run.
    Insertion,
    /// The chain call: `H`, `L`, `K`, or a TCR's `A`, `B`, `G`, `D`.
    Chain(ChainLetter),
}

impl OutputToken {
    /// The token of an output vocabulary id, `None` for an id no token has.
    pub(crate) fn from_id(id: u16, kind: ModelKind) -> Option<Self> {
        match id {
            0..=3 => Some(match id {
                0 => Self::Pad,
                1 => Self::Start,
                2 => Self::End,
                _ => Self::Skip,
            }),
            4..=131 => Some(Self::Position((id - 3) as u8)),
            INSERTION => Some(Self::Insertion),
            _ => ChainLetter::from_id(id, kind).map(Self::Chain),
        }
    }

    /// The output vocabulary id of this token.
    #[cfg(test)]
    pub(crate) fn id(self, kind: ModelKind) -> u16 {
        match self {
            Self::Pad => 0,
            Self::Start => 1,
            Self::End => 2,
            Self::Skip => 3,
            Self::Position(position) => u16::from(position) + 3,
            Self::Insertion => INSERTION,
            Self::Chain(letter) => letter.id(kind),
        }
    }

    /// The chain this token calls, for a `Chain` token.
    pub(crate) fn chain(self) -> Option<Chain> {
        match self {
            Self::Chain(letter) => Some(Chain::from(letter)),
            _ => None,
        }
    }
}

impl std::fmt::Display for OutputToken {
    /// The token as the reference's vocabulary writes it, for error messages that quote it.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pad => write!(f, "<PAD>"),
            Self::Start => write!(f, "<SOS>"),
            Self::End => write!(f, "<EOS>"),
            Self::Skip => write!(f, "<SKIP>"),
            Self::Position(position) => write!(f, "{position}"),
            Self::Insertion => write!(f, "X"),
            Self::Chain(letter) => match letter {
                ChainLetter::H => write!(f, "H"),
                ChainLetter::L => write!(f, "L"),
                ChainLetter::K => write!(f, "K"),
                ChainLetter::A => write!(f, "A"),
                ChainLetter::B => write!(f, "B"),
                ChainLetter::G => write!(f, "G"),
                ChainLetter::D => write!(f, "D"),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_specials_have_the_first_four_ids() {
        assert_eq!((PAD, SOS, EOS, SKIP), (0, 1, 2, 3));
        assert_eq!(INSERTION, 132);
    }

    #[test]
    fn residues_round_trip_through_ids() {
        for (index, &letter) in INPUT_RESIDUES.iter().enumerate() {
            let id = input_id(letter);
            assert_eq!(id, index as u16 + 4, "{letter} at the wrong id");
            assert_eq!(residue_letter(id), letter as char);
        }
        // `X` is second to last, so `Y` takes the last id of the vocabulary.
        assert_eq!(input_id(b'X'), 23);
        assert_eq!(input_id(b'Y'), 24);
    }

    #[test]
    fn non_standard_residues_map_to_x() {
        for &byte in b"BOJUZ" {
            assert_eq!(input_id(byte), input_id(b'X'));
            assert_eq!(residue_letter(input_id(byte)), 'X');
        }
    }

    #[test]
    fn unknown_bytes_map_to_x() {
        for &byte in b"-*0123?@z" {
            assert_eq!(input_id(byte), input_id(b'X'));
        }
    }

    #[test]
    fn lower_case_input_is_upper_cased() {
        assert_eq!(
            encode("acdefghiklmnpqrstvwxy"),
            encode("ACDEFGHIKLMNPQRSTVWXY")
        );
        assert_eq!(encode("aLightChain"), encode("ALIGHTCHAIN"));
    }

    #[test]
    fn sequences_are_bookended() {
        assert_eq!(encode(""), vec![SOS, EOS]);
        assert_eq!(encode("A"), vec![SOS, input_id(b'A'), EOS]);
        let sequence = encode("AYW");
        assert_eq!(sequence.len(), 5);
        assert_eq!(sequence[0], SOS);
        assert_eq!(*sequence.last().expect("bookended"), EOS);
        assert_eq!(residue_letter(sequence[2]), 'Y');
    }

    #[test]
    fn output_tokens_round_trip_every_id() {
        for kind in [
            ModelKind::AntibodyAccuracy,
            ModelKind::AntibodySpeed,
            ModelKind::TcrAccuracy,
            ModelKind::TcrSpeed,
            ModelKind::Vnar,
        ] {
            let size = kind.output_vocab_size();
            assert!(size <= MAX_OUTPUT_VOCAB_SIZE);
            for id in 0..size as u16 {
                let token = OutputToken::from_id(id, kind).expect("every vocabulary id is a token");
                assert_eq!(token.id(kind), id);
            }
            assert_eq!(OutputToken::from_id(size as u16, kind), None);
        }
        assert_eq!(
            OutputToken::from_id(u16::MAX, ModelKind::AntibodyAccuracy),
            None
        );
    }

    #[test]
    fn output_token_ids_match_the_vocabulary() {
        let kind = ModelKind::AntibodyAccuracy;
        assert_eq!(
            OutputToken::from_id(4, kind),
            Some(OutputToken::Position(1))
        );
        assert_eq!(
            OutputToken::from_id(131, kind),
            Some(OutputToken::Position(128))
        );
        assert_eq!(OutputToken::Position(75).id(kind), 78);
        assert_eq!(
            OutputToken::from_id(132, kind),
            Some(OutputToken::Insertion)
        );
        assert_eq!(
            OutputToken::from_id(133, kind),
            Some(OutputToken::Chain(ChainLetter::H))
        );
        assert_eq!(
            OutputToken::from_id(134, kind),
            Some(OutputToken::Chain(ChainLetter::L))
        );
        assert_eq!(
            OutputToken::from_id(135, kind),
            Some(OutputToken::Chain(ChainLetter::K))
        );
        assert_eq!(OutputToken::Insertion.to_string(), "X");
        assert_eq!(OutputToken::Skip.to_string(), "<SKIP>");
        assert_eq!(OutputToken::Position(9).to_string(), "9");
    }

    #[test]
    fn the_tcr_vocabulary_writes_its_own_chain_letters() {
        let kind = ModelKind::TcrAccuracy;
        for (id, letter) in [
            (133, ChainLetter::A),
            (134, ChainLetter::B),
            (135, ChainLetter::G),
            (136, ChainLetter::D),
        ] {
            assert_eq!(
                OutputToken::from_id(id, kind),
                Some(OutputToken::Chain(letter))
            );
            assert_eq!(letter.id(kind), id);
        }
        assert_eq!(OutputToken::from_id(136, ModelKind::AntibodyAccuracy), None);
        assert_eq!(
            OutputToken::from_id(136, ModelKind::TcrSpeed),
            Some(OutputToken::Chain(ChainLetter::D))
        );
    }

    #[test]
    fn chain_letters_map_to_chains() {
        assert_eq!(Chain::from(ChainLetter::H), Chain::IGH);
        assert_eq!(Chain::from(ChainLetter::K), Chain::IGK);
        assert_eq!(Chain::from(ChainLetter::L), Chain::IGL);
        assert_eq!(Chain::from(ChainLetter::A), Chain::TRA);
        assert_eq!(Chain::from(ChainLetter::B), Chain::TRB);
        assert_eq!(Chain::from(ChainLetter::G), Chain::TRG);
        assert_eq!(Chain::from(ChainLetter::D), Chain::TRD);
        assert_eq!(
            OutputToken::from_id(135, ModelKind::AntibodyAccuracy).and_then(OutputToken::chain),
            Some(Chain::IGK)
        );
        assert_eq!(
            OutputToken::from_id(136, ModelKind::TcrAccuracy).and_then(OutputToken::chain),
            Some(Chain::TRD)
        );
        assert_eq!(
            Some(OutputToken::Position(1)).and_then(OutputToken::chain),
            None
        );
    }
}
