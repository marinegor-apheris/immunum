//! The two vocabularies of the model: what it reads and what it writes.
//!
//! Both vocabularies start with the special tokens `<PAD>`, `<SOS>`, `<EOS>` and `<SKIP>` at
//! ids 0 to 3. The input vocabulary (the reference's `protein_antibody`) continues with the
//! upper case residues of `acdefghiklmnpqrstvwXy` at ids 4 to 24, so `X` sits at 23 and `Y`
//! at 24. The output vocabulary (the reference's `number_antibody`) continues with the IMGT
//! positions 1 to 128 at ids 4 to 131, then the insertion token `X` at 132 and the chain
//! letters `H`, `L`, `K` at 133 to 135.

use crate::types::Chain;

/// The four special tokens, shared by both vocabularies.
pub(crate) const PAD: u16 = 0;
pub(crate) const SOS: u16 = 1;
pub(crate) const EOS: u16 = 2;
pub(crate) const SKIP: u16 = 3;

/// Tokens in each vocabulary: 4 specials, then residues or numbering tokens.
pub(crate) const INPUT_VOCAB_SIZE: usize = 25;
pub(crate) const OUTPUT_VOCAB_SIZE: usize = 136;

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

/// A chain letter of the output vocabulary, at ids 133 to 135.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChainLetter {
    H,
    L,
    K,
}

impl ChainLetter {
    /// The chain letter of an output vocabulary id, `None` for any other id.
    pub(crate) fn from_id(id: u16) -> Option<Self> {
        match id {
            133 => Some(Self::H),
            134 => Some(Self::L),
            135 => Some(Self::K),
            _ => None,
        }
    }

    /// The output vocabulary id of this chain letter.
    #[cfg(test)]
    pub(crate) fn id(self) -> u16 {
        match self {
            Self::H => 133,
            Self::L => 134,
            Self::K => 135,
        }
    }
}

impl From<ChainLetter> for Chain {
    /// `H` numbers a heavy chain, `K` a kappa and `L` a lambda light chain.
    fn from(letter: ChainLetter) -> Self {
        match letter {
            ChainLetter::H => Chain::IGH,
            ChainLetter::K => Chain::IGK,
            ChainLetter::L => Chain::IGL,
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
    /// The chain call: `H`, `L` or `K`.
    Chain(ChainLetter),
}

impl OutputToken {
    /// The token of an output vocabulary id, `None` for an id no token has.
    pub(crate) fn from_id(id: u16) -> Option<Self> {
        match id {
            0..=3 => Some(match id {
                0 => Self::Pad,
                1 => Self::Start,
                2 => Self::End,
                _ => Self::Skip,
            }),
            4..=131 => Some(Self::Position((id - 3) as u8)),
            INSERTION => Some(Self::Insertion),
            _ => ChainLetter::from_id(id).map(Self::Chain),
        }
    }

    /// The output vocabulary id of this token.
    #[cfg(test)]
    pub(crate) fn id(self) -> u16 {
        match self {
            Self::Pad => 0,
            Self::Start => 1,
            Self::End => 2,
            Self::Skip => 3,
            Self::Position(position) => u16::from(position) + 3,
            Self::Insertion => INSERTION,
            Self::Chain(letter) => letter.id(),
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
        for id in 0..OUTPUT_VOCAB_SIZE as u16 {
            let token = OutputToken::from_id(id).expect("every vocabulary id is a token");
            assert_eq!(token.id(), id);
        }
        assert_eq!(OutputToken::from_id(OUTPUT_VOCAB_SIZE as u16), None);
        assert_eq!(OutputToken::from_id(u16::MAX), None);
    }

    #[test]
    fn output_token_ids_match_the_vocabulary() {
        assert_eq!(OutputToken::from_id(4), Some(OutputToken::Position(1)));
        assert_eq!(OutputToken::from_id(131), Some(OutputToken::Position(128)));
        assert_eq!(OutputToken::Position(75).id(), 78);
        assert_eq!(OutputToken::from_id(132), Some(OutputToken::Insertion));
        assert_eq!(
            OutputToken::from_id(133),
            Some(OutputToken::Chain(ChainLetter::H))
        );
        assert_eq!(
            OutputToken::from_id(134),
            Some(OutputToken::Chain(ChainLetter::L))
        );
        assert_eq!(
            OutputToken::from_id(135),
            Some(OutputToken::Chain(ChainLetter::K))
        );
        assert_eq!(OutputToken::Insertion.to_string(), "X");
        assert_eq!(OutputToken::Skip.to_string(), "<SKIP>");
        assert_eq!(OutputToken::Position(9).to_string(), "9");
    }

    #[test]
    fn chain_letters_map_to_chains() {
        assert_eq!(Chain::from(ChainLetter::H), Chain::IGH);
        assert_eq!(Chain::from(ChainLetter::K), Chain::IGK);
        assert_eq!(Chain::from(ChainLetter::L), Chain::IGL);
        assert_eq!(
            OutputToken::from_id(135).and_then(OutputToken::chain),
            Some(Chain::IGK)
        );
        assert_eq!(
            Some(OutputToken::Position(1)).and_then(OutputToken::chain),
            None
        );
    }
}
