//! Scoring matrices for sequence alignment

#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::alignment::AlignedPosition;
use crate::types::Chain;
use serde::{Deserialize, Serialize};

/// Default score for unknown amino acids
const DEFAULT_SCORE: f32 = -4.0;

/// A position-specific scoring matrix for a chain type
#[cfg_attr(feature = "python", pyclass(get_all))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoringMatrix {
    /// Scoring data for each position
    pub positions: Vec<PositionScores>,
}

/// Scores and gap penalties for a single position
#[cfg_attr(feature = "python", pyclass(get_all))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionScores {
    /// IMGT position number
    pub position: u8,
    /// Scores indexed by (amino_acid_byte - b'A'), 26 slots for A-Z
    /// Non-amino-acid letters default to DEFAULT_SCORE
    pub scores: [f32; 26],
    /// Penalty for gap in query sequence (skipping this consensus position)
    pub gap_penalty: f32,
    /// Penalty for gap in consensus (insertion in query at this position)
    pub insertion_penalty: f32,
    /// Best possible score at this position (max of all amino acid scores)
    pub max_score: f32,
    /// Whether this position counts toward the confidence score (occupancy > 0.5)
    pub counts_for_confidence: bool,
}

impl PositionScores {
    /// Get score for an amino acid byte (must be uppercase A-Z)
    #[inline(always)]
    pub fn score_for(&self, aa: u8) -> f32 {
        let idx = aa.wrapping_sub(b'A') as usize;
        if idx < 26 {
            self.scores[idx]
        } else {
            DEFAULT_SCORE
        }
    }
}

impl ScoringMatrix {
    /// The confidence an alignment would report for a numbering that something else produced:
    /// the same sum, over the same positions, divided by the same maximum. `states` holds one
    /// state per residue of `residues` (an IMGT position, or an insertion); each position
    /// between the first and the last numbered one that no residue takes counts as a gap in the
    /// query, and a position that counts for confidence adds the matrix's score for its residue
    /// (or the gap penalty) to the sum and its maximum to the denominator. A numbering is
    /// scored against the consensus, so the model's own score does not enter.
    pub(crate) fn numbering_confidence(&self, residues: &[u8], states: &[AlignedPosition]) -> f32 {
        let mut by_position: [Option<&PositionScores>; 256] = [None; 256];
        for position in &self.positions {
            by_position[usize::from(position.position)] = Some(position);
        }
        let (mut score, mut maximum) = (0.0f32, 0.0f32);
        let mut previous: Option<u8> = None;
        for (state, residue) in states.iter().zip(residues) {
            let AlignedPosition::Aligned(position) = *state else {
                continue;
            };
            if let Some(last) = previous {
                for skipped in last.saturating_add(1)..position {
                    if let Some(skipped) =
                        by_position[usize::from(skipped)].filter(|p| p.counts_for_confidence)
                    {
                        score += skipped.gap_penalty;
                        maximum += skipped.max_score;
                    }
                }
            }
            if let Some(scores) =
                by_position[usize::from(position)].filter(|p| p.counts_for_confidence)
            {
                score += scores.score_for(residue.to_ascii_uppercase());
                maximum += scores.max_score;
            }
            previous = Some(position);
        }
        if maximum > 0.0 {
            (score / maximum).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// The built-in scoring matrix for a chain type
    pub fn load(chain: Chain) -> Self {
        let json = match chain {
            Chain::IGH => include_str!(concat!(env!("OUT_DIR"), "/matrices/IGH.json")),
            Chain::IGK => include_str!(concat!(env!("OUT_DIR"), "/matrices/IGK.json")),
            Chain::IGL => include_str!(concat!(env!("OUT_DIR"), "/matrices/IGL.json")),
            Chain::TRA => include_str!(concat!(env!("OUT_DIR"), "/matrices/TRA.json")),
            Chain::TRB => include_str!(concat!(env!("OUT_DIR"), "/matrices/TRB.json")),
            Chain::TRG => include_str!(concat!(env!("OUT_DIR"), "/matrices/TRG.json")),
            Chain::TRD => include_str!(concat!(env!("OUT_DIR"), "/matrices/TRD.json")),
        };
        // The matrices are generated at build time; one that doesn't parse is a build bug, which
        // `test_load_all_matrices` catches
        serde_json::from_str(json).expect("built-in scoring matrix parses")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_numbering_scored_against_the_matrix_has_the_alignments_confidence() {
        use crate::alignment::align;
        let heavy = "QVTLKESGPTLVKPTQTLTLTCTFSGFSLRTSRVGVSWIRQPPGKALEWLAHIYWDDDKRYNPSLKSRLTISKDTSKNQVVLTMTNMDPVDTATYYCARRGFYGRKYEVNHFDYWGQGTTVTVSS";
        let kappa = "DIVMTQSPDSLAVSLGERATINCKSSQSVLYSSNSKNYLAWYQDKPGQPPKLLIYWASTRESGVPDRFSGSGSGTDFTLTISSLQAEDVAVYYCQQYYSTPYSFGQGTKLEIK";
        let odd = "IVLTQSPAIMSASLGEEITLTCSASSSVNYMHWYQQKSGTSPKLLIYTTSNLASGVPSRFSGSGSGTFYSLTISSVEAEDAADYYCHQWSSYPTFGGGTKLEIK";
        for (chain, sequence) in [
            (Chain::IGH, heavy),
            (Chain::IGK, kappa),
            (Chain::IGH, kappa),
            (Chain::IGK, odd),
        ] {
            // Flanks too: they are insertions and add nothing.
            let query = format!("GSGS{sequence}AAAA");
            let matrix = ScoringMatrix::load(chain);
            let alignment = align(&query, &matrix.positions, None);
            let expected =
                (alignment.confidence_score / alignment.max_confidence_score).clamp(0.0, 1.0);
            let got = matrix.numbering_confidence(query.as_bytes(), &alignment.positions);
            assert!(
                (got - expected).abs() < 1e-5,
                "{chain:?}: {got} vs {expected}"
            );
        }
    }

    #[test]
    fn test_load_igh_matrix() {
        let matrix = ScoringMatrix::load(Chain::IGH);
        assert!(!matrix.positions.is_empty());
        assert!(matrix.positions.len() > 100);
    }

    #[test]
    fn test_load_all_matrices() {
        // Test that all chain matrices can be loaded
        for chain in [
            Chain::IGH,
            Chain::IGK,
            Chain::IGL,
            Chain::TRA,
            Chain::TRB,
            Chain::TRG,
            Chain::TRD,
        ] {
            let matrix = ScoringMatrix::load(chain);
            assert!(!matrix.positions.is_empty());
        }
    }

    #[test]
    fn test_gap_penalties() {
        let matrix = ScoringMatrix::load(Chain::IGH);

        // All positions should have gap penalties
        for pos in &matrix.positions {
            assert!(
                pos.gap_penalty <= 0.0,
                "Gap in query penalty should be non-positive,"
            );
            assert!(
                pos.insertion_penalty < 0.0,
                "Gap in consensus penalty should be negative"
            );
        }
    }

    #[test]
    fn test_scores_reasonable() {
        let matrix = ScoringMatrix::load(Chain::IGH);

        // Check that scores are in reasonable range: BLOSUM62 is roughly -4 to 11, plus the J motif
        // bonus in build.rs, which lifts Trp at IGH 118 to 19
        for pos in &matrix.positions {
            for (i, &score) in pos.scores.iter().enumerate() {
                let aa = (b'A' + i as u8) as char;
                assert!(
                    (-10.0..=19.0).contains(&score),
                    "Score for {} at position {} is out of range: {}",
                    aa,
                    pos.position,
                    score
                );
            }
        }
    }
}
