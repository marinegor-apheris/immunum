//! Which at most 200 residues of a longer sequence the ANARCII package numbers, and the same
//! choice here.
//!
//! The package reads a bounded context (200 residues). A longer sequence is cut down to one slice
//! before the numbering model runs (`input_data_processing/sequences.py`, `_handle_long_sequences`):
//!
//! 1. A pattern looks for a cysteine, 5 to 25 residues, a tryptophan, 50 to 80 residues and a
//!    second cysteine (the first cysteine, the conserved tryptophan and the second cysteine of a
//!    variable domain), taking up to 40 residues before the first cysteine and up to 160 from it:
//!    one candidate slice per match. The candidates' `C...W...C` stretches are scored by a window
//!    model (the numbering model itself, one decoder step: the top logit of the first token) and
//!    the first candidate scoring over 25, else over 15, wins.
//! 2. With no pattern match or no such score, windows of 90 residues every 3 residues are scored
//!    the same way, the first over 25, else over 15, else the best, wins, and the slice runs from
//!    40 residues before the window's start to 160 after it.
//!
//! The slice is numbered as the whole sequence would have been, and its offset added back.

use std::ops::Range;

use crate::anarcii::decode::first_step_tops;
use crate::anarcii::{ModelKind, MAX_SEQUENCE_LENGTH};
use crate::nat::NatDevice;

/// One match of the package's pattern.
#[derive(Debug, PartialEq)]
pub(crate) struct Match {
    /// The slice the match asks for: up to 40 residues before the pattern and 160 from it
    pub(crate) slice: Range<usize>,
    /// The `C...W...C` stretch the window model scores
    pub(crate) stretch: Range<usize>,
}

/// The end of the `C...W...` part of the pattern at `c` (the residue before the second cysteine),
/// by the same greedy order as the package's regular expression: the longest gaps first.
fn pattern_at(residues: &[u8], c: usize) -> Option<usize> {
    if residues.get(c) != Some(&b'C') {
        return None;
    }
    for first_gap in (5..=25).rev() {
        let w = c + 1 + first_gap;
        if residues.get(w) != Some(&b'W') {
            continue;
        }
        for second_gap in (50..=80).rev() {
            let end = w + 1 + second_gap;
            if residues.get(end) == Some(&b'C') {
                return Some(end);
            }
        }
    }
    None
}

/// Every match of the pattern, as the package's `finditer` finds them: scanning left to right, up
/// to 40 residues are taken before the pattern (as many as fit, fewer when the pattern is nearer),
/// and the scan goes on from just before the second cysteine, so matches may overlap.
pub(crate) fn matches(residues: &[u8]) -> Vec<Match> {
    let n = residues.len();
    let mut found = Vec::new();
    let mut position = 0;
    while position <= n {
        let mut hit = None;
        for take in (0..=40.min(n - position)).rev() {
            let c = position + take;
            if let Some(end) = pattern_at(residues, c) {
                hit = Some((c, end));
                break;
            }
        }
        match hit {
            Some((c, end)) => {
                found.push(Match {
                    slice: position..(c + 160).min(n),
                    stretch: c..end + 1,
                });
                position = end;
            }
            None => position += 1,
        }
    }
    found
}

/// The first index scoring over `threshold`.
fn first_above(scores: &[f32], threshold: f32) -> Option<usize> {
    scores.iter().position(|&score| score > threshold)
}

/// The package's choice among scored windows: the first over 25, else over 15 (an index 0 over 25
/// falls to the second test, which gives 0 again), else the best when `fallback`.
pub(crate) fn pick(scores: &[f32], thresholds: Thresholds, fallback: bool) -> Option<usize> {
    let mut chosen = first_above(scores, thresholds.high);
    if matches!(chosen, None | Some(0)) {
        chosen = first_above(scores, thresholds.low);
    }
    if chosen.is_some() {
        return chosen;
    }
    if !fallback || scores.is_empty() {
        return None;
    }
    let mut best = 0;
    for (index, &score) in scores.iter().enumerate() {
        if score > scores[best] {
            best = index;
        }
    }
    Some(best)
}

/// The two scores the choice of a window turns on: the first window over `high` wins, else the first
/// over `low`. The package's are 25 and 15, on the scale of its model's logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Thresholds {
    pub(crate) high: f32,
    pub(crate) low: f32,
}

/// The slice of `sequence` (longer than the model's context) the package would number, with a
/// window model that scores each of the strings it is given: the candidates' `C...W...C` stretches
/// first, then (without a pattern match, or without a score over `thresholds.low`) the 90-residue
/// windows every 3 residues.
pub(crate) fn slice_by(
    sequence: &str,
    thresholds: Thresholds,
    score: impl Fn(&[&str]) -> Vec<f32>,
) -> Range<usize> {
    let residues = sequence.as_bytes();
    let candidates = matches(residues);
    if !candidates.is_empty() {
        let stretches: Vec<&str> = candidates
            .iter()
            .map(|m| &sequence[m.stretch.clone()])
            .collect();
        let scores = score(&stretches);
        if let Some(winner) = pick(&scores, thresholds, false) {
            return candidates[winner].slice.clone();
        }
    }
    let jump = 3;
    let size = 90;
    let count = residues.len().saturating_sub(size) / jump;
    let windows: Vec<&str> = (0..count)
        .map(|x| &sequence[jump * x..jump * x + size])
        .collect();
    let scores = score(&windows);
    let best = pick(&scores, thresholds, true).unwrap_or(0);
    let start = (best * jump).saturating_sub(40);
    let end = (best * jump + 160).min(residues.len());
    start..end.min(start + MAX_SEQUENCE_LENGTH)
}

/// The slice of `sequence` (longer than the model's context) the package would number, scored by
/// the ANARCII model of `kind` itself.
pub(crate) fn slice_of(sequence: &str, kind: ModelKind, on: NatDevice) -> Range<usize> {
    slice_by(
        sequence,
        Thresholds {
            high: 25.0,
            low: 15.0,
        },
        |strings| first_step_tops(strings, kind, on),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACKAGE: Thresholds = Thresholds {
        high: 25.0,
        low: 15.0,
    };

    #[test]
    fn the_pattern_takes_up_to_40_residues_before_and_160_from_the_cysteine() {
        // 50 filler residues, C, 10, W, 60, C, then filler
        let mut s = "A".repeat(50);
        s.push('C');
        s.push_str(&"A".repeat(10));
        s.push('W');
        s.push_str(&"A".repeat(60));
        s.push('C');
        s.push_str(&"A".repeat(200));
        let found = matches(s.as_bytes());
        assert!(!found.is_empty());
        let first = &found[0];
        // 40 before the first cysteine at 50; the stretch is C...W...C
        assert_eq!(first.slice.start, 10);
        assert_eq!(first.stretch, 50..50 + 1 + 10 + 1 + 60 + 1);
        assert_eq!(first.slice.end, 50 + 160);
    }

    #[test]
    fn a_sequence_without_the_pattern_has_no_match() {
        assert!(matches("A".repeat(300).as_bytes()).is_empty());
    }

    #[test]
    fn picks_follow_the_packages_thresholds() {
        assert_eq!(pick(&[10.0, 30.0, 20.0], PACKAGE, false), Some(1));
        assert_eq!(pick(&[10.0, 16.0, 20.0], PACKAGE, false), Some(1));
        assert_eq!(pick(&[1.0, 5.0, 2.0], PACKAGE, false), None);
        assert_eq!(pick(&[1.0, 5.0, 2.0], PACKAGE, true), Some(1));
    }
}
