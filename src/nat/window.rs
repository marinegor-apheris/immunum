//! Which at most 200 residues of a longer sequence `nat` numbers: the choice the ANARCII package
//! makes ([`anarcii::window`](crate::anarcii::window)), with `nat` itself as the window model.
//!
//! The package scores a candidate stretch by its numbering model's first decoder step, the top
//! logit of the first token, and compares it with 25 and 15, on its logit scale. The single-pass
//! model has no decoder step, so the score is [`window_scores`]: the mean over the residues of the
//! largest IMGT-position logit. That reads the same thing the package's score does (how sure the
//! model is that this stretch is a variable domain) from every residue instead of one token.
//!
//! The thresholds are calibrated on the validation fixtures and on stretches that are not variable
//! domains, scored with that function (`nat_4_2_128_512`, 90- to 110-residue stretches):
//!
//! | stretches                                        | n   | score, min / median / max |
//! |--------------------------------------------------|-----|---------------------------|
//! | IGH, IGK, IGL, TRA, TRB, TRG, TRD fixtures       | 798 | 5.9 / 7.5 / 8.2           |
//! | VNAR fixtures                                    | 21  | 5.3 / 5.9 / 6.6           |
//! | human CH1, C kappa, C lambda, TCR C-beta         | 4   | 3.8 / 4.1 / 5.2           |
//! | random residues around a planted Cys..Trp..Cys   | 100 | 2.3 / 3.3 / 4.4           |
//!
//! so, as the package does, the first candidate over a high threshold, 6.5 (the 5th
//! percentile of all the fixtures, above every constant domain), wins, else the
//! first over a low one, 5.25 (just above the best constant domain, just under the lowest VNAR
//! fixture). A threshold-free rule (the best-scoring candidate) was not chosen because the package
//! prefers the first domain of a sequence, which a global best does not, and because a sequence
//! holding no domain should fall through to the sliding windows rather than be sliced at its best
//! false candidate.
//!
//! The same scores were taken for the 90-residue windows (273 constructs: a fixture sequence behind
//! 0 to 140 residues of random residues, an Fc or a linker, then a constant domain or random
//! residues): the first window over 6.5 starts 0 to 23 residues before the domain (median 8), so
//! the slice from 40 before to 160 after the window starts holds the whole domain in all 273 (a
//! threshold of 5 to 6.5 does; 4 to 4.5 does not, and 7 fails twice).

use std::ops::Range;

use crate::anarcii::window::{slice_by, Thresholds};
use crate::nat::{window_scores, NatDevice};

/// The package's 25 and 15, on the scale of the `nat` model's [`window_scores`].
pub(crate) const THRESHOLDS: Thresholds = Thresholds {
    high: 6.5,
    low: 5.25,
};

/// The slice of `sequence` (longer than 200 residues) `nat` numbers.
pub(crate) fn slice_of(sequence: &str, on: NatDevice) -> Range<usize> {
    slice_by(sequence, THRESHOLDS, |strings| window_scores(strings, on))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anarcii::window::{matches, slice_by};

    const HEAVY: &str = "EVQLVESGGGLVQPGGSLRLSCAASGFNVSYSSIHWVRQAPGKGLEWVAYIYPSSGYTSYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCARSYSTKLAMDYWGQGTLVTVSS";
    const CH1: &str = "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSC";
    const FC: &str = "DKTHTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPREPQVYTLPPSRDELTKNQVSLTCLVKGFYPSDIAVEWESNGQPENNYKTTPPVLDSDGSFFLYSKLTVDKSRWQQGNVFSCSVMHEALHNHYTQKSLSLSPGK";

    fn stretch_of(sequence: &str) -> &str {
        let found = matches(sequence.as_bytes());
        &sequence[found[0].stretch.clone()]
    }

    #[test]
    fn a_variable_domain_scores_over_the_high_threshold_and_a_constant_domain_under_it() {
        let scores = window_scores(&[stretch_of(HEAVY), stretch_of(CH1)], NatDevice::Cpu);
        assert!(scores[0] > THRESHOLDS.high, "{scores:?}");
        assert!(scores[1] < THRESHOLDS.high, "{scores:?}");
    }

    #[test]
    fn a_stretch_that_is_no_domain_scores_under_the_low_threshold() {
        // The pattern's skeleton around residues of no domain
        let stretch = format!("C{}W{}C", "GS".repeat(7), "PAEKD".repeat(12));
        let score = window_scores(&[stretch.as_str()], NatDevice::Cpu)[0];
        assert!(score < THRESHOLDS.low, "{score}");
    }

    #[test]
    fn the_slice_holds_the_domain_wherever_it_sits_in_a_long_sequence() {
        for before in [0, 40, 100, 160] {
            let prefix = "PAEKDGS".chars().cycle().take(before).collect::<String>();
            let sequence = format!("{prefix}{HEAVY}{CH1}{FC}");
            let slice = slice_of(&sequence, NatDevice::Cpu);
            assert!(slice.len() <= 200, "{slice:?}");
            assert!(
                slice.start <= before && slice.end >= before + HEAVY.len(),
                "domain {before}..{} not in {slice:?}",
                before + HEAVY.len()
            );
        }
    }

    #[test]
    fn the_sliding_windows_find_a_domain_the_pattern_misses() {
        // No tryptophan in the framework: the pattern does not match, the windows decide
        let heavy = HEAVY.replace("WVRQ", "YVRQ").replace("WVAY", "YVAY");
        let sequence = format!("{}{heavy}{}", "G".repeat(90), "S".repeat(100));
        assert!(matches(sequence.as_bytes()).is_empty());
        let slice = slice_of(&sequence, NatDevice::Cpu);
        assert!(
            slice.start <= 90 && slice.end >= 90 + heavy.len() - 3,
            "{slice:?}"
        );
    }

    #[test]
    fn a_sequence_with_nothing_over_the_thresholds_falls_to_the_best_window() {
        let sequence = "GS".repeat(150);
        let slice = slice_by(&sequence, THRESHOLDS, |strings| vec![0.0; strings.len()]);
        assert_eq!(slice, 0..160);
    }
}
