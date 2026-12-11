//! The `anarcii` backend against the Python reference.
//!
//! `fixtures/anarcii_golden.jsonl` holds what the ANARCII release the embedded weights come
//! from numbered for a set of sequences, as `scripts/anarcii_golden.py` wrote it: heavy, kappa
//! and lambda chains, chains truncated at either end, chains padded with other residues, and a
//! sequence that is no antibody. The backend must reproduce every record through the public
//! API: the chain, each numbered residue's IMGT position with its insertion letter, the
//! numbered stretch of the sequence, and the score.
//!
//! `full_scale` is ignored by default. It reads a larger file of the same format from the
//! path in `ANARCII_FULL_PARITY` and prints how often the two agree:
//!
//! ```sh
//! uv run scripts/anarcii_golden.py --full --output /tmp/anarcii_full.jsonl
//! ANARCII_FULL_PARITY=/tmp/anarcii_full.jsonl \
//!     cargo test --features anarcii --test anarcii_parity -- --ignored --nocapture
//! ```

#![cfg(feature = "anarcii")]

use std::path::Path;

use immunum::{Annotator, Chain, Method, Scheme};
use serde_json::Value;

const ANTIBODY_CHAINS: [Chain; 3] = [Chain::IGH, Chain::IGK, Chain::IGL];

/// How much of the score a point of confidence stands for: the annotator reports the score
/// divided by this
const SCORE_SCALE: f32 = 30.0;

/// The two implementations add floats in different orders, so their scores differ a little
const SCORE_TOLERANCE: f32 = 0.01;

/// The confidence an annotator reports for a reference `score`
fn confidence(score: f32) -> f32 {
    (score / SCORE_SCALE).clamp(0.0, 1.0)
}

/// The most residues the model reads (`anarcii::MAX_SEQUENCE_LENGTH` in the crate)
const MAX_SEQUENCE_LENGTH: usize = 200;

/// What the reference numbered for one sequence
struct Golden {
    name: String,
    sequence: String,
    /// `H`, `K` or `L`. The reference writes `F` for a sequence it couldn't number.
    chain: String,
    score: f32,
    query_start: usize,
    /// Why the reference couldn't number the sequence
    error: Option<String>,
    /// Every IMGT position with its residue, `'-'` where the reference left a gap
    numbering: Vec<(String, char)>,
}

fn read_golden(path: &Path) -> Vec<Golden> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let records: Vec<Golden> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let value: Value = serde_json::from_str(line).expect("one JSON object per line");
            // Only a sequence the reference numbered has a stretch of the sequence to report
            let bounds = |name: &str| match value[name].as_u64() {
                Some(index) => index as usize,
                None => {
                    assert!(!value["error"].is_null(), "{line}");
                    0
                }
            };
            let numbering = value["numbering"]
                .as_array()
                .expect("`numbering` is a list")
                .iter()
                .map(|entry| {
                    let residue = entry[1].as_str().expect("a residue");
                    assert_eq!(residue.len(), 1, "{line}");
                    (
                        entry[0].as_str().expect("a position label").to_string(),
                        residue.chars().next().unwrap(),
                    )
                })
                .collect();
            Golden {
                name: value["name"].as_str().expect("a name").to_string(),
                sequence: value["sequence"].as_str().expect("a sequence").to_string(),
                chain: value["chain"].as_str().expect("a chain").to_string(),
                score: value["score"].as_f64().expect("a score") as f32,
                query_start: bounds("query_start"),
                error: value["error"].as_str().map(str::to_string),
                numbering,
            }
        })
        .collect();
    assert!(!records.is_empty(), "{} holds no records", path.display());
    records
}

impl Golden {
    /// The reference's numbered residues: `(position label, residue)` in sequence order
    fn numbered(&self) -> Vec<(String, char)> {
        self.numbering
            .iter()
            .filter(|(_, residue)| *residue != '-')
            .cloned()
            .collect()
    }

    /// The index of the last residue the reference placed. Its `query_end` can be the end of
    /// the sequence when the sequence runs on past IMGT 128, with the tail unnumbered.
    fn numbered_end(&self) -> usize {
        self.query_start + self.numbered().len() - 1
    }

    /// The residue the reference placed at the position `label`, `None` for a gap
    fn residue_at(&self, label: &str) -> Option<char> {
        self.numbering
            .iter()
            .find(|(position, _)| position == label)
            .and_then(|(_, residue)| (*residue != '-').then_some(*residue))
    }
}

/// Whether two numberings place their residues at the same positions.
///
/// The reference normalises a residue it does not know to `X`; the result reports the
/// sequence's own letter. The position either way is the same, so an `X` in the reference
/// accepts any residue.
fn same_numbering(got: &[(String, char)], expected: &[(String, char)]) -> bool {
    got.len() == expected.len()
        && got
            .iter()
            .zip(expected)
            .all(|((got_position, got_residue), (position, residue))| {
                got_position == position && (*residue == 'X' || got_residue == residue)
            })
}

/// The first place two numberings differ, for a test failure.
fn first_difference(got: &[(String, char)], expected: &[(String, char)]) -> usize {
    got.iter()
        .zip(expected)
        .position(|((got_position, got_residue), (position, residue))| {
            got_position != position || (*residue != 'X' && got_residue != residue)
        })
        .unwrap_or(got.len().min(expected.len()))
}

/// Both methods that number with the model.
const MODEL_METHODS: [Method; 2] = [Method::AnarciiAntibody, Method::BurnAntibody];

const TCR_CHAINS: [Chain; 4] = [Chain::TRA, Chain::TRB, Chain::TRG, Chain::TRD];

fn annotator(method: Method) -> Annotator {
    Annotator::with_method(&ANTIBODY_CHAINS, Scheme::IMGT, None, method).unwrap()
}

fn annotator_for(method: Method, chains: &[Chain], min_confidence: Option<f32>) -> Annotator {
    Annotator::with_method(chains, Scheme::IMGT, min_confidence, method).unwrap()
}

/// Why `annotator` numbers `golden` differently from the reference, or `None` when it doesn't
fn difference(annotator: &Annotator, golden: &Golden) -> Option<String> {
    match (&golden.error, annotator.number(&golden.sequence)) {
        (None, Ok(result)) => {
            let numbered: Vec<(String, char)> = result
                .residues(&golden.sequence)
                .expect("the result numbered the sequence")
                .map(|(position, residue)| (position.to_string(), residue))
                .collect();
            let reference = golden.numbered();
            if result.chain.to_string() != golden.chain {
                Some(format!(
                    "chain {}, but the reference called {}",
                    result.chain, golden.chain
                ))
            } else if (result.query_start, result.query_end)
                != (golden.query_start, golden.numbered_end())
            {
                Some(format!(
                    "residues {}..={}, but the reference numbered {}..={}",
                    result.query_start,
                    result.query_end,
                    golden.query_start,
                    golden.numbered_end()
                ))
            } else if !same_numbering(&numbered, &reference) {
                let first = first_difference(&numbered, &reference);
                Some(format!(
                    "the numbering differs from numbered residue {first}: {:?} there and after, \
                     the reference {:?}",
                    &numbered[first..],
                    &reference[first..]
                ))
            } else if (result.confidence - confidence(golden.score)).abs()
                > SCORE_TOLERANCE / SCORE_SCALE
            {
                Some(format!(
                    "confidence {:.4}, but the reference {:.4}",
                    result.confidence,
                    confidence(golden.score)
                ))
            } else {
                None
            }
        }
        (Some(_), Err(error)) => (error.kind() != "low_confidence").then(|| {
            format!(
                "failed with {:?}, where the reference reports low confidence",
                error.kind()
            )
        }),
        (None, Err(error)) => Some(format!(
            "failed with {error}, but the reference numbered it"
        )),
        (Some(_), Ok(result)) => Some(format!(
            "numbered it as {}, but the reference did not",
            result.chain
        )),
    }
}

fn golden_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/anarcii_golden.jsonl")
}

fn differences(annotator: &Annotator, records: &[Golden]) -> Vec<String> {
    records
        .iter()
        .filter_map(|record| {
            difference(annotator, record).map(|what| format!("{}: {what}", record.name))
        })
        .collect()
}

#[test]
fn the_golden_set_matches_the_reference() {
    let records = read_golden(&golden_path());
    // The set covers every chain, truncations, padding and a sequence that is no antibody
    for chain in ["H", "K", "L"] {
        assert!(
            records.iter().any(|record| record.chain == chain),
            "{chain}"
        );
    }
    assert!(records.iter().any(|record| record.error.is_some()));

    for method in MODEL_METHODS {
        let differences = differences(&annotator(method), &records);
        assert!(
            differences.is_empty(),
            "{} of {} sequences differ from the reference:\n{}",
            differences.len(),
            records.len(),
            differences.join("\n")
        );
    }
}

/// One checkpoint's golden, the chains it numbers, and the methods that load it.
struct ModelGolden {
    name: &'static str,
    file: &'static str,
    chains: &'static [Chain],
    /// The `anarcii_*` method: the reference's own rules, including its cut-off.
    anarcii: Method,
    /// The `burn_*` method: a plain aligner, compared on the sequences the reference numbered.
    burn: Method,
}

const MODELS: &[ModelGolden] = &[
    ModelGolden {
        name: "antibody accuracy",
        file: "fixtures/anarcii_golden.jsonl",
        chains: &ANTIBODY_CHAINS,
        anarcii: Method::AnarciiAntibody,
        burn: Method::BurnAntibody,
    },
    ModelGolden {
        name: "antibody speed",
        file: "fixtures/anarcii_antibody_speed_golden.jsonl",
        chains: &ANTIBODY_CHAINS,
        anarcii: Method::AnarciiAntibodySpeed,
        burn: Method::BurnAntibodySpeed,
    },
    ModelGolden {
        name: "TCR accuracy",
        file: "fixtures/anarcii_tcr_golden.jsonl",
        chains: &TCR_CHAINS,
        anarcii: Method::AnarciiTcr,
        burn: Method::BurnTcr,
    },
    ModelGolden {
        name: "TCR speed",
        file: "fixtures/anarcii_tcr_speed_golden.jsonl",
        chains: &TCR_CHAINS,
        anarcii: Method::AnarciiTcrSpeed,
        burn: Method::BurnTcrSpeed,
    },
    ModelGolden {
        name: "VNAR",
        file: "fixtures/anarcii_vnar_golden.jsonl",
        chains: &[Chain::IGH],
        anarcii: Method::AnarciiVnar,
        burn: Method::BurnVnar,
    },
];

/// Every checkpoint reproduces its own reference. The `anarcii_*` methods also reproduce the
/// reference's refusals; the `burn_*` methods leave the score to `min_confidence`, so on a
/// sequence the reference refused they may still return a numbering and are not compared.
#[test]
fn every_checkpoint_matches_its_reference() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for model in MODELS {
        let records = read_golden(&root.join(model.file));

        let annotator = annotator_for(model.anarcii, model.chains, None);
        let differences = differences(&annotator, &records);
        assert!(
            differences.is_empty(),
            "{}: {} of {} sequences differ from the reference:\n{}",
            model.name,
            differences.len(),
            records.len(),
            differences.join("\n")
        );

        let burn = annotator_for(model.burn, model.chains, Some(0.0));
        let differences: Vec<String> = records
            .iter()
            .filter(|record| record.error.is_none())
            .filter_map(|record| {
                difference(&burn, record).map(|what| format!("{}: {what}", record.name))
            })
            .collect();
        assert!(
            differences.is_empty(),
            "{} as a plain aligner: {} of {} numbered sequences differ:\n{}",
            model.name,
            differences.len(),
            records
                .iter()
                .filter(|record| record.error.is_none())
                .count(),
            differences.join("\n")
        );
    }
}

/// Each scheme numbers what the model found: one position per numbered residue, in the chain
/// the model called, and regions that rebuild the sequence.
#[test]
fn every_scheme_numbers_a_model_result() {
    let heavy = "QVTLKESGPTLVKPTQTLTLTCTFSGFSLRTSRVGVSWIRQPPGKALEWLAHIYWDDDKRYNPSLKSRLTISKDTSKNQVVLTMTNMDPVDTATYYCARRGFYGRKYEVNHFDYWGQGTTVTVSS";
    for method in MODEL_METHODS {
        for scheme in [
            Scheme::IMGT,
            Scheme::Kabat,
            Scheme::Chothia,
            Scheme::Martin,
            Scheme::Aho,
        ] {
            let annotator = Annotator::with_method(&ANTIBODY_CHAINS, scheme, None, method).unwrap();
            let result = annotator.number(heavy).unwrap();
            assert_eq!(result.chain, Chain::IGH, "{scheme}");
            assert_eq!(result.scheme, scheme);
            assert_eq!(
                result.positions.len(),
                result.query_end + 1 - result.query_start,
                "{scheme}"
            );
            let segments = result.segment(heavy).unwrap();
            let rebuilt: String = segments
                .regions()
                .iter()
                .map(|(_, residues)| *residues)
                .collect();
            assert_eq!(rebuilt, heavy, "{scheme}");
        }
    }
}

#[test]
fn a_sequence_past_the_model_limit_is_reported_as_too_long() {
    let records = read_golden(&golden_path());
    let numbered = records
        .iter()
        .find(|record| record.error.is_none())
        .unwrap();
    // The chain, padded with glycines to `length` residues
    let padded = |length: usize| {
        format!(
            "{}{}",
            numbered.sequence,
            "G".repeat(length - numbered.sequence.len())
        )
    };

    // At the limit the model decides; one residue past it, the sequence is not its to number
    for method in MODEL_METHODS {
        let at_limit = annotator(method).number(&padded(MAX_SEQUENCE_LENGTH));
        assert_ne!(
            at_limit.err().map(|error| error.kind()),
            Some("sequence_too_long")
        );
        let error = annotator(method)
            .number(&padded(MAX_SEQUENCE_LENGTH + 1))
            .unwrap_err();
        assert_eq!(error.kind(), "sequence_too_long");
        assert_eq!(
            error.to_string(),
            "sequence length 201 exceeds the maximum 200 the anarcii method numbers"
        );
    }
}

#[test]
fn a_chain_the_annotator_was_not_asked_for_is_reported() {
    let records = read_golden(&golden_path());
    let kappa = records.iter().find(|record| record.chain == "K").unwrap();

    for method in MODEL_METHODS {
        let heavy_only = Annotator::with_method(&[Chain::IGH], Scheme::IMGT, None, method).unwrap();
        let error = heavy_only.number(&kappa.sequence).unwrap_err();
        assert_eq!(error.kind(), "chain_mismatch");
    }
}

/// `anarcii_antibody` keeps the model's own cut-off, which refuses a sequence whatever
/// `min_confidence` is. The error carries the score the model gave.
#[test]
fn the_anarcii_cut_off_applies_whatever_the_minimum() {
    let records = read_golden(&golden_path());
    let refused = records
        .iter()
        .find(|record| record.error.is_some())
        .unwrap();
    assert!(refused.score < 15.0, "{}", refused.name);

    let lenient = annotator(Method::AnarciiAntibody);
    let error = lenient.number(&refused.sequence).unwrap_err();
    assert_eq!(error.kind(), "low_confidence");
    assert!(
        error.to_string().contains(&format!("{:.2}", refused.score)),
        "{error}"
    );
}

/// `burn_antibody` has no rule of its own on the score: `min_confidence` alone decides
/// whether a sequence the model is unsure about is numbered.
#[test]
fn min_confidence_decides_for_a_sequence_the_model_is_unsure_about() {
    let records = read_golden(&golden_path());
    let refused = records
        .iter()
        .find(|record| record.error.is_some())
        .unwrap();

    // Below the default minimum the sequence is refused, with its confidence in the error
    let error = annotator(Method::BurnAntibody)
        .number(&refused.sequence)
        .unwrap_err();
    assert_eq!(error.kind(), "low_confidence");
    assert!(
        error.to_string().starts_with("alignment confidence"),
        "{error}"
    );

    // With a lower minimum it is numbered, with the confidence that was too low
    let lenient = Annotator::with_method(
        &ANTIBODY_CHAINS,
        Scheme::IMGT,
        Some(0.0),
        Method::BurnAntibody,
    )
    .unwrap();
    let result = lenient.number(&refused.sequence).unwrap();
    assert_eq!(result.chain, Chain::IGH);
    assert!(
        (0.0..0.5).contains(&result.confidence),
        "{}",
        result.confidence
    );
    assert_eq!(
        result.positions.len(),
        result.query_end + 1 - result.query_start
    );
}

/// The model's output for a sequence that is no antibody is still a result: a numbering, or
/// an error. Never a panic.
#[test]
fn sequences_that_are_no_antibody_still_get_a_result() {
    let lenient = Annotator::with_method(
        &ANTIBODY_CHAINS,
        Scheme::IMGT,
        Some(0.0),
        Method::BurnAntibody,
    )
    .unwrap();
    let heavy = read_golden(&golden_path())
        .into_iter()
        .find(|record| record.name == "H0")
        .expect("a golden record named H0")
        .sequence;
    for sequence in [
        "A".repeat(31),
        "A".repeat(40),
        "A".repeat(60),
        "G".repeat(120),
        "X".repeat(80),
        heavy[..40].to_string(),
        heavy[..60].to_string(),
        format!("{}{}{}", &heavy[..30], "X".repeat(5), &heavy[35..]),
    ] {
        if let Ok(result) = lenient.number(&sequence) {
            assert_eq!(
                result.positions.len(),
                result.query_end + 1 - result.query_start,
                "{sequence}"
            );
        }
    }
}

/// A `min_confidence` above the model's cut-off applies to the model's score too.
#[test]
fn a_strict_min_confidence_applies_to_the_model_score() {
    let records = read_golden(&golden_path());
    // The numbered sequence the model is least confident about, short of the clamp at 30
    let numbered = records
        .iter()
        .filter(|record| record.error.is_none() && record.score < SCORE_SCALE)
        .min_by(|a, b| a.score.total_cmp(&b.score))
        .expect("a numbered sequence scored below 30");
    let with_minimum = |method: Method, min_confidence: f32| {
        Annotator::with_method(&ANTIBODY_CHAINS, Scheme::IMGT, Some(min_confidence), method)
            .unwrap()
    };
    let confidence = confidence(numbered.score);

    for method in MODEL_METHODS {
        assert!(with_minimum(method, confidence - 0.02)
            .number(&numbered.sequence)
            .is_ok());
        let error = with_minimum(method, confidence + 0.02)
            .number(&numbered.sequence)
            .unwrap_err();
        assert_eq!(error.kind(), "low_confidence");
        assert!(
            error.to_string().starts_with("alignment confidence"),
            "{error}"
        );
    }
}

#[test]
#[ignore = "numbers every sequence in the file named by ANARCII_FULL_PARITY"]
fn full_scale() {
    let path = std::env::var("ANARCII_FULL_PARITY")
        .expect("set ANARCII_FULL_PARITY to a file written by `scripts/anarcii_golden.py --full`");
    let records = read_golden(Path::new(&path));
    let annotator = annotator(Method::BurnAntibody);

    let differences = differences(&annotator, &records);
    let identical = records.len() - differences.len();
    println!(
        "{} of {} sequences numbered as the reference: {:.3}% agree",
        identical,
        records.len(),
        100.0 * identical as f64 / records.len() as f64
    );
    for difference in differences.iter().take(40) {
        println!("  {difference}");
    }

    // The conserved residues of an antibody domain: where a numbering must not go wrong
    let conserved = ["23", "41", "104", "118"];
    let numbered_by_reference: Vec<&Golden> = records
        .iter()
        .filter(|record| record.error.is_none())
        .collect();
    let (mut same, mut total) = (0, 0);
    for record in &numbered_by_reference {
        let residues: Vec<(String, char)> = match annotator.number(&record.sequence) {
            Ok(result) => result
                .residues(&record.sequence)
                .expect("the result numbered the sequence")
                .map(|(position, residue)| (position.to_string(), residue))
                .collect(),
            // Counted as a difference already by the overall figure
            Err(_) => Vec::new(),
        };
        for label in conserved {
            // Only where the reference numbered a residue: a chain that ends before a
            // conserved position has nothing to compare there
            let Some(expected) = record.residue_at(label) else {
                continue;
            };
            total += 1;
            let got = residues
                .iter()
                .find(|(position, _)| position == label)
                .map(|(_, residue)| *residue);
            if got == Some(expected) {
                same += 1;
            }
        }
    }
    println!(
        "{same} of {total} conserved residues (23, 41, 104, 118) numbered as the reference: \
         {:.4}% agree",
        100.0 * same as f64 / total as f64
    );

    assert!(
        identical as f64 / records.len() as f64 >= 0.999,
        "{} of {} sequences differ from the reference",
        differences.len(),
        records.len()
    );
    assert!(
        same as f64 / total as f64 >= 0.9999,
        "{same} of {total} conserved residues differ from the reference"
    );
}
